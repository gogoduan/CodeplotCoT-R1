from typing import List, Tuple, Optional, Sequence, Any
import io
import re
import textwrap

import torch
from PIL import Image
from transformers import PreTrainedModel, ProcessorMixin

from qwen_vl_utils import process_vision_info
from ..extras.vllm_client import VLLMClient


def _pad_to_square(image: Image.Image) -> Image.Image:
    """将图片填充为正方形，防止变形"""
    width, height = image.size
    max_size = max(width, height)
    square_image = Image.new("RGB", (max_size, max_size), (255, 255, 255))
    paste_x = (max_size - width) // 2
    paste_y = (max_size - height) // 2
    square_image.paste(image, (paste_x, paste_y))
    return square_image


def _clean_broken_code(code: str) -> str:
    """修复常见的模型幻觉，如 aximport 粘连"""
    code = code.replace("aximport", "ax\nimport")
    code = code.replace("pltimport", "plt\nimport")
    code = code.replace("npimport", "np\nimport")
    return code


def _exec_plot_code_to_pil(code: str) -> Image.Image | None:
    """执行 matplotlib 代码，返回 PIL 图片（失败则返回 None）"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        code = code.strip()
        if code.startswith("```python"):
            code = code[9:]
        elif code.startswith("```"):
            code = code[3:]
        if code.endswith("```"):
            code = code[:-3]

        code = _clean_broken_code(code)
        code = re.sub(r"plt\.show\s*\(\s*\)", "__plt_save_to_buf()", code)

        buf = io.BytesIO()

        def __plt_save_to_buf():
            plt.savefig(buf, format="png", bbox_inches="tight")
            plt.close("all")

        local_env = {"__plt_save_to_buf": __plt_save_to_buf}
        exec(code, {}, local_env)

        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        buf.close()
        return img
    except Exception:
        return None


def _all_images(conv: list[dict]) -> Optional[list[Image.Image]]:
    """
    【修改点1】：提取整个对话历史（含 user 和 assistant 刚生成的）中的所有图片。
    返回 List[Image.Image] 或者 None。
    """
    imgs = []
    for turn in conv:
        for seg in turn.get("content", []) or []:
            if seg.get("type") == "image" and isinstance(seg.get("image"), Image.Image):
                imgs.append(seg.get("image"))
    return imgs if len(imgs) > 0 else None


def parallel_iterative_mm_generate_vllm_compatible(
    model: Optional[PreTrainedModel],
    processor: ProcessorMixin,
    messages_batch: List[list[dict]],
    *,
    use_vllm: bool = False,
    vllm_client: Optional[VLLMClient] = None,
    num_generations: int = 1,
    max_steps: int = 5,
    max_new_tokens: int = 2048,
    temperature: float = 0.5,
    top_p: float = 0.9,
    top_k: int = -1,
    min_p: float = 0.0,
    stop_strings: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[list[dict]]]:
    """
    参考 `parallel_generate_vlm.py::parallel_iterative_mm_generate` 的“infer 方式”实现：
    - 多样本并行
    - 逐步生成，遇到 `<|code_start|>...<|code_end|>` 则执行代码渲染图并回喂，再继续生成
    - 支持两种后端：
      - use_vllm=False: HF `model.generate`
      - use_vllm=True : TRL `VLLMClient.generate`（server）
    """

    if not use_vllm and model is None:
        raise ValueError("use_vllm=False 时必须传入 HF model 实例。")
    if use_vllm and vllm_client is None:
        raise ValueError("use_vllm=True 时必须传入 vllm_client。")

    if stop_strings is None:
        stop_strings = ("<|code_end|>", "<|im_end|>")

    device = None if use_vllm else model.device

    # 关键配置：decoder-only 模型必须使用左 padding
    if not use_vllm and hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    batch_size = len(messages_batch)
    finished = [False] * batch_size
    text_analyses = [""] * batch_size
    step_counts = [0] * batch_size

    # A. 初始图片 Resize（与 parallel_generate_vlm.py 一致，避免 OOM）
    for i in range(batch_size):
        for turn in messages_batch[i]:
            if turn.get("role") == "user":
                for seg in turn.get("content", []):
                    if seg.get("type") == "image" and isinstance(seg.get("image"), Image.Image):
                        img = _pad_to_square(seg["image"])
                        if img.size[0] < 224:
                            img = img.resize((224, 224))
                        elif img.size[0] > 560:
                            img = img.resize((560, 560))
                        seg["image"] = img

    _round = 0
    while True:
        active_indices = [
            i for i in range(batch_size) if (not finished[i]) and (step_counts[i] < max_steps)
        ]
        if not active_indices:
            break

        import time as _time
        _t_round = _time.time()
        print(f"[iterative_gen] round={_round} active={len(active_indices)}/{batch_size} "
              f"max_steps={max_steps} max_new_tokens={max_new_tokens}")

        current_texts: List[str] = []
        current_messages_subset: List[list[dict]] = []

        for idx in active_indices:
            conv = messages_batch[idx]
            if len(conv) > 0 and conv[-1]["role"] == "user":
                text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            else:
                text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)

            if step_counts[idx] > 0:
                # 去掉末尾的 <|im_end|>\n，避免模板拼接重复终止符
                text = text.removesuffix("<|im_end|>\n")

            current_texts.append(text)
            current_messages_subset.append(conv)

        if use_vllm:
            images_for_vllm: List[Optional[list[Image.Image]]] = [_all_images(conv) for conv in current_messages_subset]

            # Round 0 去重优化：相同 prompt 合并为 n=num_generations，
            # vLLM 共享 prefill 计算，大幅减少首轮推理时间和图片传输量。
            use_dedup = (
                _round == 0
                and num_generations > 1
                and len(active_indices) == batch_size
                and batch_size % num_generations == 0
            )

            if use_dedup:
                _prompts = current_texts[::num_generations]
                _images = images_for_vllm[::num_generations]
                _n = num_generations
                print(f"[iterative_gen] round=0 DEDUP: {batch_size} -> {len(_prompts)} unique prompts, n={_n}")
            else:
                _prompts = current_texts
                _images = images_for_vllm
                _n = 1

            output = vllm_client.generate(
                prompts=_prompts,
                images=_images,
                n=_n,
                repetition_penalty=1.0,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                max_tokens=max_new_tokens,
                generation_kwargs={"stop": list(stop_strings)},
            )
            completion_ids: List[List[int]] = output["completion_ids"]
            tokenizer = processor.tokenizer
            output_texts = [
                tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                for ids in completion_ids
            ]
        else:
            image_inputs, video_inputs = process_vision_info(current_messages_subset)
            inputs = processor(
                text=current_texts,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    stop_strings=list(stop_strings),
                    tokenizer=processor.tokenizer,
                )

            generated_ids_trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_texts = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )

        _dt_round = _time.time() - _t_round
        _n_show = min(3, len(output_texts))
        print(f"[iterative_gen] round={_round} generated {len(output_texts)} completions in {_dt_round:.1f}s, showing first {_n_show}:")
        for _si in range(_n_show):
            _preview = (output_texts[_si] or "")[:300].replace("\n", "\\n")
            print(f"  [{_si}] {_preview}")
        _round += 1

        # 后处理
        for idx_in_batch, raw_text in enumerate(output_texts):
            original_idx = active_indices[idx_in_batch]

            clean_text = raw_text.replace("<|endoftext|>", "").replace("<|im_end|>", "").strip()

            if not messages_batch[original_idx] or messages_batch[original_idx][-1]["role"] == "user":
                messages_batch[original_idx].append({"role": "assistant", "content": []})

            last_content_list = messages_batch[original_idx][-1]["content"]

            if "<|code_start|>" in clean_text:
                try:
                    pre_thought, _, code_part = clean_text.partition("<|code_start|>")
                    if "<|code_end|>" in code_part:
                        code_content = code_part.split("<|code_end|>")[0]
                    else:
                        code_content = code_part

                    full_step_text = pre_thought + "<|code_start|>" + code_content + "<|code_end|>"
                    last_content_list.append({"type": "text", "text": full_step_text})
                    text_analyses[original_idx] += full_step_text

                    img = _exec_plot_code_to_pil(code_content)
                    if img is None:
                        step_counts[original_idx] += 1
                        finished[original_idx] = True
                    else:
                        img_square = _pad_to_square(img).resize((448, 448))
                        last_content_list.append({"type": "image", "image": img_square})
                        step_counts[original_idx] += 1
                except Exception:
                    if clean_text:
                        text_analyses[original_idx] += clean_text
                        last_content_list.append({"type": "text", "text": clean_text})
                    finished[original_idx] = True
            else:
                if clean_text:
                    text_analyses[original_idx] += clean_text
                    last_content_list.append({"type": "text", "text": clean_text})
                finished[original_idx] = True

    torch.cuda.empty_cache()
    text_analyses = [textwrap.dedent(t) for t in text_analyses]
    return text_analyses, messages_batch


# Backward-compatible alias (旧名字仍可用，但现在会走“infer 方式”的迭代流程)
parallel_mm_generate_vllm_compatible = parallel_iterative_mm_generate_vllm_compatible


__all__ = ["parallel_iterative_mm_generate_vllm_compatible", "parallel_mm_generate_vllm_compatible"]