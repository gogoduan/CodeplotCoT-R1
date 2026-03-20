# from typing import Any, List, Tuple
# import io
# import re
# import textwrap
# import torch
# from PIL import Image
# from transformers.generation.stopping_criteria import StoppingCriteriaList, StoppingCriteria
# from qwen_vl_utils import process_vision_info


# def _pad_to_square(image: Image.Image) -> Image.Image:
#     width, height = image.size
#     max_size = max(width, height)
#     square_image = Image.new("RGB", (max_size, max_size), (255, 255, 255))
#     paste_x = (max_size - width) // 2
#     paste_y = (max_size - height) // 2
#     square_image.paste(image, (paste_x, paste_y))
#     return square_image

# from transformers import StoppingCriteria, StoppingCriteriaList
# import torch

# from transformers import StoppingCriteria, StoppingCriteriaList

# class StopOnNewCodeEnd(StoppingCriteria):
#     def __init__(self, tokenizer, code_end_token="<|code_end|>", eos_token_id=None, input_len=None, sample_idx=None):
#         self.tokenizer = tokenizer
#         self.code_end_token = code_end_token
#         self.eos_token_id = eos_token_id
#         self.input_len = input_len  # 当前样本的原始长度
#         self.sample_idx = sample_idx  # 样本在 batch 中的索引

#     def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
#         # 针对当前样本的 input_len 检查
#         seq = input_ids[self.sample_idx]
#         new_tokens = seq[self.input_len:]
#         if len(new_tokens) == 0:
#             return False
#         decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=False)

#         if self.code_end_token in decoded or (
#             self.eos_token_id is not None and new_tokens[-1].item() == self.eos_token_id
#         ):
#             return True  # 当前样本达到停止条件
#         return False


# def _exec_plot_code_to_pil(code: str) -> Image.Image | None:
#     try:
#         import matplotlib
#         matplotlib.use("Agg")
#         import matplotlib.pyplot as plt

#         code = re.sub(r"plt\.show\s*\(\s*\)", "__plt_save_to_buf()", code)

#         buf = io.BytesIO()

#         def __plt_save_to_buf():
#             plt.savefig(buf, format="png", bbox_inches="tight")
#             plt.close("all")

#         local_env = {"__plt_save_to_buf": __plt_save_to_buf}
#         exec(code, {}, local_env)
#         buf.seek(0)
#         img = Image.open(buf).convert("RGB")
#         buf.close()
#         return img
#     except Exception:
#         return None


# def parallel_iterative_mm_generate(
#     model,
#     processor,
#     messages_batch: List[list[dict]],
#     max_steps: int = 10,
#     max_new_tokens: int = 1024,
#     temperature: float = 0.6,
# ) -> Tuple[List[str], List[list[dict]]]:
#     """
#     参考 infer.py，实现批量样本并行的“代码→渲染图→回喂→继续”多步生成。

#     入参：
#     - model, processor：与 infer.py 相同栈（Qwen2.5-VL）
#     - messages_batch：长度为 B，每个元素是对话消息列表（含 image/text 片段），形如：
#       [{"role":"user","content":[{"type":"image","image":PIL.Image}, {"type":"text","text":"..."}]}]
#     - max_steps：最多生成中间图次数
#     - max_new_tokens：每轮生成上限

#     返回：
#     - text_analyses：长度 B 的最终解析文本（含中间 markdown 图链接占位）
#     - updated_messages_batch：长度 B 的最终消息（已附加中间图像）
#     """

#     device = model.device
#     eos_token_id = processor.tokenizer.eos_token_id

#     batch_size = len(messages_batch)
#     finished = [False] * batch_size
#     text_analyses = [""] * batch_size
#     step_counts = [0] * batch_size

#     # 统一图片规整（与 infer.py 一致）
#     for i in range(batch_size):
#         for turn in messages_batch[i]:
#             if turn.get("role") == "user":
#                 for seg in turn.get("content", []):
#                     if seg.get("type") == "image" and isinstance(seg.get("image"), Image.Image):
#                         img = _pad_to_square(seg["image"])
#                         if img.size[0] < 224:
#                             img = img.resize((224, 224))
#                         elif img.size[0] > 560:
#                             img = img.resize((560, 560))
#                         seg["image"] = img

#     with torch.no_grad():
#         while True:
#             # import pdb; pdb.set_trace()
#             if all(finished) or max(step_counts) >= max_steps:
#                 break

#             # 构造每个样本的模板文本
#             texts = []
#             for i in range(batch_size):
#                 if finished[i]:
#                     texts.append("")
#                     continue
#                 conv = messages_batch[i]
#                 if len(conv) > 0 and conv[-1]["role"] == "user":
#                     text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
#                 else:
#                     text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
#                 if step_counts[i] != 0 and text.endswith("<|im_end|>\n"):
#                     text = text[: -len("<|im_end|>\n")]
#                 texts.append(text)

#             print(messages_batch[0])

#             print("================================================")

#             print(messages_batch[1])

#             # 组织多模态 batch 输入
#             image_inputs, video_inputs = process_vision_info(messages_batch)
#             inputs = processor(
#                 text=texts,
#                 images=image_inputs,
#                 videos=video_inputs,
#                 padding=True,
#                 return_tensors="pt",
#             )
#             inputs = inputs.to(device)

#             # input_lens = (inputs["attention_mask"].sum(dim=1)).tolist()

#             # # 为每个样本构造独立停止条件
#             # criteria_list = []
#             # for i, l in enumerate(input_lens):
#             #     criteria_list.append(
#             #         StopOnNewCodeEnd(
#             #             processor.tokenizer,
#             #             eos_token_id=eos_token_id,
#             #             input_len=l,
#             #             sample_idx=i,
#             #         )
#             #     )

#             # stopping_criteria = StoppingCriteriaList(criteria_list)
#             stopping_criteria = StoppingCriteriaList([])

#             # 调用 generate
#             generated_ids = model.generate(
#                 **inputs,
#                 max_new_tokens=4096,
#                 do_sample=True,
#                 eos_token_id=eos_token_id,
#                 stopping_criteria=stopping_criteria,
#                 temperature=temperature,
#                 top_p=0.85,
#             )
            
#             generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
#             output_texts = processor.batch_decode(
#                 generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
#             )

#             # 逐样本处理输出
#             for i in range(batch_size):
#                 if finished[i]:
#                     continue
#                 out_text_i = output_texts[i]

#                 if "<|code_start|>" in out_text_i and "<|code_end|>" in out_text_i:
#                     try:
#                         prefix, rest = out_text_i.split("<|code_start|>", 1)
#                         code, _ = rest.split("<|code_end|>", 1)
#                     except Exception:
#                         text_analyses[i] += out_text_i
#                         finished[i] = True
#                         continue

#                     img = _exec_plot_code_to_pil(code)
#                     if img is None:
#                         text_analyses[i] += out_text_i
#                         finished[i] = True
#                         continue

#                     text_analyses[i] += prefix
#                     img_square = _pad_to_square(img).resize((448, 448))
#                     step_counts[i] += 1

#                     if len(messages_batch[i]) == 1:
#                         messages_batch[i].append({
#                             "role": "assistant",
#                             "content": [
#                                 {"type": "text", "text": prefix + "<|code_start|>" + code + "<|code_end|>"},
#                                 {"type": "image", "image": img_square},
#                             ],
#                         })
#                     else:
#                         messages_batch[i][-1]["content"].append({"type": "text", "text": prefix + "<|code_start|>" + code + "<|code_end|>"})
#                         messages_batch[i][-1]["content"].append({"type": "image", "image": img_square})
#                 else:
#                     messages_batch[i][-1]["content"].append({"type": "text", "text": out_text_i})
#                     text_analyses[i] += out_text_i
#                     finished[i] = True

#     text_analyses = [textwrap.dedent(t) for t in text_analyses]
#     return text_analyses, messages_batch


# __all__ = ["parallel_iterative_mm_generate"]

from typing import Any, List, Tuple
import io
import re
import textwrap
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import PreTrainedModel, ProcessorMixin

# ==========================================
# 1. 辅助工具：图片处理与代码执行
# ==========================================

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
    """执行代码，返回 PIL 图片"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        
        # 1. 移除 Markdown 标记
        code = code.strip()
        if code.startswith("```python"): code = code[9:]
        elif code.startswith("```"): code = code[3:]
        if code.endswith("```"): code = code[:-3]
        
        # 2. 修复和替换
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
    except Exception as e:
        # print(f"Exec Error: {e}") 
        return None

# ==========================================
# 2. 并行推理主函数 (Logic Fixed)
# ==========================================

def parallel_iterative_mm_generate(
    model: PreTrainedModel,
    processor: ProcessorMixin,
    messages_batch: List[list[dict]],
    max_steps: int = 5,
    max_new_tokens: int = 2048,
    temperature: float = 0.5,
) -> Tuple[List[str], List[list[dict]]]:

    device = model.device
    
    # 关键配置：decoder-only 模型必须使用左 padding
    if hasattr(processor, "tokenizer"):
        tokenizer = processor.tokenizer
        tokenizer.padding_side = "left"
        # 若没有 pad_token，则回退到 eos_token，避免 generate 时的 warning / 错误行为
        # if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        #     tokenizer.pad_token_id = tokenizer.eos_token_id
    else:
        tokenizer = None
    batch_size = len(messages_batch)
    
    # 状态标记
    finished = [False] * batch_size
    text_analyses = [""] * batch_size # 最终返回的完整文本
    step_counts = [0] * batch_size

    # A. 初始图片 Resize (防止 OOM)
    for i in range(batch_size):
        for turn in messages_batch[i]:
            if turn.get("role") == "user":
                for seg in turn.get("content", []):
                    if seg.get("type") == "image" and isinstance(seg.get("image"), Image.Image):
                        img = _pad_to_square(seg["image"])
                        # 根据你的需求保持 Resize 逻辑
                        if img.size[0] < 224:
                            img = img.resize((224, 224))
                        elif img.size[0] > 560:
                            img = img.resize((560, 560))
                        seg["image"] = img

    while True:
        # 1. 筛选 active indices (只跑还没停的)
        active_indices = [
            i for i in range(batch_size) 
            if not finished[i] and step_counts[i] < max_steps
        ]

        if not active_indices:
            break

        # 2. 构造 Prompt
        current_texts = []
        current_messages_subset = []

        

        for idx in active_indices:
            conv = messages_batch[idx]
            # 使用 apply_chat_template
            # text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            if (len(conv) > 0 and conv[-1]["role"] == "user"):
                text = processor.apply_chat_template(
                    conv, tokenize=False, add_generation_prompt=True
                )
            else:
                text = processor.apply_chat_template(
                    conv, tokenize=False, add_generation_prompt=False
                )
            
            if step_counts[idx] > 0:
                text = text.removesuffix("<|im_end|>\n")
            current_texts.append(text)
            current_messages_subset.append(conv)

        # import pdb; pdb.set_trace()
            # if step_counts[idx] > 0:
            #     # if text.strip().endswith("<|im_end|>"):
            #     #     text = text.rpartition("<|im_end|>")[0]
            #     # elif text.endswith("<|im_end|>\n"):
            #     #     text = text[:-len("<|im_end|>\n")]
            #     import pdb; pdb.set_trace()
            #     text = text[:-len("<|im_end|>\n<|im_start|>assistant\n")]
            
            

        # 3. Forward
        image_inputs, video_inputs = process_vision_info(current_messages_subset)
        inputs = processor(
            text=current_texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        # 4. Generate
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                # do_sample=False,
                do_sample=True,
                # top_p=0.9,
                temperature=temperature,
                stop_strings=["<|code_end|>", "<|im_end|>"], 
                tokenizer=processor.tokenizer, 
            )

        # 5. Decode
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_texts = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

        # import pdb; pdb.set_trace()

        # 6. 后处理 (处理每个样本)
        for idx_in_batch, raw_text in enumerate(output_texts):
            # import pdb; pdb.set_trace()
            original_idx = active_indices[idx_in_batch]
            
            # 清洗 padding，保留结构
            clean_text = raw_text.replace("<|endoftext|>", "").replace("<|im_end|>", "").strip()
            
            # 【核心修正】：确保当前最后一条是 Assistant 消息
            # 如果上一条是 User，说明这是 Assistant 的第一句话，新建一条
            if messages_batch[original_idx][-1]["role"] == "user":
                messages_batch[original_idx].append({"role": "assistant", "content": []})
            
            # 拿到 content 的引用 (List)
            last_content_list = messages_batch[original_idx][-1]["content"]

            # 检查是否有代码
            if "<|code_start|>" in clean_text:
                try:
                    # 分割：Thought | Code | Remainder
                    pre_thought, _, code_part = clean_text.partition("<|code_start|>")
                    
                    if "<|code_end|>" in code_part:
                        code_content = code_part.split("<|code_end|>")[0]
                    else:
                        code_content = code_part

                    # 构造这一步的完整文本
                    full_step_text = pre_thought + "<|code_start|>" + code_content + "<|code_end|>"
                    
                    # 1. 把文本 append 进历史
                    last_content_list.append({"type": "text", "text": full_step_text})
                    text_analyses[original_idx] += full_step_text

                    # 2. 执行代码
                    img = _exec_plot_code_to_pil(code_content)

                    if img is None:
                        # 失败：记录错误，不标记 finished，让它继续尝试文字推理
                        print(f"Sample {original_idx}: Code execution failed.")
                        step_counts[original_idx] += 1
                        finished[original_idx] = True
                    else:
                        # 成功：回填图 -> 继续 Loop
                        print(f"Sample {original_idx}: Plot generated. Resuming...")
                        img_square = _pad_to_square(img).resize((448, 448))
                        last_content_list.append({"type": "image", "image": img_square})
                        step_counts[original_idx] += 1
                
                except Exception as e:
                    print(f"Parse Error: {e}")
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
    return text_analyses, messages_batch

__all__ = ["parallel_iterative_mm_generate"]