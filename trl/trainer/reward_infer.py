from qwen_vl_utils import process_vision_info
import torch
import time
import os


def reward_infer(model, processor, messages_batch, *, max_new_tokens: int = 512, debug_print: int = 0):
    if not messages_batch:
        return []

    processor.tokenizer.padding_side = "left"

    texts = [
        processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        for msg in messages_batch
    ]
    image_inputs, video_inputs = process_vision_info(messages_batch)

    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    t0 = time.time()

    # 临时将 RANK 设为 -1，让 bnb 4bit generate 以为自己在单机环境，
    # 避免 DeepSpeed ZeRO-3 的分布式 hook 干扰 generate 调用。
    _saved_rank = os.environ.get("RANK")
    _saved_local_rank = os.environ.get("LOCAL_RANK")
    _saved_world_size = os.environ.get("WORLD_SIZE")
    os.environ["RANK"] = "-1"
    os.environ["LOCAL_RANK"] = "-1"
    os.environ["WORLD_SIZE"] = "1"

    try:
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
    finally:
        # 恢复环境变量
        if _saved_rank is not None:
            os.environ["RANK"] = _saved_rank
        else:
            os.environ.pop("RANK", None)
        if _saved_local_rank is not None:
            os.environ["LOCAL_RANK"] = _saved_local_rank
        else:
            os.environ.pop("LOCAL_RANK", None)
        if _saved_world_size is not None:
            os.environ["WORLD_SIZE"] = _saved_world_size
        else:
            os.environ.pop("WORLD_SIZE", None)

    dt = time.time() - t0

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_texts = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    if debug_print and debug_print > 0:
        k = min(debug_print, len(output_texts))
        print(f"[reward_infer] batch={len(output_texts)} time={dt:.2f}s showing={k}")
        for i in range(k):
            prompt_preview = (texts[i] or "")[:300].replace("\n", "\\n")
            out_preview = (output_texts[i] or "")[:300].replace("\n", "\\n")
            print(f"[reward_infer][{i}] prompt={prompt_preview}")
            print(f"[reward_infer][{i}] out={out_preview}")

    return output_texts
