# import random
# from PIL import Image
# from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
# from qwen_vl_utils import process_vision_info

# # 1. Load the model
# print("Loading model...")
# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/models/Qwen2.5-VL-32B-Instruct-unsloth-bnb-4bit", 
#     torch_dtype="auto", 
#     device_map="auto"
# )

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

# 1. 显式配置量化参数
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16, # 如果你的显卡是 Ampere 架构及以上（如 A100/30系/40系），推荐 bfloat16；否则用 float16
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

print("Loading model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/models/Qwen2.5-VL-32B-Instruct-unsloth-bnb-4bit", 
    device_map="auto",
    quantization_config=quantization_config,
    torch_dtype=torch.bfloat16 # 建议明确指定 dtype，避免 "auto" 导致意外的类型转换
)

# 2. Load the processor (不设置 min_pixels 和 max_pixels)
print("Loading processor...")
processor = AutoProcessor.from_pretrained(
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/models/Qwen2.5-VL-32B-Instruct-unsloth-bnb-4bit"
)

processor.tokenizer.padding_side = "left"

messages1 = [
    {
        "role": "user",
        "content": [
            # {"type": "image", "image": "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/trl/test.png"},
            {"type": "text", "text": "Please solve the following equation: 2x + 3 = 7. You now have to write the solution in a detailed way."},
        ],
    }
]

messages2 = [
    {"role": "user", "content": "Please give a 100 words introduction about yourself."},
]
# Combine messages for batch processing
messages = [messages1, messages2]

texts = [
    processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    for msg in messages
]
# import pdb; pdb.set_trace()
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=texts,
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
)
inputs = inputs.to("cuda")

import pdb; pdb.set_trace()

# Batch Inference
generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_texts = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
# import pdb; pdb.set_trace()
print(output_texts)