# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# /// script
# dependencies = [
#     "trl",
#     "Pillow",
#     "peft",
#     "math-verify",
#     "latex2sympy2_extended",
#     "torchvision",
#     "trackio",
#     "kernels",
# ]
# ///

"""
pip install math_verify

# For Qwen/Qwen2.5-VL-3B-Instruct
accelerate launch \
    --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/grpo_vlm.py \
    --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
    --output_dir grpo-Qwen2.5-VL-3B-Instruct \
    --learning_rate 1e-5 \
    --gradient_checkpointing \
    --dtype bfloat16 \
    --max_prompt_length 2048 \
    --max_completion_length 1024 \
    --use_vllm \
    --vllm_mode colocate \
    --use_peft \
    --lora_target_modules "q_proj", "v_proj" \
    --log_completions

# For HuggingFaceTB/SmolVLM2-2.2B-Instruct
pip install num2words==0.5.14

accelerate launch \
    --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/grpo_vlm.py \
    --model_name_or_path HuggingFaceTB/SmolVLM2-2.2B-Instruct \
    --output_dir grpo-SmolVLM2-2.2B-Instruct \
    --learning_rate 1e-5 \
    --dtype bfloat16 \
    --max_prompt_length 2048 \
    --max_completion_length 1024 \
    --use_peft \
    --lora_target_modules "q_proj", "v_proj" \
    --log_completions \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --num_generations 2

"""

import io
import os
import sys

import torch
from datasets import load_dataset
from PIL import Image
from trl import (
    GRPOConfig,
    GRPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.rewards import accuracy_reward, think_format_reward


class _TruncatingStdout(io.TextIOBase):
    """Wraps sys.stdout to truncate any single write() call exceeding max_chars.
    Prevents base64 image data from third-party libs flooding the terminal."""
    def __init__(self, stream, max_chars=2_000):
        self._stream = stream
        self._max = max_chars

    def write(self, s):
        if len(s) > self._max:
            s = s[: self._max] + f"... [TRUNCATED, original {len(s)} chars]\n"
        return self._stream.write(s)

    def flush(self):
        return self._stream.flush()

    def fileno(self):
        return self._stream.fileno()

    def isatty(self):
        return self._stream.isatty()

sys.stdout = _TruncatingStdout(sys.stdout)


# Enable logging in a Hugging Face Space
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    ################
    # Model
    ################
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    training_args.model_init_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        training_args.model_init_kwargs["device_map"] = get_kbit_device_map()
        training_args.model_init_kwargs["quantization_config"] = quantization_config

    ################
    # Dataset
    ################
    dataset = load_dataset("/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/trl/ori_data", split="train")
    # dataset = dataset.train_test_split(test_size=100, seed=42)

    # def make_conversation(example):
    #     prompt = [
    #         {"role": "user", "content": {"type": "text", "text": example["problem"]}},
    #     ]
    #     images = [Image.open(image).convert("RGB") for image in example["image"]]
    #     for i, image in enumerate(images):
    #         if image.size[0] > 512:
    #             images[i] = image.resize((512, 512))
    #         if image.size[0] < 224:
    #             images[i] = image.resize((224, 224))

    #     return {"prompt": prompt, "images": images, "solution": example["solution"]}

    # dataset = dataset.map(make_conversation)

    def make_conversation_batched(examples):
        prompts = []
        all_images = []
        solutions = []
        
        # examples 是一个包含多个样本的字典的列表
        for i in range(len(examples["problem"])):
            prompt = [
                {"role": "user", "content": {"type": "text", "text": examples["problem"][i]}},
            ]
            prompts.append(prompt)
            solutions.append(examples["solution"][i])
            
            # 处理当前样本的图片
            img_paths = examples["image"][i]
            # 保证 features 对齐：images 字段要么是 "None"，要么是非空的 PIL.Image 列表。
            # 如果返回空列表 []，datasets 会推断成 List(null)，与其他 shard 的 List(Image) 对不上。
            if img_paths is None or len(img_paths) == 0:
                all_images.append(None)
                continue

            processed_images = []
            for img_path in img_paths:
                try:
                    img = Image.open(img_path).convert("RGB")
                except Exception:
                    # 跳过损坏/路径错误的图片，避免整个 map 失败
                    continue

                if img.size[0] > 512:
                    processed_images.append(img.resize((512, 512)))
                elif img.size[0] < 224:
                    processed_images.append(img.resize((224, 224)))
                else:
                    processed_images.append(img)

            all_images.append(processed_images if len(processed_images) > 0 else None)

        return {"prompt": prompts, "images": all_images, "solution": solutions}

    dataset = dataset.map(
        make_conversation_batched,
        batched=True,
        batch_size=100,      # 每次处理 100 条
        num_proc=16          # 多进程
    )

    # import pdb; pdb.set_trace()

    # Filter have big images
    # def filter_big_images(example):
    #     image = example["image"]
    #     return image.size[0] < 512 and image.size[1] < 512

    # dataset = dataset.filter(filter_big_images)

    train_dataset = dataset
    eval_dataset = dataset["test"] if training_args.eval_strategy != "no" else None

    ################
    # Training
    ################
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        reward_funcs=[think_format_reward, accuracy_reward],
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=get_peft_config(model_args),
    )

    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)
