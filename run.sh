/export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29501}"

# 如果你遇到卡在 "Initializing TorchBackend ... nccl" 很久，可以临时打开这些 debug/规避开关：
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV
export NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1

accelerate launch \
    --num_processes 1 \
    --main_process_port "${MASTER_PORT}" \
    --config_file examples/accelerate_configs/deepspeed_zero2.yaml \
    examples/scripts/grpo_vlm.py \
    --model_name_or_path /mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/Qwen2.5-VL/output/Math-MM/qwen25-vl-3b-except-2500-fix-pad-bs256-lr-3e-5-full-finetune-8epoch-resume/checkpoint-1500 \
    --output_dir grpo-Qwen2.5-VL-3B-Instruct \
    --learning_rate 1e-5 \
    --offload_main_model_during_reward True \
    --reward_model_name_or_path /mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/models/Qwen2.5-VL-32B-Instruct-unsloth-bnb-4bit \
    --gradient_checkpointing \
    --eval_strategy "no" \
    --dtype bfloat16 \
    --max_prompt_length 8192 \
    --max_completion_length 8192 \
    --use_peft \
    --lora_target_modules "q_proj", "v_proj", "k_proj", "o_proj" \
    --log_completions \
    --temperature 0.6 \
    --num_generations 6 \
    --beta 0.0 \
    --loss_type "grpo" \
    --per_device_train_batch_size 6
    # --attn_implementation flash_attention_2 \


# --model_name_or_path /mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/Qwen2.5-VL/output/Math-MM/qwen25-vl-32b-mix-train-llm-mlp-fulltune-from-resume-5e-5-5epochs-bs256-multi/checkpoint-5000 \
# --model_name_or_path /mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/Qwen2.5-VL/output/Math-MM/qwen25-vl-3b-except-2500-fix-pad-bs256-lr-3e-5-full-finetune-8epoch-resume/checkpoint-1500 \