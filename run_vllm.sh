#!/usr/bin/env bash

# colocate 模式：8 卡全部用于训练，vLLM 与训练模型共存在同一进程中。
# 32B 模型：ZeRO-3 分片训练 + vLLM TP=8 colocate 推理

set -uo pipefail

# ===== 强制使用 trl conda 环境运行（避免误用 qwen 等其它环境）=====
if [[ "${CONDA_DEFAULT_ENV:-}" != "trl" ]]; then
  echo "[run_vllm] current env=${CONDA_DEFAULT_ENV:-<none>}, re-exec in conda env: trl"
  exec conda run -n trl bash "$0" "$@"
fi

# ===== 禁用 wandb =====
export WANDB_DISABLED=true
export WANDB_MODE=disabled
export WANDB_SILENT=true

# ===== NCCL 超时设置（32B需要更长时间） =====
export NCCL_TIMEOUT=600
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL

# ===== GPU 划分：8 卡全部用于训练 =====
TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
TRAIN_NUM_PROCESSES="${TRAIN_NUM_PROCESSES:-8}"

# 32B 模型 vLLM colocate 参数
# TP=8：8张卡共同承载一个 vLLM 实例（32B 单卡放不下）
VLLM_TP="${VLLM_TP:-8}"
# 给 vLLM 留 45% 显存（32B bf16 约 64GB，8卡分摊后每卡 8GB，
# 加上 KV cache 需要更多空间，但训练也需要显存）
VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.45}"
# 适当缩短序列长度以节省显存
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"

MODEL_PATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/Qwen2.5-VL/output/Math-MM/qwen25-vl-32b-mix-train-llm-mlp-fulltune-from-resume-5e-5-5epochs-bs256-multi/checkpoint-5000"

mkdir -p logs

# ===== 清理所有残留进程 =====
cleanup_old_processes() {
  local killed=0

  local train_pids
  train_pids=$(pgrep -f "grpo_vlm.py" 2>/dev/null || true)
  if [[ -n "${train_pids}" ]]; then
    echo "[run_vllm] killing stale training processes: ${train_pids}"
    echo "${train_pids}" | xargs kill -9 2>/dev/null || true
    killed=1
  fi

  local orphan_pids
  orphan_pids=$(ps -eo pid,ppid,cmd | awk '$2==1 && /Miniconda3\/envs\/trl\/bin\/python/ {print $1}' || true)
  if [[ -n "${orphan_pids}" ]]; then
    echo "[run_vllm] killing orphan trl workers: ${orphan_pids}"
    echo "${orphan_pids}" | xargs kill -9 2>/dev/null || true
    killed=1
  fi

  local gpu_pids
  gpu_pids=$(fuser /dev/nvidia* 2>/dev/null | tr ' ' '\n' | sort -un | tr '\n' ' ' || true)
  if [[ -n "${gpu_pids}" ]]; then
    echo "[run_vllm] killing remaining GPU processes: ${gpu_pids}"
    echo "${gpu_pids}" | xargs kill -9 2>/dev/null || true
    killed=1
  fi

  if [[ "${killed}" -eq 1 ]]; then
    sleep 3
    echo "[run_vllm] cleanup done."
  fi
}

cleanup_old_processes

LOG_FILE="logs/train_$(date +%Y%m%d_%H%M%S).log"
echo "[run_vllm] logging to ${LOG_FILE}"

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" accelerate launch \
    --num_processes "${TRAIN_NUM_PROCESSES}" \
    --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/grpo_vlm.py \
    --model_name_or_path "${MODEL_PATH}" \
    --output_dir grpo-Qwen2.5-VL-32B-colocate \
    --learning_rate 1e-5 \
    --reward_model_name_or_path /mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/models/Qwen2.5-VL-32B-Instruct-unsloth-bnb-4bit \
    --gradient_checkpointing \
    --eval_strategy "no" \
    --dtype bfloat16 \
    --max_prompt_length 4096 \
    --max_completion_length 4096 \
    --use_peft \
    --lora_target_modules "q_proj" "v_proj" "k_proj" "o_proj" \
    --report_to none \
    --log_completions \
    --debug_rollout_print_samples 1 \
    --debug_rollout_print_every 10 \
    --temperature 0.6 \
    --num_generations 4 \
    --beta 0.0 \
    --loss_type "grpo" \
    --per_device_train_batch_size 2 \
    --use_vllm \
    --vllm_mode colocate \
    --vllm_tensor_parallel_size "${VLLM_TP}" \
    --vllm_gpu_memory_utilization "${VLLM_GPU_MEM}" \
    --vllm_enable_sleep_mode True \
    --vllm_max_model_len "${VLLM_MAX_MODEL_LEN}" \
    2>&1 | tee "${LOG_FILE}"
