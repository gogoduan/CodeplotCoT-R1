#!/usr/bin/env bash

# colocate 模式：8 卡全部用于训练，vLLM 与训练模型共存在同一进程中。
# 不再需要独立的 vLLM server 进程，推理速度更快（无 HTTP 开销）。
# Reward Model (4bit 量化) 在每张卡上各自常驻一份，不走 DeepSpeed ZeRO init。

set -uo pipefail

# ===== 强制使用 trl conda 环境运行（避免误用 qwen 等其它环境）=====
if [[ "${CONDA_DEFAULT_ENV:-}" != "trl" ]]; then
  echo "[run_vllm] current env=${CONDA_DEFAULT_ENV:-<none>}, re-exec in conda env: trl"
  exec conda run -n trl bash "$0" "$@"
fi

# ===== 禁用 wandb（本地调试不上传日志）=====
export WANDB_DISABLED=true
export WANDB_MODE=disabled
export WANDB_SILENT=true

# ===== NCCL 超时设置 =====
# 设为 3 分钟，让死锁时快速报错暴露真实原因，而不是等 30 分钟
export NCCL_TIMEOUT=180
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=180
# 任何卡崩溃立刻把真实报错栈抛出来，不再死等
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL

# ===== GPU 划分：8 卡全部用于训练（colocate 模式） =====
TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
TRAIN_NUM_PROCESSES="${TRAIN_NUM_PROCESSES:-8}"

# vLLM colocate 参数
# TP=1：每张卡上各自有一个独立的 vLLM 实例（不做 Tensor Parallel）
# 这样 8 张卡就有 8 个并行推理实例，总吞吐是 server 模式的 8/3 ≈ 2.7 倍
VLLM_TP="${VLLM_TP:-1}"
# GPU memory 给 vLLM 的比例（colocate 模式下要给训练留显存）
VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.35}"
# vLLM 的 max_model_len
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"

MODEL_PATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/Qwen2.5-VL/output/Math-MM/qwen25-vl-3b-except-2500-fix-pad-bs256-lr-3e-5-full-finetune-8epoch-resume/checkpoint-1500"

mkdir -p logs

# ===== 清理所有残留的 vLLM / 训练 / 孤儿子进程 =====
cleanup_old_processes() {
  local killed=0

  # 1) 杀残留的 accelerate/grpo 训练进程
  local train_pids
  train_pids=$(pgrep -f "grpo_vlm.py" 2>/dev/null || true)
  if [[ -n "${train_pids}" ]]; then
    echo "[run_vllm] killing stale training processes: ${train_pids}"
    echo "${train_pids}" | xargs kill -9 2>/dev/null || true
    killed=1
  fi

  # 2) 杀 trl 环境下的孤儿子进程（PPID=1，包括 multiprocessing worker 和 vLLM worker）
  local orphan_pids
  orphan_pids=$(ps -eo pid,ppid,cmd | awk '$2==1 && /Miniconda3\/envs\/trl\/bin\/python/ {print $1}' || true)
  if [[ -n "${orphan_pids}" ]]; then
    echo "[run_vllm] killing orphan trl workers: ${orphan_pids}"
    echo "${orphan_pids}" | xargs kill -9 2>/dev/null || true
    killed=1
  fi

  # 3) 兜底：杀当前用户所有占 GPU 的残留 python 进程
  local gpu_pids
  gpu_pids=$(fuser /dev/nvidia* 2>/dev/null | tr ' ' '\n' | sort -un | tr '\n' ' ' || true)
  if [[ -n "${gpu_pids}" ]]; then
    echo "[run_vllm] killing remaining GPU processes: ${gpu_pids}"
    echo "${gpu_pids}" | xargs kill -9 2>/dev/null || true
    killed=1
  fi

  if [[ "${killed}" -eq 1 ]]; then
    sleep 2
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
    --output_dir grpo-Qwen2.5-VL-3B-colocate \
    --learning_rate 1e-5 \
    --reward_model_name_or_path /mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/models/Qwen2.5-VL-32B-Instruct-unsloth-bnb-4bit \
    --gradient_checkpointing \
    --eval_strategy "no" \
    --dtype bfloat16 \
    --max_prompt_length 6144 \
    --max_completion_length 6144 \
    --use_peft \
    --lora_target_modules "q_proj" "v_proj" "k_proj" "o_proj" \
    --report_to none \
    --log_completions \
    --debug_rollout_print_samples 2 \
    --debug_rollout_print_every 10 \
    --temperature 0.6 \
    --num_generations 8 \
    --beta 0.0 \
    --loss_type "grpo" \
    --per_device_train_batch_size 8 \
    --use_vllm \
    --vllm_mode colocate \
    --vllm_tensor_parallel_size "${VLLM_TP}" \
    --vllm_gpu_memory_utilization "${VLLM_GPU_MEM}" \
    --vllm_enable_sleep_mode True \
    2>&1 | tee "${LOG_FILE}"
