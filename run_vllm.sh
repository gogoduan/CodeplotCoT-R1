#!/usr/bin/env bash

# 简单示例：使用 vLLM server 做并行多模态推理的 GRPO 训练
# 你可以根据需要修改模型路径、端口、TP/DP 设置等。
#
# 推荐做法（避免训练与推理抢同一批卡）：
# - 训练进程用 CUDA_VISIBLE_DEVICES 指向“训练卡”
# - vLLM server 进程用 --vllm_server_launch_cuda_visible_devices 指向“推理卡”
# 这样主模型不会在同一张卡上重复占显存，同时 vLLM 可以用多卡 TP/DP 提速。

set -euo pipefail

# ===== 强制使用 trl conda 环境运行（避免误用 qwen 等其它环境）=====
if [[ "${CONDA_DEFAULT_ENV:-}" != "trl" ]]; then
  echo "[run_vllm] current env=${CONDA_DEFAULT_ENV:-<none>}, re-exec in conda env: trl"
  exec conda run -n trl bash "$0" "$@"
fi

# ===== 禁用 wandb（本地调试不上传日志）=====
export WANDB_DISABLED=true
export WANDB_MODE=disabled
export WANDB_SILENT=true

# ===== GPU 划分（单机 8 卡：2 卡训练 + 6 卡推理）=====
# 你可以在命令行覆盖：
#   TRAIN_GPUS="0,1" INFER_GPUS="2,3,4,5,6,7" bash run_vllm.sh
TRAIN_GPUS="${TRAIN_GPUS:-0,1}"
INFER_GPUS="${INFER_GPUS:-2,3,4,5,6,7}"

# 训练卡数量（用于 accelerate 的 --num_processes）
TRAIN_NUM_PROCESSES="${TRAIN_NUM_PROCESSES:-2}"

# vLLM server: TP2+DP3 = 6 卡，3 个推理实例并行
# TP=2 能整除 Qwen2.5-VL-32B 的 40 heads，每实例占 2 卡约 32GB 模型权重
VLLM_TP="${VLLM_TP:-2}"
VLLM_DP="${VLLM_DP:-3}"

# 端口与通信端口（确保节点内不冲突）
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_WEIGHT_UPDATE_GROUP_PORT="${VLLM_WEIGHT_UPDATE_GROUP_PORT:-51216}"
# vLLM 冷启动可能很慢（大模型+TP），建议把超时拉长
VLLM_SERVER_TIMEOUT="${VLLM_SERVER_TIMEOUT:-1800}"
# vLLM 的 max_model_len：不需要 128k 的话强烈建议降下来，加速启动&降低风险
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"

# 是否预启动 vLLM（让 vLLM 的加载/编译与训练模型加载并行）
PRESTART_VLLM="${PRESTART_VLLM:-1}"

MODEL_PATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/Qwen2.5-VL/output/Math-MM/qwen25-vl-3b-except-2500-fix-pad-bs256-lr-3e-5-full-finetune-8epoch-resume/checkpoint-1500"

mkdir -p logs

# ===== 清理所有残留的 vLLM / 训练 / 孤儿子进程 =====
cleanup_old_processes() {
  local killed=0

  # 1) 杀占用 vLLM 端口的进程
  if lsof -i :"${VLLM_PORT}" -t &>/dev/null; then
    echo "[run_vllm] port ${VLLM_PORT} is occupied, killing..."
    lsof -i :"${VLLM_PORT}" -t | xargs kill -9 2>/dev/null
    killed=1
  fi

  # 2) 杀残留的 vllm_serve 进程
  local vllm_pids
  vllm_pids=$(pgrep -f "trl.scripts.vllm_serve" 2>/dev/null || true)
  if [[ -n "${vllm_pids}" ]]; then
    echo "[run_vllm] killing stale vllm_serve processes: ${vllm_pids}"
    echo "${vllm_pids}" | xargs kill -9 2>/dev/null
    killed=1
  fi

  # 3) 杀残留的 accelerate/grpo 训练进程
  local train_pids
  train_pids=$(pgrep -f "grpo_vlm.py" 2>/dev/null || true)
  if [[ -n "${train_pids}" ]]; then
    echo "[run_vllm] killing stale training processes: ${train_pids}"
    echo "${train_pids}" | xargs kill -9 2>/dev/null
    killed=1
  fi

  # 4) 杀 trl 环境下的孤儿子进程（PPID=1，包括 multiprocessing worker 和 vLLM worker）
  local orphan_pids
  orphan_pids=$(ps -eo pid,ppid,cmd | awk '$2==1 && /Miniconda3\/envs\/trl\/bin\/python/ {print $1}' || true)
  if [[ -n "${orphan_pids}" ]]; then
    echo "[run_vllm] killing orphan trl workers: ${orphan_pids}"
    echo "${orphan_pids}" | xargs kill -9 2>/dev/null
    killed=1
  fi

  # 5) 兜底：杀当前用户所有占 GPU 的残留 python 进程
  local gpu_pids
  gpu_pids=$(fuser /dev/nvidia* 2>/dev/null | tr ' ' '\n' | sort -un | tr '\n' ' ' || true)
  if [[ -n "${gpu_pids}" ]]; then
    echo "[run_vllm] killing remaining GPU processes: ${gpu_pids}"
    echo "${gpu_pids}" | xargs kill -9 2>/dev/null
    killed=1
  fi

  if [[ "${killed}" -eq 1 ]]; then
    sleep 2
    echo "[run_vllm] cleanup done."
  fi
}

cleanup_old_processes

if [[ "${PRESTART_VLLM}" == "1" ]]; then
  VLLM_LOG="logs/vllm_server_${VLLM_PORT}_$(date +%Y%m%d_%H%M%S).log"
  echo "[run_vllm] prestarting vLLM server on ${INFER_GPUS} -> ${VLLM_LOG}"
  # 后台启动 vLLM server（不阻塞），让其与训练模型加载并行进行
  CUDA_VISIBLE_DEVICES="${INFER_GPUS}" \
    nohup python -u -m trl.scripts.vllm_serve \
      --model "${MODEL_PATH}" \
      --host 0.0.0.0 \
      --port "${VLLM_PORT}" \
      --tensor_parallel_size "${VLLM_TP}" \
      --data_parallel_size "${VLLM_DP}" \
      --gpu_memory_utilization 0.90 \
      --max_model_len "${VLLM_MAX_MODEL_LEN}" \
      --enforce_eager \
      --enable_prefix_caching True \
      >> "${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!
  echo "[run_vllm] vLLM PID=${VLLM_PID}"
fi

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" nohup accelerate launch \
    --num_processes "${TRAIN_NUM_PROCESSES}" \
    --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/grpo_vlm.py \
    --model_name_or_path "${MODEL_PATH}" \
    --output_dir grpo-Qwen2.5-VL-32B-Instruct-vllm \
    --learning_rate 1e-5 \
    --offload_main_model_during_reward True \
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
    --per_device_train_batch_size 16 \
    --use_vllm \
    --vllm_mode server \
    --vllm_server_auto_start False \
    --vllm_server_base_url "http://127.0.0.1:${VLLM_PORT}" \
    --vllm_server_port "${VLLM_PORT}" \
    --vllm_server_public_host "${MASTER_ADDR:-127.0.0.1}" \
    --vllm_server_launch_cuda_visible_devices "${INFER_GPUS}" \
    --vllm_server_tensor_parallel_size "${VLLM_TP}" \
    --vllm_server_data_parallel_size "${VLLM_DP}" \
    --vllm_server_gpu_memory_utilization 0.90 \
    --vllm_server_max_model_len "${VLLM_MAX_MODEL_LEN}" \
    --vllm_server_enforce_eager True \
    --vllm_weight_update_group_port "${VLLM_WEIGHT_UPDATE_GROUP_PORT}" \
    --vllm_server_timeout "${VLLM_SERVER_TIMEOUT}" &

