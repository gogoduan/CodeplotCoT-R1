#!/usr/bin/env bash

# 启动 Qwen2.5-VL-32B 的 vLLM 服务
# 注意：
# 1. 请先在当前环境中安装 vLLM：pip install -U vllm --torch-backend auto
# 2. 根据实际 GPU 数量/型号调整 CUDA_VISIBLE_DEVICES 与 --tensor-parallel-size

set -e

# 可按需修改为你自己的权重路径或 HF 仓库名
MODEL_PATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/Qwen2.5-VL/output/Math-MM/qwen25-vl-32b-mix-train-llm-mlp-fulltune-from-resume-5e-5-5epochs-bs256-multi/checkpoint-5000"

# 使用哪些 GPU
export CUDA_VISIBLE_DEVICES=4,5,6,7

PORT=8001
TP=4          # tensor parallel size，按 GPU 数量和显存调整

echo "Starting vLLM server for Qwen2.5-VL model:"
echo "  MODEL_PATH = ${MODEL_PATH}"
echo "  CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES}"
echo "  PORT = ${PORT}, TP = ${TP}"
echo

vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --tensor-parallel-size "${TP}" \
  --limit-mm-per-prompt '{"image":2,"video":0}' \
  --max-model-len 65536

