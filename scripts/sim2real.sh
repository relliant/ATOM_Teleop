#!/bin/bash
cd "$(dirname "$0")/.."

policy_path="${1:-exported_policy/0417_stage2_stu/model_30000.onnx}"
net="${2:-${NET:-eno1}}"

python deployment/scripts/server_low_level_g1_real.py \
    --policy "${policy_path}" \
    --net "${net}" \
    --device cuda
