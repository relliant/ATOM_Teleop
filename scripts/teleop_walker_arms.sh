#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/data_processing:$PWD${PYTHONPATH:+:$PYTHONPATH}"

cmd=(
    python deployment/scripts/xrobot_teleop_to_walker_arms.py
    --config deployment/configs/robot/walker/teleop_arms.yaml
)

"${cmd[@]}" "$@"
