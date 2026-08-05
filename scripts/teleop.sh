#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/data_processing:$PWD${PYTHONPATH:+:$PYTHONPATH}"

robot="unitree_g1"
if [[ $# -gt 0 && "$1" != --* ]]; then
    robot="$1"
    shift
fi

case "${robot}" in
    g1|unitree_g1)
        robot="unitree_g1"
        ;;
    tienkung)
        robot="tienkung"
        ;;
    *)
        echo "Unsupported robot: ${robot}" >&2
        echo "Usage: bash scripts/teleop.sh [g1|unitree_g1|tienkung]" >&2
        exit 1
        ;;
esac

cmd=(
    python deployment/scripts/xrobot_teleop_to_sim.py
    --robot "${robot}"
    --actual_human_height 1.6
    --redis_ip localhost
    --redis_db 0
    --target_fps 100
    --measure_fps 1
    --toggle_button_field key_one
    --exit_button_field key_one
    --trigger_combo_threshold 0.5
    --xrobot_wait_timeout 30
)

"${cmd[@]}" "$@"
