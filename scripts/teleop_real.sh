#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/data_processing:$PWD${PYTHONPATH:+:$PYTHONPATH}"

robot="tienkung"
if [[ $# -gt 0 && "$1" != --* ]]; then
    robot="$1"
    shift
fi

case "${robot}" in
    tienkung)
        robot="tienkung"
        ;;
    *)
        echo "Unsupported real robot: ${robot}" >&2
        echo "Usage: bash scripts/teleop_real.sh [tienkung]" >&2
        exit 1
        ;;
esac

cmd=(
    python deployment/scripts/xrobot_teleop_to_real.py
    --config deployment/configs/robot/tienkung/teleop_real.yaml
    --robot "${robot}"
)

"${cmd[@]}" "$@"
