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
        cmd=(
            python deployment/scripts/xrobot_teleop_to_real.py
            --config deployment/configs/robot/tienkung/teleop_real.yaml
            --robot tienkung
        )
        ;;
    walker)
        policy="${1:-}"
        if [[ -z "${policy}" || "${policy}" == --* ]]; then
            echo "Usage: bash scripts/teleop_real.sh walker <walker_policy.onnx> [options...]" >&2
            exit 1
        fi
        shift
        cmd=(
            python deployment/scripts/xrobot_teleop_to_walker_real.py
            --config deployment/configs/robot/walker/teleop_real.yaml
            --policy "${policy}"
        )
        ;;
    *)
        echo "Unsupported real robot: ${robot}" >&2
        echo "Usage: bash scripts/teleop_real.sh [tienkung|walker] [policy/options]" >&2
        exit 1
        ;;
esac

"${cmd[@]}" "$@"
