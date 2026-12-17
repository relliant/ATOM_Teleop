#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/data_processing:$PWD${PYTHONPATH:+:$PYTHONPATH}"

robot="unitree_g1"
config="deployment/configs/robot/g1/teleop.yaml"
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
        config="deployment/configs/robot/tienkung/teleop_sim.yaml"
        ;;
    walker)
        robot="walker"
        config="deployment/configs/robot/walker/teleop_sim.yaml"
        ;;
    walker-supermimic)
        robot="walker"
        config="deployment/configs/robot/walker/teleop_supermimic.yaml"
        ;;
    *)
        echo "Unsupported robot: ${robot}" >&2
        echo "Usage: bash scripts/teleop.sh [g1|unitree_g1|tienkung|walker|walker-supermimic]" >&2
        exit 1
        ;;
esac

cmd=(
    python deployment/scripts/xrobot_teleop_to_sim.py
    --config "${config}"
    --robot "${robot}"
)

"${cmd[@]}" "$@"
