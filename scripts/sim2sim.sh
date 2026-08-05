#!/bin/bash
cd "$(dirname "$0")/.."

usage() {
    cat <<'EOF'
Usage:
  bash scripts/sim2sim.sh <policy_onnx_path> [sim2sim_args...]
  bash scripts/sim2sim.sh <robot> <policy_onnx_path> [sim2sim_args...]

Robots:
  g1 (default)
  tienkung
  walker

Options:
  --config PATH       use an alternate YAML configuration
  --record_proprio    record one proprio segment per motion server playback
  --record_video      record the MuJoCo viewer
EOF
}

robot="g1"
case "${1:-}" in
    g1|unitree_g1)
        robot="g1"
        shift
        ;;
    tienkung)
        robot="tienkung"
        shift
        ;;
    walker)
        robot="walker"
        shift
        ;;
esac

ckpt_path="${1:-}"
if [[ -z "${ckpt_path}" ]]; then
    usage
    exit 1
fi
shift

ckpt_path=$(realpath "${ckpt_path}")
extra_args=("$@")

case "${robot}" in
    g1)
        cmd=(
            python deployment/scripts/server_low_level_g1_sim.py
            --config deployment/configs/robot/g1/sim.yaml
            --policy "${ckpt_path}"
        )
        ;;
    tienkung)
        cmd=(
            python deployment/scripts/server_low_level_tienkung_sim.py
            --config deployment/configs/robot/tienkung/sim.yaml
            --policy "${ckpt_path}"
        )
        ;;
    walker)
        cmd=(
            python deployment/scripts/server_low_level_walker_sim.py
            --config deployment/configs/robot/walker/sim.yaml
            --policy "${ckpt_path}"
        )
        ;;
    *)
        echo "Unsupported robot: ${robot}" >&2
        usage
        exit 1
        ;;
esac

cmd+=("${extra_args[@]}")
"${cmd[@]}"
