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
  --record_proprio  record one proprio segment per motion server playback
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
            --xml assets/g1/g1_sim2sim_29dof.xml
            --policy "${ckpt_path}"
            --device cuda
            --measure_fps 1
            --policy_frequency 100
            --limit_fps 1
            --redis_ip localhost
            --redis_db 0
        )
        ;;
    tienkung)
        cmd=(
            python deployment/scripts/server_low_level_tienkung_sim.py
            --xml assets/tienkung/mjcf/tienkung.xml
            --policy "${ckpt_path}"
            --device cuda
            --measure_fps 1
            --policy_frequency 50
            --limit_fps 1
            --redis_ip localhost
            --redis_db 0
        )
        ;;
    walker)
        cmd=(
            python deployment/scripts/server_low_level_walker_sim.py
            --xml assets/walker/urdf/walker_tienkung_ei_nofinger_aligned.xml
            --policy "${ckpt_path}"
            --device cuda
            --measure_fps 1
            --policy_frequency 50
            --limit_fps 1
            --redis_ip localhost
            --redis_db 0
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
