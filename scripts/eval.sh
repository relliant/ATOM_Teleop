#!/bin/bash
cd "$(dirname "$0")/.."

sim_pkl="${1:-}"
motion_file="${2:-}"
robot="${3:-unitree_g1}"
if [[ -z "${sim_pkl}" || -z "${motion_file}" ]]; then
    echo "Usage: bash scripts/eval.sh <sim_recording.pkl> <motion.pkl|yaml> [robot]" >&2
    exit 1
fi
shift 2
if [[ $# -gt 0 && "${1}" != --* ]]; then
    shift
fi

case "${robot}" in
    g1|unitree_g1) xml="assets/g1/g1_sim2sim_29dof.xml"; robot="unitree_g1" ;;
    tienkung) xml="assets/tienkung/mjcf/tienkung.xml" ;;
    walker) xml="assets/walker/urdf/walker_tienkung_ei_nofinger_aligned.xml" ;;
    *) echo "Unsupported robot: ${robot}" >&2; exit 1 ;;
esac

python deployment/scripts/eval_sim_tracking.py \
    --config deployment/configs/tools/eval_sim_tracking.yaml \
    --sim_pkl "${sim_pkl}" \
    --motion_file "${motion_file}" \
    --robot "${robot}" \
    --xml "${xml}" \
    "$@"
