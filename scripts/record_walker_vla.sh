#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/data_processing:$PWD${PYTHONPATH:+:$PYTHONPATH}"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/record_walker_vla.sh <output_dir> <instruction> [--success|--no-success]

Example:
  bash scripts/record_walker_vla.sh \
    ~/vla_data/walker_task \
    "Pick up the object"

Recorder settings are loaded from deployment/configs/robot/walker/record_vla.yaml.
EOF
}

if [[ $# -lt 2 ]]; then
    usage >&2
    exit 2
fi

output_dir="$1"
instruction="$2"
shift 2

cmd=(
    python deployment/scripts/record_walker_vla_pkl.py
    --config deployment/configs/robot/walker/record_vla.yaml
    --output "${output_dir}"
    --instruction "${instruction}"
)

cmd+=("$@")
"${cmd[@]}"
