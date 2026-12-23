#!/bin/bash
cd "$(dirname "$0")/.."

output_dir="${1:-}"
instruction="${2:-}"
if [[ -z "${output_dir}" || -z "${instruction}" ]]; then
    echo "Usage: bash scripts/record_tienkung.sh <output_dir> <instruction> [teleop options...]" >&2
    exit 1
fi
shift 2

bash scripts/teleop_real.sh tienkung \
    --record_output "${output_dir}" \
    --record_instruction "${instruction}" \
    "$@"
