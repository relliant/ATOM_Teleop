#!/bin/bash
cd "$(dirname "$0")/.."

robot="${1:-}"
if [[ -z "${robot}" ]]; then
    echo "Usage: bash scripts/start_motion_server.sh <robot> <motion_file>" >&2
    exit 1
fi

case "${robot}" in
    g1)
        robot="unitree_g1"
        ;;
    unitree_g1)
        ;;
    tienkung)
        ;;
    walker)
        ;;
    *)
        echo "Unsupported robot: ${robot}" >&2
        echo "Supported robots: g1, unitree_g1, tienkung, walker" >&2
        exit 1
        ;;
esac

motion_file="${2:-}"
if [[ -z "${motion_file}" ]]; then
        echo "Usage: bash scripts/start_motion_server.sh <robot> <motion_file>" >&2
    exit 1
fi

cmd=(
    python deployment/scripts/server_motion_lib.py
    --config "${MOTION_CONFIG:-deployment/configs/tools/motion_server.yaml}"
    --motion_file "${motion_file}"
    --robot "${robot}"
    --redis_ip "${REDIS_IP:-localhost}"
    --redis_db "${REDIS_DB:-0}"
)

if [[ "${MOTION_VIS:-1}" != "0" ]]; then
    cmd+=(--vis)
fi

"${cmd[@]}"
