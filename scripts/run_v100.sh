#!/usr/bin/env bash
# Run one configuration, by default one MPI rank on one visible GPU.
#
#   ./scripts/run_v100.sh                            # configs/v100_smoke.cfg
#   ./scripts/run_v100.sh configs/v100_prod.cfg
#   PIC_DEVICE=0 NP=1 ./scripts/run_v100.sh configs/v100_extreme.cfg
#
# NP must equal px*pz in the configuration.  Do not run more than one rank per
# GPU for production work: the ranks would share the 32 GB and serialize.
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIG="${1:-configs/v100_smoke.cfg}"
NP="${NP:-1}"
export PIC_DEVICE="${PIC_DEVICE:-0}"

if [ ! -x ./pic ]; then
    echo "error: ./pic is missing; submit scripts/submit_v100.pbs so the job builds it" >&2
    exit 1
fi
if [ ! -f "$CONFIG" ]; then
    echo "error: configuration '$CONFIG' not found" >&2
    exit 1
fi

# Report the device that the job actually received.  On a PBS allocation the
# scheduler usually sets CUDA_VISIBLE_DEVICES; PIC_DEVICE selects within that
# list.
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>} PIC_DEVICE=$PIC_DEVICE"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
fi

echo "Running $CONFIG on $NP rank(s)"
if command -v mpirun >/dev/null 2>&1; then
    exec mpirun -np "$NP" ./pic "$CONFIG"
else
    if [ "$NP" -ne 1 ]; then
        echo "error: mpirun not found and NP=$NP" >&2
        exit 1
    fi
    exec ./pic "$CONFIG"
fi
