#!/usr/bin/env bash
# Validate the toolchain and report the selected target for a Tesla V100
# (sm_70) build on the NSU cluster.
#
#   ./scripts/build_v100.sh            # check sm_70 toolchain, print info
#   ARCH=sm_80 ./scripts/build_v100.sh # check another target
#
# nvcc exists only on the GPU compute nodes, not on the login node, so the
# compile and link steps live in scripts/submit_v100.pbs and run inside the
# PBS allocation.  Run this script on a compute node (normally from the job
# itself) to check the environment before the build.
set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
ARCH="${ARCH:-sm_70}"

if ! command -v nvcc >/dev/null 2>&1; then
    if [ -x "$CUDA_HOME/bin/nvcc" ]; then
        export PATH="$CUDA_HOME/bin:$PATH"
    else
        echo "error: nvcc not found in PATH (CUDA_HOME=$CUDA_HOME)" >&2
        echo "       on clu.nusc.ru CUDA is only on the GPU nodes;" >&2
        echo "       submit scripts/submit_v100.pbs, which compiles in the job" >&2
        exit 1
    fi
fi
if ! command -v mpicxx >/dev/null 2>&1; then
    echo "error: mpicxx not found in PATH; load the MPI module first" >&2
    exit 1
fi

arch_num="${ARCH#sm_}"
arch_list=$(nvcc --list-gpu-arch 2>/dev/null || true)
if [ -n "$arch_list" ] \
   && ! printf '%s\n' "$arch_list" | grep -Eq "(^|[[:space:]])(compute|sm)_${arch_num}([[:space:]]|$)"; then
    echo "error: this nvcc does not target ${ARCH}." >&2
    echo "       Available: $(printf '%s ' $arch_list)" >&2
    echo "       For Volta load a CUDA toolkit that still supports sm_70 (e.g. 12.6)." >&2
    exit 1
fi

make ARCH="$ARCH" info
