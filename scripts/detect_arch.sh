#!/usr/bin/env bash
# Print the nvcc architecture flag that matches the local GPU.
#
# Used by the Makefile as the default for ARCH.  On a login node without a
# visible GPU (the usual case when cross-compiling for a cluster compute node)
# this falls back to sm_70, i.e. the Tesla V100 in the NSU Apollo 6500 node.
set -u

fallback=sm_70

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "$fallback"
    exit 0
fi

cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
      | head -n 1 | tr -d '[:space:].')
if [ -z "$cap" ]; then
    echo "$fallback"
    exit 0
fi

case "$cap" in
    60|61|62|70|72|75|80|86|87|89|90)
        echo "sm_$cap"
        ;;
    *)
        echo "$fallback"
        ;;
esac
