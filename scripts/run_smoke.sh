#!/usr/bin/env bash
# Fast local regression: the two energy/field checks plus the Poisson
# single-mode test.  Used by `make test`.
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x ./pic ]; then
    echo "error: ./pic is missing; run make first" >&2
    exit 1
fi

./pic configs/smoke.cfg
./pic configs/smoke_periodic.cfg
./pic configs/poisson_mode.cfg

python3 tools/read_snapshot.py out_poisson_mode/snapshots/snapshot_000000.bin \
    >/dev/null

echo "smoke tests complete"
