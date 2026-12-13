#!/usr/bin/env bash
# Create a compact source archive for transfer to the cluster.
#
#   ./scripts/package.sh                 # -> ../pic-src.tgz
#   ./scripts/package.sh /tmp/pic.tgz
#
# Run outputs, object files, and the locally built binary are excluded; build
# on the cluster for the target GPU.
set -euo pipefail

cd "$(dirname "$0")/.."
out="${1:-../pic-src.tgz}"

items=(Makefile README.md src configs scripts tools v100.sh)
if [ -f tests.tex ]; then items+=(tests.tex); fi
if [ -f tests.pdf ]; then items+=(tests.pdf); fi

tar czf "$out" --exclude='*.o' --exclude='__pycache__' "${items[@]}"
echo "wrote $out"
