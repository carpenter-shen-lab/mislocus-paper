#!/usr/bin/env bash
# Print the interpreter of a locked pixi environment of this checkout (default: "default"; also "gpu", "subcell", ...).
# Replaces the hard-coded interpreter of worktree agent-a18c737bd6fe60d23 that the rebuttal runs used. That env was the
# "default" (and "gpu") env of the same pixi.lock (sha256 079d2d70...; 247 conda packages and pip list identical,
# checked 2026-11-16), so this resolves to an identical environment. Override with MISLOCUS_PY / MISLOCUS_GPU_PY.
# Usage: PY=$(bash tools/pixi_python.sh [env])
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV="${1:-default}"
case "$ENV" in
  default) [ -n "${MISLOCUS_PY:-}" ] && { echo "$MISLOCUS_PY"; exit 0; } ;;
  gpu) [ -n "${MISLOCUS_GPU_PY:-}" ] && { echo "$MISLOCUS_GPU_PY"; exit 0; } ;;
esac
if [ ! -x "$ROOT/.pixi/envs/$ENV/bin/python" ]; then
  pixi install --frozen --manifest-path "$ROOT/pyproject.toml" -e "$ENV" >&2
fi
echo "$ROOT/.pixi/envs/$ENV/bin/python"
