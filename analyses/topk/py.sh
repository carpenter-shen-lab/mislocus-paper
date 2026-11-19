#!/usr/bin/env bash
# CPU-only python wrapper for issue #7 work.
export CUDA_VISIBLE_DEVICES=""
export POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-8}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$(dirname "$(dirname "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")")")/src${PYTHONPATH:+:$PYTHONPATH}"
ENV="$(dirname "$(dirname "$(bash "$(_r="$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")"; while [ ! -f "$_r/pyproject.toml" ]; do _r="$(dirname "$_r")"; done; echo "$_r")/tools/pixi_python.sh" default)")")"
exec taskset -c 64-95,352-383 "$ENV/bin/python" "$@"
