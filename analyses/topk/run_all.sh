#!/usr/bin/env bash
# Issue #7 top-K driver: importance (T1-T3 only) -> rank -> PA on T4 -> HPA. Resumable (stages skip done outputs).
set -u
cd ${MISLOCUS_WORK}/runs/issue-7/topk
PY=../tools/py.sh
W=${WORKERS:-56}
BATCHES="2024_02_06_Batch_8 2024_01_23_Batch_7 2025_01_27_Batch_13 2025_01_28_Batch_14 2025_03_17_Batch_15 2025_03_17_Batch_16"
echo "driver pid $$ start $(date -Is)"
for S in cellprofiler:GFP cellprofiler:ALL subcell_finetuned_vit:EMBED; do
  for B in $BATCHES; do
    echo "== importance $S $B $(date -Is)"
    $PY topk.py importance $S $B $W || echo "FAILED importance $S $B"
  done
done
echo "== rank $(date -Is)"
$PY topk.py rank || { echo "FAILED rank"; exit 1; }
for S in cellprofiler:ALL subcell_finetuned_vit:EMBED cellprofiler:GFP; do
  for B in $BATCHES; do
    echo "== pa $S $B $(date -Is)"
    $PY topk.py pa $S $B $W || echo "FAILED pa $S $B"
  done
done
echo "== hpa $(date -Is)"
$PY topk.py hpa 32 || echo "FAILED hpa"
echo "driver done $(date -Is)"
