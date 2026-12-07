#!/bin/bash
# After run_random.sh: label-free UW on the paper's full window grid (BC_PAIRS=all), seed 0, so the number compares
# with the paper's in-sample UW.
cd "$(dirname "$0")/../.."
mkdir -p results/framing_dec04/logs
PY=${PY:-python}
OUT=notebooks/results/framing_dec04/fullgrid
for b in terra civil iwildcam fmow camelyon17 rxrx1; do
  echo "=== $b fullgrid labelfree $(date +%T)"
  RQ3_BENCH=$b RQ3_OUT=$OUT/$b BC_PAIRS=all BC_CHUNKS=50,200 CHECK_WORKERS=8 \
    $PY scripts/batch_claim.py labelfree > results/framing_dec04/logs/${b}_fullgrid.log 2>&1 || echo "FAILED $b"
done
echo "=== FULLGRID DONE $(date +%T)"
