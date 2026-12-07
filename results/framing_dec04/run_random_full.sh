#!/bin/bash
cd "$(dirname "$0")/../.."
mkdir -p results/framing_dec04/logs
PY=${PY:-python}
OUT=notebooks/results/framing_dec04/fullgrid
for b in camelyon17 terra civil iwildcam fmow rxrx1; do
  echo "=== $b fullgrid random $(date +%T)"
  RQ3_BENCH=$b RQ3_OUT=$OUT/$b BC_PAIRS=all BC_CHUNKS=50,200 BC_RANDOM_CHUNKS=1 CHECK_WORKERS=8 \
    $PY scripts/batch_claim.py labelfree > results/framing_dec04/logs/${b}_fullgrid_random.log 2>&1 || echo "FAILED $b"
done
echo "=== RANDOM FULL DONE $(date +%T)"
