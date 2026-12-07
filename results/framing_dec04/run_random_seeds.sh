#!/bin/bash
# After run_fullgrid.sh: random-chunk control at seeds 1 and 2 (contiguity control).
cd "$(dirname "$0")/../.."
mkdir -p results/framing_dec04/logs
PY=${PY:-python}
OUT=notebooks/results/framing_dec04
for s in 1 2; do for b in terra civil iwildcam camelyon17 rxrx1; do
  case $b in rxrx1) P="100|100,200|100";; *) P="100|100,200|100,400|100";; esac
  echo "=== $b seed$s random chunks $(date +%T)"
  RQ3_SEED=$s RQ3_BENCH=$b RQ3_OUT=$OUT/$b BC_PAIRS="$P" BC_CHUNKS=50,200 BC_RANDOM_CHUNKS=1 CHECK_WORKERS=8 \
    $PY scripts/batch_claim.py labelfree > results/framing_dec04/logs/${b}_seed${s}_lfrandom.log 2>&1 || echo "FAILED $b seed$s"
done; done
echo "=== RANDOM SEEDS DONE $(date +%T)"
