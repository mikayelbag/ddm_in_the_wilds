#!/bin/bash
cd /home/mikayel/projects/phd/ddm_in_the_wilds
until grep -q "RANDOM SEEDS DONE" results/framing_dec04/logs/random_seeds.log; do sleep 60; done
PY=~/Documents/mvenv/bin/python
OUT=/home/mikayel/projects/phd/ddm_in_the_wilds/notebooks/results/framing_dec04/fullgrid
for b in camelyon17 terra civil iwildcam fmow rxrx1; do
  [ "$(date +%H%M)" -gt 0815 ] && { echo "time limit, stop before $b"; break; }
  echo "=== $b fullgrid random $(date +%T)"
  RQ3_BENCH=$b RQ3_OUT=$OUT/$b BC_PAIRS=all BC_CHUNKS=50,200 BC_RANDOM_CHUNKS=1 CHECK_WORKERS=8 \
    $PY scripts/batch_claim.py labelfree > results/framing_dec04/logs/${b}_fullgrid_random.log 2>&1 || echo "FAILED $b"
done
echo "=== RANDOM FULL DONE $(date +%T)"
