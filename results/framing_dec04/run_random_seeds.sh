#!/bin/bash
# After run_fullgrid.sh: random-chunk control at seeds 1 and 2 (the contiguity test, F7). No start after 08:30.
cd /home/mikayel/projects/phd/ddm_in_the_wilds
until grep -q "FULLGRID DONE" results/framing_dec04/logs/fullgrid.log; do sleep 60; done
PY=~/Documents/mvenv/bin/python
OUT=/home/mikayel/projects/phd/ddm_in_the_wilds/notebooks/results/framing_dec04
for s in 1 2; do for b in terra civil iwildcam camelyon17 rxrx1; do
  [ "$(date +%H%M)" -gt 0830 ] && { echo "time limit, stop before $b seed$s"; break 2; }
  case $b in rxrx1) P="100|100,200|100";; *) P="100|100,200|100,400|100";; esac
  echo "=== $b seed$s random chunks $(date +%T)"
  RQ3_SEED=$s RQ3_BENCH=$b RQ3_OUT=$OUT/$b BC_PAIRS="$P" BC_CHUNKS=50,200 BC_RANDOM_CHUNKS=1 CHECK_WORKERS=8 \
    $PY scripts/batch_claim.py labelfree > results/framing_dec04/logs/${b}_seed${s}_lfrandom.log 2>&1 || echo "FAILED $b seed$s"
done; done
echo "=== RANDOM SEEDS DONE $(date +%T)"
