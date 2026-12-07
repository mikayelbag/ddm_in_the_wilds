#!/bin/bash
# After run_seeds.sh: control for label-free UW, PRE rows dealt to chunks of 50/200 at random (seed 0).
cd /home/mikayel/projects/phd/ddm_in_the_wilds
until grep -q "SEEDS DONE" results/framing_dec04/logs/seeds.log; do sleep 60; done
PY=~/Documents/mvenv/bin/python
OUT=/home/mikayel/projects/phd/ddm_in_the_wilds/notebooks/results/framing_dec04
for b in terra civil iwildcam fmow camelyon17 rxrx1; do
  case $b in rxrx1) P="100|100,200|100";; *) P="100|100,200|100,400|100";; esac
  echo "=== $b random chunks $(date +%T)"
  RQ3_BENCH=$b RQ3_OUT=$OUT/$b BC_PAIRS="$P" BC_CHUNKS=50,200 BC_RANDOM_CHUNKS=1 CHECK_WORKERS=8 \
    $PY scripts/batch_claim.py labelfree > results/framing_dec04/logs/${b}_lfrandom.log 2>&1 || echo "FAILED $b"
done
echo "=== RANDOM DONE $(date +%T)"
