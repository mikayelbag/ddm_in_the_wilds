#!/bin/bash
# After run_night.sh: label-free UW at seeds 1 and 2 (robustness), absolute output path.
cd /home/mikayel/projects/phd/ddm_in_the_wilds
until grep -q "ALL DONE" results/framing_dec04/logs/runner.log; do sleep 60; done
PY=~/Documents/mvenv/bin/python
OUT=/home/mikayel/projects/phd/ddm_in_the_wilds/notebooks/results/framing_dec04
for s in 1 2; do
for b in terra civil iwildcam camelyon17 rxrx1 fmow; do
  [ -f results/batch_claim/full/$b/seed$s/superbatch/B22/per_stream.npz ] || [ -f results/batch_claim/full/$b/seed$s/arrange/intact/per_stream.npz ] || { echo "skip $b seed$s"; continue; }
  case $b in rxrx1) P="100|100,200|100";; *) P="100|100,200|100,400|100";; esac
  echo "=== $b seed$s labelfree $(date +%T)"
  RQ3_SEED=$s RQ3_BENCH=$b RQ3_OUT=$OUT/$b BC_PAIRS="$P" BC_CHUNKS=50,200 CHECK_WORKERS=8 \
    $PY scripts/batch_claim.py labelfree > results/framing_dec04/logs/${b}_seed${s}_labelfree.log 2>&1 || echo "FAILED $b seed$s"
done; done
echo "=== SEEDS DONE $(date +%T)"
