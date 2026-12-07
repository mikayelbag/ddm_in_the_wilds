#!/bin/bash
# Night Dec 4: block-size dose (piece<m>) and label-free UW (chunk whitening), seed 0, T=100 pairs, six benchmarks.
cd /home/mikayel/projects/phd/ddm_in_the_wilds
PY=~/Documents/mvenv/bin/python
OUT=results/framing_dec04
for b in terra civil iwildcam fmow camelyon17 rxrx1; do
  case $b in rxrx1) P="100|100,200|100";; *) P="100|100,200|100,400|100";; esac
  echo "=== $b piece $(date +%T)"
  RQ3_BENCH=$b RQ3_OUT=$OUT/$b BC_PAIRS="$P" BC_ARRANGE=piece5,piece20,piece50 BC_CHECK=0 CHECK_WORKERS=8 \
    $PY scripts/batch_claim.py arrange > $OUT/logs/${b}_piece.log 2>&1 || echo "FAILED $b piece"
  echo "=== $b labelfree $(date +%T)"
  RQ3_BENCH=$b RQ3_OUT=$OUT/$b BC_PAIRS="$P" BC_CHUNKS=50,200 CHECK_WORKERS=8 \
    $PY scripts/batch_claim.py labelfree > $OUT/logs/${b}_labelfree.log 2>&1 || echo "FAILED $b labelfree"
done
echo "=== ALL DONE $(date +%T)"
