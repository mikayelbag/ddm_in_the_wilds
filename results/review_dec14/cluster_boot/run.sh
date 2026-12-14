#!/bin/bash
# Rescore the leak-free t100 picks per change, one benchmark at a time, under a 20 GB memory cap.
cd "$(dirname "$0")/../../.."
PY=${PY:-python}
L=results/review_dec14/cluster_boot/logs
for b in terra camelyon17 civil iwildcam fmow rxrx1; do
  echo "=== $b $(date +%T)"
  RQ3_BENCH=$b CHECK_WORKERS=4 systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 \
    $PY scripts/review_dec14_cluster_rescore.py > $L/$b.log 2>&1 || echo "FAILED $b"
  tail -1 $L/$b.log
done
echo "=== ALL DONE $(date +%T)"
