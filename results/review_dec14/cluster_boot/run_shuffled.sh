#!/bin/bash
# Rescore the leak-free t100_shuffled picks per change (streams shuffled within each domain), one benchmark at a time.
cd "$(dirname "$0")/../../.."
PY=${PY:-python}
L=results/review_dec14/cluster_boot/logs
for b in terra camelyon17 civil iwildcam fmow rxrx1; do
  echo "=== $b $(date +%T)"
  RQ3_BENCH=$b LF_ARRANGE=shuffled LF_CHANNELS=error,c2st,c2stfg,px,ks,pre,uw,ks_uw,ks_pre CHECK_WORKERS=4 \
    systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 \
    $PY scripts/review_dec14_cluster_rescore.py > $L/shuffled_$b.log 2>&1 || echo "FAILED $b"
  tail -1 $L/shuffled_$b.log
done
echo "=== ALL DONE $(date +%T)"
