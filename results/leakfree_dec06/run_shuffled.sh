#!/bin/bash
# Leak-free RQ3 on streams shuffled within each domain (T = 100), core channels; starts when the intact queues finish.
cd "$(dirname "$0")/../.."
mkdir -p results/leakfree_dec06/logs
PY=${PY:-python}
L=results/leakfree_dec06/logs
CH=error,c2st,c2stfg,px,ks,pre,uw,ks_uw,ks_pre
q() { wait_for=$1; shift; until [ -f results/leakfree_dec06/t100/$wait_for/results.csv ]; do sleep 60; done
      for b in "$@"; do echo "=== $b $(date +%T)"; RQ3_BENCH=$b LF_T=100 LF_ARRANGE=shuffled LF_CHANNELS=$CH CHECK_WORKERS=7 \
        $PY scripts/leakfree.py > $L/shuf_$b.log 2>&1 || echo "FAILED $b"; done; }
q fmow terra iwildcam rxrx1 fmow > $L/shuf_queueB.log 2>&1 &
q terra camelyon17 civil > $L/shuf_queueA.log 2>&1 &
wait
echo "=== ALL DONE $(date +%T)" >> $L/shuf_queueA.log
