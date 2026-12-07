#!/bin/bash
# Leak-free RQ3, window pairs with T = 100, all channels; two queues in parallel.
cd /home/mikayel/projects/phd/ddm_in_the_wilds
PY=~/Documents/mvenv/bin/python
L=results/leakfree_dec06/logs
q() { for b in "$@"; do echo "=== $b $(date +%T)"; RQ3_BENCH=$b LF_T=100 CHECK_WORKERS=7 $PY scripts/leakfree.py > $L/t100_$b.log 2>&1 || echo "FAILED $b"; done; }
q camelyon17 civil terra > $L/t100_queueA.log 2>&1 &
q rxrx1 iwildcam fmow > $L/t100_queueB.log 2>&1 &
wait
echo "=== ALL DONE $(date +%T)" >> $L/t100_queueA.log
