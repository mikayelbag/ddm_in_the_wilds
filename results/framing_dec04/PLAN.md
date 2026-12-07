# Night Dec 4 — framing experiments (deadline 10:30, final-pass cron 9:37)

Code: scripts/framing_icc.py (new), scripts/batch_claim.py (added arrangement piece<m>, stage labelfree;
original copy in batch_claim.orig.py). Runner: run_night.sh, logs/. Nothing committed.

## Queue / status
1. [DONE] Ranking/ceiling from existing results/batch_claim/full (seed 0, T=100 pairs, ANY, strict mean).
2. [DONE] Design effect: icc_T100.csv, icc_vs_recall.csv.
3. [RUNNING 00:18; outputs land in notebooks/results/framing_dec04/<b>/ (relative RQ3_OUT after chdir)] run_night.sh: per benchmark (terra, civil, iwildcam, fmow, camelyon17, rxrx1):
   arrange piece5,piece20,piece50 (blocks cut into pieces of m, pieces permuted within domain) -> <b>/arrange/piece*/
   labelfree chunks 50,200 (UW / KS whitened by contiguous PRE chunks, no block IDs) -> <b>/labelfree/
4. [TODO after 3] analyse: dose curve recall vs m (with intact = natural blocks, shuffled = m 1) from
   ../batch_claim/full/<b>/arrange; label-free vs uw / ks_uw / ks_pre and placebo (rb) from full/<b>/superbatch.
   Bootstrap paired by stream: use per_stream.npz like batch_claim analyse (or point means + stream bootstrap).
5. [QUEUED, auto-starts after 3] run_seeds.sh: labelfree at seeds 1,2 -> notebooks/results/framing_dec04/<b>/seed<s>/labelfree; log logs/seeds.log. Compare with full/<b>/seed<s>/superbatch/B22 (uw, ks_uw, ks_pre, rb).

## Findings so far
F1 Shuffled streams cannot rank monitors. Strict-budget recall spread over the 7 representation channels
   (max-min): intact 0.49-0.61 on every benchmark; shuffled 0.012 Camelyon17, 0.023 Terra, 0.009 iWildCam
   (6-7 of 8 channels within 0.02 of top), 0.11 RxRx1, 0.21 fMoW, 0.25 Civil. Kendall tau intact vs shuffled
   0.14 (iWildCam) to 0.91 (fMoW); intact vs blocks-permuted 0.47-0.93 (blocks permuted ~ intact).
F2 Dose (existing mix<p>): permuting 25% of positions lifts most representation channels near ceiling on Camelyon17
   (c2st .418 -> .856), Terra (.361 -> .907), iWildCam (.370 -> .833).
F3 Design effect DE = 1 + (m_T - 1) rho (m_T = sum n_b^2 / T over windows of T=100, rho = mean per-feature ANOVA
   ICC of blocks within domain, on the features each channel reads). Benchmark level (mean over 7 rep channels):
   Spearman DE vs recall gained by shuffling 0.94 (p=0.005, n=6); m_T alone 0.26, rho alone 0.14.
   Per channel across benchmarks: c2st .94, c2stfg .89, px .94, ks_pre .94, uw .77, ks .37, ks_uw .03.
   Pooled 48 pairs Spearman .62 (p 2e-6) but WITHIN benchmark ~0 (channels not ordered by DE). Honest reading:
   DE orders benchmarks by their cost, not channels. n = 6.

F4 Block-size dose (piece<m>, 4 of 6 benchmarks so far): recall rises as blocks are cut smaller. iWildCam C2ST
   intact .370, piece50 .384, piece20 .569, piece5 .935, shuffled .991; UW .574/.907/1.0/1.0/1.0. Civil C2ST
   .463/.380/.681/.806/.681. Pieces >= block length = blocks-permuted (Terra blocks ~13, fMoW ~4.4 rows).
F5 Window-pair block contrast K = T/2 sum_b (p_ref,b - p_cur,b)^2 (1 for independent draws, T for two whole
   different blocks); DE = 1 + rho/(1-rho) K_q99 (scripts/framing_de_arrange.py, framing_law.py, law.csv).
   Within each benchmark x channel, across arrangements (intact, blocks, mix25/50/75, piece5/20/50, shuffled):
   Spearman recall vs DE median -0.85, negative in 41 of 42 representation cells (98%). Pooled across benchmarks
   -0.45 (benchmarks differ in domain-change size). Binned: DE<=5 recall ~.93-.96; DE>5 ~.72-.80.
F6 Label-free UW (PRE whitened by contiguous chunks of c rows, no block IDs; 4 of 6 benchmarks):
   uw_lf200 - uw: Terra +.023 [-.03,.08], Civil +.005, iWildCam -.028, fMoW +.014 [0,.03] (all CIs reach 0);
   uw_lf50 - uw: Terra +.153 [.09,.22], Civil +.032, iWildCam +.037, fMoW -.019.
   vs random-row super-batches (B22, rows dealt at random): lf beats them on Terra, Civil, fMoW (CIs > 0).
   KS on lf features is worse than ks_uw / ks_pre on Civil and fMoW. Camelyon17, RxRx1 pending (where labels mattered).
F6b Camelyon17 (01:58): uw_lf50 - uw +.077 [.060,.094], uw_lf200 - uw +.025 [.005,.045]; vs random-row super-batches
   +.21 / +.16. ks_lf50 - ks_uw +.046 [.023,.068], ks_lf200 -.041. So on the benchmark where real block labels beat
   the placebo, contiguous chunks of the pool (no block IDs) do as well or better. Dose on Camelyon17 (c2st):
   intact .418, piece50 .653, piece20 .910, piece5 .973, shuffled .988 — monotone.

## 02:05 update
3. [DONE 02:01] run_night.sh, all six benchmarks. analyse_out.txt holds the tables (scripts/framing_analyse.py).
5. [RUNNING from 02:01] run_seeds.sh (labelfree seeds 1,2), log logs/seeds.log.
6. [QUEUED after 5] run_random.sh: control, PRE rows dealt to chunks of 50/200 AT RANDOM (uw_lr*, ks_lr*), seed 0,
   -> notebooks/results/framing_dec04/<b>/labelfree_random/. Question: is it contiguity or just many deviations
   (Camelyon17 S_u from real blocks has rank <= 19 of 99; chunks give many more) that lifts lf over uw?
   framing_analyse.py needs to read labelfree_random/ too (add when done).
F6c All six, T=100 pairs, strict mean: uw .790, uw_lf50 .839, uw_lf200 .801. uw_lf50 - uw: Camelyon17 +.077,
   RxRx1 +.012 [.009,.015], Terra +.153, Civil +.032, iWildCam +.037, fMoW -.019. Two chunk sizes tried, both reported.
F5b law with RxRx1 pieces: within benchmark x channel median Spearman -0.85, 98% negative (unchanged).
02:25 seeds run on track (seed1: 4 of 6 done). scripts/framing_lf_seeds.py -> labelfree_seeds.csv (reads seeds and
   labelfree_random when present; lf - lr column = contiguity test). Seed1 partial: uw_lf50 - uw mean +.041,
   uw_lf200 +.046 (seed0 +.049, +.011). KS on lf features stays below ks_uw on average.
5. [DONE 02:52] seeds 1,2 (fMoW has no seed folders, skipped). 6. [RUNNING from 02:52] random-chunk control.
F6d uw_lf50 - uw, three seeds: Camelyon17 +.077/+.073/+.076 (all CIs > 0), RxRx1 +.012/+.008/+.011 (all > 0),
   Terra +.153/+.042/+.009, Civil +.032/+.023/+.051, iWildCam +.037/+.028/-.065 [-.12,-.005], fMoW (seed0) -.019.
   Five-benchmark mean +.062/+.035/+.017. Reading: block IDs are not needed; contiguous chunks of the pool match
   UW with labels or beat it, clearly where it matters most (Camelyon17). uw_lf200 mean +.011/+.042/-.010.
7. [QUEUED after 6] run_fullgrid.sh: labelfree on the full window grid (BC_PAIRS=all), seed 0 -> notebooks/results/
   framing_dec04/fullgrid/<b>/labelfree; logs/fullgrid.log. No new benchmark starts after 08:30.
6. [DONE 03:20] random-chunk control. 7. [RUNNING from 03:20] full grid.
F7 CONTIGUITY TEST (seed 0, T=100 pairs): same chunk count, rows dealt at random (lr) vs in arrival order (lf).
   uw_lf50 - uw_lr50: Camelyon17 +.196 [.169,.223], RxRx1 +.011 [.007,.015], Terra +.227 [.180,.282],
   Civil +.106 [.051,.167], iWildCam +.028 [-.037,.088], fMoW -.005 [-.019,.009].
   Means over six: uw_lf50 .838, uw_lf200 .801, uw (real labels) .790, uw_lr200 .746, uw_lr50 .745.
   => the gain comes from the arrival-order structure (blocks), not from having more deviations to estimate S_u.
   This is the first control in the project where separating the blocks clearly beats a matched placebo on 4 of 6.
8. [QUEUED after 7] run_random_seeds.sh: contiguity control at seeds 1,2; logs/random_seeds.log. framing_lf_seeds.py picks them up.
04:00 full grid partial (point means, strict, ANY): uw vs uw_lf50 vs uw_lf200 — Terra .977/.968/.944,
   Civil .769/.782/.769, iWildCam .898/.829/.843, fMoW 1.000/.968/1.000. On the full grid label-free is level,
   not ahead (iWildCam lower). Camelyon17, RxRx1 running. Need paired CIs once done (extend framing_lf_seeds.py
   to read fullgrid/<b>/labelfree; full-grid uw is in the same file).
04:24 camelyon17 full grid done, rxrx1 running
   Camelyon17 full grid: uw .845, uw_lf50 .858, uw_lf200 .819; ks_uw .916, ks_lf50 .951, ks_pre .825.
7. [DONE 04:31] full grid. F8 (paired, seed 0): uw_lf50 - uw: Camelyon17 +.012 [.001,.024], RxRx1 +.012 [.009,.015],
   Terra -.009 [-.04,.02], Civil +.014 [-.03,.06], iWildCam -.069 [-.106,-.032], fMoW -.032 [-.06,-.009].
   Means: uw .907, uw_lf50 .894, uw_lf200 .892; ks_uw .906, ks_lf50 .897. So on the paper's grid label-free is
   level with labelled UW (-0.012 mean), ahead on the two few-block benchmarks, behind on iWildCam and fMoW.
9. [QUEUED after 8] run_random_full.sh: contiguity control on the full grid (seed 0).
F7b contiguity seed1 (uw_lf50 - uw_lr50): Camelyon17 +.088 [.062,.115], RxRx1 +.007 [.004,.010], Terra +.088 [.005,.176], Civil +.056 [.000,.111], iWildCam -.023 [-.12,.07]. Same sign as seed0 on 4/5, smaller.
8. [DONE 05:24] F7c contiguity seed2: Camelyon17 +.095 [.065,.126], RxRx1 +.012 [.008,.016], Terra +.167 [.106,.231],
   Civil +.116 [.060,.167], iWildCam +.005 [-.05,.06]. Over 3 seeds: CI > 0 on Camelyon17, RxRx1 (3/3), Terra,
   Civil (3/3, seed1 lower bounds .005/.000); iWildCam never; fMoW seed0 only, level.
9. [RUNNING from 05:24] full-grid contiguity control.
F9 full-grid contiguity Camelyon17: uw_lf50 - uw_lr50 +.103 [.084,.123] (.858 vs .754; real labels .845). Terra running 05:50.
F9b full-grid contiguity (uw_lf50 - uw_lr50, seed 0): Camelyon17 +.103 [.084,.123], Terra +.074 [.028,.125],
   Civil -.005 [-.07,.06], fMoW -.005 [-.03,.02], iWildCam -.074 [-.106,-.042] (random chunks better there).
   RxRx1 running (its grid = the T=100 grid, expect ~+.011). Means (5 so far + RxRx1 lf): uw_lf50 .894, uw_lr50 .862.
   Reading on the paper's grid: contiguity helps on the two benchmarks with long or many blocks (Camelyon17, Terra),
   level on Civil/fMoW, hurts on iWildCam. Weaker than the T=100 result; state both.

## 07:15 ALL RUNS DONE. Draft updated by hand (see writing/paper_draft_blocks/DRAFT_NOTES.md, NIGHT_RESULTS.md). Recurring check-in cron deleted; final-pass cron 9:37 remains.
