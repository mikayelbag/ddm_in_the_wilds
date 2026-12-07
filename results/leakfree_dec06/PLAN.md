# Night Dec 6 (04:20 -> ~14:30): leak-free RQ3 + JIIS-ready paper

## User instructions (verbatim intent)
1. RQ3 and the paper's overall discovery = the block structure.
2. UW (our method) is not the best way to use the structure; chosen to show it exists. Better methods -> future work.
3. Examples in the paper text describe best-case scenarios (illustrations); 4. results report truly ALL results (appendix/supplement).
5. LEAK: fitting on hospitals and scoring the same hospitals is a leak. Rule chosen by user: for each scored change C->D,
   everything learned from the source pool AND threshold selection must exclude C and D (leave-pair-out). If UW fails
   leak-free while the block structure stays, change the method. User chose: try BOTH self-whitening (stream's own recent
   past, contiguous chunks, no pool) and Fisher contrast (GEP between-domain vs between-block on pool domains other than
   C, D); report all.
6. Target: Journal of Intelligent Information Systems (Springer, 10844). User pastes guidelines (page blocks bots).
   Authors/declarations: keep what is in the paper now.
Questions -> PushNotification to phone.

## Folders
- Paper: writing/paper_jiis/ (copy of writing/paper_draft_blocks at Dec 6). NEVER edit writing/paper, writing/final_submission.
- Results: ddm_in_the_wilds/results/leakfree_dec06/ ; logs/ ; nothing committed.
- Heavy runs: systemd-inhibit + systemd-run --user --scope -p MemoryMax=22G, CHECK_WORKERS<=8, never kill by name in same cmd.

## Status
- 04:30 scripts/leakfree.py written (leave-pair-out sets, refit per set, per-set KS maps, per-set selection; new
  channels sw, sw_r, fc, uw_lf50, pre). Smoke Terra T=100 ok (6 min): 3 of 6 sets live (pool = one camera), changes
  36 of 72; strict recall uw .815 (fa .82/1000), ks .611, ks_uw .583, sw .407, sw_r .574, error .435, fc = uw (k=0).
- 04:30 LAUNCHED run_t100.sh in scope leakfree-t100 (queue A camelyon17, civil, terra; queue B rxrx1, iwildcam, fmow),
  logs logs/t100_*.log, outputs t100/<benchmark>/.
- 05:10 JIIS skeleton built: writing/paper_jiis/jiis_src/*.tex -> build_all.sh -> manuscript.pdf (19 pp, TODOs for
  leak-free), ESM_1.pdf (Online Resource 1, 23 pp, all old tables + leakfree_tables.tex). refs.bib (75, sn-basic, clean).
- scripts/leakfree_analyse.py: summary/paired/insample + "recall at matched realised FA" (0.2/0.5/1.0 per 1000) because
  leak-free selection overshoots budgets (Terra smoke: every strict cell over budget; UW .815 @ .82/1000 vs KS .611 @ .37;
  at matched 0.5/1000 KS .771 > UW .636). Writes Fig3.pdf, leakfree_main.tex, leakfree_tables.tex into paper_jiis.
- 05:25 smoke shuffled ok (terra: c2st .935 @ .21/1000, uw .954, error .537). QUEUED run_shuffled.sh (scope leakfree-shuf): waits for t100 fmow -> terra,iwildcam,rxrx1,fmow; waits for t100 terra -> camelyon17,civil. Channels error,c2st,c2stfg,px,ks,pre,uw,ks_uw,ks_pre. Output t100_shuffled/.
- 05:12 Fig1 = real Camelyon17 example (scripts/fig_blocks_example.py): C2ST score intact vs shuffled; figures renumbered (Fig2 rq2, Fig3 dose, Fig4 leak-free). leakfree_analyse.py: shuffle_gain (t100 vs t100_shuffled) added. Camelyon17 t100 at set s1/9 at 05:08 (~12 min per set); rxrx1 signals done 05:07, selecting. NEXT: when results land run scripts/leakfree_analyse.py, fill TODOs in writing/paper_jiis/jiis_src/{abstract.txt,s1_intro,s6_results,s7_discussion}.tex, ./build_all.sh.
- 05:31 check-in: camelyon17 signals at set s5/9; rxrx1 selection (error, c2st, c2stfg, px done; ks mapped next). No failures. shuffled queue waiting.
- 06:01 check-in: camelyon17 signals at s8/9; rxrx1 selection: ks mapped took 34 min (15 sets x 4 folds), uw, pre done; ks_uw/ks_pre ~35 min each -> rxrx1 ~07:30. Expect t100 all ~09:30, shuffled ~11:30.
- 06:31 check-in: camelyon17 signals done, selection (c2st, c2stfg, px done; ks mapped next); rxrx1 ks_uw done (31 min), ks_pre running.
- 07:01 check-in: camelyon17 selection ks (25 min), uw (8 min) done; rest ~1.3 h -> ~08:20. rxrx1 at sw_r/fc -> ~07:10, then iwildcam, fmow (~09:40). civil, terra after camelyon17 (~10:15). Shuffled will run to ~13:00; priority order already camelyon17/terra/iwildcam first.
- 07:31 check-in: rxrx1 + iwildcam DONE. First leak-free picture (mean of 2): whitened KS .783 best; KS on PRE .711;
  SW-R .700; KS .691; UW-lf .683; FC .671; UW .662; PRE .644; CF .613; C2ST-G .608; SW .604; C2ST .568; error .494.
  iWildCam collapses leak-free for classifier tests (UW .407, C2ST .259; error bit .537; whitened KS .648). Paired:
  UW > error (+.169), > C2ST (+.094), > CF (+.049), vs KS -.028 (ns), vs PRE +.019 (ns); SW < SW-R (-.095, CI<0);
  FC vs UW +.008 strict, +.090 at matched 0.5/1000. Budgets overshot in most strict cells (iWildCam all).
- 08:01 check-in: fmow done (6 refits, 25 min). Mean of 3 (rxrx1, fmow, iwildcam): whitened KS .775, KS on PRE .767, SW-R .755, FC .720, UW .709, UW-lf .684, KS .681, PRE .665, SW .664, CF .639, C2ST-G .560, C2ST .487, error .374. Shuffled terra done. camelyon17 in last channels (~08:30); then civil, terra intact.
- 08:31 check-in: camelyon17 at fc (last channel, ~08:40). Shuffled iwildcam done (13 min). civil intact next in queue A; shuffled queue B on rxrx1.
- 09:01 check-in: camelyon17 done (10 sets, 9 refits). Camelyon17 leak-free: whitened KS .704, KS on PRE .697, SW .669 (> SW-R .629), UW-lf .665, UW .607 (> PRE .474), FC .597, CF .535, C2ST .338, KS .244, error .231. Mean of 4: whitened KS .757, KS on PRE .749, SW-R .723, FC .689, UW .683, UW-lf .679, SW .665, PRE .617, CF .613, KS .572, C2ST-G .509, C2ST .450, error .338. civil running (selection), then terra; shuffled rxrx1 running, then fmow; shuffled camelyon17/civil after civil+terra intact.
- 09:55 ALL SIX t100 DONE. analysis_t100.txt, t100/{summary,paired,insample,leak_vs_insample,shuffle_gain}.csv, Fig4.
  Leak-free means (strict | at 0.5 fa/1000): error .313|.382, C2ST .388|.531, C2ST-G .444|.549, KS .538|.658, CF .590|.694,
  PRE .604|.674, KS on PRE .645|.713, wKS .653|.707, UW .672|.684, UW-lf .655|.685, SW .602|.673, SW-R .647|.747, FC .676|.715.
  In sample (T=100) -> leak-free: every monitor -0.10..-0.19; FA .18-.23 -> .27-.43 (allowed .27).
  Survives: UW vs error +.303 matched, vs C2ST-G +.136; CF vs C2ST-G +.145. Not separated: UW vs PRE +.010 matched, UW vs
  CF -.010. Best case Camelyon17: UW-PRE +.133 strict/+.116 matched; lf-UW +.058; SW-SW-R +.040; SW-PRE +.195.
  SW < SW-R on average (-.045/-.074), Terra/iWildCam/fMoW. FC > UW +.030 matched [.003,.051], > PRE +.041, > KS +.057.
  Shuffled leak-free (terra, iwildcam so far): big gains, FA down (Terra UW .82 -> .36) => overspend largely blocks.
  PAPER: s6 RQ3b written, intro/discussion/conclusion/abstract (249 w) filled. manuscript 21 pp, ESM 27 pp. One TODO left
  in s6 (shuffled numbers when runs finish) + author TODOs (funding, URL, contributions).
- 10:01 check-in: shuffled rxrx1 at ks_pre (~10:30), then fmow; shuffled camelyon17 selecting (signals done), then civil.
- 10:35 shuffled rxrx1, fmow done (4 of 6). s6 shuffled paragraph written for 4 benchmarks (mean intact->shuffled: C2ST .430->.905, UW .735->.972, wKS .727->.933; FA .26-.50 -> .21-.32; all rep monitors CI>0 on all 4). UPDATE when camelyon17 (~11:30) and civil (~12:15) finish: rerun leakfree_analyse.py, edit 'four benchmarks run so far' paragraph in jiis_src/s6_results.tex, ./build_all.sh.
- 11:01 check-in: shuffled camelyon17 at ks_uw/ks_pre (~50 min), civil after (~12:40).
- 11:35 shuffled camelyon17 done (5 of 6); s6 paragraph updated to five (40/40 rep pairings CI>0, max +.723 KS Camelyon17; means C2ST .411->.909, UW .710->.972, wKS .723->.943; FA .26-.46 -> .21-.31). civil shuffled running (~12:20); then final update.
- 12:05 ALL SHUFFLED DONE (scopes inactive). 48/48 rep pairings CI>0; six-mean C2ST .388->.847, UW .672->.947, wKS .653->.910; FA .27-.43 -> .22-.30. s6 paragraph final. Paper builds. All experiments finished; awaiting 13:43 final pass.
- 12:40 DONE. Final review agent pass + quick fixes (matched-rate method in 5.1, descriptive intervals, C2ST-G expanded, matched tables in ESM). Sent manuscript.pdf, ESM_1.pdf, MORNING_SUMMARY.txt, MOCK_REVIEW.md to user; push sent. Crons deleted.
