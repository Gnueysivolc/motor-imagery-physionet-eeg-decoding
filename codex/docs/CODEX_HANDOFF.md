# Cohort evaluation completed · 2026-12-25

Read the [cohort guide](../COHORT.md) first. The original handoff and all raw data, notebooks,
root scripts, project dependency files and earlier results are intact. Continue work under
`codex/` only. This is a private exploration. Nothing was published.

## Current results

- The local run is [motor_study](../results/motor_study/). Start with the [review](../results/motor_study/reports/results_summary.md), [figures](../results/motor_study/figures/) and [offline Plotly dashboard](../results/motor_study/dashboard/index.html). Generated outputs, caches and extras are Git-ignored. They are local to this workspace.
- All 109 local folders were attempted. S088, S092 and S100 report 128 Hz. S104 has a 2.975 s cue in R08. These four failed the existing fixed checks. No performance exclusions. All 105 successful participants had 45 trials each, totaling 4,725. The 104-person validation cohort excludes development participant S001. The sensitivity analysis includes S001.
- Frozen five-model comparison, runs 04/08/12, original filtering and epoching, seed 42. Each person has independent pipelines, identical splits across configurations and a single preprocessing pass. Participant test accuracy is now explicitly the fold mean. Pooled accuracy is also saved. They agree for all retained participants.
- Primary validation cross-run ROC-AUC was 0.6117 for Baseline and 0.6166 for Motor 9. Paired change +0.0050 (95% percentile bootstrap CI −0.0220 to +0.0315, p = 0.720, d_z = 0.035). 58 improved, 1 tied and 45 declined. Accuracy rose 1.94 pp (Holm p = 0.566). The cross-run AUC gap narrowed by 0.0821 and the accuracy gap by 14.34 pp. Lower training scores contributed heavily. No clear mean AUC improvement was established. Standalone OAS and LDA Auto did not show clear advantages. Combined and Motor 9 had equal mean cross-run AUC to four decimals.
- Statistics use equal-weight participant means, 10,000 bootstrap samples with seed 42, two-sided paired t-tests and separate Holm families documented in the review. The primary comparison is unadjusted and limited to validation. The two cohorts overlap.

## Execution and verification

- Reproduced S001 Baseline and Motor 9. Extended to S001–S004, verified identical splits, resumed without duplicate rows, then completed the other 105 attempts using six workers. Full resume reused 109 checkpoints. Use `--resume motor_study` only with matching settings, versions, training code and EDF hashes. Start a fresh named run for changes.
- Verified 47,250 held-out predictions, 4,200 fold rows, 1,050 participant rows, 140 descriptive summaries, 108 paired comparisons and the 17 sets of static figures. Reviewed previews, refined labels and checked plot coordinates. Tested the HTML offline in Chromium. Fourteen unit and integration tests passed.
- The existing uv environment lacked pandas, Plotly and Seaborn. They were installed separately under `codex/.deps`. See [analysis-requirements.txt](../analysis-requirements.txt). The original environment remains unchanged.
- Next, let the user explore S049, S065 and S076, the two validation methods and the variation in individual changes. Any 128 Hz sensitivity analysis, alternative channel sets, matched solver control or nested tuning should be a separate study. No cross-subject classification or formal publication requested.

---

# Earlier S001 phase · superseded by the cohort update above

Read this update alongside the [original handoff](../CODEX_HANDOFF.md).
The user requested that existing files stay untouched. Keep changes within newly created
files under `codex/`. Preserve the original handoff, archive, scripts, notebooks and project files.

## Current state

- All five comparisons and both validation methods are implemented and verified on the local S001 EDFs. No other participants were evaluated. The [README](../README.md) contains the full table, configuration guide and an example sixth variant.
- From the project root, run `.venv/bin/python codex/main.py`. This runs every entry in [config.py](../config.py) unless `--experiments` is supplied. Select participants with `--subjects 1 2` when requested. Use `(cd codex && ../.venv/bin/python -m unittest discover -s tests -v)` for the tests.
- The original Python helper fixes the time window and replaces the supplied splitter with LeaveOneGroupOut. The original script labels runs 0, 1, 2. Both root notebooks use R04 alone with seed 67. The new files adapt their filtering, epoching and CSP/LDA steps with explicit T0/T1/T2 codes, actual run IDs, no montage, configurable windows and shared splits. Within-session validation uses all three runs with seed 42.
- The existing uv environment has Python 3.13.5, MNE 1.13.2, scikit-learn 1.10.0, NumPy 2.5.5 and SciPy 1.18.1. MNE attempted to open the read-only home settings file for writing. The entry point now defaults to MNE's temporary settings mode. No package changes were needed.

## Verification

- All three EDF checksums matched the archived reference notebook. At 160 Hz the default input was (45, 64, 241), with 8/7, 8/7 and 7/8 left/right trials in R04, R08 and R12. Every imagery annotation lasted 4.1 s.
- Baseline reproduced 23/45 for both methods. Mean test AUC was 0.5600 within session and 0.5774 across held-out runs. All 45 grouped predictions, trial IDs, cue times and labels matched the archive. Correct counts were 7, 9 and 7. Left/right confusion matrix was `[[10, 13], [9, 13]]`.
- Nine tests passed, including six synthetic tests. Recomputed all 40 test fold accuracies and AUCs from the exported predictions and checked the split indices. A second complete run reproduced all scores and predictions. A two-experiment subset matched the full run. A missing subject reported all missing paths.
- The final local run is in `codex/results/20261225_171152_667954/` with 10 summary rows, 40 folds, 450 predictions and settings. Outputs are ignored by Git and can be regenerated. Settings include the exact splits.

## Next step

The strongest held-out result was `motor_9` (33/45, AUC 0.7619). Seven of its ten extra
correct predictions over baseline came from R04. Treat this as exploratory. Leave the cohort
run for the user's next instruction. Decide whether to include the matched LSQR control
before proceeding, freeze the comparison, then compare participants using paired scores.
Different sampling rates, invalid windows or dropped trials stop the run for inspection.

---

# Final planned electrode study · 2026-12-25

This addition supersedes the earlier suggested next experiments. The user wants personal
review before any project conclusion, abstract or public presentation. No further model
variants were requested. Keep all work local and preserve prior code and outputs.

- Start with the [review](../results/electrode_study/reports/final_experiment_results.md),
  [offline dashboard](../results/electrode_study/dashboard/index.html) and
  [rerun and data guide](../final_stage/README.md). The new source is in `codex/final_stage/`
  and the new Git-ignored outputs are in `codex/results/electrode_study/`. The prior study is
  required to validate raw inputs and reproduce its splits and reference scores.
- The 8-person benchmark took 12.6 s on eight workers. Its checkpoints were reused.
  All 109 participants were attempted. The same four technical failures remained, S088,
  S092 and S100 at 128 Hz and S104 with a 2.975 s cue in R08. No missing required channels
  among successes. S001 stays separate, leaving 104 validation participants.
- The four-component anatomy analysis includes Motor 9, Posterior 9, Full 64 and 100 shared
  uniform nine-channel sets (seed 42). The two-component count analysis includes Motor 3,
  Motor 9, Motor 15, Motor 21 and Full 64. All are unregularized CSP plus SVD LDA.
- Exploratory primary result, cross-run AUC. Motor 9 averaged 0.616644 and the random mean
  0.586062. Paired change +0.030582, bootstrap CI +0.009564 to +0.051793, paired p = 0.00527,
  d_z = 0.280. Resampling both people and shared montage columns gave +0.00937 to +0.05245.
  Motor 9 exceeded the personal random mean in 63 of 104. It exceeded all 100 sampled
  population means by as little as 0.000114. Those are different comparisons.
  All 55 secondary tests were Holm-adjusted together. No equivalence or causal inference.
- Checks matched all 90,720 fold rows and 1,020,600 held-out trials, the original 1,680
  four-component Baseline and Motor 9 fold rows, both bootstrap methods, all 56 tests and
  all nine figure sets. Inspected all figure previews and tested dashboard controls offline.
  Verified checksums for 201 pre-existing result files. No earlier code, figures or results
  changed. Dependencies are listed in [requirements.txt](../final_stage/requirements.txt).
