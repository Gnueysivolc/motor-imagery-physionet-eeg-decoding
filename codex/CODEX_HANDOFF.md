# Codex handoff · Motor imagery EEG with CSP + LDA

**Current task** — Implement a configurable experiment runner for my existing Python project. Start with participant S001. I want to compare settings by editing one configuration file and running one command, without duplicating scripts. Preserve my existing work and keep the code easy to learn from.

## Start here

1. Inspect the repository, local instructions, current Python files, notebooks, environment and data paths. My current working files may be newer than the reference notebooks. Explain any material differences before interpreting the scores.
2. Reuse my working functions where practical. Preserve my original notebook and uncommitted changes. Keep raw EDFs, local environments and generated outputs out of version control. Use the existing dependency manager if present.
3. Implement the baseline and four variants below. Run both validation methods on S001, verify the results and show me a single comparison table. Give me the exact commands to rerun the tests and experiment, and show how to add a sixth variant.
4. Make multiple participants selectable, with S001 as the default. Leave the full cohort run for my next instruction. Keep a short record of the current results, limitations and next step in the project so future sessions can resume.

I am learning Python, MNE and machine learning. Use straightforward functions, descriptive variables, and short comments explaining EEG shapes, splitting and data leakage. I want to understand and present the work myself. Avoid a heavy framework or a large rewrite.

## Research question and current state

Can reducing the number of electrodes or regularizing the covariance estimates improve left-versus-right motor imagery predictions on unseen trials or runs from the same person?

I have already explored the EEG, epoching, mu/beta ERD and ERS, CSP, LDA, and two cross-validation strategies. I reproduced the main baseline scores locally. The next step is a controlled comparison. The four variants below are planned experiments. Their results are unknown.

The earlier run 04 power analysis compared rest (−2 to −0.5 s) with imagery (+2 to +3.5 s). It showed descriptive contralateral decreases, sensitive to the window and individual trials. We did not establish statistical significance. The classifier takes filtered trial voltages directly. Keep Welch, Morlet maps, rest normalization and ERD/ERS percentages out of its input.

## Reproduce this baseline first

- Dataset — [PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/). Default relative path `all_100_subject_trial/S001/S001R04.edf`. Make the data root configurable. Format names with `f"S{subject:03d}R{run:02d}.edf"` under the corresponding subject directory. Check which recordings exist. Report missing files explicitly.
- Use runs **04, 08, 12**, in that order. These are repeated left/right imagery runs within one session. T0 is rest, T1 imagined left fist, T2 imagined right fist. In MNE use explicit codes `{"T0": 1, "T1": 2, "T2": 3}` then `{"left_fist": 2, "right_fist": 3}` for epoching. Other runs can have different tasks.
- Read each EDF with `preload=True` and call `mne.datasets.eegbci.standardize(raw)`. Retain the recording reference and native 160 Hz sampling for S001. The original notebook uses the `fsaverage_1005` montage for electrode positions. The numerical classifier does not need a montage.
- Filter each continuous run separately with MNE's default FIR filter at 8–30 Hz. Epoch from 2.0 through 3.5 s relative to the imagery cue, both endpoints included. Use `baseline=None`, EEG channels only, and no ICA, additional rereferencing, trial balancing or amplitude threshold for the reference run. This is offline decoding.
- Validate channel names, order, sampling rate, labels and time axes across runs. Preserve original trial order. Use one run ID per retained epoch, e.g. `np.repeat([4, 8, 12], [len(e04), len(e08), len(e12)])`. If trial lengths or sampling rates differ for later participants, flag them and report the handling.
- For S001 expect 15 epochs per run, 8/7, 8/7 and 7/8 left/right respectively. Combined `X.shape == (45, 64, 241)` in volts. `y.shape == groups.shape == (45,)`. Labels 2 and 3 occur 23 and 22 times. The groups 4, 8 and 12 describe recording runs. Never pass group IDs to the classifier as features.
- Use `mne.decoding.CSP(n_components=4, log=True, reg=None, norm_trace=False)` and `sklearn.discriminant_analysis.LinearDiscriminantAnalysis(solver="svd")` inside one scikit-learn pipeline. CSP produces four log-power features per trial. Fit the entire pipeline separately in each training fold.

## Configurations to run together

Keep the same trial IDs, labels, folds, epoch timing, frequency band and component count across these comparisons. Use the nine named channels in the given order.

```python
MOTOR_9 = ["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"]

DEFAULT_CONFIG = {
    "l_freq": 8.0, "h_freq": 30.0, "tmin": 2.0, "tmax": 3.5,
    "channels": None, "n_components": 4, "reg": None,
    "lda_solver": "svd", "shrinkage": None,
}

EXPERIMENTS = {
    "baseline": {},
    "motor_9": {"channels": MOTOR_9},
    "csp_oas": {"reg": "oas"},
    "lda_auto": {"lda_solver": "lsqr", "shrinkage": "auto"},
    "combined": {"channels": MOTOR_9, "reg": "oas",
                 "lda_solver": "lsqr", "shrinkage": "auto"},
}
```

Create each configuration with `{**DEFAULT_CONFIG, **overrides}`. Validate unknown keys, channels, filter bands, epoch limits, component counts and solver compatibility. The LDA shrinkage variant also changes solver because SVD does not support shrinkage. If isolating shrinkage later, add a matched LSQR control without shrinkage. Keep the original baseline unchanged.

## Evaluation

For each participant independently, construct two sets of splits. Reuse the same splits across all five variants. Save trial indices so the splits can be audited.

| Evaluation | Splitter | S001 train / test per fold |
|---|---|---|
| Within-session | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on all 45 trials | 36 / 9 |
| Leave-one-run-out | `LeaveOneGroupOut()` using run IDs | 30 / 15 |

For example, materialize `list(cv.split(X, y))` for stratified folds and `list(cv.split(X, y, groups))` for grouped folds. Pass the selected splits as `cv` to `cross_validate` with `scoring=["accuracy", "roc_auc"]`, `return_train_score=True` and `error_score="raise"`. If collecting predictions, use each fold's fitted estimator and corresponding test indices. Compute ROC-AUC from continuous decision scores for the right-hand class. Average AUC across folds. Keep balanced accuracy separate from AUC.

Check that every trial is tested once per method, no fold shares training and test indices, every test fold contains both classes, and grouped folds share no run IDs. For within-session splits, runs may mix. Comparing participants evaluated independently is still within-subject evaluation. Cross-subject classification would hold out entire people.

## Reference results for checking the implementation

These numbers came from earlier runs. Compute scores from data and investigate discrepancies. Do not hardcode outputs or tune settings to match them.

| S001 baseline | Test accuracy | Mean test ROC-AUC |
|---|---:|---:|
| Five-fold within-session | 23/45 = 51.11% | 0.5600 |
| Leave-one-run-out | 23/45 = 51.11% | 0.5774 |

| Held-out run | Correct | Train accuracy | Train AUC | Test AUC |
|---|---:|---:|---:|---:|
| R04 | 7/15 | 1.0000 | 1.0000 | 0.7679 |
| R08 | 9/15 | 0.9667 | 0.9956 | 0.5000 |
| R12 | 7/15 | 1.0000 | 1.0000 | 0.4643 |

Pooled held-out confusion matrix with true labels in rows, predicted labels in columns, order left then right, is `[[10, 13], [9, 13]]`. Mean cross-run training accuracy was 98.89% and mean training AUC was about 0.9985. The gap suggests overfitting or differences between runs. The training-majority baseline also got 23 of 45 test trials right. A previous 60% score was a five-trial practice split on R04.

The reference notebooks used MNE 1.13.2. Record actual dependency versions, random seed, run list and resolved settings. Check the input and split order before attributing deviations to package versions.

## Suggested layout and deliverables

Fit this structure to the repository if it already has an equivalent layout.

| File | Purpose |
|---|---|
| `preprocessing.py` | Load and filter one run, epoch, combine trials with run and trial IDs |
| `classification.py` | Build the pipeline, generate splits and evaluate |
| `config.py` | Paths, participants, defaults, experiment overrides |
| `main.py` | Orchestrate runs and save outputs with a simple entry point |
| `tests/` | Verify configuration merging, correct labels and split integrity |
| `README.md` | Setup, one-command examples, results and scientific limitations |

Reuse filtered epochs across variants with identical preprocessing. Keep independent copies when changing channels or filtering because MNE operations can modify objects in place. If the frequency or time window changes, rebuild from the appropriate input. Keep default execution noninteractive.

Write a fresh results directory per invocation containing resolved settings, per-fold scores, summary CSV, and held-out trial predictions. Include subject, experiment, validation method, fold, held-out run where applicable, training and test accuracy and AUC, and sample counts. For trial rows include original run, trial ID, true and predicted hand, and decision score. For S001, five configurations and two methods give 10 summary rows, 40 fold rows and 450 held-out predictions.

Run quick synthetic tests even if EDF files are unavailable. Clearly separate synthetic checks from actual EEG results. Report what ran, any errors and what remains. Explain how to inspect the training–test gap. If current files or dependencies differ, document adaptations.

## Scientific boundaries and future work

S001 is exploratory. Keep all configurations and report weak results. Choosing settings on these folds and reporting the winning score on the same folds can inflate performance. Freeze planned comparisons before testing more participants, or use nested validation for tuning. Later, aggregate participant-level results with paired comparisons across configurations. The dataset has 109 participants, but the local folder may contain fewer usable files.

The [MOABB paper results](https://moabb.neurotechx.com/docs/paper_results.html) report about 0.6575 mean ROC-AUC for PhysionetMI left versus right with CSP + LDA. This is a multi-participant, within-session figure. Our current study is separate. Swapping only the model to pyRiemann OAS covariance, six CSP filters and SVD LDA previously gave 20/45 correct and 0.518 mean AUC on S001 held-out runs. That experiment differs from the MNE CSP OAS variant above. Full MOABB replication, separate mu/beta models, deep learning and cross-subject testing can wait.

## Optional evidence

The companion archive contains reference notebooks and a prediction CSV under `reference/`. This document is sufficient without them. The notebooks may download S001 recordings when local files are missing. Inspect them as references before running. Preserve local project changes.

- `S001-CSP-LDA.ipynb` and `S001-CSP-LDA-predictions.csv` cover the held-out-run baseline.
- `S001-MOABB-comparison.ipynb` compares the two classifier pipelines on the same held-out runs.
- `S001R04-ERD-ERS.ipynb` covers the earlier physiological analysis, separate from classification.
