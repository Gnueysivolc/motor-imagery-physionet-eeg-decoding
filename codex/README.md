# Compare motor imagery classifiers

For the completed 109-participant evaluation, see the [cohort guide](COHORT.md), [personal review](results/motor_study/reports/results_summary.md) and [offline dashboard](results/motor_study/dashboard/index.html). The original S001 workflow follows.

From the project root, run all experiments on S001 with both validation methods.

```bash
.venv/bin/python codex/main.py
```

With the project environment active, `cd codex` and `python main.py` also work.
This project uses uv. On a fresh checkout, run `uv sync --locked` from the project root
to set up the environment. The verified run used the existing environment.

The runner looks for `all_100_subject_trial/S001/S001R04.edf`, `S001R08.edf` and
`S001R12.edf`. It checks every requested path before training and lists missing files.
It never downloads data. MNE uses temporary settings so it can run with a read-only home directory.

## Change the comparison

Open [config.py](config.py). Each key in `EXPERIMENTS` becomes one row in the terminal.
Each value is a dictionary of changes to `DEFAULT_CONFIG`. For example, add this line
inside `EXPERIMENTS` to run a sixth comparison on the next invocation.

```python
    "lsqr_control": {"lda_solver": "lsqr"},
```

This row inherits `shrinkage=None`. Compare it with `lda_auto` to estimate the effect
of automatic shrinkage while keeping the solver fixed. Comparing `baseline` with
`lda_auto` changes both settings because SVD cannot use shrinkage.

- Set `channels` to an ordered list of names or use `None` for all EEG electrodes.
- `n_components` is the number of CSP features. It cannot exceed the electrode count.
- `reg` controls CSP covariance estimation. Options include `None`, `"oas"`, `"ledoit_wolf"` and a float from 0.0 to 1.0.
- `lda_solver` accepts `"svd"`, `"lsqr"` or `"eigen"`. With LSQR or eigen, `shrinkage` can be `None`, `"auto"` or a float from 0.0 to 1.0.
- To change preprocessing for one variant, override `l_freq` and `h_freq` in Hz or `tmin` and `tmax` in seconds after the cue. For example, `"earlier": {"tmin": 1.0, "tmax": 2.5},` uses a different imagery window.
- Change `SUBJECTS` to a list of participant numbers or select them for one invocation. Each participant gets separate models, splits and scores.

Optional commands from the project root follow.

```bash
# Run only two named experiments, still with both validation methods
.venv/bin/python codex/main.py --experiments baseline motor_9

# Evaluate S001 and S002 independently when ready
.venv/bin/python codex/main.py --subjects 1 2

# Point to the parent folder containing the S001 directory
.venv/bin/python codex/main.py --data-root /path/to/recordings
```

## How to read the code

1. [preprocessing.py](preprocessing.py) reads each continuous run separately, standardizes channel names and applies MNE's default 8–30 Hz FIR filter. T0 is rest. T1 and T2 become left (2) and right (3). The default 2.0–3.5 s epoch includes both endpoints, so 1.5 × 160 + 1 gives 241 samples. The input is filtered voltage in volts, with the recording reference and no baseline subtraction. Electrode positions and power maps are unnecessary here.
2. [main.py](main.py) loads each frequency band and time window once per person. Channel selection copies the requested electrodes in order. Changing the band or window starts from fresh recordings and checks the cue identities and labels before reusing the splits.
3. [classification.py](classification.py) gives every experiment the same train and test indices. Inside each fold, CSP learns four spatial filters using only training trials. LDA learns to classify the resulting four log-power features. Fitting CSP on all trials would reveal test labels during training.
4. Five-fold stratified validation mixes trials across runs while keeping hand counts similar. It uses seed 42 and 36 training and 9 test trials per S001 fold. Leave-one-run-out validation trains on two complete runs (30 trials) and tests on the remaining run (15 trials). The run number only determines grouping and reporting. Both methods evaluate one person within one session.

The runner stops on unexpected sampling rates, missing classes, mismatched electrode order
or sample times, and lost trials. It requires a post-cue window inside every imagery annotation.
If durations differ but the window fits, it reports the range and retains the fixed window.
It does no resampling, rereferencing, artifact thresholding or class balancing.

## S001 results

The table shows correct predictions out of 45 and mean test ROC-AUC for each method.

| Experiment | Within-session accuracy | AUC | Held-out run accuracy | AUC |
|---|---:|---:|---:|---:|
| baseline | 23/45 (51.11%) | 0.5600 | 23/45 (51.11%) | 0.5774 |
| motor_9 | 25/45 (55.56%) | 0.6700 | 33/45 (73.33%) | 0.7619 |
| csp_oas | 21/45 (46.67%) | 0.5200 | 24/45 (53.33%) | 0.5774 |
| lda_auto | 23/45 (51.11%) | 0.5200 | 22/45 (48.89%) | 0.5893 |
| combined | 28/45 (62.22%) | 0.6600 | 29/45 (64.44%) | 0.7381 |

Accuracy counts correct hard decisions. AUC measures how well the continuous scores rank
right-hand trials above left-hand trials. A positive decision score favors right. The runner
averages AUC across folds, since each fold has a different fitted model.

The nine-electrode model gained ten correct held-out predictions over baseline.
Seven of those gains came from R04 alone (14 versus 7 correct). The gains were smaller
on R08 (10 versus 9) and R12 (9 versus 7). This variation matters with only three runs.
The combined model had the highest within-session accuracy, while `motor_9` had the highest
within-session AUC. These are exploratory comparisons on one person. Choosing a winner on
these trials and quoting its score as a new performance estimate can be optimistic.
Keep the planned comparisons fixed for additional participants, or use nested validation for tuning.

## Inspect a run

Each successful invocation prints a fresh `codex/results/<timestamp>/` path. Results are ignored by Git.

| File | What to check |
|---|---|
| `summary.csv` | Compare pooled test accuracy, mean test AUC and mean training scores across 10 rows for the default run. |
| `folds.csv` | Inspect 40 folds, including sample counts, correct predictions and the held-out run where applicable. |
| `predictions.csv` | Inspect 450 held-out trials. Trial indices and within-run trial numbers start at zero. Cue times are relative to recording start. |
| `settings.json` | Reproduce the settings, versions, files, original channel order and exact train/test indices. Match indices to `trial_index` within a subject. |

For the training–test gap, filter `summary.csv` to `leave_one_run_out` and subtract
`test_accuracy` from `train_accuracy`. Baseline goes from 98.89% to 51.11% (47.78 percentage
points). The nine-electrode model goes from 88.89% to 73.33% (15.56 points).
This is consistent with less overfitting, though differences between runs could also contribute.

## Run the tests

From the project root, use the following command.

```bash
(cd codex && ../.venv/bin/python -m unittest discover -s tests -v)
```

The synthetic runner tests need no EDFs. Additional cohort tests cover QC, pairing and resume. See the [cohort setup](COHORT.md#setup) for analysis dependencies. The three S001 tests check the original default
settings, fold scores, confusion matrix and archived trial predictions. They skip when
local data is unavailable, and only the archive comparison needs the ZIP. Keep the original
defaults and seed for these reference checks. Add experiments using overrides.

See the [current handoff](docs/CODEX_HANDOFF.md) for verification details and next steps.
