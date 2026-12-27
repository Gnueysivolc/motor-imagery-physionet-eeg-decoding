# Explore the motor imagery cohort

The completed local run is in [results/motor_study](results/motor_study/).
Open the [personal review](results/motor_study/reports/results_summary.md) in a Markdown viewer
or open [dashboard/index.html](results/motor_study/dashboard/index.html) directly in a browser.
The HTML embeds Plotly, scores and fold results and works offline. The [overview](results/motor_study/figures/overview/00_overview.preview.png)
is a quick starting point. S001 is excluded from the static figures and can be included with the dashboard selector.

## Setup

All commands here start at the project root. The existing uv environment and local extras are already available on this machine.
On a fresh checkout, recreate them with the following commands.

```bash
uv sync --locked
uv pip install --python .venv/bin/python --target codex/.deps --no-deps -r codex/analysis-requirements.txt
```

The project lockfile supplies MNE, scikit-learn, NumPy, SciPy, Matplotlib, Pillow, tqdm,
threadpoolctl, joblib and supporting libraries. The additional three packages install under
`codex/.deps`. The review modules add that directory to their own Python path.
Training uses the original environment. Version records are in `experiment_config.json` and
`analysis_config.json`. The app needs no server, and reading the report needs no Python.

## Evaluate participants

```bash
# Original quick comparison, still defaults to S001 and runs all configured experiments
.venv/bin/python codex/main.py

# One participant, an explicit list, or an inclusive range of local folders
.venv/bin/python codex/cohort.py --subjects 1
.venv/bin/python codex/cohort.py --subjects 2 4 7
.venv/bin/python codex/cohort.py --range 1 4 --name pilot --jobs 2

# Extend the pilot while keeping all matching checkpoints
.venv/bin/python codex/cohort.py --resume pilot --all --jobs 6

# Start a fresh complete run or continue an interrupted one
.venv/bin/python codex/cohort.py --all --name replication --jobs 6
.venv/bin/python codex/cohort.py --resume replication
```

Use a unique run name or omit `--name` for a timestamp. `--data-root` selects the directory
containing S001 through S109. The default is `all_100_subject_trial`. New runs default
to all available S followed by three-digit directories. Pass `--jobs 1` for sequential
processing. Each worker uses one BLAS thread.

The study uses exactly the five named configurations from [config.py](config.py).
Keep these settings unchanged for replication. [main.py](main.py) still supports adding
other exploratory configurations. Within one person the runner reuses preprocessed voltages,
then selects channels on independent arrays. Model fitting remains inside each fold.
The cohort-specific checks expect the standard 64 channels in acquisition order and
241 samples. Only complete participants enter group comparisons.

The manifest is written before fitting. Completed workers save a temporary JSON file that
is renamed to a single checkpoint per person. Resume automatically skips matching entries,
including logged failures. It checks resolved settings, run list, seed, versions, training code
and recording hashes. Raw data or training-code changes require a new named run.
Resume may expand a selection. It cannot remove previously requested participants.
CSV exports are rebuilt from checkpoints, so resuming does not append duplicate rows.
Rerun analysis after expanding the selection. Keep one writer per named run.

## Rebuild the analysis without training

The following commands update the corresponding derived files in the chosen run.
They do not read EDFs or fit models. To keep an earlier interpretation or custom edits,
save it separately before regenerating that output.

```bash
run=codex/results/motor_study
.venv/bin/python codex/analysis.py "$run"
.venv/bin/python codex/visualization.py "$run"
.venv/bin/python codex/dashboard.py "$run"
.venv/bin/python codex/report.py "$run"
```

The statistics command alone recomputes both cohorts. Run the visualization command
alone to regenerate just the figures from the saved tables. The dashboard uses
participant, fold and aggregate CSVs. The Markdown review uses all tables and embeds
the 150 DPI images. Its explanatory text is written for the current five-model protocol
and full cohort. Recheck interpretation if applying it to other data. At least two
validation participants are required for group statistics.

| Output | How to use it |
|---|---|
| `quality_control.csv`, `failed_participants.csv` | Inspect class counts by run, timing in seconds, cue lengths, warnings, inclusion and errors. |
| `checkpoints/Sxxx.json` | Inspect EDF hashes, exact train/test indices, channel order and participant results. |
| `predictions.csv` | Follow one test prediction by subject, model, method and zero-based trial index. Positive decision scores favor right. |
| `fold_results.csv` | Compare training, test, training-majority scores, fitting seconds and gaps by fold. |
| `participant_results.csv` | Inspect fold means, sample SDs, total trials, pooled accuracy and train minus test gaps. |
| `aggregate_results.csv` | Compare participant means, SDs, quartiles, range and bootstrap intervals. Accuracy is stored as a fraction. |
| `statistical_tests.csv` | Read paired mean changes, 95% intervals, test statistic, p-values and Cohen's d_z. Accuracy changes use percentage points. For gaps, improvement means a reduction. Method contrasts define positive as cross-run higher. |
| `figures/` | Each figure has a PDF, editable SVG, 600 DPI PNG and 150 DPI preview. |
| `reports/` | Personal review and stand-alone figure captions, with relative links. |

## Check the results

```bash
(cd codex && ../.venv/bin/python -m unittest discover -s tests -v)
.venv/bin/python codex/verify.py codex/results/motor_study
.venv/bin/python codex/verify_plots.py codex/results/motor_study
```

The first command covers synthetic data, QC, resume and the archived S001 baseline.
The second reconstructs the folds, computes test AUC from all right–left decision pairs,
and checks participant averages, paired tests, Holm corrections, bootstrap intervals
and file exports. The last rebuilds the plots in memory and checks coordinates,
distributions, confusion matrices and intervals against the saved data.
