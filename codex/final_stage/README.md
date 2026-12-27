# Electrode selection study

Start with the [personal review](../results/electrode_study/reports/final_experiment_results.md),
[offline dashboard](../results/electrode_study/dashboard/index.html) or
[primary figure](../results/electrode_study/figures/03_motor_vs_random.preview.png).
The dashboard opens directly in a browser. Its link to the previous five-model dashboard
works when the two study folders remain side by side. S001 is available in the individual
selector and stays out of all group estimates.

## Rerun from the project root

The existing uv environment and the three local analysis extras suffice.
[Runtime versions](requirements.txt) record the dependencies. On another machine follow the
[cohort setup](../COHORT.md#setup) to install them. No additional model or chart package is needed.
Keep the local EDFs and the original `codex/results/motor_study` manifest and checkpoints.
The extension compares recording hashes, predictions, trial identities and splits to that study.
These local files are ignored by Git.

```bash
# Benchmark on the first worker batch, up to eight participants.
.venv/bin/python codex/final_stage/run.py --benchmark --jobs 8

# Run all participants or continue after interruption. Resume is automatic.
.venv/bin/python codex/final_stage/run.py --resume --jobs 8
```

The runner uses one worker per active participant and one numerical thread per worker.
Each participant loads and filters each recording once. The original implementation caches
epochs in memory and selects independent arrays of channels. Each checkpoint is written to a
temporary file before being renamed. A repeat run checks the protocol, software, resolved
settings, training code and EDF hashes. It reuses matching checkpoints, including recorded
technical failures, and rebuilds the CSVs without duplicate rows. Use a single writer at a time.
The fixed output path is `codex/results/electrode_study`. The runner refuses to mix different
inputs or protocols in that directory. Do not remove the prior study or the saved checkpoints.

### Rebuild derived outputs without fitting

```bash
.venv/bin/python codex/final_stage/summarize.py
.venv/bin/python codex/final_stage/charts.py
.venv/bin/python codex/final_stage/explore.py
.venv/bin/python codex/final_stage/review.py
```

These commands update only the corresponding new study files. The review prose interprets
this completed cohort. Recheck it if using different data.

### Verify

```bash
.venv/bin/python codex/final_stage/audit.py
.venv/bin/python codex/final_stage/check_figures.py
```

The audit instruments both fit steps on 16 S001 folds of the specified models. It also checks
the saved design, predictions, prior-study comparability, trial alignment, bootstrap estimates,
paired tests and Holm adjustment. The chart check recreates plots in memory, compares their
data to the tables and checks that all PDF, SVG, 150 DPI and 600 DPI PNG files are readable.

## Finding the data

All paths below are inside [the new results folder](../results/electrode_study/).

| File | Contents |
|---|---|
| `experiment_config.json` | Full settings, experiment identifiers, montage membership, seeds and hashes |
| `random_montages.csv` | The 100 nine-channel sets in acquisition order |
| `quality_control.csv`, `processing.log` | Eligibility, failures, trial counts by run and class, benchmark and timing |
| `checkpoints/` | One compressed JSON per person, including the exact fold indices for successful participants |
| `predictions.csv.gz` | All held-out decisions and labels. Pandas can open this compressed CSV directly. |
| `fold_results.csv` | Training time in seconds, sample counts, scores and gaps for each fit |
| `participant_results.csv` | Fold means per participant and actual fitted configuration |
| `participant_means.csv` | Named comparisons, including the within-person average of the 100 random scores |
| `random_montage_performance.csv` | Participant scores for every individual random montage |
| `random_comparison.csv` | Random mean, median, SD, paired change, strict wins, ties and midrank per participant |
| `random_population_means.csv`, `population_ranks.csv` | Validation mean per shared random set and the Motor 9 empirical rank |
| `population_results.csv` | Participant-level summaries and intervals by component count, montage, method and measure |
| `statistical_tests.csv`, `analysis_config.json` | All 56 tests, adjustment, sensitivity intervals, seeds and software |
| `reports/`, `figures/`, `dashboard/` | Personal review, nine chart layouts and the HTML explorer |

Always filter by `components` before comparing montages. A raw name such as `random_009`
identifies one drawn set. The label `random_9` in the comparison tables denotes the mean over
all sets. Accuracy scores in raw tables are fractions. Accuracy differences in the statistical
test table use percentage points. AUC retains its natural scale. Gaps are training minus test.
