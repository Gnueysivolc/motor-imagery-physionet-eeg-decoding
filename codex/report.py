"""Build personal review notes, captions and relative figure links from the saved study."""

import json
from study import (
    COHORTS,
    CROSS,
    WITHIN,
    LABELS,
    METHODS,
    METRICS,
    NAMES,
    confusion,
    folder_arg,
    load,
    wide,
)
import pandas as pd


def number(p):
    return f"{p:.3g}" if pd.notna(p) else "—"


def table(headings, rows):
    lines = ["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]
    lines.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)
    return "\n".join(lines)


def main(folder):
    cfg = json.loads((folder / "experiment_config.json").read_text())
    data = load(folder)
    qc = pd.read_csv(folder / "quality_control.csv").fillna("")
    failed = qc[qc.status == "failed"]
    all_data = load(folder, "all")
    n = data.subject.nunique()
    total = all_data.subject.nunique()
    tests = pd.read_csv(folder / "statistical_tests.csv")
    v = tests[tests.cohort == "validation"]
    aggs = pd.read_csv(folder / "aggregate_results.csv")
    primary = v[v.family == "primary"].iloc[0]
    s001 = wide(all_data, CROSS, "test_roc_auc")
    example = (
        f"For example, the Motor 9 advantage on S001 was {s001.loc['S001', 'motor_9'] - s001.loc['S001', 'baseline']:+.4f} AUC, compared with {primary['mean']:+.4f} in the validation group."
        if "S001" in s001.index
        else ""
    )
    mean = data.groupby(["method", "experiment"]).mean(numeric_only=True)
    cm = confusion(folder, data.subject.unique())
    reports = folder / "reports"
    reports.mkdir(exist_ok=True)
    out, captions = [], ["# Figure captions for personal review"]
    write = out.append

    def comparison(method, metric, model="motor_9", family="score"):
        families = [family, "primary"] if family == "score" else [family]
        return v[
            (v.method == method)
            & (v.metric == metric)
            & (v.experiment == model)
            & v.family.isin(families)
        ].iloc[0]

    def figure(index, title, reading, observation, interpretation, limit, suffix=""):
        files = list((folder / "figures").glob(f"*/{index:02}_*.preview.png"))
        path = next(f for f in files if f.name.endswith(f"{suffix}.preview.png"))
        link = "../" + str(path.relative_to(folder))
        heading = f"### {index} · {title}" if index else "### Reading the overview"
        body = (
            f"**How to read it**  {reading}\n\n**Observation**  {observation}\n\n"
            f"**Interpretation**  {interpretation}\n\n**Limit**  {limit}"
        )
        write(f"{heading}\n\n![{title}]({link})\n\n{body}")
        captions.append(f"{heading}\n\n[Open preview]({link})\n\n{body}")

    auc = wide(data, CROSS, "test_roc_auc")
    acc = wide(data, CROSS, "test_accuracy")
    delta = (auc.motor_9 - auc.baseline).round(12)
    secondary = comparison(CROSS, "accuracy")
    gap = comparison(CROSS, "roc_auc", family="gap")
    evidence = ("The interval includes both losses and gains. It does not establish equivalence."
                if primary.ci_low <= 0 <= primary.ci_high else
                "The pointwise interval lies on one side of zero. Consider the paired test and magnitude together.")
    train_change = mean.loc[(CROSS, "motor_9"), "train_roc_auc"] - mean.loc[(CROSS, "baseline"), "train_roc_auc"]
    score_tests = v[v.family=="score"]
    gap_tests = v[(v.family=="gap") & v.experiment.isin(["csp_oas","lda_auto"])]
    write(f"""# Motor imagery decoding across recording runs

Personal exploration of the local PhysioNet EEGMMIDB recordings. [Open the offline explorer](../dashboard/index.html) or [read the captions](figure_captions.md).

**Primary comparison.** Across {n} validation participants, mean cross-run ROC-AUC was {auc.baseline.mean():.4f} with all 64 electrodes and {auc.motor_9.mean():.4f} with Motor 9. The mean paired change was **{primary["mean"]:+.4f}** (95% bootstrap CI {primary.ci_low:+.4f} to {primary.ci_high:+.4f}, two-sided p = {primary.p_raw:.3f}). {evidence}

**Secondary outcome.** Accuracy changed from {acc.baseline.mean():.2%} to {acc.motor_9.mean():.2%}, a difference of {secondary["mean"]:+.2f} percentage points (95% CI {secondary.ci_low:+.2f} to {secondary.ci_high:+.2f}). The unadjusted p-value was {secondary.p_raw:.4f}. After accounting for the exploratory score comparisons it was {secondary.p_holm:.3f}. The interval is pointwise and does not account for those multiple comparisons.

**What stands out.** The cross-run ROC-AUC training–test gap changed by {gap["mean"]:+.4f}. This is the difference between the change in training AUC ({train_change:+.4f}) and the change in held-out AUC ({primary["mean"]:+.4f}). Compare both when interpreting the gap.""")
    figure(
        0,
        "Cross-run overview",
        "A shows test ROC-AUC for each model. B pairs Baseline on the horizontal axis with Motor 9 on the vertical axis. C shows Motor 9 minus Baseline, and D shows training minus test. Each dot or tick represents a person.",
        f"{(delta > 0).sum()} people gained, {(delta < 0).sum()} lost and {(delta == 0).sum()} tied. The SD of the changes was {primary.sd:.4f}.",
        "The average masks substantial individual variation.",
        "Three runs cannot establish whether an individual's gain would repeat on another day.",
    )

    write(f"""## Who contributed data

The local folder contained {len(cfg["available"])} participants. The run attempted {len(qc)}, completed {total} and failed for {len(failed)}. {int(qc.n_trials.sum()):,} distinct imagery trials contributed to successful evaluations. No participant was removed because of their score.

S001 informed development. The validation analysis leaves S001 out and includes {n} people with {int(qc.loc[qc.validation, "n_trials"].sum()):,} trials. The sensitivity analysis includes all {total} successful participants. These groups overlap and are not independent replications. The only development exclusion was S001.

### Recording checks

The runner requires 160 Hz sampling, the standard 64-channel order, both imagery classes, valid events and finite, aligned epochs. It retains recorded referencing and uses neither interpolation nor resampling. If a cue ends before the inclusive window can fit, the participant fails the fixed protocol. No partial run is substituted. [Quality control](../quality_control.csv) records class counts for each run, warnings, timing and errors.""")
    if len(failed):
        write(
            table(
                ["ID", "Processing failure"],
                [(r.subject, r.error.replace(cfg["root"] + "/", "")) for r in failed.itertuples()],
            )
        )
    unusual = qc[(qc.notes != "") & (qc.status == "success")]
    write(
        f"**Retained observations.** {len(unusual)} participants had unusual cue lengths or class counts. Their complete analysis windows were retained. IDs were {', '.join(unusual.subject) or 'none'}."
    )
    write("""## How trials became predictions

Each participant supplied runs 04, 08 and 12 of imagined left and right fist movement. T0 was rest, T1 was left and T2 was right. Each continuous recording was filtered separately at 8–30 Hz with MNE's default FIR filter. The window ran from 2.0 through 3.5 seconds after cue onset. Both endpoints count, giving 241 samples per electrode. There was no baseline subtraction, extra artifact rejection, ICA, rereferencing or class balancing. All five settings and the preprocessing match the requested protocol.

CSP learns spatial filters that distinguish the classes by their variance. Four log-power features per trial go to LDA. OAS regularizes the CSP covariance estimates. Automatic shrinkage regularizes the LDA covariance estimates. The latter also requires switching solvers, so this comparison cannot isolate shrinkage alone.""")
    write(
        table(
            ["Configuration", "Electrodes", "CSP", "LDA"],
            [
                (
                    LABELS[name],
                    len(c["channels"] or cfg["channels"]),
                    c["reg"] or "Unregularized",
                    c["lda_solver"].upper() + (" + automatic shrinkage" if c["shrinkage"] else ""),
                )
                for name, c in cfg["experiments"].items()
            ],
        )
    )
    figure(
        1,
        "Template electrode locations",
        "The nose points up. Left and right follow the participant. A shows every recorded channel. B highlights FC3, FCz, FC4, C3, Cz, C4, CP3, CPz and CP4.",
        "The reduced set retains nine of 64 sensors and removes 55 inputs.",
        "This comparison constrains CSP to a sensorimotor region.",
        "Template coordinates are approximate and cannot localize neural sources or establish which channel is essential.",
    )

    write("""## What each validation method tests

- **Within-session** uses five stratified, shuffled folds with seed 42 across all three runs. Each fold trains on 36 trials and tests on nine. Trials from the same recording can be on both sides.
- **Cross-run** leaves one whole recording out at a time. Each fold trains on 30 trials and tests on 15. The other two runs supply all training data.

Each participant has their own models. All five configurations use the same indices and labels. Both CSP and LDA are fitted inside each training fold. Neither run IDs nor participant IDs enter the classifier. Every trial is held out once per method and configuration. All runs belong to one session.

Accuracy is the fraction of correct hand decisions. AUC is the probability that a randomly chosen right-hand trial receives a higher decision score than a left-hand trial, giving half credit for ties. The runner averages the fold AUCs because decision-score scales may vary across fitted models. It also averages fold accuracies. All retained participants had equal fold sizes within each method. Training-majority predictions use the more common training label, choosing left on a tie.

## Group results

Each row summarizes participant averages. Accuracy is shown as a percentage. AUC ranges from zero to one. SD describes between-person variation. The gaps are training minus testing, with accuracy gaps in percentage points (pp).""")
    for cohort in COHORTS:
        frame = aggs[aggs.cohort == cohort].set_index(["method", "experiment", "measure"])
        write(
            f"### {'Validation cohort' if cohort == 'validation' else 'All successful participants'} (n = {int(frame.n.iloc[0])})"
        )
        rows = []
        for m in METHODS:
            for name in NAMES:
                a, b, c, d = [
                    frame.loc[(m, name, key)]
                    for key in ["train_accuracy", "test_accuracy", "train_roc_auc", "test_roc_auc"]
                ]
                rows.append(
                    [
                        METHODS[m],
                        LABELS[name],
                        f"{a['mean']:.2%}",
                        f"{b['mean']:.2%} ± {b.sd:.2%}",
                        f"{(a['mean'] - b['mean']) * 100:.2f}",
                        f"{c['mean']:.4f}",
                        f"{d['mean']:.4f} ± {d.sd:.4f}",
                        f"{c['mean'] - d['mean']:.4f}",
                    ]
                )
        write(
            table(
                [
                    "Validation",
                    "Model",
                    "Train acc.",
                    "Test acc. ± SD",
                    "Gap (pp)",
                    "Train AUC",
                    "Test AUC ± SD",
                    "Gap",
                ],
                rows,
            )
        )
    write("""## Paired statistical analysis

For each person, subtract the reference score from the comparison score after averaging folds. Resample these people with replacement 10,000 times using seed 42. The 2.5th and 97.5th percentiles of bootstrap means form each 95% interval. This preserves pairing. Intervals describe uncertainty across participants and do not capture a new session for the same person.

The two-sided paired t-test tests zero **mean** change. It assumes independence across people and approximately normal sampling of the mean difference. The latter is more plausible with this sample size, although outliers and bounded scores can still matter. Cohen’s d_z is the mean difference divided by its sample SD. A positive value means a higher score, or a larger gap for gap comparisons. Values below 10⁻¹² in absolute magnitude are treated as numerical ties.

Only Motor 9 versus Baseline on validation cross-run AUC is primary. Secondary accuracy is included in the exploratory score family. Holm adjustments are separate by cohort and by family across both metrics and methods.

| Family | Validation / all tests | Contrast |
|---|---:|---|
| Primary | 1 / 0 | Prespecified cross-run AUC contrast, no correction |
| Score | 15 / 16 | Remaining test scores against Baseline |
| Gap | 16 / 16 | Training–test gaps against Baseline |
| Additional | 4 / 4 | Combined minus Motor 9 |
| Method | 10 / 10 | Cross-run minus within-session |
| Interaction | 8 / 8 | Change in the model advantage across methods |

These families are analysis choices. Correction controls error within each family. The sensitivity cohort repeats the underlying data. [All tests](../statistical_tests.csv) include sample size, raw and adjusted p-values, effect sizes, intervals, median and SD, and directional proportions. [All summaries](../aggregate_results.csv) include quartiles, ranges and 95% intervals. Accuracy scores there are fractions, while accuracy contrasts in the test table use pp.""")
    for cohort in COHORTS:
        write(
            "### Differences from Baseline in "
            + ("validation" if cohort == "validation" else "all successful participants")
        )
        rows = []
        for r in tests[(tests.cohort == cohort) & tests.family.isin(["score", "primary"])].itertuples():
            decimals = 2 if r.metric == "accuracy" else 4

            def fmt(x):
                return f"{x:+.{decimals}f}"

            rows.append(
                [
                    METHODS[r.method],
                    LABELS[r.experiment],
                    "pp" if r.metric == "accuracy" else "AUC",
                    f"{fmt(r.mean)} [{fmt(r.ci_low)}, {fmt(r.ci_high)}]",
                    fmt(r.median),
                    f"{r.sd:.{decimals}f}",
                    f"{r.improved_pct:.1f} / {r.unchanged_pct:.1f} / {r.worse_pct:.1f}",
                    f"{r.dz:.3f}",
                    f"{r.t:.2f}",
                    number(r.p_raw),
                    number(r.p_holm),
                ]
            )
        write(
            table(
                [
                    "Method",
                    "Model",
                    "Unit",
                    "Mean [95% CI]",
                    "Median",
                    "SD",
                    "Up / tied / down (%)",
                    "d_z",
                    "t",
                    "p",
                    "Holm p",
                ],
                rows,
            )
        )

    write("## Visual exploration of the validation cohort")
    figure(
        2,
        "Performance distributions",
        "The vertical axis is held-out performance. The horizontal axis lists models. Wider sections contain more participant scores. Dots show individuals. Boxes show medians and quartiles. Diamonds and bars show means and 95% intervals.",
        f"Cross-run mean AUC ranged from {auc.mean().min():.4f} to {auc.mean().max():.4f}. Training-majority accuracy was {mean.loc[(WITHIN, 'baseline')].majority_accuracy:.2%} within session and {mean.loc[(CROSS, 'baseline')].majority_accuracy:.2%} across runs.",
        "The distributions overlap considerably.",
        "Distribution overlap alone cannot answer the paired question. The dashed chance line is a reference, not a significance threshold.",
    )
    figure(
        3,
        "Where individuals gained or lost",
        "The horizontal coordinate is Baseline, the vertical coordinate is Motor 9. Blue circles above the diagonal improved, grey diamonds tied and orange triangles below it declined. Some points coincide.",
        f"Cross-run AUC increased for {primary.improved_pct:.1f}% and decreased for {primary.worse_pct:.1f}%. Cross-run accuracy increased for {secondary.improved_pct:.1f}%.",
        "A majority with small gains can coexist with sizeable losses in others.",
        "This does not establish that future participants have the same probability of improvement.",
    )
    figure(
        4,
        "Paired changes",
        "Horizontal values are Motor 9 minus Baseline. Bin heights count participants, ticks show people and grey marks zero changes. Diamonds show the mean and its interval. Triangles mark the median.",
        f"The cross-run AUC median change was {primary['median']:+.4f}. The middle half lay between {primary.q1:+.4f} and {primary.q3:+.4f}.",
        "Changes extend well to both sides of zero.",
        "The tails can reflect sampling variation as well as individual differences.",
    )

    for k in METRICS:
        scale, unit = (100, "pp") if k == "accuracy" else (1, "AUC")
        d = comparison(CROSS, k, family="gap")
        before = mean.loc[(CROSS, "baseline"), k + "_gap"] * scale
        after = mean.loc[(CROSS, "motor_9"), k + "_gap"] * scale
        figure(
            5,
            "Training and testing for " + ("accuracy" if k == "accuracy" else "ROC-AUC"),
            "In A and C, read the open training and filled test means along the horizontal axis. B and D show each person's training minus test gap and the mean diamond.",
            f"Cross-run gaps averaged {before:.4g} and {after:.4g} {unit} for Baseline and Motor 9. Change {d['mean']:+.4g} [{d.ci_low:+.4g}, {d.ci_high:+.4g}], Holm p = {number(d.p_holm)}.",
            f"The mean gap was {'smaller' if after < before else 'no smaller'} with nine electrodes. Compare how the open and filled markers moved.",
            "Smaller gaps can also arise when a model fits less signal. They alone do not prove stronger generalization.",
            "_" + k,
        )
    extra = comparison(CROSS, "roc_auc", "combined", "additional")
    figure(
        6,
        "Differences versus Baseline",
        "Rows are alternative models. Horizontal coordinates show mean paired differences. Each line is a pointwise 95% bootstrap interval. The dashed vertical line marks zero.",
        f"Cross-run AUC changed by {comparison(CROSS, 'roc_auc', 'csp_oas')['mean']:+.4f} with CSP OAS, {comparison(CROSS, 'roc_auc', 'lda_auto')['mean']:+.4f} with LDA Auto and {comparison(CROSS, 'roc_auc', 'combined')['mean']:+.4f} with Combined. Combined minus Motor 9 was {extra['mean']:+.4f} [{extra.ci_low:+.4f}, {extra.ci_high:+.4f}].",
        f"Of {len(score_tests)} exploratory test score contrasts against Baseline, {(score_tests.p_holm < .05).sum()} had Holm-adjusted p below 0.05.",
        "The data cannot isolate either regularizer on nine channels because those individual combinations were not evaluated.",
    )
    figure(
        7,
        "Held-out confusion matrices",
        "Rows show cued hand and columns show prediction. For each participant divide each true-class row by its trial count, then average these probabilities across people. Only held-out labels enter.",
        f"Cross-run correct left/right rates were {cm.loc[(CROSS, 'baseline', 'left'), 'left']:.1%} / {cm.loc[(CROSS, 'baseline', 'right'), 'right']:.1%} for Baseline and {cm.loc[(CROSS, 'motor_9', 'left'), 'left']:.1%} / {cm.loc[(CROSS, 'motor_9', 'right'), 'right']:.1%} for Motor 9.",
        "The two diagonal cells separate left and right recall. Comparing the diagonals shows which hand contributes more to the change.",
        "Different class denominators mean the diagonal average can differ from ordinary accuracy. This does not demonstrate hemispheric dominance.",
    )
    for k in METRICS:
        values = wide(data, CROSS, "test_" + k)
        scale, unit = (100, "accuracy") if k == "accuracy" else (1, "ROC-AUC")
        change = ((values.motor_9 - values.baseline) * scale).round(12)
        best = " and ".join(change.index[change == change.max()])
        worst = " and ".join(change.index[change == change.min()])
        units = "percentage points" if scale == 100 else "AUC units"
        for difference in [False, True]:
            obs = (
                f"Motor 9 changes ranged from {change.min():+.4g} to {change.max():+.4g}."
                if difference
                else f"Cross-run Baseline ranged from {values.baseline.min() * scale:.4g} to {values.baseline.max() * scale:.4g}. Its SD was {values.baseline.std() * scale:.4g}."
            )
            figure(
                8,
                ("Changes in " if difference else "Individual ") + unit,
                "Rows follow people, ordered by decreasing Baseline cross-run AUC. Columns show models. Read A and B together, then C and D. "
                + (
                    "Orange shows declines from Baseline and blue shows gains."
                    if difference
                    else "Darker cells show higher scores."
                ),
                obs
                + " Units are "
                + (
                    "percentage points."
                    if difference and scale == 100
                    else "percent."
                    if scale == 100
                    else "AUC."
                ),
                "Participants differ in both absolute performance and the direction of change.",
                "Ordering by Baseline can accentuate patterns related to regression to the mean. The colors do not identify stable responder groups.",
                "_" + k + ("_difference" if difference else ""),
            )
        method = comparison("cross_minus_within", k, "baseline", "method")
        interaction = comparison("cross_minus_within", k, "motor_9", "interaction")
        figure(
            9,
            "Validation methods for " + unit,
            "Within-session scores run horizontally and cross-run scores vertically. Each point is a person. F shows the paired mean cross-run minus within-session change and 95% interval.",
            f"In {units}, Baseline changed by {method['mean']:+.4g} [{method.ci_low:+.4g}, {method.ci_high:+.4g}], Holm p = {number(method.p_holm)}. The difference between the Motor 9 gains under the two methods was {interaction['mean']:+.4g}, Holm p = {number(interaction.p_holm)}.",
            "Cross-run estimates can exceed within-session estimates. Neither method must win for every participant.",
            "Training sizes, run composition and test sizes change together. These results cannot isolate why estimates differ.",
            "_" + k,
        )
        figure(
            10,
            "Ranked cross-run " + unit + " changes",
            "Each row is one person. Horizontal positions give Motor 9 minus Baseline. Blue indicates a gain and orange a decline. Read ranks down the left panel first.",
            f"Largest gain in {units} for {best} ({change.max():+.4g}). Largest loss for {worst} ({change.min():+.4g}).",
            "Use these IDs to inspect the three folds in the dashboard.",
            "Ranks are descriptive. Extreme observations and tied scores should not determine participant-specific settings.",
            "_" + k,
        )
    folds = pd.read_csv(folder / "fold_results.csv")
    selected = folds[(folds.method == CROSS) & folds.subject.isin([delta.idxmin(), delta.idxmax()])]
    breakdown = selected.pivot(
        index=["subject", "held_out_run"], columns="experiment", values="test_roc_auc"
    )
    write("## Checking the largest cross-run AUC changes")
    write(
        table(
            ["ID", "Held-out run", "Baseline AUC", "Motor 9 AUC", "Difference"],
            [
                [
                    subject,
                    f"R{int(run):02d}",
                    f"{r.baseline:.4f}",
                    f"{r.motor_9:.4f}",
                    f"{r.motor_9 - r.baseline:+.4f}",
                ]
                for (subject, run), r in breakdown.iterrows()
            ],
        )
    )
    write(
        "These two examples were chosen after seeing the scores. Compare the signs within each person before interpreting the magnitude. Training sets overlap across folds, so the three changes are correlated."
    )
    write(f"""## What to investigate next

**Unusual observations.** Inspect {delta.idxmin()} and {delta.idxmax()} side by side. One useful follow-up is to inspect the per-hand errors and the decision scores near zero. The lowest cross-run Baseline AUC was {auc.baseline.min():.4f} for {auc.baseline.idxmin()}. Below-chance scores remain in the analysis. An extreme score alone cannot diagnose a recording problem.

**Interpretation.** The cross-run AUC gap was {"smaller" if gap["mean"] < 0 else "no smaller"} with nine electrodes. Of the {len(gap_tests)} gap contrasts for the two standalone regularization methods, {(gap_tests.p_holm < .05).sum()} had Holm-adjusted p below 0.05. Adding both regularizers to Motor 9 changed held-out AUC by {extra["mean"]:+.4f} (Holm p = {number(extra.p_holm)}). A higher score for one person need not translate into an average gain. {example}

**Hypotheses to test.** Fewer electrodes may reduce the number of nuisance spatial patterns that CSP can fit. The same reduction may discard useful signals in some people. No source localization, artifact attribution or causal mechanism was tested.

**Limitations.** This is offline decoding of three short recordings in one session. Validation concerns new trials or runs from the same person. It does not measure transfer to a new person, a new day or live use. The fixed technical rules omit some recordings. S001 was separated after development and the primary question was specified after observing S001. There was no external replication.

**Follow-up experiments.** Freeze any new protocol before evaluating it. Consider a matched LSQR control, separate nine-channel regularization variants, and nine-channel comparison sets outside the sensorimotor region. Compare these against a new session if available. If choosing parameters from data, nest tuning inside training folds. Investigate the 128 Hz and short-cue cases separately under an explicit sensitivity protocol.

[Participant scores](../participant_results.csv) · [Fold scores](../fold_results.csv) · [Held-out predictions](../predictions.csv) · [Training settings](../experiment_config.json) · [Analysis settings](../analysis_config.json)""")
    (reports / "results_summary.md").write_text("\n\n".join(out) + "\n")
    (reports / "figure_captions.md").write_text("\n\n".join(captions) + "\n")


if __name__ == "__main__":
    main(folder_arg())
