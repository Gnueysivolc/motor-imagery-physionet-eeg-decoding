"""Generate private review notes for this fixed exploratory study."""

from design import ANATOMY, COUNT, LAYOUTS, OUT
from study import CROSS, WITHIN, pd
from charts import LABEL
from report import table, number


def main():
    stats = pd.read_csv(OUT / "statistical_tests.csv")
    raw = pd.read_csv(OUT / "participant_means.csv")
    scores = raw[raw.cohort == "validation"]
    means = scores.groupby(["components", "method", "montage"])[
        [
            "test_accuracy",
            "train_accuracy",
            "accuracy_gap",
            "train_roc_auc",
            "test_roc_auc",
            "roc_auc_gap",
        ]
    ].mean()
    qc = pd.read_csv(OUT / "quality_control.csv")
    failed = qc[qc.status == "failed"]
    ranks = pd.read_csv(OUT / "random_comparison.csv")
    indiv = ranks[(ranks.metric == "roc_auc") & (ranks.method == CROSS) & (ranks.cohort == "validation")]
    pop = pd.read_csv(OUT / "population_ranks.csv").set_index(["method", "metric"])
    n = len(indiv)
    p = stats[stats.primary].iloc[0]
    random_auc = pop.loc[CROSS, "roc_auc"]
    post = means.loc[4, CROSS, "posterior_9"]
    full = means.loc[4, CROSS, "full_64"]
    motor = means.loc[4, CROSS, "motor_9"]
    random = means.loc[4, CROSS, "random_9"]
    count = means.loc[2, CROSS]
    reports = OUT / "reports"
    reports.mkdir(exist_ok=True)
    out = []
    add = out.append

    def contrast(components, method, measure, first, second):
        rows = stats[
            (stats.components == components)
            & (stats.method == method)
            & (stats.measure == measure)
            & (stats["first"] == first)
            & (stats.second == second)
        ]
        return rows.iloc[0]

    def figure(name, title, guide, observed, meaning, caution):
        add(f"""### {title}

![{title}](../figures/{name}.preview.png)

**Reading the figure.** {guide}

**Observed.** {observed}

**Interpretation.** {meaning}

**Still uncertain.** {caution}""")

    def score_table(components, names):
        rows = []
        for name in names:
            w = means.loc[components, WITHIN, name]
            x = means.loc[components, CROSS, name]
            rows.append(
                [
                    LABEL[name],
                    f"{w.test_accuracy:.2%}",
                    f"{w.test_roc_auc:.4f}",
                    f"{x.test_accuracy:.2%}",
                    f"{x.test_roc_auc:.4f}",
                    f"{x.train_roc_auc:.4f}",
                    f"{x.roc_auc_gap:.4f}",
                ]
            )
        add(
            table(
                [
                    "Montage",
                    "Within accuracy",
                    "Within AUC",
                    "Cross-run accuracy",
                    "Cross-run AUC",
                    "Cross-run train AUC",
                    "AUC gap",
                ],
                rows,
            )
        )

    def comparison_table(components, measure):
        rows = []
        for r in stats[
            (stats.components == components) & (stats.method == CROSS) & (stats.measure == measure)
        ].itertuples():
            rows.append(
                [
                    LABEL[r.first] + " − " + LABEL[r.second],
                    f"{r.mean:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]",
                    f"{r.median:+.4f}",
                    f"{r.sd:.4f}",
                    f"{r.improved_pct:.1f} / {r.unchanged_pct:.1f} / {r.worse_pct:.1f}",
                    f"{r.dz:.3f}",
                    f"{r.t:.2f}",
                    number(r.p_raw),
                    number(r.p_holm),
                ]
            )
        add(
            table(
                [
                    "First − second",
                    "Mean [95% CI]",
                    "Median",
                    "SD",
                    "Better / tied / worse (%)",
                    "d_z",
                    "t",
                    "p",
                    "Holm p",
                ],
                rows,
            )
        )

    add(f"""# Electrode placement and count in motor imagery EEG

**Personal review · exploratory analysis**

[Explore the participants offline](../dashboard/index.html) · [All paired tests](../statistical_tests.csv) · [Previous study](../../motor_study/reports/results_summary.md)

## What this experiment asks

Do nine sensors over the sensorimotor region outperform an equally sized set drawn uniformly from the 64 recorded electrodes? The earlier Motor 9 versus Full 64 comparison changed both location and dimensionality. The new primary contrast holds the electrode count and CSP feature count fixed. A separate comparison varies the number of electrodes.

These questions arose after looking at results from these same participants. The primary contrast sets the focus of this extension. It is **exploratory**, with no independent confirmation cohort.

### The main observation

Across {n} participants, four-component Motor 9 averaged **{motor.test_roc_auc:.4f}** cross-run ROC-AUC. The average of 100 Random 9 sets was **{random.test_roc_auc:.4f}**. The paired difference was **{p["mean"]:+.4f}** (95% bootstrap CI {p.ci_low:+.4f} to {p.ci_high:+.4f}). The two-sided paired test gave t({n - 1}) = {p.t:.3f}, p = {p.p_raw:.5f}, Cohen’s d_z = {p.dz:.3f}.

Motor 9 exceeded the random mean for {(indiv.difference > 0).sum()} participants and fell below it for {(indiv.difference < 0).sum()}. The group comparison favors this particular sensorimotor layout over an average random set. A new individual could experience a loss. The experiment does not establish an optimal montage or the neural origin of this difference.

## Recordings and eligibility

The runner checked all {len(qc)} local PhysioNet EEGMMIDB participant folders against the earlier recording hashes. It processed {sum(qc.status == "success")} participants and retained {int(qc.n_trials.sum()):,} trials. S001 was used during development and has a separate label in the data. Group statistics and figures use the remaining {n} participants ({int(qc.loc[qc.validation, "n_trials"].sum()):,} trials). Each contributed 45 trials.

The same {len(failed)} participants failed the original technical criteria. There were no exclusions for low performance. All required electrode names were present in the expected standardized order for every included participant. See [quality checks and run counts](../quality_control.csv).""")
    add(
        table(
            ["Participant", "Reason"], [(r.subject, r.error.split("/")[-1]) for r in failed.itertuples()]
        )
    )
    add("""### From recording to features

Runs 04, 08 and 12 contain imagined left and right fist movements. T0 was rest, T1 was left and T2 was right. Each continuous run was filtered independently at 8–30 Hz using the original MNE FIR settings. The original reference and 160 Hz sampling were retained. The epoch included 2.0 to 3.5 seconds after the cue, giving 241 samples per channel. No baseline subtraction, extra artifact rejection, ICA, rereferencing or resampling was applied.

Common spatial patterns (CSP) learn weighted combinations of electrode signals whose variances distinguish the two hand labels. The log powers of these combinations feed linear discriminant analysis (LDA). Both operations learn from training trials within a scikit-learn pipeline. CSP used no covariance regularization or trace normalization. LDA used the SVD solver without shrinkage. No settings were tuned.

### Two comparisons with different numbers of features

- **Anatomy, four CSP components.** Motor 9, Posterior 9, each of the 100 Random 9 sets and Full 64. The location question is most directly addressed by the equal-count comparisons.
- **Electrode count, two CSP components.** Motor 3, Motor 9, Motor 15, Motor 21 and Full 64. A three-channel input cannot give four independent spatial components. Using two components throughout this comparison keeps the LDA input dimension fixed.

Motor 9 and Full 64 appear twice. Read them within their own component setting. A difference across these tables changes the feature count.""")
    add(
        table(
            ["Montage", "Channels in model order"],
            [
                (
                    LABEL[name],
                    ", ".join(LAYOUTS[name]) if name != "full_64" else "All 64 in acquisition order",
                )
                for name in COUNT + ["posterior_9"]
            ],
        )
    )
    add(
        """The 100 random sets were generated once with NumPy’s default generator and seed 42. Each draw sampled nine unique channels without replacement. Repeated sets were rejected regardless of order. Sensorimotor channels remained eligible. Every person and both validation methods used the same sets. The comparator is the person’s average **score** across those sets. There was no vote across classifiers and no selection of the best random layout. [Exact random sets](../random_montages.csv) · [Complete configuration](../experiment_config.json)"""
    )
    figure(
        "01_montages",
        "Figure 1 · Electrode positions",
        "Look down on the head with the nose at the top. Horizontal position runs left to right and vertical position runs front to back. Each dot is a template sensor. Colored dots are selected.",
        "The motor subsets grow from 3 to 9, 15 and 21 channels. Posterior 9 includes parieto-occipital and occipital locations. Panel F shows the first random draw, chosen by its index.",
        "Motor 9 and Random 9 have the same number of inputs. A performance contrast between them can therefore reflect which sensors were selected.",
        "Scalp positions are MNE template coordinates. They do not localize sources. Posterior electrodes could contain visual cue information, so Posterior 9 is an anatomical comparison with potentially useful signal.",
    )

    add("""## Validation and statistical methods

**Within-session validation** used five shuffled stratified folds with seed 42, 36 training trials and nine test trials. Trials from the same run can occur on both sides. **Cross-run validation** used leave-one-run-out splits, 30 training trials from two runs and 15 test trials from the third. Each trial appeared once in testing per configuration and method. The fixed offline filter uses continuous samples from each run before epoching. Within-session splits therefore share a recording context. No test labels or test epochs entered CSP or LDA fitting. Trial identities, labels and split indices matched the previous study. Models were separate for each person.

Accuracy counts correct hand decisions. AUC measures ranking. Within a fold it is the probability that a random right-hand trial scores above a random left-hand trial, with half credit for ties. AUC and accuracy were averaged over folds within each person. For Random 9, the next step was to average the 100 montage scores within that person. Each person then contributed one paired difference.

- The primary outcome was Motor 9 minus mean Random 9 cross-run AUC with four components. The two-sided paired t-test asks whether the mean difference is zero. It assumes independent participants and an approximately normal sampling distribution of the mean difference. Scores for a participant can be dependent across models. Cohen’s d_z divides the paired mean difference by its sample SD.
- We used 10,000 participant bootstrap draws with replacement, seed 42, and the 2.5th and 97.5th percentiles of the mean. CIs for Random 9 are **conditional on these 100 sampled montages**. A sensitivity calculation independently resampled participants and montage columns. Within each replicate all resampled participants shared the same column draw. This preserves the crossed design.
- The main exploratory contrast has one unadjusted p-value. All 55 secondary tests share one Holm correction across outcomes, gaps, methods and component settings. The 95% intervals are pointwise. A pointwise interval and a multiplicity-adjusted decision can differ.
- Score differences favor the first named set when positive. The generalization gap is training minus test. A smaller gap counts as an improvement in the gap tables. Differences below 10⁻¹² in magnitude count as numerical ties. Accuracy changes use percentage points (pp).
- The [full statistical table](../statistical_tests.csv) reports the mean, median, SD, bootstrap intervals, t statistic, sample size, effect size, p-values and paired directions. The [population summaries](../population_results.csv) give between-person variability, ranges and quartiles. Neither folds nor montage draws count as participants.

## Electrode count with two CSP components""")
    score_table(2, COUNT)
    figure(
        "02_count_performance",
        "Figure 2 · Electrode count and test scores",
        "The horizontal axis is the actual number of sensors, with a larger distance from 21 to 64. The vertical axes show accuracy or AUC. Dots are people, and connected means have 95% intervals. Dashes mark chance.",
        "From 3 to 64 channels, cross-run AUC means were "
        + ", ".join(f"{count.loc[k, 'test_roc_auc']:.4f}" for k in COUNT)
        + f". Motor 3 averaged {count.loc['motor_3', 'test_accuracy']:.2%} accuracy and Full 64 averaged {count.loc['full_64', 'test_accuracy']:.2%}.",
        "The three-channel model retained substantial observed performance. Increasing sensor count did not yield a monotonic increase in test scores.",
        "Each step changes locations as well as count. No equivalence or non-inferiority margin was specified. Similar means cannot establish that dropping sensors is harmless.",
    )
    add("### Paired cross-run AUC changes with two components")
    comparison_table(2, "test_roc_auc")
    add("## Anatomical comparisons with four CSP components")
    score_table(4, ANATOMY)
    a = contrast(4, CROSS, "test_accuracy", "motor_9", "random_9")
    w = contrast(4, WITHIN, "test_roc_auc", "motor_9", "random_9")
    figure(
        "03_motor_vs_random",
        "Figure 3 · Motor 9 against each person’s random mean",
        "Each point pairs one person’s mean Random 9 score horizontally with Motor 9 vertically. Blue points above the diagonal favor Motor 9. Orange triangles below it favor Random 9. Panel D is the primary contrast.",
        f"Cross-run AUC increased for {p.improved_pct:.1f}% and decreased for {p.worse_pct:.1f}%. The median change was {p['median']:+.4f} and the SD was {p.sd:.4f}. Accuracy changed by {a['mean']:+.2f} pp (Holm p = {number(a.p_holm)}). Within-session AUC changed by {w['mean']:+.4f} (Holm p = {number(w.p_holm)}).",
        f"The primary mean change was positive. Resampling both subjects and montage sets gave a similar interval, {p.crossed_low:+.4f} to {p.crossed_high:+.4f}. The difference is unlikely to hinge entirely on this particular random draw.",
        "These intervals describe a population mean. They cannot tell us in advance which person will benefit. The repeated use of the same cohort limits confirmation.",
    )
    figure(
        "04_random_population",
        "Figure 4 · Where Motor 9 ranks among random population means",
        "Each histogram counts montages. The horizontal coordinate is one fixed montage’s average test AUC across all validation participants. Each panel has 100 such observations. Lines show the three fixed montages.",
        f"Cross-run random means ranged from {random_auc.random_min:.6f} to {random_auc.random_max:.6f}. Motor 9 averaged {motor.test_roc_auc:.6f}, exceeding {random_auc.strict_win_pct:.0f} of the 100 sampled population means. Its lead over the highest was only {motor.test_roc_auc - random_auc.random_max:.6f}. The within-session percentile rank was {pop.loc[(WITHIN, 'roc_auc'), 'percentile']:.1f}.",
        "A layout can rank first on the group average yet lose to the random mean in many individuals. These are different comparisons.",
        "This empirical rank concerns the sampled sets. It is neither a hypothesis-test p-value nor evidence that Motor 9 beats every possible nine-electrode set. The highest random score is shown for context only.",
    )
    back = contrast(4, CROSS, "test_roc_auc", "motor_9", "posterior_9")
    baseline = contrast(4, CROSS, "test_roc_auc", "motor_9", "full_64")
    figure(
        "05_anatomy",
        "Figure 5 · Participant distributions by location",
        "Each horizontal category is a layout. The vertical axis shows a test score. Violin widths show score density. Dots are participants, boxes show quartiles and median, and mean diamonds have 95% intervals.",
        f"Posterior 9 averaged {post.test_roc_auc:.4f} cross-run AUC. Motor 9 minus Posterior 9 was {back['mean']:+.4f} [{back.ci_low:+.4f}, {back.ci_high:+.4f}], Holm p = {number(back.p_holm)}. Motor 9 minus Full 64 was {baseline['mean']:+.4f} [{baseline.ci_low:+.4f}, {baseline.ci_high:+.4f}].",
        "Motor 9 had a higher point estimate than Posterior 9. The paired evidence does not clearly distinguish these layouts or establish an advantage over Full 64.",
        "Averaging 100 random scores can narrow their distribution. A single random set may vary considerably. Posterior signals could reflect visual processing, shared sources or artifacts.",
    )
    add("### Paired cross-run AUC changes with four components")
    comparison_table(4, "test_roc_auc")
    add("## Training and test gaps")
    for metric, unit, scale in [("accuracy", "pp", 100), ("roc_auc", "AUC units", 1)]:
        small, large = count.loc["motor_3"], count.loc["full_64"]
        key = metric + "_gap"
        train = "train_" + metric
        figure(
            "06_gap_" + metric,
            "Figure 6 · "
            + ("Accuracy" if metric == "accuracy" else "ROC-AUC")
            + " and the training–test gap",
            "Horizontal position gives the channel count for the two-component models. A and C show mean training and test scores. B and D show their difference. Each interval is a participant bootstrap CI.",
            f"The cross-run gap rose from {small[key] * scale:.4g} to {large[key] * scale:.4g} {unit} between Motor 3 and Full 64. Training changed by {(large[train] - small[train]) * scale:+.4g} {unit} and testing by {(large['test_' + metric] - small['test_' + metric]) * scale:+.4g} {unit}.",
            "The larger model fitted training trials more closely. Its much smaller change in held-out performance is consistent with overfitting.",
            "A narrower gap can also result from underfitting. Differences in coverage and run-to-run variation could contribute.",
        )
    gap = contrast(4, CROSS, "roc_auc_gap", "motor_9", "random_9")
    add(f"""### Does placement also explain the smaller gap?

With four components, cross-run AUC gaps were {motor.roc_auc_gap:.4f} for Motor 9, {random.roc_auc_gap:.4f} for Random 9 and {full.roc_auc_gap:.4f} for Full 64. Motor 9 minus Random 9 was {gap["mean"]:+.4f} [{gap.ci_low:+.4f}, {gap.ci_high:+.4f}], Holm p = {number(gap.p_holm)}. Both nine-channel approaches had smaller observed gaps than Full 64. This pattern is compatible with an input-dimension contribution to the gap. It does not quantify the separate causal contribution of channel count.

**Two-component cross-run AUC gaps**""")
    comparison_table(2, "roc_auc_gap")
    add("**Four-component cross-run AUC gaps**")
    comparison_table(4, "roc_auc_gap")
    add("## Individual variability and statistical findings")
    pct = indiv.percentile
    figure(
        "07_individual_ranks",
        "Figure 7 · Individual cross-run AUC percentile ranks",
        "A counts people by rank. B and C list all participants in descending order. The horizontal axis is 100 times the fraction of random sets beaten, with half credit for ties. A strict win gives zero credit to ties. The dashed line marks 50.",
        f"Median rank was {pct.median():.1f}. {(pct > 75).sum()} people ({(pct > 75).mean():.1%}) were strictly above 75 and {(pct > 90).sum()} ({(pct > 90).mean():.1%}) above 90. {(pct < 25).sum()} were below 25. Across people, Motor 9 strictly beat an average of {indiv.strict_win_pct.mean():.1f}% of random sets.",
        "A person can beat their mean random score without exceeding most of the random sets. The mean, strict win rate and percentile answer different questions.",
        "Ranks use one session and 100 draws. The data cannot identify stable responders. Extreme cases are selected retrospectively.",
    )
    extremes = pd.concat([indiv.nlargest(2, "difference"), indiv.nsmallest(2, "difference")])
    add(
        table(
            ["Example", "Motor 9", "Random mean", "Random SD", "Difference", "Percentile"],
            [
                (
                    r.subject,
                    f"{r.motor_9:.4f}",
                    f"{r.random_mean:.4f}",
                    f"{r.random_sd:.4f}",
                    f"{r.difference:+.4f}",
                    f"{r.percentile:.1f}",
                )
                for r in extremes.itertuples()
            ],
        )
    )
    add(
        "Inspect these people in the dashboard. [All per-person random summaries](../random_comparison.csv) include accuracy and AUC under both methods. [Individual random layouts](../random_montage_performance.csv) retain every performance estimate."
    )
    figure(
        "08_forest",
        "Figure 8 · Paired score differences",
        "Rows specify first minus second. Blue circles represent cross-run differences and grey squares represent within-session differences. Lines are pointwise 95% intervals. Left panels use AUC, right panels use pp. Top panels use four components, bottom panels use two.",
        f"The starred exploratory primary difference was {p['mean']:+.4f} AUC. Of the secondary test-score comparisons, {(stats.measure.str.startswith('test_') & (stats.p_holm < 0.05)).sum()} had Holm p below 0.05. These were the other Motor 9 versus Random 9 score comparisons.",
        "The clearest score differences were between the specified sensorimotor set and the average random selection. The direction was consistent across the two validation methods.",
        "The two methods reuse the same people and recordings. They do not provide independent replications. Intervals crossing zero do not demonstrate equivalence.",
    )
    add("""## What remains unresolved

**Possible physiology.** One explanation is that the selected central channels capture useful sensorimotor rhythms more consistently than a typical random set. This analysis did not measure event-related desynchronization directly. Spatial correlation, reference effects, cue responses and unremoved artifacts could also contribute. The comparison does not establish a cortical mechanism.

**What the design separates.** The nine-versus-nine contrast holds input count and CSP feature count fixed. It provides evidence about this chosen set relative to uniform draws, which can include motor sites. The count series changes both count and spatial extent. Full 64 also introduces nonmotor locations. There is no randomized factorial decomposition of location and input count.

**Open questions.** Would individual rankings persist across days? How stable are they to new recordings or new people? Could information captured at posterior sites reflect visual cues? What performance loss, if any, would be acceptable for a smaller device? This study did not define an acceptable loss or test non-inferiority.

**Scope.** These are within-person, offline results for three runs, with only 15 trials per held-out run. They do not establish clinical benefit, online control, practical usability or cross-subject generalization. The earlier results motivated the design, and this review leaves the final project interpretation open.

[Participant scores](../participant_results.csv) · [Fold scores and fit times](../fold_results.csv) · [Training log](../processing.log) · [Analysis settings](../analysis_config.json)""")
    (reports / "final_experiment_results.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
