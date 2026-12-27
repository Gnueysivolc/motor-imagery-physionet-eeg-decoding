"""Independent numerical audit of the completed cohort, without model fitting."""

import json
import re

from study import COHORTS, CROSS, WITHIN, METRICS, folder_arg, load, wide
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import ttest_rel
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11)


def audit_scores(folder):
    people = load(folder, "all")
    predictions = pd.read_csv(folder / "predictions.csv")
    folds = pd.read_csv(folder / "fold_results.csv")
    ids = ["subject", "experiment", "method"]
    check(not predictions.duplicated(ids + ["trial_index"]).any(), "Duplicate test predictions")
    check(not folds.duplicated(ids + ["fold"]).any(), "Duplicate folds")
    check(set(predictions.subject) == set(people.subject) == set(folds.subject), "Subject mismatch")
    check(np.isfinite(predictions.decision_score).all(), "Invalid scores")
    check(
        (predictions.correct == (predictions.actual == predictions.predicted)).all(), "Incorrect label"
    )
    check(((predictions.decision_score > 0) == (predictions.predicted == "right")).all(), "Wrong sign")
    fields = ["run", "actual", "trial_in_run", "cue_seconds", "cue_duration_seconds"]
    groups = predictions.groupby(["subject", "trial_index"])
    check(
        (groups[fields].nunique() == 1).all().all() and (groups.size() == 10).all(), "Unmatched trials"
    )
    original = predictions.drop_duplicates(["subject", "trial_index"]).sort_values(
        ["subject", "trial_index"]
    )
    qc = pd.read_csv(folder / "quality_control.csv").set_index("subject")
    config = json.loads((folder / "experiment_config.json").read_text())
    check(set(qc.index) == set(config["subjects"]) and qc.index.is_unique, "Missing QC rows")
    splits = {}
    for subject, rows in original.groupby("subject"):
        check(len(rows) == qc.loc[subject, "n_trials"], "Trial count mismatch")
        for run, sub in rows.groupby("run"):
            for label in ["left", "right"]:
                close((sub.actual == label).sum(), qc.loc[subject, f"R{run:02}_{label}"])
        audit = json.loads((folder / "checkpoints" / f"{subject}.json").read_text())["audit"]
        check(audit["channels"] == config["channels"], "Channel mismatch")
        y = rows.actual.to_numpy()
        splitters = {
            WITHIN: StratifiedKFold(5, shuffle=True, random_state=42).split(rows, y),
            CROSS: LeaveOneGroupOut().split(rows, y, rows.run),
        }
        for method, cv in splitters.items():
            for i, (tr, te) in enumerate(cv, 1):
                saved = audit["splits"][method][i - 1]
                check(tr.tolist() == saved["train"] and te.tolist() == saved["test"], "Split mismatch")
                majority = "right" if (y[tr] == "right").mean() > 0.5 else "left"
                splits[subject, method, i] = (te, len(tr), np.mean(y[te] == majority))
    indexed = folds.set_index(ids + ["fold"])
    check(len(indexed) == len(splits) * 5, "Missing folds")
    for key, rows in predictions.groupby(ids + ["fold"]):
        subject, name, method, i = key
        fold = indexed.loc[key]
        te, size, majority = splits[subject, method, i]
        close(te, rows.trial_index)
        close([size, len(te), majority], [fold.n_train, fold.n_test, fold.majority_accuracy])
        if method == CROSS:
            check(set(rows.run) == {fold.held_out_run}, "Incorrect run")
        # AUC is the fraction of right-left pairs ranked correctly, with half credit for ties.
        right = rows.actual == "right"
        differences = rows.decision_score[right].values[:, None] - rows.decision_score[~right].values
        auc = (differences > 0).mean() + 0.5 * (differences == 0).mean()
        close(
            [auc, rows.correct.mean(), rows.correct.sum()],
            [fold.test_roc_auc, fold.test_accuracy, fold.correct],
        )
    group = folds.groupby(ids)
    summary = people.set_index(ids).sort_index()
    close(group.size(), summary.n_folds)
    close(group.majority_accuracy.mean(), summary.majority_accuracy)
    for metric in METRICS:
        for phase in ["train_", "test_"]:
            key = phase + metric
            close(group[key].mean(), summary[key])
            close(group[key].std(), summary[key + "_sd"])
        for frame in [summary, folds]:
            close(frame["train_" + metric] - frame["test_" + metric], frame[metric + "_gap"])
    if "S001" in set(people.subject):
        for model, method, acc, auc in [
            ("baseline", WITHIN, 23, 0.56),
            ("baseline", CROSS, 23, 0.5774),
            ("motor_9", CROSS, 33, 0.7619),
        ]:
            r = summary.loc[("S001", model, method)]
            close(r.test_accuracy, acc / 45)
            close(round(r.test_roc_auc, 4), auc)
    print(f"Matched {len(predictions)} predictions, {len(folds)} folds, {len(summary)} participant rows")


def audit_statistics(folder):
    tests = pd.read_csv(folder / "statistical_tests.csv")
    agg = pd.read_csv(folder / "aggregate_results.csv")
    for cohort in COHORTS:
        data = load(folder, cohort)
        n = data.subject.nunique()
        # Recompute intervals with direct index resampling instead of the weight matrix.
        draws = np.random.default_rng(42).integers(0, n, (10000, n))

        def check_stats(row, x):
            x = np.array(x)
            q1, median, q3 = np.percentile(x, [25, 50, 75])
            close(
                [row.n, row.mean, row.sd, row.median, row.iqr, row.minimum, row.maximum],
                [len(x), x.mean(), x.std(ddof=1), median, q3 - q1, x.min(), x.max()],
            )
            close([row.ci_low, row.ci_high], np.percentile(x[draws].mean(axis=1), [2.5, 97.5]))

        for row in agg[agg.cohort == cohort].itertuples():
            check_stats(row, wide(data, row.method, row.measure)[row.experiment])
        subset = tests[tests.cohort == cohort]
        check(len(subset) == 54, "Missing comparisons")
        for row in subset.itertuples():
            metric = row.metric
            scale = 100 if metric == "accuracy" else 1
            if row.family in ["interaction", "method"]:
                cr = wide(data, CROSS, "test_" + metric)
                ws = wide(data, WITHIN, "test_" + metric)
                a, b = cr[row.experiment], ws[row.experiment]
                if row.family == "interaction":
                    a, b = a - cr.baseline, b - ws.baseline
            else:
                col = metric + "_gap" if row.family == "gap" else "test_" + metric
                v = wide(data, row.method, col)
                a, b = v[row.experiment], v[row.reference]
            delta = scale * (a - b)
            check_stats(row, delta)
            close([row.t, row.p_raw], ttest_rel(a, b))
            close(row.dz, delta.mean() / delta.std())
            sign = np.sign(delta.round(11)) * (-1 if row.family == "gap" else 1)
            close(
                [row.improved_pct, row.unchanged_pct, row.worse_pct],
                [(sign == v).mean() * 100 for v in [1, 0, -1]],
            )
        for family, rows in subset.groupby("family"):
            if family == "primary":
                check(rows.p_holm.isna().all(), "Primary included in correction")
                continue
            prev = 0
            for i, row in enumerate(rows.sort_values("p_raw").itertuples()):
                prev = min(1, max(prev, row.p_raw * (len(rows) - i)))
                close(row.p_holm, prev)
    print(f"Matched {len(agg)} summaries and {len(tests)} paired comparisons, including bootstrap CIs")


def audit_exports(folder):
    import xml.etree.ElementTree as ET

    svgs = sorted((folder / "figures").glob("*/*.svg"))
    check(len(svgs) == 17, "Missing figures")
    for svg in svgs:
        ET.parse(svg)
        check(svg.with_suffix(".pdf").read_bytes().startswith(b"%PDF"), "Invalid PDF")
        for suffix, dpi in [(".png", 600), (".preview.png", 150)]:
            with Image.open(svg.with_suffix(suffix)) as im:
                check(abs(im.info["dpi"][0] - dpi) < 1, "Wrong DPI")
                im.verify()
    text = (folder / "reports/results_summary.md").read_text()
    links = re.findall(r"!\[.*?\]\((.*?)\)", text)
    check(
        len(set(links)) == len(svgs) and all((folder / "reports" / link).exists() for link in links),
        "Broken or missing embedded figure",
    )
    print("17 figure sets, 68 files and Markdown image links verified")


if __name__ == "__main__":
    root = folder_arg()
    audit_scores(root)
    audit_statistics(root)
    if (root / "reports/results_summary.md").exists():
        audit_exports(root)
