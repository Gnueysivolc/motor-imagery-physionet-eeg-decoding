"""Rebuild descriptive statistics and paired tests from participant results."""

from study import (
    COHORTS,
    CROSS,
    WITHIN,
    METHODS,
    METRICS,
    NAMES,
    bootstrap_weights,
    folder_arg,
    interval,
    load,
    wide,
)
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp


def holm(p):
    """Adjust a single prespecified family, keeping original row order."""
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(1, adjusted[np.argsort(order)])


def describe(values, weights):
    values = np.asarray(values)
    low, high = interval(values, weights)
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    return dict(
        n=len(values),
        mean=values.mean(),
        sd=values.std(ddof=1),
        median=median,
        q1=q1,
        q3=q3,
        iqr=q3 - q1,
        minimum=min(values),
        maximum=max(values),
        ci_low=low,
        ci_high=high,
    )


def paired(delta, weights, gap=False):
    delta = np.asarray(delta).copy()
    delta[np.abs(delta) < 1e-12] = 0  # Only numerical roundoff counts as a tie.
    stats = describe(delta, weights)
    t, p, dz = np.nan, np.nan, np.nan
    if stats["sd"] > 0:
        t, p = ttest_1samp(delta, 0)
        dz = stats["mean"] / stats["sd"]
    elif not np.any(delta):
        t, p = 0, 1
    benefit = -delta if gap else delta
    return dict(
        **stats,
        t=t,
        p_raw=p,
        dz=dz,
        improved_pct=100 * np.mean(benefit > 0),
        unchanged_pct=100 * np.mean(benefit == 0),
        worse_pct=100 * np.mean(benefit < 0),
    )


def analyse(data, cohort):
    n = data.subject.nunique()
    if n < 2:
        raise ValueError("Paired group analysis requires at least two participants per cohort")
    weights = bootstrap_weights(n)
    aggregates, tests = [], []
    for method in METHODS:
        for measure in [
            "train_accuracy",
            "test_accuracy",
            "train_roc_auc",
            "test_roc_auc",
            "accuracy_gap",
            "roc_auc_gap",
            "majority_accuracy",
        ]:
            matrix = wide(data, method, measure)
            for name in NAMES:
                aggregates.append(
                    dict(
                        cohort=cohort,
                        method=method,
                        experiment=name,
                        measure=measure,
                        **describe(matrix[name], weights),
                    )
                )

    for metric in METRICS:
        scale = 100 if metric == "accuracy" else 1
        unit = "percentage points" if scale == 100 else "ROC-AUC"

        def compare(family, method, name, reference, delta):
            result = paired(scale * delta, weights, gap=family == "gap")
            tests.append(
                dict(
                    cohort=cohort,
                    family=family,
                    method=method,
                    experiment=name,
                    reference=reference,
                    metric=metric,
                    unit=unit,
                    **result,
                )
            )

        scores = {m: wide(data, m, "test_" + metric) for m in METHODS}
        for method, score in scores.items():
            gaps = wide(data, method, metric + "_gap")
            for name in NAMES[1:]:
                primary = (cohort, method, metric, name) == ("validation", CROSS, "roc_auc", "motor_9")
                compare(
                    "primary" if primary else "score",
                    method,
                    name,
                    "baseline",
                    score[name] - score.baseline,
                )
                compare("gap", method, name, "baseline", gaps[name] - gaps.baseline)
            compare("additional", method, "combined", "motor_9", score.combined - score.motor_9)

        # A paired difference of differences tests whether the model contrast changes by method.
        change = scores[CROSS] - scores[WITHIN]
        for name in NAMES:
            compare("method", "cross_minus_within", name, WITHIN, change[name])
        for name in NAMES[1:]:
            compare(
                "interaction", "cross_minus_within", name, "baseline", change[name] - change.baseline
            )

    tests = pd.DataFrame(tests)
    tests["p_holm"] = np.nan
    for family, rows in tests.groupby("family"):
        if family != "primary":
            tests.loc[rows.index, "p_holm"] = holm(rows.p_raw.fillna(1))
    return pd.DataFrame(aggregates), tests


def main(folder):
    aggregates, tests = zip(*(analyse(load(folder, c), c) for c in COHORTS))
    pd.concat(aggregates).to_csv(folder / "aggregate_results.csv", index=False)
    results = pd.concat(tests)
    results.to_csv(folder / "statistical_tests.csv", index=False)
    info = dict(
        python=platform.python_version(),
        bootstrap_iterations=10000,
        seed=42,
        test="two-sided paired t",
        effect="Cohen dz",
        correction="Holm per cohort and family",
        packages={
            k: version(k) for k in ["numpy", "pandas", "scipy", "matplotlib", "seaborn", "plotly", "mne"]
        },
    )
    (folder / "analysis_config.json").write_text(json.dumps(info, indent=2))
    print(results[results.family == "primary"].T)


if __name__ == "__main__":
    main(folder_arg())
