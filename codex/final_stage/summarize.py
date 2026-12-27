"""Reduce folds and shared montages to paired, participant-level measurements."""

from design import ANATOMY, COUNT, OUT, RANDOM, SEED
from study import CROSS, METHODS, METRICS, bootstrap_weights
from analysis import describe, holm, paired
import json
from importlib.metadata import version

import numpy as np
import pandas as pd

MEASURES = [
    "train_accuracy",
    "test_accuracy",
    "accuracy_gap",
    "train_roc_auc",
    "test_roc_auc",
    "roc_auc_gap",
]
CONTRASTS = {
    4: [("motor_9", name) for name in ["random_9", "posterior_9", "full_64"]],
    2: [
        ("motor_3", "motor_9"),
        ("motor_15", "motor_9"),
        ("motor_21", "motor_9"),
        ("motor_9", "full_64"),
    ],
}


def rank(values, reference):
    """Use the empirical midrank. The strict win rate omits ties from the numerator."""
    diff = np.asarray(reference)[..., None] - np.asarray(values)
    wins = 100 * (diff > 1e-12).mean(axis=-1)
    tied = 100 * (abs(diff) <= 1e-12).mean(axis=-1)
    return wins, tied, wins + tied / 2


def crossed_interval(motor, random, weights):
    # Use the same resampled montage columns across all people in each draw.
    # The participant indices (seed 42) and montage stream (a child of 42) are independent.
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(1)[0])
    montage_ids = rng.integers(0, len(RANDOM), (len(weights), len(RANDOM)))
    means = weights @ np.asarray(random)
    random_draws = np.take_along_axis(means, montage_ids, axis=1).mean(axis=1)
    return np.quantile(weights @ np.asarray(motor) - random_draws, [0.025, 0.975])


def build_tables():
    rows = pd.read_csv(OUT / "participant_results.csv")
    qc = pd.read_csv(OUT / "quality_control.csv")
    expected = set(qc.loc[qc.status == "success", "subject"])
    if set(rows.subject) != expected or rows.duplicated(["subject", "method", "experiment"]).any():
        raise ValueError("Unexpected or duplicate subjects or experiments")
    if not (rows.groupby(["subject", "method"]).size() == 108).all() or len(rows) != len(expected) * 216:
        raise ValueError("Missing configurations")
    keys = ["subject", "method", "components", "montage"]
    controls = rows[rows.montage.isin(RANDOM)][keys + MEASURES]
    controls.to_csv(OUT / "random_montage_performance.csv", index=False)
    # A participant contributes one random-control score regardless of montage count.
    mean = controls.groupby(["subject", "method", "components"], as_index=False)[MEASURES].mean()
    mean["montage"] = "random_9"
    named = rows[~rows.montage.isin(RANDOM)][keys + MEASURES]
    scores = pd.concat([named, mean], ignore_index=True).sort_values(keys)
    scores["cohort"] = np.where(scores.subject == "S001", "development", "validation")
    scores.to_csv(OUT / "participant_means.csv", index=False)
    return scores, controls


def main():
    scores, controls = build_tables()
    valid = scores[scores.cohort == "validation"]
    weights = bootstrap_weights(valid.subject.nunique())
    aggregates, tests, individual, population, ranks = [], [], [], [], []
    for method in METHODS:
        for components, names in [(4, ANATOMY), (2, COUNT)]:
            subset = valid[(valid.method == method) & (valid.components == components)]
            for measure in MEASURES:
                matrix = subset.pivot(index="subject", columns="montage", values=measure)[
                    names
                ].sort_index()
                if not np.isfinite(matrix).all().all():
                    raise ValueError("Incomplete pairing")
                for name in names:
                    aggregates.append(
                        dict(
                            components=components,
                            method=method,
                            montage=name,
                            measure=measure,
                            **describe(matrix[name], weights),
                        )
                    )
                if measure.startswith("train_"):
                    continue
                scale = 100 if "accuracy" in measure else 1
                for a, b in CONTRASTS[components]:
                    primary = (components, method, measure, a, b) == (
                        4,
                        CROSS,
                        "test_roc_auc",
                        "motor_9",
                        "random_9",
                    )
                    delta = (matrix[a] - matrix[b]) * scale
                    result = paired(delta, weights, gap=measure.endswith("_gap"))
                    row = dict(
                        components=components,
                        method=method,
                        measure=measure,
                        first=a,
                        second=b,
                        primary=primary,
                        unit="percentage points" if scale == 100 else "ROC-AUC",
                        **result,
                    )
                    if b == "random_9":
                        controls_m = controls[controls.method == method].pivot(
                            index="subject", columns="montage", values=measure
                        )
                        samples = controls_m.loc[matrix.index, RANDOM]
                        row["crossed_low"], row["crossed_high"] = crossed_interval(
                            matrix[a] * scale, samples * scale, weights
                        )
                    tests.append(row)

        for metric in METRICS:
            measure = "test_" + metric
            sets = controls[controls.method == method].pivot(
                index="subject", columns="montage", values=measure
            )[RANDOM]
            named = scores[(scores.components == 4) & (scores.method == method)].pivot(
                index="subject", columns="montage", values=measure
            )
            motor = named.motor_9.loc[sets.index]
            win, tie, percentile = rank(sets, motor)
            indiv = pd.DataFrame(
                dict(
                    subject=sets.index,
                    method=method,
                    metric=metric,
                    cohort=np.where(sets.index == "S001", "development", "validation"),
                    motor_9=motor,
                    random_mean=sets.mean(axis=1),
                    random_median=sets.median(axis=1),
                    random_sd=sets.std(axis=1),
                    difference=motor - sets.mean(axis=1),
                    strict_win_pct=win,
                    tied_pct=tie,
                    percentile=percentile,
                )
            )
            individual.append(indiv)
            # Each column now contributes one mean across the same validation participants.
            means = sets.drop("S001").mean(axis=0)
            motor_mean = motor.drop("S001").mean()
            wins, ties, pct = rank(means, motor_mean)
            population.extend(
                dict(method=method, metric=metric, montage=name, mean=value, n=valid.subject.nunique())
                for name, value in means.items()
            )
            ranks.append(
                dict(
                    method=method,
                    metric=metric,
                    motor_9=motor_mean,
                    random_mean=means.mean(),
                    random_min=means.min(),
                    random_max=means.max(),
                    random_sd=means.std(),
                    strict_win_pct=wins,
                    tied_pct=ties,
                    percentile=pct,
                )
            )
    tests = pd.DataFrame(tests)
    secondary = ~tests.primary
    tests.loc[secondary, "p_holm"] = holm(tests.loc[secondary, "p_raw"])
    tests.to_csv(OUT / "statistical_tests.csv", index=False)
    pd.DataFrame(aggregates).to_csv(OUT / "population_results.csv", index=False)
    pd.concat(individual).to_csv(OUT / "random_comparison.csv", index=False)
    pd.DataFrame(population).to_csv(OUT / "random_population_means.csv", index=False)
    pd.DataFrame(ranks).to_csv(OUT / "population_ranks.csv", index=False)
    settings = dict(
        seed=SEED,
        bootstrap_draws=10000,
        development="S001",
        test="Two-sided paired t, Cohen dz",
        adjustment="Holm across all 55 secondary tests",
        rank="100 * (strict wins + 0.5 * ties) / 100, tolerance 1e-12",
        crossed="Resample participant rows and shared random montage columns independently",
        packages={
            name: version(name)
            for name in ["numpy", "pandas", "scipy", "seaborn", "matplotlib", "plotly", "mne", "pillow"]
        },
    )
    (OUT / "analysis_config.json").write_text(json.dumps(settings, indent=2))
    print(tests[tests.primary].T)


if __name__ == "__main__":
    main()
