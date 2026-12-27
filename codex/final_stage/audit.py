"""Independent checks of the registered montages, model fits, rows and statistics."""

import json
from unittest.mock import patch

from design import OUT, OLD, LAYOUTS, ELECTRODES, RANDOM, sample_montages, configurations
from run import fingerprint
from study import WITHIN, CROSS, METHODS, METRICS
from verify import check, close
from preprocessing import load_trials, recording_paths, select_channels
from config import DATA_ROOT
from classification import make_splits, evaluate, CSP, LinearDiscriminantAnalysis
from scipy.stats import ttest_rel
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
import pandas as pd
import numpy as np
import mne

KEY = ["subject", "components", "montage", "method"]
MEASURES = [
    "train_accuracy",
    "test_accuracy",
    "train_roc_auc",
    "test_roc_auc",
    "accuracy_gap",
    "roc_auc_gap",
]


def design_check():
    cfg = json.loads((OUT / "experiment_config.json").read_text())
    key = cfg.pop("protocol_sha256")
    check(fingerprint(cfg) == key, "Protocol hash mismatch")
    sets = sample_montages()
    csv = pd.read_csv(OUT / "random_montages.csv").set_index("montage")
    check(sets == cfg["random_sets"] == {n: list(csv.loc[n]) for n in RANDOM}, "Cannot reproduce draws")
    check(len({frozenset(v) for v in sets.values()}) == 100, "Duplicate sets")
    check(
        all(len(set(v)) == 9 and set(v) <= set(ELECTRODES) for v in sets.values()),
        "Unknown/duplicate sensor",
    )
    for size, cols in [(9, "3 z 4"), (15, "3 1 z 2 4"), (21, "5 3 1 z 2 4 6")]:
        check(
            LAYOUTS[f"motor_{size}"] == [r + c for r in ("FC", "C", "CP") for c in cols.split()],
            "Motor set",
        )
    check(
        LAYOUTS["motor_3"] == "C3 Cz C4".split() and LAYOUTS["posterior_9"] == ELECTRODES[-9:],
        "Incorrect subset",
    )
    check(
        cfg["experiments"] == configurations(sets) and len(cfg["experiments"]) == 108, "Design mismatch"
    )
    for name, model in cfg["experiments"].items():
        check(cfg["config_hashes"][name] == fingerprint(model), "Configuration hash")
        check(
            model["n_components"] == int(name[3])
            and model["reg"] is None
            and model["lda_solver"] == "svd"
            and model["shrinkage"] is None,
            "Wrong model",
        )
    print("Recreated 100 shared samples and checked all 108 configurations")


def fit_check():
    # Repeat two planned S001 montages with instrumentation at both fit boundaries.
    with mne.use_log_level("WARNING"):
        trials = load_trials(recording_paths(DATA_ROOT, "S001"), 8.0, 30.0, 2.0, 3.5)
        for code in ["csp2_motor_3", "csp4_motor_9"]:
            cfg = json.loads((OUT / "experiment_config.json").read_text())["experiments"][code]
            X = select_channels(trials, cfg)
            for method, splits in make_splits(trials).items():
                csp_fit, lda_fit = CSP.fit, LinearDiscriminantAnalysis.fit
                features = []
                seen = []

                def watch_csp(self, x, y, **kwargs):
                    train, test = splits[len(features)]
                    close(x, X[train])
                    close(y, trials.y[train])
                    model = csp_fit(self, x, y, **kwargs)
                    features.append(model.transform(X[train]))
                    return model

                def watch_lda(self, x, y, **kwargs):
                    i = len(seen)
                    close(x, features[i])
                    close(y, trials.y[splits[i][0]])
                    seen.append(i)
                    return lda_fit(self, x, y, **kwargs)

                with (
                    patch.object(CSP, "fit", watch_csp),
                    patch.object(LinearDiscriminantAnalysis, "fit", watch_lda),
                ):
                    evaluate(X, trials, cfg, splits, "S001", code, method)
                check(len(features) == len(seen) == len(splits), "Missing fit calls")
    print("Traced training-only CSP and LDA inputs for 16 S001 folds")


def score_check():
    qc = pd.read_csv(OUT / "quality_control.csv")
    previous = pd.read_csv(OLD / "quality_control.csv")
    pd.testing.assert_frame_equal(qc.drop(columns="seconds"), previous.drop(columns="seconds"))
    people = pd.read_csv(OUT / "participant_results.csv")
    folds = pd.read_csv(OUT / "fold_results.csv")
    check(len(people) == 22680 and len(folds) == 90720, "Incomplete evaluation")
    check(not people.duplicated(KEY).any() and not folds.duplicated(KEY + ["fold"]).any(), "Duplicates")
    check((folds.fit_seconds > 0).all(), "Missing timing")
    # Predictions are exported in participant order, with 108 models × 2 methods × 45 trials.
    seen = set()
    blocks = pd.read_csv(OUT / "predictions.csv.gz", chunksize=9720, float_precision="round_trip")
    for p in blocks:
        s = p.subject.iloc[0]
        check(
            p.subject.nunique() == 1 and s not in seen and len(p) == 9720, "Bad participant boundaries"
        )
        seen.add(s)
        check((p.correct == (p.actual == p.predicted)).all(), "Bad prediction flag")
        check(((p.decision_score > 0) == (p.predicted == "right")).all(), "Bad decision sign")
        base = p.drop_duplicates("trial_index").sort_values("trial_index")
        check(len(base) == 45 and not p.duplicated(KEY + ["trial_index"]).any(), "Duplicate trials")
        for col in ["actual", "run", "trial_in_run", "cue_seconds", "cue_duration_seconds"]:
            check((p[col].to_numpy() == base[col].to_numpy()[p.trial_index]).all(), "Trial mismatch")
        for m, cv in [
            (WITHIN, StratifiedKFold(5, shuffle=True, random_state=42).split(base, base.actual)),
            (CROSS, LeaveOneGroupOut().split(base, base.actual, base.run)),
        ]:
            for i, (tr, te) in enumerate(cv, 1):
                held = p[(p.method == m) & (p.fold == i)]
                close(held.trial_index, np.tile(te, 108))
                if m == CROSS:
                    check(set(base.run.iloc[tr]).isdisjoint(held.run), "Run leakage")
        # Average decision ranks give tie-aware binary AUC independently of sklearn.
        idx = ["experiment", "method", "fold"]
        groups = p.groupby(idx)
        rank = groups.decision_score.rank()
        p["right"] = p.actual == "right"
        p["positive_rank"] = rank * p.right
        pos = groups.right.sum()
        auc = (groups.positive_rank.sum() - pos * (pos + 1) / 2) / (pos * (groups.size() - pos))
        f = folds[folds.subject == s].set_index(idx).sort_index()
        close(auc, f.test_roc_auc)
        close(groups.correct.mean(), f.test_accuracy)
        close(groups.size(), f.n_test)
    check(seen == set(qc[qc.status == "success"].subject), "Wrong participant list")
    grouped = folds.groupby(KEY)[MEASURES].mean()
    close(grouped, people.set_index(KEY).sort_index()[MEASURES])
    for k in METRICS:
        close(folds["train_" + k] - folds["test_" + k], folds[k + "_gap"])
    original = pd.read_csv(OLD / "fold_results.csv")
    for new, old in [("csp4_motor_9", "motor_9"), ("csp4_full_64", "baseline")]:
        index = ["subject", "method", "fold"]
        a = folds[folds.experiment == new].set_index(index).sort_index()
        b = original[original.experiment == old].set_index(index).sort_index()
        close(a[MEASURES], b[MEASURES])
    print("All 1,020,600 held-out trials, 90,720 folds and 22,680 participant rows matched")
    print("Reproduced all 1,680 four-component Baseline and Motor 9 fold score rows")


def stats_check():
    scores = pd.read_csv(OUT / "participant_means.csv")
    raw = pd.read_csv(OUT / "participant_results.csv")
    controls = raw[raw.montage.isin(RANDOM)]
    close(controls[MEASURES], pd.read_csv(OUT / "random_montage_performance.csv")[MEASURES])
    fixed = scores[scores.montage != "random_9"].set_index(KEY).sort_index()
    close(fixed[MEASURES], raw[~raw.montage.isin(RANDOM)].set_index(KEY).sort_index()[MEASURES])
    close(
        controls.groupby(["subject", "method"])[MEASURES].mean(),
        scores[scores.montage == "random_9"].sort_values(["subject", "method"])[MEASURES],
    )
    comparisons = pd.read_csv(OUT / "random_comparison.csv")
    population = pd.read_csv(OUT / "random_population_means.csv")
    ranks = pd.read_csv(OUT / "population_ranks.csv")
    for m in METHODS:
        for k in METRICS:
            key = "test_" + k
            draws = controls[controls.method == m].pivot(index="subject", columns="montage", values=key)[
                RANDOM
            ]
            motor = fixed.xs((4, "motor_9", m), level=KEY[1:])[key].sort_index()
            rows = comparisons[(comparisons.method == m) & (comparisons.metric == k)].sort_values(
                "subject"
            )
            diff = draws.rsub(motor, axis=0).round(12)
            close(draws.mean(axis=1), rows.random_mean)
            close(draws.std(axis=1), rows.random_sd)
            close(draws.median(axis=1), rows.random_median)
            close(diff.mean(axis=1), rows.difference)
            close((diff > 0).sum(axis=1), rows.strict_win_pct)
            close((diff > 0).sum(axis=1) + 0.5 * (diff == 0).sum(axis=1), rows.percentile)
            means = draws.drop("S001").mean()
            close(means, population[(population.method == m) & (population.metric == k)]["mean"])
            r = ranks[(ranks.method == m) & (ranks.metric == k)].iloc[0]
            d = (motor.drop("S001").mean() - means).round(12)
            close(
                [r.random_min, r.random_max, r.percentile],
                [means.min(), means.max(), (d > 0).sum() + 0.5 * (d == 0).sum()],
            )
    validation = scores[scores.subject != "S001"]
    tests = pd.read_csv(OUT / "statistical_tests.csv")
    agg = pd.read_csv(OUT / "population_results.csv")
    draws = np.random.default_rng(42).integers(0, 104, (10000, 104))
    columns = np.random.default_rng(np.random.SeedSequence(42).spawn(1)[0]).integers(
        0, 100, (10000, 100)
    )

    def verify(row, x):
        close([x.mean(), np.median(x), x.std(ddof=1)], [row.mean, row.median, row.sd])
        close(np.percentile(x[draws].mean(axis=1), [2.5, 97.5]), [row.ci_low, row.ci_high])

    for r in agg.itertuples():
        subset = validation[
            (validation.method == r.method)
            & (validation.components == r.components)
            & (validation.montage == r.montage)
        ]
        verify(r, subset.sort_values("subject")[r.measure].values)
    for r in tests.itertuples():
        frame = validation[(validation.components == r.components) & (validation.method == r.method)]
        scores = frame.pivot(index="subject", columns="montage", values=r.measure)
        scale = 100 if "accuracy" in r.measure else 1
        a, b = scores[r.first].values, scores[r.second].values
        delta = (a - b) * scale
        verify(r, delta)
        close(ttest_rel(a, b), [r.t, r.p_raw])
        close(delta.mean() / delta.std(ddof=1), r.dz)
        sign = np.sign(delta.round(11)) * (-1 if r.measure.endswith("_gap") else 1)
        close(
            [100 * (sign == v).mean() for v in [1, 0, -1]],
            [r.improved_pct, r.unchanged_pct, r.worse_pct],
        )
        if r.second == "random_9":
            rand = (
                controls[(controls.subject != "S001") & (controls.method == r.method)]
                .pivot(index="subject", columns="montage", values=r.measure)[RANDOM]
                .values
            )
            crossed = []
            for i in range(0, len(draws), 100):
                ix = draws[i : i + 100]
                random_mean = rand[ix[:, :, None], columns[i : i + 100, None, :]].mean(axis=(1, 2))
                crossed.extend(scale * (a[ix].mean(axis=1) - random_mean))
            close(np.percentile(crossed, [2.5, 97.5]), [r.crossed_low, r.crossed_high])
    secondary = tests[~tests.primary].sort_values("p_raw")
    check(len(secondary) == 55 and tests.primary.sum() == 1, "Incorrect testing family")
    prev = 0
    for i, row in enumerate(secondary.itertuples()):
        prev = max(prev, min(1, (55 - i) * row.p_raw))
        close(prev, row.p_holm)
    print("Matched montage statistics, participant ranks, all 56 tests, Holm and both bootstrap designs")


if __name__ == "__main__":
    design_check()
    fit_check()
    score_check()
    stats_check()
