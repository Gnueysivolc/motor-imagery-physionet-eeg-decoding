"""Build one decoder and evaluate it on previously fixed train/test indices."""

import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

from config import SEED

HAND = {2: "left", 3: "right"}


def build_pipeline(cfg):
    # Both steps learn from labels. Fitting CSP before splitting would leak test data.
    return make_pipeline(
        CSP(n_components=cfg["n_components"], log=True, reg=cfg["reg"], norm_trace=False),
        LinearDiscriminantAnalysis(solver=cfg["lda_solver"], shrinkage=cfg["shrinkage"]),
    )


def check_splits(splits, y, groups, grouped):
    seen = np.zeros(len(y), dtype=int)
    for train, test in splits:
        if not np.array_equal(np.sort(np.concatenate([train, test])), np.arange(len(y))):
            raise ValueError("Train and test must partition all trials without overlap")
        if set(y[train]) != set(HAND) or set(y[test]) != set(HAND):
            raise ValueError("Both hands must appear on each side of every split")
        if grouped and (len(set(groups[test])) != 1 or set(groups[train]) & set(groups[test])):
            raise ValueError("Grouped folds must hold out one complete run")
        seen[test] += 1
    if not np.all(seen == 1):
        raise ValueError("Each trial must be tested exactly once per method")


def make_splits(trials):
    """Materialize the indices once so every experiment tests the same trials."""
    X, y, groups = trials.X, trials.y, trials.groups
    if any(np.sum(y == label) < 5 for label in HAND):
        raise ValueError("Need at least five trials of each class for stratification")
    within = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = {
        "within_session": list(within.split(X, y)),
        "leave_one_run_out": list(LeaveOneGroupOut().split(X, y, groups)),
    }
    for method, folds in splits.items():
        check_splits(folds, y, groups, grouped=method == "leave_one_run_out")
    return splits


def evaluate(X, trials, cfg, splits, subject, experiment, method):
    y = trials.y
    scores = cross_validate(
        build_pipeline(cfg), X, y, cv=splits, scoring=["accuracy", "roc_auc"],
        return_train_score=True, return_estimator=True, error_score="raise",
    )
    context = {"subject": subject, "experiment": experiment, "method": method}
    folds, predictions = [], []
    metrics = ["train_accuracy", "train_roc_auc", "test_accuracy", "test_roc_auc"]
    for i, (train, test) in enumerate(splits):
        model = scores["estimator"][i]
        predicted = model.predict(X[test])
        # Binary LDA scores favor classes_[1], which is right (3) for labels 2 and 3.
        decisions = model.decision_function(X[test])
        held_out = trials.groups[test[0]] if method == "leave_one_run_out" else ""
        if not np.isfinite(decisions).all() or not all(np.isfinite(scores[m][i]) for m in metrics):
            raise ValueError(f"{subject} {experiment} {method}: nonfinite scores")
        majority_label = np.bincount(y[train]).argmax()
        fold = {**context, "fold": i + 1, "held_out_run": held_out}
        folds.append({
            **fold, "n_train": len(train), "n_test": len(test),
            "fit_seconds": scores["fit_time"][i],
            "majority_accuracy": np.mean(y[test] == majority_label),
            "accuracy_gap": scores["train_accuracy"][i] - scores["test_accuracy"][i],
            "roc_auc_gap": scores["train_roc_auc"][i] - scores["test_roc_auc"][i],
            "correct": int(np.sum(predicted == y[test])),
            **{metric: scores[metric][i] for metric in metrics},
        })
        for index, label, score in zip(test, predicted, decisions):
            predictions.append({
                "correct": bool(label == y[index]),
                **fold, "trial_index": index, **trials.ids[index],
                "actual": HAND[y[index]], "predicted": HAND[label], "decision_score": score,
            })

    correct = sum(row["correct"] for row in folds)
    summary = {
        **context, "n_channels": X.shape[1], "n_samples": X.shape[2],
        "n_folds": len(folds), "n_test": len(y), "correct": correct,
        "train_accuracy": scores["train_accuracy"].mean(),
        "train_roc_auc": scores["train_roc_auc"].mean(),
        "test_accuracy": scores["test_accuracy"].mean(),
        "pooled_accuracy": correct / len(y),
        "majority_accuracy": np.mean([row["majority_accuracy"] for row in folds]),
        **{metric + "_sd": scores[metric].std(ddof=1) for metric in metrics},
        # Scores from different fitted models can have different scales. Average fold AUCs.
        "test_roc_auc": scores["test_roc_auc"].mean(),
    }
    for metric in ("accuracy", "roc_auc"):
        summary[metric + "_gap"] = summary["train_" + metric] - summary["test_" + metric]
    return summary, folds, predictions
