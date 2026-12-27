"""Shared names and I/O for analyses of saved cohort results. No model fitting."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".deps"))
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache" / "matplotlib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAMES = ["baseline", "motor_9", "csp_oas", "lda_auto", "combined"]
LABELS = dict(zip(NAMES, ["Baseline", "Motor 9", "CSP OAS", "LDA Auto", "Combined"]))
COLORS = dict(zip(NAMES, ["#64748B", "#0072B2", "#E69F00", "#009E73", "#CC79A7"]))
WITHIN, CROSS = "within_session", "leave_one_run_out"
METHODS = {WITHIN: "Within-session", CROSS: "Cross-run"}
METRICS = ["accuracy", "roc_auc"]
COHORTS = ["validation", "all"]


def folder_arg():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing participant_results.csv")
    return parser.parse_args().folder.resolve()


def load(folder, cohort="validation"):
    data = pd.read_csv(folder / "participant_results.csv")
    qc = pd.read_csv(folder / "quality_control.csv")
    expected = set(qc.loc[qc.status == "success", "subject"])
    if set(data.subject) != expected:
        raise ValueError("Inconsistent QC and participant results")
    if cohort == "validation":
        data = data[data.subject != "S001"]
    expected_keys = pd.MultiIndex.from_product([data.subject.unique(), NAMES, list(METHODS)])
    keys = data.set_index(["subject", "experiment", "method"]).index
    if len(keys) != len(expected_keys) or not keys.is_unique or len(expected_keys.difference(keys)):
        raise ValueError("Duplicate or missing participant, model or method")
    return data.sort_values(["subject", "method", "experiment"])


def wide(data, method, column):
    matrix = data[data.method == method].pivot(index="subject", columns="experiment", values=column)
    if not np.isfinite(matrix.values).all():
        raise ValueError("Nonfinite scores")
    return matrix[NAMES].sort_index()


def confusion(folder, subjects):
    pred = pd.read_csv(folder / "predictions.csv")
    pred = pred[pred.subject.isin(subjects)]
    # One row of probabilities per participant and true class before group averaging.
    keys = ["method", "experiment", "subject", "actual"]
    counts = pred.groupby(keys + ["predicted"]).size().unstack(fill_value=0)
    normalized = counts.div(counts.sum(axis=1), axis=0)
    return normalized.groupby(["method", "experiment", "actual"]).mean()[["left", "right"]]


def bootstrap_weights(n):
    # Each bootstrap sample draws n participant IDs with replacement.
    draws = np.random.default_rng(42).integers(0, n, (10_000, n))
    weights = np.zeros((len(draws), n))
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return weights / n


def interval(values, weights):
    return np.quantile(weights @ np.asarray(values), [0.025, 0.975], axis=0)
