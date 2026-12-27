"""Run all configured comparisons by default. See python main.py --help."""

import argparse
import csv
import json
import os
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

# MNE normally opens the user's settings file for writing, even on a read.
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")

import mne
import numpy as np

from classification import evaluate, make_splits
from config import DATA_ROOT, EXPERIMENTS, HERE, RUNS, SEED, SFREQ, SUBJECTS, resolve_config
from preprocessing import load_trials, recording_paths, select_channels


def print_trial_counts(subject, trials):
    print(f"{subject}  {trials.X.shape} (trials, EEG channels, samples)")
    for run in RUNS:
        labels = trials.y[trials.groups == run]
        print(f"  R{run:02d}  {sum(labels == 2)} left, {sum(labels == 3)} right")


def run_subject(subject, paths, configs, check_trials=None):
    """Keep one set of splits per person and one set of trials per band and window."""
    cache = {}
    summaries, folds, predictions = [], [], []
    for name, cfg in configs.items():
        key = (cfg["l_freq"], cfg["h_freq"], cfg["tmin"], cfg["tmax"])
        if key not in cache:
            trials = load_trials(paths, *key)
            if not cache:
                reference = trials
                splits = make_splits(reference)
                if check_trials is None:
                    print_trial_counts(subject, reference)
                else:
                    check_trials(reference)
            elif trials.ids != reference.ids or not np.array_equal(trials.y, reference.y):
                raise ValueError(f"{subject} {name}: trial identity or labels changed")
            cache[key] = trials

        trials = cache[key]
        X = select_channels(trials, cfg)
        for method, indices in splits.items():
            summary, scores, rows = evaluate(X, trials, cfg, indices, subject, name, method)
            summaries.append(summary)
            folds.extend(scores)
            predictions.extend(rows)

    audit = {
        "channels": reference.channels,
        "files": [str(path) for path in paths.values()],
        "splits": {
            method: [
                {"fold": i, "train": train.tolist(), "test": test.tolist()}
                for i, (train, test) in enumerate(indices, start=1)
            ]
            for method, indices in splits.items()
        },
    }
    return summaries, folds, predictions, audit


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def print_comparison(summaries):
    table = {}
    for row in summaries:
        key = (row["subject"], row["experiment"])
        table.setdefault(key, {})[row["method"]] = row

    width = max(12, max(len(row["experiment"]) for row in summaries))
    print(f"\nSubject  {'Experiment':<{width}}   Within acc     AUC   Held-run acc     AUC")
    for (subject, name), scores in table.items():
        within = scores["within_session"]
        grouped = scores["leave_one_run_out"]
        print(f"{subject:<9}{name:<{width}}"
              f"  {within['test_accuracy']:>10.2%}  {within['test_roc_auc']:.4f}"
              f"  {grouped['test_accuracy']:>12.2%}  {grouped['test_roc_auc']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", type=int, default=SUBJECTS, help="IDs, e.g. 1 2")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS),
                        default=list(EXPERIMENTS), help="Select a subset (default: all)")
    args = parser.parse_args()
    if not args.subjects or any(s < 1 for s in args.subjects):
        parser.error("Specify at least one positive subject ID")
    if not args.experiments:
        parser.error("Add at least one experiment to config.py")
    if len(set(RUNS)) != len(RUNS) or len(RUNS) < 2 or not set(RUNS) <= {4, 8, 12}:
        parser.error("Choose at least two distinct left/right imagery runs from 4, 8, 12")

    subjects = [f"S{number:03d}" for number in args.subjects]
    recordings = {s: recording_paths(args.data_root.resolve(), s) for s in subjects}
    missing = [str(p) for paths in recordings.values() for p in paths.values() if not p.is_file()]
    if missing:
        parser.error("Missing EDF files:\n" + "\n".join(missing))
    configs = {}
    for name in args.experiments:
        try:
            configs[name] = resolve_config(EXPERIMENTS[name])
        except ValueError as error:
            parser.error(f"{name}: {error}")
    settings = {
        "python": platform.python_version(),
        "versions": {pkg: version(pkg) for pkg in ("mne", "scikit-learn", "numpy", "scipy")},
        "runs": RUNS, "seed": SEED, "sfreq": SFREQ, "experiments": configs, "subjects": {},
    }

    summaries, folds, predictions = [], [], []
    with mne.use_log_level("WARNING"):
        for subject, paths in recordings.items():
            results, scores, rows, audit = run_subject(subject, paths, configs)
            summaries.extend(results)
            folds.extend(scores)
            predictions.extend(rows)
            settings["subjects"][subject] = audit

    output = HERE / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "folds.csv", folds)
    write_csv(output / "predictions.csv", predictions)
    print_comparison(summaries)
    print(f"\nResults saved in {output}")


if __name__ == "__main__":
    main()
