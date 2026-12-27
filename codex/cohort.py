"""Run the fixed five-way comparison with one atomic checkpoint per participant."""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from main import run_subject
import mne
import numpy as np
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import DATA_ROOT, HERE, EXPERIMENTS, MOTOR_9, RUNS, SEED, SFREQ, resolve_config
from preprocessing import recording_paths, EVENT_CODES

NAMES = ["baseline", "motor_9", "csp_oas", "lda_auto", "combined"]
RESULTS = HERE / "results"
PACKAGES = ["mne", "numpy", "scipy", "scikit-learn", "threadpoolctl", "tqdm", "joblib"]
# Standardized EEGMMIDB names, in acquisition order from the verified S001 run.
ELECTRODES = """FC5 FC3 FC1 FCz FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6
Fp1 Fpz Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 Fz F2 F4 F6 F8 FT7 FT8 T7 T8 T9 T10 TP7 TP8
P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2 Iz""".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def protocol(root):
    return {
        "root": str(root), "runs": RUNS, "seed": SEED, "sfreq": SFREQ,
        "experiments": {name: resolve_config(EXPERIMENTS[name]) for name in NAMES},
        "events": EVENT_CODES, "channels": ELECTRODES, "baseline": None,
        "reference": "recorded", "filter": "MNE default FIR, per continuous run",
        "within_session": "StratifiedKFold(5, shuffle=True)", "leave_one_run_out": "LeaveOneGroupOut",
        "python": platform.python_version(), "versions": {pkg: version(pkg) for pkg in PACKAGES},
        "code_sha256": {f: digest(HERE / f) for f in
                        ["cohort.py", "main.py", "preprocessing.py", "classification.py"]},
    }


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, default=lambda x: x.item(), allow_nan=False))
    temp.replace(path)


def validate(trials, qc):
    if trials.channels != ELECTRODES or not set(MOTOR_9).issubset(trials.channels):
        raise ValueError("Unexpected electrode names or order. Missing " +
                         str(sorted(set(ELECTRODES) - set(trials.channels))))
    if trials.X.shape != (len(trials.y), 64, 241) or not np.isfinite(trials.X).all():
        raise ValueError(f"Unexpected dimensions or nonfinite values {trials.X.shape}")
    qc["n_trials"] = len(trials.y)
    for run in RUNS:
        y = trials.y[trials.groups == run]
        qc[f"R{run:02}_left"] = int(sum(y == 2))
        qc[f"R{run:02}_right"] = int(sum(y == 3))
        if sorted([sum(y == 2), sum(y == 3)]) != [7, 8]:
            qc["notes"] += f"R{run:02} unusual class counts. "
    durations = sorted({float(row["cue_duration_seconds"]) for row in trials.ids})
    qc["cue_lengths_s"] = str(durations)
    if durations != [4.1]:
        qc["notes"] += "Atypical cue durations, full window retained. "


def evaluate_one(subject, root, configs, hashes):
    start = time.perf_counter()
    paths = recording_paths(root, subject)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    qc = dict(subject=subject, status="failed", n_trials=0, notes="", missing=" | ".join(missing),
              reason="", error="", exclusion_reason="", validation=False)
    result = {"qc": qc, "edf_sha256": hashes}
    log = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, redirect_stdout(log):
        warnings.simplefilter("always")
        try:
            if missing:
                raise FileNotFoundError(qc["missing"])
            with threadpool_limits(limits=1), mne.use_log_level("WARNING"):
                summary, folds, predictions, audit = run_subject(
                    subject, paths, configs, lambda trials: validate(trials, qc))
            result.update(participant_results=summary, fold_results=folds,
                          predictions=predictions, audit=audit)
            qc.update(status="success", validation=subject != "S001",
                      exclusion_reason="Development participant (validation only)" if subject == "S001" else "")
        except Exception as exc:
            qc.update(reason=type(exc).__name__, error=str(exc), exclusion_reason="Processing failed",
                      n_trials=0)
    qc["warnings"] = " | ".join(dict.fromkeys(str(w.message) for w in caught))
    qc["seconds"] = time.perf_counter() - start
    return result


def export(folder, subjects):
    # Rebuild from unique IDs, never append duplicate rows on resume.
    records = [json.loads((folder / "checkpoints" / f"{s}.json").read_text()) for s in subjects]
    qc = [r["qc"] for r in records]
    failed = [r for r in qc if r["status"] == "failed"]
    tables = {"quality_control": qc, "failed_participants": failed}
    for name in ["participant_results", "fold_results", "predictions"]:
        tables[name] = [row for r in records for row in r.get(name, [])]
    for name, rows in tables.items():
        columns = list(dict.fromkeys(k for row in (rows or qc) for k in row))
        temp = folder / f"{name}.tmp"
        with temp.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(folder / f"{name}.csv")
    print(f"{len(qc)} selected, {len(qc)-len(failed)} successful, {len(failed)} failed, "
          f"{sum(r['validation'] for r in qc)} in validation, {sum(r['n_trials'] for r in qc)} trials")
    for row in failed:
        print(row["subject"], row["error"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--resume", metavar="RUN", help="Resume a named run, reusing matching checkpoints")
    parser.add_argument("--name", help="New directory name under codex/results")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--subjects", type=int, nargs="+")
    select.add_argument("--range", type=int, nargs=2, metavar=("FIRST", "LAST"))
    select.add_argument("--all", action="store_true", help="All local participants (default for new runs)")
    args = parser.parse_args()
    name = args.resume or args.name or datetime.now().strftime("cohort_%Y%m%d_%H%M%S_%f")
    if not re.fullmatch(r"[\w-]+", name) or args.jobs < 1 or (args.name and args.resume):
        parser.error("Choose one simple run name and a positive number of workers")
    folder = RESULTS / name
    path = folder / "experiment_config.json"
    if args.resume and not path.is_file():
        parser.error(f"Missing run manifest {path}")
    old = json.loads(path.read_text()) if args.resume else {}
    root = (args.data_root or Path(old.get("root", DATA_ROOT))).resolve()
    settings = protocol(root)
    if old and any(old.get(k) != v for k, v in settings.items()):
        parser.error("Training code, settings, environment or dataset location changed. Start a new run.")
    available = sorted(p.name for p in root.glob("S[0-9][0-9][0-9]") if p.is_dir())
    if args.subjects:
        selected = sorted({f"S{i:03d}" for i in args.subjects})
    elif args.range:
        selected = [s for s in available if args.range[0] <= int(s[1:]) <= args.range[1]]
    else:
        selected = available if args.all or not old else old["subjects"]
    if not selected or not set(old.get("subjects", [])).issubset(selected):
        parser.error("Empty selection or attempt to shrink an existing run")
    if not old:
        folder.mkdir(parents=True, exist_ok=False)
    checkpoints = folder / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    pending = {}
    for subject in selected:
        hashes = {p.name: digest(p) for p in recording_paths(root, subject).values()}
        checkpoint = checkpoints / f"{subject}.json"
        if checkpoint.exists():
            if json.loads(checkpoint.read_text())["edf_sha256"] != hashes:
                parser.error(f"{subject} inputs changed. Use a fresh run to preserve older results.")
        else:
            pending[subject] = hashes
    print(f"{folder} | {len(available)} available, {len(selected)-len(pending)} cached", flush=True)
    settings.update(available=available, subjects=selected, jobs=args.jobs)
    atomic_json(path, settings)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(evaluate_one, s, root, settings["experiments"], h)
                   for s, h in pending.items()]
        for future in tqdm(as_completed(futures), total=len(futures), unit="person", mininterval=2):
            record = future.result()
            atomic_json(checkpoints / (record["qc"]["subject"] + ".json"), record)
    export(folder, selected)


if __name__ == "__main__":
    main()
