"""Benchmark, run and automatically resume the electrode study."""

import argparse
import csv
import gzip
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

from design import CODE, OLD, OUT, RANDOM, configurations, sample_montages
from cohort import atomic_json, digest, evaluate_one, protocol
from config import DATA_ROOT
from preprocessing import recording_paths
from tqdm import tqdm


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def prepare():
    OUT.mkdir(exist_ok=True)
    (OUT / "checkpoints").mkdir(exist_ok=True)
    manifest = OUT / "experiment_config.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    random_sets = saved["random_sets"] if saved else sample_montages()
    settings = protocol(DATA_ROOT)
    settings["experiments"] = configurations(random_sets)
    settings["random_sets"] = random_sets
    settings["code_sha256"].update({f: digest(CODE / f) for f in ["design.py", "run.py"]})
    settings["config_hashes"] = {key: fingerprint(cfg) for key, cfg in settings["experiments"].items()}
    previous = json.loads((OLD / "experiment_config.json").read_text())
    for key in [
        "seed",
        "runs",
        "events",
        "channels",
        "sfreq",
        "filter",
        "reference",
        "baseline",
        "within_session",
        "leave_one_run_out",
    ]:
        if settings[key] != previous[key]:
            raise ValueError(f"Changed protocol: {key}")
    reference = previous["experiments"]["baseline"]
    if any(
        cfg[k] != reference[k]
        for cfg in settings["experiments"].values()
        for k in reference
        if k not in ("channels", "n_components")
    ):
        raise ValueError("Preprocessing or classifier changed")
    settings["subjects"] = previous["subjects"]
    settings["inputs"] = {}
    for subject in settings["subjects"]:
        hashes = {p.name: digest(p) for p in recording_paths(DATA_ROOT, subject).values()}
        before = json.loads((OLD / "checkpoints" / f"{subject}.json").read_text())
        if hashes != before["edf_sha256"]:
            raise ValueError(f"Recording hashes differ from the prior cohort: {subject}")
        settings["inputs"][subject] = hashes
    settings["protocol_sha256"] = fingerprint(settings)
    if saved and saved != settings:
        raise ValueError("Stored protocol differs. Refusing to mix results.")
    if not saved:
        atomic_json(manifest, settings)
        with (OUT / "random_montages.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["montage"] + [f"channel_{j}" for j in range(1, 10)])
            writer.writerows([[key, *random_sets[key]] for key in RANDOM])
    return settings


def checkpoint(subject):
    return OUT / "checkpoints" / f"{subject}.json.gz"


def read_record(subject, key):
    with gzip.open(checkpoint(subject), "rt") as f:
        record = json.load(f)
    if record["protocol_sha256"] != key or record["qc"]["subject"] != subject:
        raise ValueError(f"Invalid checkpoint {subject}")
    return record


def worker(subject, settings):
    # The original runner caches epochs and fits the same fold-local sklearn pipeline.
    record = evaluate_one(subject, DATA_ROOT, settings["experiments"], settings["inputs"][subject])
    old = json.loads((OLD / "checkpoints" / f"{subject}.json").read_text())
    if old["qc"]["status"] != record["qc"]["status"]:
        raise RuntimeError(f"Unexpected QC change for {subject}: {record['qc']}")
    if record["qc"]["status"] == "success":
        if old["audit"]["splits"] != record["audit"]["splits"]:
            raise ValueError(f"Splits differ for {subject}")
        # Check actual cues and held-out predictions before committing the checkpoint.
        previous = {(r["experiment"], r["method"], r["trial_index"]): r for r in old["predictions"]}
        for row in record["predictions"]:
            base = previous["baseline", row["method"], row["trial_index"]]
            if any(row[k] != base[k] for k in ("run", "trial_in_run", "cue_seconds", "actual", "fold")):
                raise ValueError(f"Changed trial identity for {subject}")
            matched = {"csp4_full_64": "baseline", "csp4_motor_9": "motor_9"}.get(row["experiment"])
            if (
                matched
                and row["predicted"] != previous[matched, row["method"], row["trial_index"]]["predicted"]
            ):
                raise ValueError(f"Reference prediction mismatch for {subject}")
    record["protocol_sha256"] = settings["protocol_sha256"]
    dest = checkpoint(subject)
    temp = dest.with_suffix(".partial")
    with gzip.open(temp, "wt", compresslevel=2) as f:
        f.write(json.dumps(record, default=lambda x: x.item(), allow_nan=False))
    temp.replace(dest)
    return record["qc"]


def export(settings):
    # Stream one checkpoint at a time. Never append to an existing score table.
    import contextlib

    filenames = ["quality_control", "participant_results", "fold_results", "predictions"]
    paths = {name: OUT / (name + (".csv.gz" if name == "predictions" else ".csv")) for name in filenames}
    with contextlib.ExitStack() as stack:
        writers = {}
        for s in settings["subjects"]:
            obj = read_record(s, settings["protocol_sha256"])
            for name, path in paths.items():
                rows = [obj["qc"]] if name == "quality_control" else obj.get(name, [])
                if not rows:
                    continue
                if name not in writers:
                    temp = path.with_suffix(".partial")
                    stream = (
                        gzip.open(temp, "wt", newline="", compresslevel=2)
                        if name == "predictions"
                        else temp.open("w", newline="")
                    )
                    columns = list(rows[0])
                    if name != "quality_control":
                        columns = ["components", "montage"] + columns
                    writers[name] = csv.DictWriter(stack.enter_context(stream), fieldnames=columns)
                    writers[name].writeheader()
                for row in rows:
                    if name != "quality_control":
                        prefix, row["montage"] = row["experiment"].split("_", 1)
                        row["components"] = int(prefix[-1])
                    writers[name].writerow(row)
    for path in paths.values():
        path.with_suffix(".partial").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--benchmark", action="store_true", help="First worker batch only")
    parser.add_argument(
        "--resume", action="store_true", help="Reuse matching checkpoints (also the default)"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Choose a positive worker count")
    settings = prepare()
    subjects = settings["subjects"]
    selected = subjects[: min(args.jobs, 8)] if args.benchmark else subjects
    pending = [s for s in selected if not checkpoint(s).exists()]
    print(f"{len(selected) - len(pending)} cached, {len(pending)} pending", flush=True)
    start = time.perf_counter()
    with (OUT / "processing.log").open("a") as log:

        def event(text):
            print(datetime.now().isoformat(timespec="seconds"), text, file=log, flush=True)

        event(f"jobs={args.jobs} benchmark={args.benchmark} pending={len(pending)}")
        with ProcessPoolExecutor(args.jobs) as pool:
            tasks = {pool.submit(worker, s, settings): s for s in pending}
            for task in tqdm(as_completed(tasks), total=len(tasks), mininterval=4, unit="participant"):
                try:
                    row = task.result()
                    event(f"{row['subject']} {row['status']} {row['seconds']:.2f}s {row['error']}")
                except Exception as exc:
                    event(f"{tasks[task]} interrupted {exc}")
                    raise
        seconds = time.perf_counter() - start
        if args.benchmark and pending:
            estimate = seconds * len(subjects) / len(pending)
            msg = f"{len(pending)} participants in {seconds:.1f}s. Estimated full evaluation {estimate / 60:.1f} minutes at {args.jobs} workers."
            event(msg)
            print(msg)
        if not args.benchmark:
            export(settings)
            event(f"Completed {len(selected)} records, {seconds:.2f}s for pending workers")
            print("Results in", OUT)


if __name__ == "__main__":
    main()
