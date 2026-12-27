"""Turn continuous EDF runs into ordered imagery trials in volts."""

from dataclasses import dataclass

import mne
import numpy as np
from mne.datasets import eegbci

from config import RUNS, SFREQ

EVENT_CODES = {"T0": 1, "T1": 2, "T2": 3}
HANDS = {"left_fist": 2, "right_fist": 3}


@dataclass
class Trials:
    X: np.ndarray  # trials x electrodes x time samples
    y: np.ndarray  # one hand label per trial
    groups: np.ndarray  # run numbers, used only for splitting and reporting
    channels: list[str]
    ids: list[dict]  # original run, imagery trial number and cue time


def recording_paths(root, subject):
    return {run: root / subject / f"{subject}R{run:02d}.edf" for run in RUNS}


def preprocess(path, l_freq, h_freq, tmin, tmax):
    """Start from a fresh recording because MNE filters in place."""
    raw = mne.io.read_raw_edf(path, preload=True)
    eegbci.standardize(raw)
    if raw.info["sfreq"] != SFREQ:
        raise ValueError(f"{path}: expected {SFREQ} Hz, got {raw.info['sfreq']} Hz")

    if not np.isfinite(raw.get_data()).all():
        raise ValueError(f"{path}: nonfinite EEG samples")
    unknown = set(raw.annotations.description) - set(EVENT_CODES)
    if unknown or not np.isfinite(raw.annotations.duration).all():
        raise ValueError(f"{path}: invalid annotations or unknown events {unknown}")
    events, codes = mne.events_from_annotations(raw, event_id=EVENT_CODES)
    if not np.all(np.diff(events[:, 0]) > 0):
        raise ValueError(f"{path}: repeated or unordered cue onsets")
    if codes != EVENT_CODES:
        raise ValueError(f"{path}: expected {EVENT_CODES}, found {codes}")
    imagery = np.isin(raw.annotations.description, ["T1", "T2"])
    durations = raw.annotations.duration[imagery]
    shortest = durations.min()
    if round(tmax * SFREQ) >= round(shortest * SFREQ):
        raise ValueError(f"{path}: keep the last sample inside the shortest cue ({shortest}s)")

    # Filter each run before cutting epochs. No rereferencing or baseline subtraction.
    raw.filter(l_freq=l_freq, h_freq=h_freq, picks="eeg")
    epochs = mne.Epochs(
        raw, events, event_id=HANDS, tmin=tmin, tmax=tmax,
        picks="eeg", baseline=None, preload=True,
    )
    cues = events[np.isin(events[:, 2], list(HANDS.values()))]
    if not np.array_equal(epochs.events, cues):
        raise ValueError(f"{path}: lost or reordered imagery trials, check the window")
    return epochs, durations


def load_trials(paths, l_freq, h_freq, tmin, tmax):
    runs = {}
    ids = []
    for run, path in paths.items():
        epochs, durations = preprocess(path, l_freq, h_freq, tmin, tmax)
        if not runs:
            first = epochs
        if epochs.ch_names != first.ch_names or not np.array_equal(epochs.times, first.times):
            raise ValueError(f"{path}: channel order or sample times differ across runs")
        runs[run] = epochs
        for trial_number, sample in enumerate(epochs.events[:, 0]):
            ids.append({
                "run": run,
                "trial_in_run": trial_number,
                "cue_seconds": sample / SFREQ,
                "cue_duration_seconds": durations[trial_number],
            })

    lengths = {trial["cue_duration_seconds"] for trial in ids}
    if len(lengths) > 1:
        print(f"Imagery cues vary from {min(lengths)} to {max(lengths)} s. "
              f"Keeping the same {tmin} to {tmax} s window for every trial.")

    X = np.concatenate([e.get_data() for e in runs.values()])
    y = np.concatenate([e.events[:, 2] for e in runs.values()])
    groups = np.repeat(list(runs), [len(e) for e in runs.values()])
    return Trials(X, y, groups, first.ch_names, ids)


def select_channels(trials, cfg):
    """Index in the requested order and leave the cached full data untouched."""
    names = cfg["channels"] or trials.channels
    missing = set(names) - set(trials.channels)
    if missing:
        raise ValueError(f"Unknown EEG electrodes: {sorted(missing)}")
    if cfg["n_components"] > len(names):
        raise ValueError(f"Only {len(names)} EEG channels available for CSP")
    indices = [trials.channels.index(name) for name in names]
    return trials.X[:, indices, :]
