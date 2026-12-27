"""Edit EXPERIMENTS to compare settings. An empty override uses all defaults."""

from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parent / "all_100_subject_trial"
SUBJECTS = [1]  # For example, [1, 2] evaluates S001 and S002 independently.
RUNS = [4, 8, 12]
SEED = 42
SFREQ = 160  # Reject unexpected sampling rates instead of silently resampling.

MOTOR_9 = ["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"]

DEFAULT_CONFIG = {
    "l_freq": 8.0,
    "h_freq": 30.0,
    "tmin": 2.0,
    "tmax": 3.5,
    "channels": None,  # All EEG electrodes
    "n_components": 4,
    "reg": None,  # CSP covariance regularization
    "lda_solver": "svd",
    "shrinkage": None,  # LDA covariance regularization
}

EXPERIMENTS = {
    "baseline": {},
    "motor_9": {"channels": MOTOR_9},
    "csp_oas": {"reg": "oas"},
    "lda_auto": {"lda_solver": "lsqr", "shrinkage": "auto"},
    "combined": {
        "channels": MOTOR_9,
        "reg": "oas",
        "lda_solver": "lsqr",
        "shrinkage": "auto",
    },
}


def resolve_config(overrides):
    """Merge one variant without modifying DEFAULT_CONFIG or the other variants."""
    unknown = overrides.keys() - DEFAULT_CONFIG.keys()
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    cfg = {**DEFAULT_CONFIG, **overrides}
    for key in ("l_freq", "h_freq", "tmin", "tmax"):
        if type(cfg[key]) not in (int, float) or not isfinite(cfg[key]):
            raise ValueError(f"{key} must be a finite number")
    if not 0 < cfg["l_freq"] < cfg["h_freq"] < SFREQ / 2:
        raise ValueError(f"Require 0 < l_freq < h_freq < {SFREQ / 2} Hz")
    if not 0 <= cfg["tmin"] < cfg["tmax"] or (
        round(cfg["tmin"] * SFREQ) == round(cfg["tmax"] * SFREQ)
    ):
        raise ValueError("Use 0 <= tmin < tmax spanning at least two samples")

    channels = cfg["channels"]
    if channels is not None:
        if not isinstance(channels, list) or not channels or not all(
            isinstance(ch, str) and ch.strip() for ch in channels
        ):
            raise ValueError("channels must be None or a nonempty list of names")
        if len(set(channels)) != len(channels):
            raise ValueError("Duplicate electrode names")
        cfg["channels"] = channels.copy()

    count = cfg["n_components"]
    if type(count) is not int or count < 1 or (channels and count > len(channels)):
        raise ValueError("n_components must be a positive integer <= channel count")
    if cfg["lda_solver"] not in ("svd", "lsqr", "eigen"):
        raise ValueError("Choose svd, lsqr or eigen for lda_solver")
    if cfg["lda_solver"] == "svd" and cfg["shrinkage"] is not None:
        raise ValueError("LDA shrinkage needs lsqr or eigen")
    for key, choices in (("reg", (None, "oas", "ledoit_wolf")), ("shrinkage", (None, "auto"))):
        value = cfg[key]
        if value not in choices and not (type(value) is float and 0 <= value <= 1):
            raise ValueError(f"{key} must be one of {choices} or a float from 0 to 1")
    return cfg
