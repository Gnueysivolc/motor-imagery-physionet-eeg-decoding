"""Fixed design for the exploratory electrode comparisons."""

import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/final_stage/mpl"))
for lib in ("OPENBLAS", "OMP", "MKL"):
    os.environ[lib + "_NUM_THREADS"] = "1"

import numpy as np
from cohort import ELECTRODES
from config import MOTOR_9, SEED, resolve_config

OLD = PROJECT / "results/motor_study"
OUT = PROJECT / "results/electrode_study"
COUNT = ["motor_3", "motor_9", "motor_15", "motor_21", "full_64"]
ANATOMY = ["motor_9", "posterior_9", "random_9", "full_64"]
RANDOM = [f"random_{i:03d}" for i in range(1, 101)]
LAYOUTS = {
    "motor_3": ["C3", "Cz", "C4"],
    "motor_9": MOTOR_9,
    "motor_15": "FC3 FC1 FCz FC2 FC4 C3 C1 Cz C2 C4 CP3 CP1 CPz CP2 CP4".split(),
    "motor_21": "FC5 FC3 FC1 FCz FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6".split(),
    "posterior_9": "PO7 PO3 POz PO4 PO8 O1 Oz O2 Iz".split(),
    "full_64": ELECTRODES,
}


def sample_montages():
    rng = np.random.default_rng(SEED)
    seen = set()
    result = {}
    for name in RANDOM:
        while True:
            # Sort to keep acquisition order and reject permutations of the same set.
            indices = tuple(sorted(rng.choice(len(ELECTRODES), 9, replace=False)))
            if indices not in seen:
                seen.add(indices)
                result[name] = [ELECTRODES[i] for i in indices]
                break
    return result


def configurations(random_sets):
    configs = {}
    for components, layouts in [(4, ["motor_9", "posterior_9", "full_64"] + RANDOM), (2, COUNT)]:
        for name in layouts:
            channels = random_sets[name] if name in RANDOM else LAYOUTS[name]
            if set(channels) - set(ELECTRODES):
                raise ValueError(f"Unknown channels for {name}")
            cfg = resolve_config({"channels": channels, "n_components": components})
            if (cfg["reg"], cfg["lda_solver"], cfg["shrinkage"]) != (None, "svd", None):
                raise ValueError("Expected unregularized CSP and SVD LDA")
            configs[f"csp{components}_{name}"] = cfg
    return configs
