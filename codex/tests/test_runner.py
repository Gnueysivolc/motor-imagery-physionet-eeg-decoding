"""Small synthetic checks that need no local recordings."""

import unittest
from unittest.mock import patch

from main import run_subject
import mne
import numpy as np

from classification import check_splits, make_splits
from config import MOTOR_9, resolve_config
from preprocessing import Trials, preprocess, select_channels


def synthetic_trials():
    rng = np.random.default_rng(42)
    groups = np.repeat([4, 8, 12], 10)
    labels = np.tile([2, 3], 15)
    ids = [{"run": run, "trial_in_run": i % 10} for i, run in enumerate(groups)]
    return Trials(rng.normal(size=(30, 9, 50)), labels, groups, MOTOR_9, ids)


class RunnerTests(unittest.TestCase):
    def test_overrides_are_independent(self):
        variant = resolve_config({"channels": MOTOR_9, "reg": "oas"})
        self.assertEqual(variant["n_components"], 4)
        self.assertEqual(variant["reg"], "oas")
        variant["channels"].reverse()
        self.assertEqual(MOTOR_9[0], "FC3")
        self.assertIsNone(resolve_config({})["reg"])
        self.assertIsNone(resolve_config({})["channels"])

    def test_invalid_settings(self):
        for overrides in [
            {"typo": 3}, {"l_freq": 30}, {"h_freq": 80}, {"tmin": 3.5},
            {"tmax": float("inf")}, {"channels": []}, {"channels": ["C3", "C3"]},
            {"channels": ["C3", "C4"]}, {"n_components": 0}, {"shrinkage": "auto"},
            {"lda_solver": "invalid"}, {"reg": 1.2},
        ]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                resolve_config(overrides)

    def test_channel_order_and_copy(self):
        trials = synthetic_trials()
        cfg = resolve_config({"channels": ["C4", "C3"], "n_components": 2})
        selected = select_channels(trials, cfg)
        np.testing.assert_array_equal(selected, trials.X[:, [5, 3], :])
        self.assertFalse(np.shares_memory(selected, trials.X))
        with self.assertRaises(ValueError):
            select_channels(trials, {**cfg, "channels": ["C3", "missing"]})

    def test_annotation_labels_and_inclusive_endpoint(self):
        info = mne.create_info(["C3.", "CZ.", "C4."], 160, "eeg")
        raw = mne.io.RawArray(np.zeros((3, 160 * 12)), info, verbose=False)
        raw.set_annotations(mne.Annotations([0, 4, 8], [4] * 3, ["T0", "T2", "T1"]))
        with patch("mne.io.read_raw_edf", return_value=raw), mne.use_log_level("WARNING"):
            epochs, durations = preprocess("synthetic.edf", 8, 30, 2.0, 3.5)
        np.testing.assert_array_equal(durations, [4, 4])
        self.assertEqual(epochs.get_data().shape, (2, 3, 241))
        np.testing.assert_array_equal(epochs.events[:, 2], [3, 2])

    def test_partitions(self):
        trials = synthetic_trials()
        splits = make_splits(trials)
        self.assertEqual(len(splits["within_session"]), 5)
        self.assertEqual(len(splits["leave_one_run_out"]), 3)
        for method, folds in splits.items():
            seen = []
            for train, test in folds:
                self.assertTrue(set(train).isdisjoint(test))
                self.assertEqual(set(trials.y[test]), {2, 3})
                if method == "leave_one_run_out":
                    self.assertTrue(set(trials.groups[train]).isdisjoint(trials.groups[test]))
                seen.extend(test)
            self.assertEqual(sorted(seen), list(range(30)))
        with self.assertRaises(ValueError):
            check_splits(splits["within_session"], trials.y, trials.groups, grouped=True)

    def test_reuse_and_changed_preprocessing(self):
        trials = synthetic_trials()
        configs = {
            "base": resolve_config({}),
            "oas": resolve_config({"reg": "oas"}),
            "earlier": resolve_config({"tmin": 1.0}),
            "narrower": resolve_config({"h_freq": 24.0}),
        }
        with patch("main.load_trials", return_value=trials) as load, mne.use_log_level("WARNING"):
            summaries, folds, predictions, audit = run_subject("synthetic", {}, configs)
        self.assertEqual(load.call_count, 3)
        self.assertEqual((len(summaries), len(folds), len(predictions)), (8, 32, 240))
        for row in predictions:
            split = audit["splits"][row["method"]][row["fold"] - 1]
            self.assertIn(row["trial_index"], split["test"])
