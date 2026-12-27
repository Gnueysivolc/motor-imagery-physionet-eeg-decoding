"""Regression checks for pairing, checkpoint reuse and cohort QC."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import cohort
from analysis import holm, paired
from study import bootstrap_weights
import numpy as np


class CohortTests(unittest.TestCase):
    def test_holm_in_original_order(self):
        np.testing.assert_allclose(holm([0.03, 0.01, 0.2, 0.011]), [0.06, 0.04, 0.2, 0.04])

    def test_paired_direction_and_ties(self):
        delta = np.array([0.1, 0.2, -0.3, 1e-16])
        weights = bootstrap_weights(len(delta))
        regular = paired(delta, weights)
        gap = paired(delta, weights, gap=True)
        self.assertEqual(regular["improved_pct"], 50)
        self.assertEqual(gap["improved_pct"], 25)
        self.assertEqual(gap["unchanged_pct"], 25)
        self.assertAlmostEqual(regular["mean"], 0)
        self.assertEqual(regular["ci_low"], gap["ci_low"])

    def test_invalid_samples(self):
        from preprocessing import Trials

        values = np.zeros((45, 64, 241))
        values[0, 0, 0] = np.nan
        trials = Trials(values, np.zeros(45), np.zeros(45), cohort.ELECTRODES, [])
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            cohort.validate(trials, {})

    def test_missing_recordings_are_logged(self):
        with tempfile.TemporaryDirectory(dir=cohort.HERE) as root:
            result = cohort.evaluate_one("S123", Path(root), {}, {})
            self.assertEqual(result["qc"]["status"], "failed")
            for run in ["04", "08", "12"]:
                self.assertIn(f"S123R{run}.edf", result["qc"]["missing"])

    def test_partial_resume_and_mismatch(self):
        with tempfile.TemporaryDirectory(dir=cohort.HERE) as temp:
            root = Path(temp)
            run = root / "run"
            cache = run / "checkpoints"
            cache.mkdir(parents=True)
            for s in ["S001", "S002"]:
                (root / s).mkdir()
            manifest = cohort.protocol(root)
            manifest["subjects"] = ["S001", "S002"]
            cohort.atomic_json(run / "experiment_config.json", manifest)
            hashes = {p.name: None for p in cohort.recording_paths(root, "S001").values()}
            saved = cohort.evaluate_one("S001", root, manifest["experiments"], hashes)
            cohort.atomic_json(cache / "S001.json", saved)
            argv = ["cohort.py", "--resume", "run", "--jobs", "1"]
            with (
                patch("sys.argv", argv),
                patch("cohort.RESULTS", root),
                redirect_stderr(StringIO()),
                redirect_stdout(StringIO()),
            ):
                cohort.main()
                self.assertTrue((cache / "S002.json").exists())
                self.assertEqual(json.loads((cache / "S001.json").read_text()), saved)
                self.assertEqual(len((run / "quality_control.csv").read_text().splitlines()), 3)
                with patch("cohort.SEED", 43), self.assertRaises(SystemExit):
                    cohort.main()
                (root / "S001/S001R04.edf").write_bytes(b"synthetic placeholder")
                with self.assertRaises(SystemExit):
                    cohort.main()
