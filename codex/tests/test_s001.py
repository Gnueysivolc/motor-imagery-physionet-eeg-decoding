"""Compare the original design with the handoff when local EDFs are present."""

import csv
import io
import unittest
import zipfile

from main import run_subject
import mne
from sklearn.metrics import confusion_matrix, roc_auc_score

from config import DATA_ROOT, HERE, resolve_config
from preprocessing import recording_paths

PATHS = recording_paths(DATA_ROOT, "S001")
ARCHIVE = HERE / "S001-Codex-handoff.zip"


@unittest.skipUnless(all(p.is_file() for p in PATHS.values()), "S001 EDF files missing")
class S001Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mne.use_log_level("WARNING"):
            cls.summaries, cls.folds, cls.rows, cls.audit = run_subject(
                "S001", PATHS, {"baseline": resolve_config({})}
            )
        cls.grouped = [r for r in cls.rows if r["method"] == "leave_one_run_out"]

    def test_baseline(self):
        expected_auc = {"within_session": 0.5600, "leave_one_run_out": 0.5774}
        self.assertEqual((len(self.summaries), len(self.folds), len(self.rows)), (2, 8, 90))
        for row in self.summaries:
            self.assertEqual((row["n_test"], row["n_channels"], row["n_samples"]), (45, 64, 241))
            self.assertEqual(row["correct"], 23)
            self.assertAlmostEqual(row["test_roc_auc"], expected_auc[row["method"]], places=4)
        matrix = confusion_matrix(
            [r["actual"] for r in self.grouped], [r["predicted"] for r in self.grouped],
            labels=["left", "right"],
        )
        self.assertEqual(matrix.tolist(), [[10, 13], [9, 13]])

    def test_folds_and_decision_scores(self):
        # Held-out correct, train accuracy, train AUC, test AUC from the handoff.
        expected = {
            4: (7, 1.0000, 1.0000, 0.7679),
            8: (9, 0.9667, 0.9956, 0.5000),
            12: (7, 1.0000, 1.0000, 0.4643),
        }
        for fold in self.folds:
            test = [r for r in self.rows if r["method"] == fold["method"] and r["fold"] == fold["fold"]]
            auc = roc_auc_score([r["actual"] == "right" for r in test],
                                [r["decision_score"] for r in test])
            self.assertAlmostEqual(auc, fold["test_roc_auc"])
            if fold["method"] == "leave_one_run_out":
                self.assertEqual((fold["n_train"], fold["n_test"]), (30, 15))
                keys = ["correct", "train_accuracy", "train_roc_auc", "test_roc_auc"]
                for key, target in zip(keys, expected[fold["held_out_run"]]):
                    self.assertAlmostEqual(fold[key], target, places=4)
            else:
                self.assertEqual((fold["n_train"], fold["n_test"]), (36, 9))

    @unittest.skipUnless(ARCHIVE.is_file(), "Optional prediction archive missing")
    def test_archived_predictions(self):
        with zipfile.ZipFile(ARCHIVE) as archive:
            data = archive.read("reference/S001-CSP-LDA-predictions.csv").decode()
        for row, ref in zip(self.grouped, csv.DictReader(io.StringIO(data)), strict=True):
            self.assertEqual(f"R{row['run']:02d}", ref["test_run"])
            self.assertEqual(row["trial_in_run"], int(ref["trial_in_run"]))
            self.assertAlmostEqual(row["cue_seconds"], float(ref["cue_seconds"]), places=4)
            self.assertEqual(row["actual"], ref["actual"])
            self.assertEqual(row["predicted"], ref["predicted"])
