"""Regression checks for pairing, archived provenance and reported uncertainty."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import controls
import manual
import study


class GridTests(unittest.TestCase):
    def test_factorial_and_pairing(self):
        runs = study.grid()
        self.assertEqual(len(runs), len(set(runs)))
        self.assertEqual(len(runs), 730)
        self.assertEqual(sum(r.family == "clean" for r in runs), 10)
        self.assertEqual(len({r.group for r in runs}), 146)
        for group in {r.group for r in runs}:
            self.assertEqual({r.seed for r in runs if r.group == group}, set(range(1, 6)))

    def test_spread_is_paired_seed_sample_sd(self):
        curves = {i: [i, i+10] for i in range(1, 6)}
        summary = study.aggregate(curves)
        self.assertEqual([m for m, _ in summary], [3, 13])
        for _, sd in summary:
            self.assertAlmostEqual(sd, 2.5 ** .5)
        del curves[3]
        self.assertIsNone(study.aggregate(curves))

    def test_calibration_and_device_assignment(self):
        self.assertEqual(study.protocol()["defence"]["trust_power"], .75)
        self.assertEqual(controls.choose_devices(range(1, 6), 1, True), dict.fromkeys("12345", "cuda:0"))
        self.assertEqual(controls.choose_devices(range(1, 6), 3, False), dict.fromkeys("12345", "cpu"))

    def test_manual_selection_filters_measured_cases_and_reuses_calibration(self):
        done = study.Run("grover", 5, 50, "fedavg", 1)
        missing = study.Run("grover", 5, 50, "defense", 1)
        p = study.protocol()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(study, "grid", return_value=[done, missing]), \
                 patch.object(study, "sources", return_value=[]), \
                 patch.object(study, "measured_record", side_effect=[object(), None]), \
                 patch("builtins.input", side_effect=["Grover", "5", "50", "OFF", "ON", "1"]):
                saved = manual.prepare_one(root, [])
            spec = json.loads(saved.read_text())
            self.assertEqual(spec["condition"], study.asdict(missing))
            self.assertEqual(spec["defense_parameters"], p["defence"])
            self.assertEqual(spec["protocol_hash"], study.PROTOCOL_HASH)
            self.assertEqual(spec["measurement_status"], "planned")
            self.assertFalse(list(root.rglob("complete.json")))
            self.assertIsNone(manual.settings(done, p)["defense_parameters"])

    def test_all_measured_or_cancelled_leaves_no_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(study, "sources", return_value=[]), \
                 patch.object(study, "measured_record", return_value=object()), \
                 patch("builtins.input", side_effect=AssertionError("unexpected prompt")):
                self.assertIsNone(manual.prepare_one(root, []))
            with patch.object(study, "sources", return_value=[]), \
                 patch.object(study, "measured_record", return_value=None), \
                 patch("builtins.input", return_value="q"):
                self.assertIsNone(manual.prepare_one(root, []))
            self.assertFalse(list(root.iterdir()))

    def test_older_defense_is_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            old = out / "archive"
            run = study.Run("grover", 5, 50, "defense", 1)
            p = old / run.relative_path
            p.mkdir(parents=True)
            (p / "complete.json").write_text("{}")
            with patch.object(study, "sources", return_value=[(old, False)]), \
                 patch.object(study, "draw_graphs"):
                self.assertEqual(study.report(out, []), 730)
            with (out / "accuracy_by_round.csv").open() as f:
                self.assertEqual(list(csv.DictReader(f)), [])

    def test_bad_labels_and_incomplete_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            run = study.Run("clean", 0, 0, "defense", 1)
            (path / "run.json").write_text(json.dumps(dict(dataset="mnist", attack="clean",
                q=0, rho=0, arm="defense", seed=1, persistent_ids=[], device="cpu",
                training_examples=53_996, validation_examples=6_004)))
            label = dict(run_hash=study.PROTOCOL_HASH, arm="defense", seed=1,
                         trust_power=.75, malicious_clients=0)
            (path / "label.json").write_text(json.dumps(dict(label, trust_power=1.0)))
            with self.assertRaisesRegex(ValueError, "calibration"):
                study.read_curve(path, run, True)
            (path / "label.json").write_text(json.dumps(label))
            (path / "rounds.csv").write_text("round,accuracy\n1,10\n3,20\n")
            with self.assertRaisesRegex(ValueError, "exactly rounds"):
                study.read_curve(path, run, True)


if __name__ == "__main__":
    unittest.main()
