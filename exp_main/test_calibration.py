"""Checks for dataset calibration, saved record identity and result isolation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import paper_comparison as benchmark


class CalibrationTests(unittest.TestCase):
    def test_calibrated_defense_and_dataset_scope(self):
        mnist = benchmark.load_config("mnist")
        cifar = benchmark.load_config("cifar")
        self.assertEqual(cifar["trust_power"], 1.0)
        self.assertEqual(mnist["eval_batch_size"], cifar["eval_batch_size"])
        pub = json.loads((benchmark.MNIST_STUDY / "protocol.json").read_text())
        self.assertEqual({k: mnist[k] for k in pub["defence"]}, pub["defence"])
        self.assertEqual(mnist["protocol_hash"], pub["run_hash"])
        # The configuration constructor itself uses no tensors.
        with patch.object(benchmark.core.defence_module, "_ensure_backend"):
            detector = benchmark.core.PeerTrustDefense(mnist)
        self.assertEqual(detector.cfg["trust_power"], .75)
        self.assertEqual(benchmark.OUT, Path(benchmark.__file__).resolve().parent / "results")

    def test_consistency_defaults_match_mnist_calibration(self):
        expected = json.loads(benchmark.core.MNIST_PROTOCOL.read_text())["defence"]
        args = vars(benchmark.core.parse_args([]))
        self.assertEqual({key: args[key] for key in expected}, expected)
        override = benchmark.core.parse_args(["--trust-power", "0.9"])
        self.assertEqual(override.trust_power, 0.9)
        self.assertEqual(override.initial_trust, expected["initial_trust"])

    def test_archived_completion_is_separate_from_local_output(self):
        cfg = benchmark.load_config("mnist")
        job = ("clean", 0., 0., 1, "defense")
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "results"
            archive = Path(tmp) / "archive"
            with patch.object(benchmark, "OUT", local), patch.object(benchmark, "HISTORICAL_RESULTS", archive):
                path = benchmark.folder("mnist", job)
                original = archive / path.relative_to(local) / "complete.json"
                benchmark.core.atomic_json(original, {"rounds": 100})
                self.assertEqual(benchmark.outstanding("mnist", [job], cfg), ([], 1))
                self.assertFalse(local.exists())
                self.assertEqual(json.loads(original.read_text()), {"rounds": 100})

                identity = benchmark.calibration_record(cfg, "defense")
                benchmark.core.atomic_json(path / "run.json",
                    dict(dataset="mnist", arm="defense", aggregation_config=identity))
                benchmark.core.atomic_json(path / "complete.json", dict(aggregation_config=identity))
                self.assertEqual(benchmark.outstanding("mnist", [job], cfg), ([], 0))
                prior = dict(identity, trust_power=1.0)
                benchmark.core.atomic_json(path / "complete.json", dict(aggregation_config=prior))
                with self.assertRaisesRegex(ValueError, "calibration differs"):
                    benchmark.outstanding("mnist", [job], cfg)


if __name__ == "__main__":
    unittest.main()
