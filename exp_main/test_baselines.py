"""Regression tests for clean-baseline execution and MNIST figure coverage."""
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import mnist_baselines
import paper_comparison as benchmark
import plot_paper_comparison as report


class BaselineTests(unittest.TestCase):
    def test_baseline_only_trains_controls_and_calls_plotter(self):
        for flag in (["--baselines-only"], []):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                with patch.object(benchmark, "OUT", out), \
                     patch.object(sys, "argv", ["benchmark", "mnist", *flag]), \
                     patch.object(mnist_baselines, "ensure") as clean, \
                     patch.object(benchmark, "run_comparison") as sweep, \
                     patch.object(benchmark.subprocess, "run") as plot:
                    benchmark.main()
                clean.assert_called_once_with(out)
                self.assertEqual(sweep.call_count, 0 if flag else 1)
                self.assertEqual(Path(plot.call_args.args[0][-1]).name, "plot_paper_comparison.py")
                self.assertTrue((out / "mnist/calibration.json").is_file())

    def test_only_missing_controls_launch_training(self):
        full = {arm: dict.fromkeys(mnist_baselines.SEEDS) for arm in mnist_baselines.ARMS}
        out = Path("/example/results")
        with patch.object(mnist_baselines, "curves", return_value=full), \
             patch.object(mnist_baselines.subprocess, "run") as launch:
            mnist_baselines.ensure(out)
            launch.assert_not_called()
        with patch.object(mnist_baselines, "curves", side_effect=[{"fedavg": {}, "defense": {}}, full]), \
             patch.object(mnist_baselines.subprocess, "run") as launch:
            mnist_baselines.ensure(out)
            self.assertEqual(Path(launch.call_args.args[0][2]).name, "controls.py")
            self.assertEqual(launch.call_args.args[0][-1], str(out))

    def test_exact_seeds_and_sample_sd(self):
        data = {i: float(i) for i in range(1, 6)}
        self.assertEqual(report.paired_summary(data), (3., math.sqrt(2.5)))
        data[6] = data.pop(1)
        self.assertIsNone(report.paired_summary(data))

    def test_both_dotted_baselines_and_six_shares_on_each_mnist_panel(self):
        curves = {}
        pts = np.array([[1, 100], [10, 90], [2, 1]])
        for arm in mnist_baselines.ARMS:
            curves["mnist", "clean", 0., 0., arm] = pts
            for rho in report.ACTIVATIONS:
                for q in report.QS:
                    curves["mnist", "grover", q, rho, arm] = pts
        for rho in (.5, .9, 1.):
            fig = report.figure(curves, "grover", "q", "test", {"mnist": {"trust_power": .75}}, rho)
            try:
                for ax in fig.axes:
                    self.assertEqual(len(ax.lines), 8)
                    self.assertEqual(sum(line.get_linestyle() == ":" for line in ax.lines), 2)
                    self.assertEqual(len(ax.collections), 8)
            finally:
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
