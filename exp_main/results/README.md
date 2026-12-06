# Experiment results

The paper-comparison benchmark writes per-run settings, round metrics, checkpoints and final models under `mnist/` or `cifar/`. Each dataset's `calibration.json` identifies the defense. The paired clean MNIST controls, including logs, checkpoints and per-seed round accuracies, are saved under `controls/`. Their five-seed mean and sample SD appear in `graphs/plotted_means.csv`. The comparison plots and coverage tables are saved under `graphs/`. The consistency study uses `consistency/` for its default outputs.

The archived 1.0 measurements live in [the original results directory](../../Results_and_Graphs/paper_comparison). Changing the output location does not copy, relabel or automatically resubmit those historical jobs.
