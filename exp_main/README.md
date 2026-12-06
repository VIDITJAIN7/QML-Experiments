# Paper-comparison benchmark

The MNIST defense uses the published peer-trust calibration with **trust power 0.75**. The benchmark loads the complete calibrated defense settings and retains the dataset and evaluation settings from the parent protocol. CIFAR-10 uses its existing 1.0 calibration. FedAvg uses an unweighted mean. Attack-condition training uses the original paper-comparison grid and 100-round protocol. [MNIST calibration](../Results_and_Graphs/Non_persistent_attackers_tuned_def/protocol.json) · [Historical benchmark protocol](../Results_and_Graphs/paper_comparison/protocol.json)

| Files | Role |
| --- | --- |
| `paper_comparison.py` | Benchmark, dataset-specific calibration and output paths |
| `experiment_common.py`, `peer_trust_defense.py` | Shared training functions, validation and aggregation |
| `clean_readout.py` | Quantum readout helper used by the shared experiment module |
| `plot_paper_comparison.py`, `plot_consistency_rounds.py` | Comparison plots and per-round reporting |

New run files, tables and graphs go under [results/](results/), relative to this directory, including when the scripts are invoked from another working directory. The benchmark reads the pinned calibration copies under `exp_main/calibration/`. Source datasets and the pinned CULT submodule are shared from the repository root. Every local paper-comparison run records its aggregation method. Defended runs also record their trust exponent and calibration identity in the run metadata, checkpoints and completion marker.

## Shared experiment dependencies

`experiment_common.py` uses its sibling copies of `peer_trust_defense.py`, `clean_readout.py` and `plot_consistency_rounds.py`. The former supplies the peer-trust implementation. The latter two support the analytic readout and round-accuracy reports, respectively.

The pinned CULT source remains a separate checkout, and the Python packages are installed in the project environment. See the [runtime dependency resolution](experiment_common.py#L248) and the [environment setup](../Experiments/mnist_trust_grid/README.md). The MNIST paper benchmark and the consistency CLI defaults both read the published defense values from `calibration/mnist/protocol.json`. Explicit consistency CLI options can override those defaults.

## Paired MNIST clean baselines

The MNIST benchmark starts or resumes ten clean trajectories using the project's memory-guarded control trainer. FedAvg (defense OFF) and calibrated peer trust (defense ON, 0.75) each use seeds 1–5, zero malicious clients, zero activation and 100 rounds. Each seed is assigned the same backend for both arms. Completed local controls are validated and reused. On a full checkout, the 680 historical MNIST attack-condition jobs remain archived. The ten controls are shared across circuit families and activation levels.

With the [Linux training environment](../Experiments/mnist_trust_grid/README.md) active, run the following from the repository root to train just those baselines and refresh the plots.

```bash
python exp_main/paper_comparison.py mnist --baselines-only
```

Control logs, checkpoints and raw round measurements are saved in `exp_main/results/controls/`. Plots use one dotted line for each clean baseline and shading for ±1 sample standard deviation. Each published round mean requires all five seed IDs. Both clean curves appear in every MNIST comparison panel.

Under `exp_main/results/graphs/mnist/`, the `activation_050`, `activation_090` and `activation_100` directories contain one figure per circuit family, with separate OFF/ON panels for the six malicious-client percentages (5%, 10%, 20%, 30%, 40%, 50%). The report reads available local measurements. Broader plotting coverage does not add training jobs. `graphs/mnist_fraction_coverage.csv` lists the completed and missing seeds by condition. `graphs/plotted_means.csv` records the per-round mean and sample SD in percentage points.

To regenerate the reports from existing local files:

```bash
python exp_main/plot_paper_comparison.py
```
