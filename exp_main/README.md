# Paper-comparison benchmark

The MNIST defense uses the published peer-trust calibration with **trust power 0.75**. The benchmark loads the complete calibrated defense settings and retains the dataset and evaluation settings from the parent protocol. CIFAR-10 uses its existing 1.0 calibration. FedAvg uses an unweighted mean. The original paper-comparison grid and the 100-round training protocol are preserved. [MNIST calibration](../Results_and_Graphs/Non_persistent_attackers_tuned_def/protocol.json) · [Historical benchmark protocol](../Results_and_Graphs/paper_comparison/protocol.json)

| Files | Role |
| --- | --- |
| `paper_comparison.py` | Benchmark, dataset-specific calibration and output paths |
| `experiment_common.py`, `peer_trust_defense.py` | Shared training functions, validation and aggregation |
| `clean_readout.py` | Quantum readout helper used by the shared experiment module |
| `plot_paper_comparison.py`, `plot_consistency_rounds.py` | Comparison plots and per-round reporting |

New run files, tables and graphs go under [results/](results/), relative to this directory, including when the scripts are invoked from another working directory. Source datasets and published calibration files are still read from the repository root. Every local paper-comparison run records its aggregation method. Defended runs also record their trust exponent and calibration identity in the run metadata, checkpoints and completion marker.

The scheduler reports local and historical completions separately. It skips completed historical jobs when deciding what to submit. The comparison plotter reads only local measurements and checks the calibration before plotting them. On a checkout with all 685 historical MNIST completions, the benchmark writes its calibration record and schedules zero fresh MNIST jobs. Any new measurements stay separate from the [archived 1.0 results](../Results_and_Graphs/paper_comparison).
