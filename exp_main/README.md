# Historical paper-comparison benchmark

This directory contains the Python source for the paper-comparison study that produced the archived MNIST circuit-condition measurements. The study used a peer-trust exponent of **1.0**, 20 clients, 100 rounds and five seeds. Its design varied the client fraction at 90% activation and the activation rate at a 20% client fraction. The [recorded protocol](../Results_and_Graphs/paper_comparison/protocol.json) identifies its scientific sources by SHA-256.

| Files | Role |
| --- | --- |
| `paper_comparison.py` | Historical benchmark and its dataset, calibration and results paths |
| `experiment_common.py`, `peer_trust_defense.py` | Shared training functions, validation and aggregation |
| `clean_readout.py` | Quantum readout helper used by the shared experiment module |
| `plot_paper_comparison.py`, `plot_consistency_rounds.py` | Comparison plots and per-round reporting |

The three scientific sources are byte-for-byte copies of the files identified in the protocol. The [archive manifest](../Archive/2026-12-05_earlier_experiment_code/manifest.json) records their original locations. The per-round plotter reports its current source location in generated reports.

The Python files import their sibling modules from this directory when used as scripts. Data, the pinned CULT checkout, calibration and results resolve from the repository root. The comparison continues to use [Results_and_Graphs/paper_comparison](../Results_and_Graphs/paper_comparison) for measurements and graphs. The later [0.75 calibration](../Results_and_Graphs/Non_persistent_attackers_tuned_def/protocol.json) belongs to a separate study.
