# Folder structure

| Folder | Contents |
| --- | --- |
| `Experiments/` | MNIST training, defence calibration, evaluation, plotting, and tests. |
| `Results_and_Graphs/` | Per-seed measurements, checkpoints, graphs, and downloadable ZIPs. The named tuned study keeps each rerun in its own folder. |
| `Archive/` | Earlier experiment code with its file manifest, plus a snapshot of local-only files from the upstream checkout. |
| `CULT/` | The upstream research code, pinned to a Git revision as a submodule. |
| `CULT-Original/` | The original reference files included with this project. |
| `Docs/` | Research notes and reference papers. |
| `Logs/` | Run logs, timings, and installation records. |
| `data/` | MNIST and CIFAR-10 inputs and prepared MNIST arrays. |
| `.venv/` | The Python environments from the development machine. Large binaries and arrays use Git LFS. |
