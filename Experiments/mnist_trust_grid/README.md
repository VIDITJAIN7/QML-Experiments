# MNIST peer-trust evaluation

This directory plans the 730-trajectory study, trains the 10 clean controls on Linux, and plots completed trajectories from the repository or an additional measurement directory. The repository's index at commit `864bda6` contains 10 clean controls and 160 eligible attack-condition FedAvg records. The other 560 trajectories require measurements from an independent source. The clean-control runner cannot generate those trajectories.

## Study design

| Parameter | Setting |
| --- | --- |
| Model | Released CULT MNIST QNet, 4 data qubits, 1 ancilla, depth 6 |
| Circuit families in the records | Grover, Pauli rotation, bit-flip, sign-flip |
| Malicious clients out of 20 | 1, 2, 4, 6, 8, 10 (5%, 10%, 20%, 30%, 40%, 50%) |
| Activation rate | 50%, 90%, 100% |
| Aggregation | Peer trust with the published calibrated weights, or full-data FedAvg |
| Pairing | Seeds 1–5 in every cell. Client identities are fixed within a trajectory and matched across conditions at each seed and fraction. |
| Training | 100 rounds, all 20 clients each round, one local epoch, AdamW, learning rate 0.001, weight decay 0.01, batch size 128 |
| Data | The published Dirichlet partition uses alpha 0.9 and partition seed 1. FedAvg trains on all 60,000 images. Peer trust uses 53,996 for training and 6,004 for private client holdouts. Both report accuracy on all 10,000 official test images. |

Four families × 36 attack configurations × five seeds produces 720 trajectories. The two shared clean baselines add 10. The published ON/OFF comparison includes the difference in training-set size shown above. The calibrated trust exponent is **0.75**. The base protocol and the 5 December rerun both record that selection. The report validates the protocol hash and excludes archived defended measurements from the earlier 1.0 calibration.

## Select a remaining setting manually

From the repository root, run this command in a terminal.

```bash
python Experiments/mnist_trust_grid/manual.py
```

Choose the circuit family, malicious-client percentage, activation percentage, defense ON/OFF, and one of the five paired seeds. At each prompt the menu shows the choices with outstanding measurements for the preceding selections. It uses the same record validation and source precedence as the report. Supply `--records DIR` to include additional completed measurements. A sparse checkout can show more outstanding settings than a checkout with all result files.

The command writes one `settings.json` under `Results_and_Graphs/mnist_trust_grid/manual_settings/`. ON includes the complete calibrated peer-trust parameters with `trust_power = 0.75`. OFF selects full-data FedAvg. The file documents a planned trajectory. This command does not launch client training or produce accuracy measurements. The selection remains available until a compatible measured record exists. Type `q` to exit any prompt.

## Plan and report

Run from the repository root with Python 3.10+ and the repository checkout. Only NumPy and Matplotlib are needed for reporting. A standalone report environment can be set up with the following commands.

```bash
python3 -m venv ~/venvs/qfl-mnist
source ~/venvs/qfl-mnist/bin/activate
python -m pip install 'numpy>=1.26' 'matplotlib>=3.7'
python Experiments/mnist_trust_grid/study.py plan
python Experiments/mnist_trust_grid/study.py report
```

Outputs go to `Results_and_Graphs/mnist_trust_grid/`. Use the same `--output PATH` for all commands to select another directory. The report validates each run's identity, roster, data counts, completion marker and 100 consecutive rounds. Each graph has separate OFF/ON panels, a dotted clean baseline for that arm, a line per measured fraction, and shading for one sample standard deviation across the five seeds (denominator 4). A panel states how many of its six fractions were measured. Incomplete groups appear in the coverage log and do not contribute a curve.

| Output | Contents |
| --- | --- |
| `manifest.csv` | All 730 requested trajectories |
| `coverage.csv` | Per-seed completion, backend, source role and exact source directory |
| `accuracy_by_round.csv` | Mean accuracy in percent and sample SD in percentage points, by round and condition |
| `round100.csv` | Final-round mean and sample SD for each complete five-seed group |
| `graphs/*.png` | Twelve figures, one per circuit-family and activation-rate combination |

For additional completed records in the repository's **labelled study format**, pass one or more `--records DIR` options. A study root contains its `protocol.json` and `training/mnist/<family>/<run>/` directories with `label.json`, `run.json`, `complete.json` and `rounds.csv`. The existing clean records under `Results_and_Graphs/Non_persistent_attackers_tuned_def/training/` illustrate the format. The scientific identity and the trust exponent in each defended label must match the selected calibration. Source precedence is local clean reruns, supplied studies in argument order, the published named study, and finally eligible earlier FedAvg runs. Existing and freshly generated results can be distinguished in `coverage.csv` by source path and backend.

```bash
python Experiments/mnist_trust_grid/study.py report --records /path/to/labelled-study --require-complete
```

With `--require-complete`, the report still writes its outputs and returns exit status 2 if any requested trajectory is missing.

## Rerun the clean baselines on Linux

Use the project's working CUDA Python environment, or install the scientific dependencies into the virtual environment above. The command below uses the Torch and CUDA wheel versions recorded in the original protocol and requires a compatible NVIDIA driver. The pinned CULT submodule provides the released model and client code. The runner verifies the source hashes before training.

```bash
git submodule update --init CULT
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'numpy<2.3' 'pennylane==0.41.1' 'pennylane-lightning==0.41.1' 'autoray<0.8' 'scikit-learn==1.7.0' scipy 'matplotlib>=3.7' tensorboardX
python Experiments/mnist_trust_grid/controls.py
python Experiments/mnist_trust_grid/study.py report
```

The launcher uses a systemd user scope with cgroup v2 memory accounting. It sets an aggregate RAM ceiling from Linux `MemAvailable` minus **10 GiB**, disables swap for the scope, and admits workers using an 8 GiB estimate per process. It pins disjoint sets of four physical cores per worker. On a single RTX 4500 it admits one CUDA process at a time, caps the Torch allocator using actual free VRAM minus **5 GiB** and a further 1 GiB allowance, and schedules other trajectories on the CPU. A one-second monitor stops the workers if available RAM or VRAM crosses the reserve. Other software and allocations outside PyTorch can cause temporary dips between samples.

Both arms of a clean seed use the same backend. The assignment is saved in `controls/devices.json`. Use `--cpu-only` for a fresh CPU-only run, `--workers N` to limit process count, `--threads N` to change cores per worker, and `--ram-per-worker-gib N` to adjust the admission estimate. If the machine has a pre-existing systemd service or container cap, its lower limit also applies.

`controls/launcher.log` records worker starts, completions and failures. Each trajectory has its own `training.log` and `rounds.csv`. The original training loop checkpoints after round 1 and every fifth round. Rerunning the same command resumes interrupted trajectories and skips verified completions. Source and model definitions are imported from their existing locations. Fresh run outputs stay under the selected output directory. The original data loader can prepare its usual MNIST cache under `data/.consistency_cache/` on first use.

```bash
python -m unittest discover -s Experiments/mnist_trust_grid -p 'test_*.py'
```
