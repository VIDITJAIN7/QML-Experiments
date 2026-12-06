# Full consistency experiment sweep

The project is installed at `/home/icl1/Desktop/Projects_Vidit/QML Project`.
Repository commit: `bde61f56d4138a058d229648a60836bbcf281c7c`.
The six modular experiment files are unchanged from that commit. The private
ChatGPT Library ZIP could not be retrieved, so equivalence to that ZIP is unverified.
The complete CULT dependency is pinned to
`30570586cfe2cc0984434da6cb1ec6a9483d86c5`.

## Active full run

Started: **13 November 2026, 20:41 Dubai time**.

Scope: four attacks, 18 settings, five seeds, FedAvg and defence, 100 rounds:
**720 trajectories / 72,000 total federated rounds**. All MNIST training and test
data are used as specified by the unchanged experiment code.

24 CPU workers use four physical cores each, covering all 96 physical cores of
the AMD Ryzen Threadripper PRO 7995WX. CUDA is unavailable because the installed
NVIDIA driver is not functioning. The virtual environment has CPU PyTorch.

- [Current process status](full_run_status.json)
- [Full execution log](consistency_full_20261113T164103Z.log)
- [Scientific protocol](../Results_and_Graphs/peer_trust/16f6608b359ff49c/protocol.json)
- [Final summary — appears when the sweep finishes](../Results_and_Graphs/peer_trust/16f6608b359ff49c/summary.md)

The supervisor writes the exit code and finish time to `full_run_status.json`.
The experiment runner writes resumable checkpoints every five rounds. Keep the
machine awake for the run. To watch the log:

```bash
cd '/home/icl1/Desktop/Projects_Vidit/QML Project'
tail -f Logs/consistency_full_20261113T164103Z.log
```

If interrupted, resume the same scientific configuration and source with:

```bash
cd '/home/icl1/Desktop/Projects_Vidit/QML Project'
.venv/bin/python -u Logs/run_full_experiments.py
```

## Measured estimate

A full-load benchmark used 24 simultaneous workers and completed all 48 requested
one-round trajectories with zero failed jobs. Mean round time was 11.615 seconds.
The simple projection is `720 × 100 × 11.615 / 24 = 9.68 hours`.
Allow **10–14 hours** for the full run, including uncertainty in later-round
attack histories, peer-review demand, checkpoints and sustained system load.
This suggests **14 November, about 06:40–10:40 Dubai time** if uninterrupted.

This is a one-round benchmark projection, not a completion guarantee. The
benchmark output is separate from the full sweep and does not count as the
requested final scientific result.

- [Benchmark log](benchmark_24workers_20261113.log)
- [Measured runtime data](runtime_estimate_20261113.json)
- [Installation provenance and source hashes](install_provenance.json)
- [Installed Python packages](../requirements-local.lock.txt)

Validation completed: dependency consistency, syntax of all six experiment files,
finite forward/backward results for all five circuit variants, an eight-trajectory
end-to-end preflight, and the 48-trajectory maximum-load benchmark. The quoted
30-check suite was not included in the supplied repository and was not rerun.
