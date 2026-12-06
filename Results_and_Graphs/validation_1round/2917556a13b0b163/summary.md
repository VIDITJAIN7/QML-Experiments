# MNIST circuit-attack experiment summary

Completed trajectories: **8/8**. Requested seeds per setting: **1**; rounds: **1**.
Only completed trajectories enter means. Every table reports its actual sample count. Unstarted groups are absent; a partial group is not a finished five-run result.

Values are mean +/- sample standard deviation across seeds; CSV files also contain Student-t 95% confidence-interval half-widths. Percent units are used below.

Server validation samples: **0**. Client-local holdout fraction: **10%**. Report policy: **honest**. Each client keeps its own holdout private; the server receives aggregate statistics only. Both arms use the same local training/holdout split. Test images only measure classification performance.

This is a proposed hybrid of FFL+AD-style peer verification, dynamic trust, and DBSCAN audits of client/reviewer models. Gupta et al. (ECAI 2023, DOI 10.3233/FAIA230365) do not use persistent trust history. Shi et al. (TIFS 2026, DOI 10.1109/TIFS.2026.3714274) use a server validation set; this adaptation moves that comparison to clients. Their published guarantees/results do not apply automatically to this hybrid. Reviewers start unverified; sufficiently honest and independently supported reviewers are required, and 50% corruption remains a stress test.

The ratio grid follows Table 1 and Figure 2. Figure 2 used MUD-HoG in the paper; these experiments use a paired FedAvg control and the new defense, so their numbers are not an exact reproduction of that figure.

## Classification results

| Attack | q (%) | rho (%) | Arm | Completed/expected | Test accuracy (%) |
|---|---:|---:|---|---:|---:|
| bitflip | 20 | 90 | defense | 1/1 | 9.82 (SD undefined) |
| bitflip | 20 | 90 | fedavg | 1/1 | 9.82 (SD undefined) |
| grover | 20 | 90 | defense | 1/1 | 9.82 (SD undefined) |
| grover | 20 | 90 | fedavg | 1/1 | 9.82 (SD undefined) |
| noise | 20 | 90 | defense | 1/1 | 9.82 (SD undefined) |
| noise | 20 | 90 | fedavg | 1/1 | 9.82 (SD undefined) |
| signflip | 20 | 90 | defense | 1/1 | 9.82 (SD undefined) |
| signflip | 20 | 90 | fedavg | 1/1 | 9.82 (SD undefined) |

## Paired defense improvement

Positive values mean higher test accuracy with the defense, comparing matching seeds.

| Attack | q (%) | rho (%) | Paired seeds/expected | Gain (percentage points) |
|---|---:|---:|---:|---:|
| bitflip | 20 | 90 | 1/1 | 0.00 |
| grover | 20 | 90 | 1/1 | 0.00 |
| noise | 20 | 90 | 1/1 | 0.00 |
| signflip | 20 | 90 | 1/1 | 0.00 |

## Validation detector

Each decision concerns one submitted client update. A positive prediction is a **rejected update**; downweighting without rejection does not count as a detection. Quarantine for insufficient peer evidence also counts as rejection, and is separately identified in clients.csv; it is not proof that a client is malicious. A ground-truth positive is a round where S1 was active or S2 changed the submitted delta. These labels are used only for evaluation after the decision.

- Frequency = (TP + FP) / all evaluated client-rounds.
- Accuracy = (TP + TN) / all evaluated client-rounds.
- Balanced accuracy = (recall + specificity) / 2.
- Precision = TP / (TP + FP); recall = TP / (TP + FN); FPR = FP / (FP + TN).

Undefined rates remain N/A. Per-rate sample counts in detector_summary.csv may be smaller than the number of completed runs. Ordinary accuracy can be high when attacks are rare; interpret it with balanced accuracy, precision, recall and FPR. Persistent-attacker identity metrics are separate columns in summary.csv.

| Attack | q (%) | rho (%) | Runs | Flag frequency (%) | Accuracy (%) | Balanced accuracy (%) | Precision (%) | Recall (%) | FPR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bitflip | 20 | 90 | 1/1 | 0.00 (SD undefined) | 80.00 (SD undefined) | 50.00 (SD undefined) | N/A | 0.00 (SD undefined) | 0.00 (SD undefined) |
| grover | 20 | 90 | 1/1 | 0.00 (SD undefined) | 80.00 (SD undefined) | 50.00 (SD undefined) | N/A | 0.00 (SD undefined) | 0.00 (SD undefined) |
| noise | 20 | 90 | 1/1 | 0.00 (SD undefined) | 80.00 (SD undefined) | 50.00 (SD undefined) | N/A | 0.00 (SD undefined) | 0.00 (SD undefined) |
| signflip | 20 | 90 | 1/1 | 0.00 (SD undefined) | 80.00 (SD undefined) | 50.00 (SD undefined) | N/A | 0.00 (SD undefined) | 0.00 (SD undefined) |

## Graphs

### Accuracy vs q

![accuracy_vs_q](accuracy_vs_q.png)

[Vector PDF](accuracy_vs_q.pdf)

### Accuracy vs rho

![accuracy_vs_rho](accuracy_vs_rho.png)

[Vector PDF](accuracy_vs_rho.pdf)

### Detector validation

![detector_validation](detector_validation.png)

[Vector PDF](detector_validation.pdf)

### Detector over rounds

![detector_over_rounds](detector_over_rounds.png)

[Vector PDF](detector_over_rounds.pdf)

### Trust over rounds

![trust_over_rounds](trust_over_rounds.png)

[Vector PDF](trust_over_rounds.pdf)

## Machine-readable outputs

- summary.csv: full per-setting statistics, per-class accuracy and detection rates.
- detector_summary.csv: defense-only detection statistics and event totals.
- paired_defense_gain_pp.csv: paired improvement across matching seeds.
- round_means.csv: learning curves and per-round detector statistics.
- runs.csv: final results for every completed trajectory.
- Each run folder: rounds.csv, clients.csv, peer_reports.csv, final_model.pt and configuration.
- clients.csv: model trust, reviewer credibility, committee membership and cluster flags.
- peer_reports.csv: round/owner/reviewer-tagged aggregate statistics; no private examples.
- Timing/communication columns: local training seconds, client validation seconds, server logic seconds, validation image counts, request counts and extra protocol bytes.
