# MNIST circuit-attack experiment summary

Completed trajectories: **720/720**. Requested seeds per setting: **5**; rounds: **100**.
Only completed trajectories enter means. Every table reports its actual sample count. Unstarted groups are absent; a partial group is not a finished five-run result.

Values are mean +/- sample standard deviation across seeds; CSV files also contain Student-t 95% confidence-interval half-widths. Percent units are used below.

Server validation samples: **0**. Client-local holdout fraction: **10%**. Report policy: **honest**. Each client keeps its own holdout private; the server receives aggregate statistics only. Both arms use the same local training/holdout split. Test images only measure classification performance.

This is a proposed hybrid of FFL+AD-style peer verification, dynamic trust, and DBSCAN audits of client/reviewer models. Gupta et al. (ECAI 2023, DOI 10.3233/FAIA230365) do not use persistent trust history. Shi et al. (TIFS 2026, DOI 10.1109/TIFS.2026.3714274) use a server validation set; this adaptation moves that comparison to clients. Their published guarantees/results do not apply automatically to this hybrid. Reviewers start unverified; sufficiently honest and independently supported reviewers are required, and 50% corruption remains a stress test.

The ratio grid follows Table 1 and Figure 2. Figure 2 used MUD-HoG in the paper; these experiments use a paired FedAvg control and the new defense, so their numbers are not an exact reproduction of that figure.

## Classification results

| Attack | q (%) | rho (%) | Arm | Completed/expected | Test accuracy (%) |
|---|---:|---:|---|---:|---:|
| bitflip | 0 | 90 | defense | 5/5 | 92.36 +/- 1.82 |
| bitflip | 0 | 90 | fedavg | 5/5 | 92.66 +/- 2.01 |
| bitflip | 5 | 90 | defense | 5/5 | 92.75 +/- 2.83 |
| bitflip | 5 | 90 | fedavg | 5/5 | 91.43 +/- 3.05 |
| bitflip | 10 | 90 | defense | 5/5 | 92.94 +/- 2.40 |
| bitflip | 10 | 90 | fedavg | 5/5 | 92.06 +/- 2.67 |
| bitflip | 20 | 0 | defense | 5/5 | 92.71 +/- 1.66 |
| bitflip | 20 | 0 | fedavg | 5/5 | 92.64 +/- 2.00 |
| bitflip | 20 | 5 | defense | 5/5 | 91.94 +/- 2.08 |
| bitflip | 20 | 5 | fedavg | 5/5 | 91.51 +/- 3.63 |
| bitflip | 20 | 10 | defense | 5/5 | 91.89 +/- 2.27 |
| bitflip | 20 | 10 | fedavg | 5/5 | 91.68 +/- 3.10 |
| bitflip | 20 | 20 | defense | 5/5 | 91.39 +/- 2.58 |
| bitflip | 20 | 20 | fedavg | 5/5 | 91.24 +/- 3.25 |
| bitflip | 20 | 30 | defense | 5/5 | 91.92 +/- 2.10 |
| bitflip | 20 | 30 | fedavg | 5/5 | 90.29 +/- 2.86 |
| bitflip | 20 | 40 | defense | 5/5 | 90.40 +/- 3.05 |
| bitflip | 20 | 40 | fedavg | 5/5 | 80.21 +/- 21.41 |
| bitflip | 20 | 50 | defense | 5/5 | 89.23 +/- 5.28 |
| bitflip | 20 | 50 | fedavg | 5/5 | 86.67 +/- 7.94 |
| bitflip | 20 | 60 | defense | 5/5 | 91.87 +/- 5.43 |
| bitflip | 20 | 60 | fedavg | 5/5 | 89.32 +/- 7.40 |
| bitflip | 20 | 70 | defense | 5/5 | 93.24 +/- 2.80 |
| bitflip | 20 | 70 | fedavg | 5/5 | 91.24 +/- 2.22 |
| bitflip | 20 | 80 | defense | 5/5 | 92.97 +/- 2.31 |
| bitflip | 20 | 80 | fedavg | 5/5 | 89.63 +/- 6.14 |
| bitflip | 20 | 90 | defense | 5/5 | 93.05 +/- 1.87 |
| bitflip | 20 | 90 | fedavg | 5/5 | 90.49 +/- 2.48 |
| bitflip | 20 | 100 | defense | 5/5 | 93.04 +/- 2.07 |
| bitflip | 20 | 100 | fedavg | 5/5 | 83.16 +/- 8.74 |
| bitflip | 30 | 90 | defense | 5/5 | 92.44 +/- 3.09 |
| bitflip | 30 | 90 | fedavg | 5/5 | 89.54 +/- 5.02 |
| bitflip | 40 | 90 | defense | 5/5 | 91.50 +/- 3.31 |
| bitflip | 40 | 90 | fedavg | 5/5 | 80.95 +/- 10.81 |
| bitflip | 50 | 90 | defense | 5/5 | 89.75 +/- 5.33 |
| bitflip | 50 | 90 | fedavg | 5/5 | 73.59 +/- 9.30 |
| grover | 0 | 90 | defense | 5/5 | 92.36 +/- 1.82 |
| grover | 0 | 90 | fedavg | 5/5 | 92.66 +/- 2.01 |
| grover | 5 | 90 | defense | 5/5 | 90.33 +/- 4.99 |
| grover | 5 | 90 | fedavg | 5/5 | 91.07 +/- 2.67 |
| grover | 10 | 90 | defense | 5/5 | 92.58 +/- 3.02 |
| grover | 10 | 90 | fedavg | 5/5 | 92.47 +/- 3.17 |
| grover | 20 | 0 | defense | 5/5 | 92.45 +/- 1.77 |
| grover | 20 | 0 | fedavg | 5/5 | 92.66 +/- 1.99 |
| grover | 20 | 5 | defense | 5/5 | 92.20 +/- 2.01 |
| grover | 20 | 5 | fedavg | 5/5 | 91.51 +/- 3.68 |
| grover | 20 | 10 | defense | 5/5 | 91.85 +/- 2.26 |
| grover | 20 | 10 | fedavg | 5/5 | 91.77 +/- 3.20 |
| grover | 20 | 20 | defense | 5/5 | 91.17 +/- 2.62 |
| grover | 20 | 20 | fedavg | 5/5 | 90.15 +/- 3.90 |
| grover | 20 | 30 | defense | 5/5 | 92.17 +/- 1.60 |
| grover | 20 | 30 | fedavg | 5/5 | 90.38 +/- 2.80 |
| grover | 20 | 40 | defense | 5/5 | 91.13 +/- 3.04 |
| grover | 20 | 40 | fedavg | 5/5 | 80.16 +/- 21.35 |
| grover | 20 | 50 | defense | 5/5 | 90.35 +/- 4.65 |
| grover | 20 | 50 | fedavg | 5/5 | 88.86 +/- 4.50 |
| grover | 20 | 60 | defense | 5/5 | 91.84 +/- 5.42 |
| grover | 20 | 60 | fedavg | 5/5 | 89.81 +/- 7.36 |
| grover | 20 | 70 | defense | 5/5 | 93.23 +/- 2.50 |
| grover | 20 | 70 | fedavg | 5/5 | 90.99 +/- 2.20 |
| grover | 20 | 80 | defense | 5/5 | 92.90 +/- 2.39 |
| grover | 20 | 80 | fedavg | 5/5 | 90.34 +/- 4.81 |
| grover | 20 | 90 | defense | 5/5 | 92.85 +/- 2.53 |
| grover | 20 | 90 | fedavg | 5/5 | 91.20 +/- 2.00 |
| grover | 20 | 100 | defense | 5/5 | 92.64 +/- 2.37 |
| grover | 20 | 100 | fedavg | 5/5 | 81.99 +/- 10.46 |
| grover | 30 | 90 | defense | 5/5 | 92.64 +/- 3.27 |
| grover | 30 | 90 | fedavg | 5/5 | 89.60 +/- 4.66 |
| grover | 40 | 90 | defense | 5/5 | 92.01 +/- 3.50 |
| grover | 40 | 90 | fedavg | 5/5 | 77.23 +/- 17.13 |
| grover | 50 | 90 | defense | 5/5 | 89.91 +/- 5.32 |
| grover | 50 | 90 | fedavg | 5/5 | 76.97 +/- 8.52 |
| noise | 0 | 90 | defense | 5/5 | 92.45 +/- 1.76 |
| noise | 0 | 90 | fedavg | 5/5 | 92.65 +/- 1.97 |
| noise | 5 | 90 | defense | 5/5 | 92.37 +/- 2.13 |
| noise | 5 | 90 | fedavg | 5/5 | 90.49 +/- 3.87 |
| noise | 10 | 90 | defense | 5/5 | 88.56 +/- 8.52 |
| noise | 10 | 90 | fedavg | 5/5 | 86.22 +/- 9.80 |
| noise | 20 | 0 | defense | 5/5 | 92.60 +/- 1.75 |
| noise | 20 | 0 | fedavg | 5/5 | 92.66 +/- 2.00 |
| noise | 20 | 5 | defense | 5/5 | 91.93 +/- 2.12 |
| noise | 20 | 5 | fedavg | 5/5 | 91.70 +/- 2.70 |
| noise | 20 | 10 | defense | 5/5 | 91.85 +/- 2.22 |
| noise | 20 | 10 | fedavg | 5/5 | 91.87 +/- 2.53 |
| noise | 20 | 20 | defense | 5/5 | 92.17 +/- 1.80 |
| noise | 20 | 20 | fedavg | 5/5 | 91.08 +/- 2.22 |
| noise | 20 | 30 | defense | 5/5 | 92.02 +/- 2.04 |
| noise | 20 | 30 | fedavg | 5/5 | 90.15 +/- 2.90 |
| noise | 20 | 40 | defense | 5/5 | 90.56 +/- 3.00 |
| noise | 20 | 40 | fedavg | 5/5 | 80.63 +/- 21.64 |
| noise | 20 | 50 | defense | 5/5 | 91.02 +/- 3.27 |
| noise | 20 | 50 | fedavg | 5/5 | 87.26 +/- 5.70 |
| noise | 20 | 60 | defense | 5/5 | 92.19 +/- 4.64 |
| noise | 20 | 60 | fedavg | 5/5 | 91.53 +/- 4.28 |
| noise | 20 | 70 | defense | 5/5 | 93.05 +/- 2.86 |
| noise | 20 | 70 | fedavg | 5/5 | 89.72 +/- 5.22 |
| noise | 20 | 80 | defense | 5/5 | 91.02 +/- 4.96 |
| noise | 20 | 80 | fedavg | 5/5 | 91.08 +/- 2.73 |
| noise | 20 | 90 | defense | 5/5 | 92.63 +/- 2.81 |
| noise | 20 | 90 | fedavg | 5/5 | 88.96 +/- 2.96 |
| noise | 20 | 100 | defense | 5/5 | 93.11 +/- 2.17 |
| noise | 20 | 100 | fedavg | 5/5 | 89.03 +/- 2.45 |
| noise | 30 | 90 | defense | 5/5 | 92.45 +/- 3.14 |
| noise | 30 | 90 | fedavg | 5/5 | 86.15 +/- 12.50 |
| noise | 40 | 90 | defense | 5/5 | 92.02 +/- 3.32 |
| noise | 40 | 90 | fedavg | 5/5 | 80.09 +/- 6.84 |
| noise | 50 | 90 | defense | 5/5 | 89.65 +/- 4.94 |
| noise | 50 | 90 | fedavg | 5/5 | 76.25 +/- 10.24 |
| signflip | 0 | 90 | defense | 5/5 | 92.47 +/- 1.75 |
| signflip | 0 | 90 | fedavg | 5/5 | 92.64 +/- 2.01 |
| signflip | 5 | 90 | defense | 5/5 | 90.61 +/- 5.11 |
| signflip | 5 | 90 | fedavg | 5/5 | 91.06 +/- 2.61 |
| signflip | 10 | 90 | defense | 5/5 | 92.65 +/- 2.97 |
| signflip | 10 | 90 | fedavg | 5/5 | 92.32 +/- 2.58 |
| signflip | 20 | 0 | defense | 5/5 | 92.47 +/- 1.75 |
| signflip | 20 | 0 | fedavg | 5/5 | 92.64 +/- 2.01 |
| signflip | 20 | 5 | defense | 5/5 | 92.00 +/- 2.03 |
| signflip | 20 | 5 | fedavg | 5/5 | 91.58 +/- 3.66 |
| signflip | 20 | 10 | defense | 5/5 | 91.87 +/- 2.20 |
| signflip | 20 | 10 | fedavg | 5/5 | 91.69 +/- 3.21 |
| signflip | 20 | 20 | defense | 5/5 | 91.41 +/- 2.43 |
| signflip | 20 | 20 | fedavg | 5/5 | 90.43 +/- 3.37 |
| signflip | 20 | 30 | defense | 5/5 | 92.52 +/- 1.68 |
| signflip | 20 | 30 | fedavg | 5/5 | 90.28 +/- 2.84 |
| signflip | 20 | 40 | defense | 5/5 | 90.98 +/- 2.97 |
| signflip | 20 | 40 | fedavg | 5/5 | 80.12 +/- 21.35 |
| signflip | 20 | 50 | defense | 5/5 | 89.70 +/- 4.96 |
| signflip | 20 | 50 | fedavg | 5/5 | 87.64 +/- 5.14 |
| signflip | 20 | 60 | defense | 5/5 | 91.70 +/- 5.82 |
| signflip | 20 | 60 | fedavg | 5/5 | 89.43 +/- 6.78 |
| signflip | 20 | 70 | defense | 5/5 | 93.36 +/- 2.72 |
| signflip | 20 | 70 | fedavg | 5/5 | 90.82 +/- 2.89 |
| signflip | 20 | 80 | defense | 5/5 | 92.81 +/- 2.62 |
| signflip | 20 | 80 | fedavg | 5/5 | 89.62 +/- 6.05 |
| signflip | 20 | 90 | defense | 5/5 | 92.82 +/- 2.58 |
| signflip | 20 | 90 | fedavg | 5/5 | 90.26 +/- 2.93 |
| signflip | 20 | 100 | defense | 5/5 | 92.81 +/- 1.75 |
| signflip | 20 | 100 | fedavg | 5/5 | 86.18 +/- 5.35 |
| signflip | 30 | 90 | defense | 5/5 | 92.34 +/- 3.02 |
| signflip | 30 | 90 | fedavg | 5/5 | 88.90 +/- 4.49 |
| signflip | 40 | 90 | defense | 5/5 | 91.66 +/- 3.46 |
| signflip | 40 | 90 | fedavg | 5/5 | 81.21 +/- 6.46 |
| signflip | 50 | 90 | defense | 5/5 | 89.70 +/- 5.45 |
| signflip | 50 | 90 | fedavg | 5/5 | 76.57 +/- 7.29 |

## Paired defense improvement

Positive values mean higher test accuracy with the defense, comparing matching seeds.

| Attack | q (%) | rho (%) | Paired seeds/expected | Gain (percentage points) |
|---|---:|---:|---:|---:|
| bitflip | 0 | 90 | 5/5 | -0.30 +/- 0.89 |
| bitflip | 5 | 90 | 5/5 | 1.31 +/- 1.14 |
| bitflip | 10 | 90 | 5/5 | 0.88 +/- 0.64 |
| bitflip | 20 | 0 | 5/5 | 0.07 +/- 0.99 |
| bitflip | 20 | 5 | 5/5 | 0.43 +/- 2.65 |
| bitflip | 20 | 10 | 5/5 | 0.21 +/- 1.74 |
| bitflip | 20 | 20 | 5/5 | 0.15 +/- 3.04 |
| bitflip | 20 | 30 | 5/5 | 1.62 +/- 2.53 |
| bitflip | 20 | 40 | 5/5 | 10.19 +/- 20.07 |
| bitflip | 20 | 50 | 5/5 | 2.56 +/- 2.99 |
| bitflip | 20 | 60 | 5/5 | 2.55 +/- 2.01 |
| bitflip | 20 | 70 | 5/5 | 2.00 +/- 1.28 |
| bitflip | 20 | 80 | 5/5 | 3.34 +/- 4.01 |
| bitflip | 20 | 90 | 5/5 | 2.56 +/- 1.94 |
| bitflip | 20 | 100 | 5/5 | 9.88 +/- 8.43 |
| bitflip | 30 | 90 | 5/5 | 2.89 +/- 2.72 |
| bitflip | 40 | 90 | 5/5 | 10.56 +/- 7.63 |
| bitflip | 50 | 90 | 5/5 | 16.17 +/- 7.52 |
| grover | 0 | 90 | 5/5 | -0.30 +/- 0.89 |
| grover | 5 | 90 | 5/5 | -0.73 +/- 3.47 |
| grover | 10 | 90 | 5/5 | 0.11 +/- 0.51 |
| grover | 20 | 0 | 5/5 | -0.21 +/- 0.60 |
| grover | 20 | 5 | 5/5 | 0.69 +/- 2.72 |
| grover | 20 | 10 | 5/5 | 0.09 +/- 1.82 |
| grover | 20 | 20 | 5/5 | 1.02 +/- 2.75 |
| grover | 20 | 30 | 5/5 | 1.78 +/- 1.67 |
| grover | 20 | 40 | 5/5 | 10.97 +/- 19.68 |
| grover | 20 | 50 | 5/5 | 1.49 +/- 1.63 |
| grover | 20 | 60 | 5/5 | 2.03 +/- 1.97 |
| grover | 20 | 70 | 5/5 | 2.24 +/- 1.49 |
| grover | 20 | 80 | 5/5 | 2.56 +/- 2.83 |
| grover | 20 | 90 | 5/5 | 1.65 +/- 1.74 |
| grover | 20 | 100 | 5/5 | 10.65 +/- 9.39 |
| grover | 30 | 90 | 5/5 | 3.04 +/- 2.27 |
| grover | 40 | 90 | 5/5 | 14.78 +/- 13.69 |
| grover | 50 | 90 | 5/5 | 12.94 +/- 3.21 |
| noise | 0 | 90 | 5/5 | -0.20 +/- 0.59 |
| noise | 5 | 90 | 5/5 | 1.88 +/- 1.77 |
| noise | 10 | 90 | 5/5 | 2.34 +/- 2.30 |
| noise | 20 | 0 | 5/5 | -0.06 +/- 1.20 |
| noise | 20 | 5 | 5/5 | 0.23 +/- 1.30 |
| noise | 20 | 10 | 5/5 | -0.02 +/- 0.86 |
| noise | 20 | 20 | 5/5 | 1.09 +/- 1.18 |
| noise | 20 | 30 | 5/5 | 1.87 +/- 1.76 |
| noise | 20 | 40 | 5/5 | 9.94 +/- 20.17 |
| noise | 20 | 50 | 5/5 | 3.77 +/- 2.56 |
| noise | 20 | 60 | 5/5 | 0.66 +/- 0.75 |
| noise | 20 | 70 | 5/5 | 3.34 +/- 4.64 |
| noise | 20 | 80 | 5/5 | -0.05 +/- 2.38 |
| noise | 20 | 90 | 5/5 | 3.67 +/- 2.43 |
| noise | 20 | 100 | 5/5 | 4.08 +/- 1.22 |
| noise | 30 | 90 | 5/5 | 6.29 +/- 9.49 |
| noise | 40 | 90 | 5/5 | 11.93 +/- 4.10 |
| noise | 50 | 90 | 5/5 | 13.40 +/- 5.38 |
| signflip | 0 | 90 | 5/5 | -0.17 +/- 0.64 |
| signflip | 5 | 90 | 5/5 | -0.45 +/- 3.45 |
| signflip | 10 | 90 | 5/5 | 0.32 +/- 0.84 |
| signflip | 20 | 0 | 5/5 | -0.17 +/- 0.64 |
| signflip | 20 | 5 | 5/5 | 0.43 +/- 2.72 |
| signflip | 20 | 10 | 5/5 | 0.18 +/- 1.89 |
| signflip | 20 | 20 | 5/5 | 0.98 +/- 1.62 |
| signflip | 20 | 30 | 5/5 | 2.24 +/- 1.97 |
| signflip | 20 | 40 | 5/5 | 10.86 +/- 19.73 |
| signflip | 20 | 50 | 5/5 | 2.05 +/- 3.03 |
| signflip | 20 | 60 | 5/5 | 2.27 +/- 1.18 |
| signflip | 20 | 70 | 5/5 | 2.54 +/- 1.21 |
| signflip | 20 | 80 | 5/5 | 3.19 +/- 3.79 |
| signflip | 20 | 90 | 5/5 | 2.56 +/- 1.54 |
| signflip | 20 | 100 | 5/5 | 6.62 +/- 3.63 |
| signflip | 30 | 90 | 5/5 | 3.44 +/- 2.76 |
| signflip | 40 | 90 | 5/5 | 10.45 +/- 3.10 |
| signflip | 50 | 90 | 5/5 | 13.13 +/- 2.22 |

## Validation detector

Each decision concerns one submitted client update. A positive prediction is a **rejected update**; downweighting without rejection does not count as a detection. Quarantine for insufficient peer evidence also counts as rejection, and is separately identified in clients.csv; it is not proof that a client is malicious. A ground-truth positive is a round where S1 was active or S2 changed the submitted delta. These labels are used only for evaluation after the decision.

- Frequency = (TP + FP) / all evaluated client-rounds.
- Accuracy = (TP + TN) / all evaluated client-rounds.
- Balanced accuracy = (recall + specificity) / 2.
- Precision = TP / (TP + FP); recall = TP / (TP + FN); FPR = FP / (FP + TN).

Undefined rates remain N/A. Per-rate sample counts in detector_summary.csv may be smaller than the number of completed runs. Ordinary accuracy can be high when attacks are rare; interpret it with balanced accuracy, precision, recall and FPR. Persistent-attacker identity metrics are separate columns in summary.csv.

| Attack | q (%) | rho (%) | Runs | Flag frequency (%) | Accuracy (%) | Balanced accuracy (%) | Precision (%) | Recall (%) | FPR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bitflip | 0 | 90 | 5/5 | 21.72 +/- 7.18 | 78.28 +/- 7.18 | N/A | 0.00 +/- 0.00 | N/A | 21.72 +/- 7.18 |
| bitflip | 5 | 90 | 5/5 | 21.75 +/- 9.09 | 82.20 +/- 9.24 | 85.84 +/- 6.10 | 24.79 +/- 14.12 | 89.87 +/- 5.06 | 18.20 +/- 9.64 |
| bitflip | 10 | 90 | 5/5 | 24.69 +/- 9.35 | 83.49 +/- 9.17 | 87.09 +/- 4.94 | 40.82 +/- 15.10 | 91.57 +/- 3.62 | 17.39 +/- 10.28 |
| bitflip | 20 | 0 | 5/5 | 19.52 +/- 8.36 | 80.48 +/- 8.36 | N/A | 0.00 +/- 0.00 | N/A | 19.52 +/- 8.36 |
| bitflip | 20 | 5 | 5/5 | 21.37 +/- 6.33 | 80.04 +/- 6.46 | 83.18 +/- 6.84 | 8.32 +/- 3.75 | 86.47 +/- 11.92 | 20.10 +/- 6.54 |
| bitflip | 20 | 10 | 5/5 | 20.84 +/- 4.58 | 81.67 +/- 4.48 | 83.00 +/- 4.32 | 15.10 +/- 3.94 | 84.46 +/- 8.42 | 18.45 +/- 4.70 |
| bitflip | 20 | 20 | 5/5 | 23.69 +/- 5.19 | 80.77 +/- 5.18 | 81.49 +/- 3.78 | 24.91 +/- 6.26 | 82.32 +/- 6.06 | 19.33 +/- 5.62 |
| bitflip | 20 | 30 | 5/5 | 25.14 +/- 5.96 | 81.19 +/- 5.58 | 81.91 +/- 4.39 | 33.14 +/- 7.12 | 82.77 +/- 8.43 | 18.95 +/- 6.41 |
| bitflip | 20 | 40 | 5/5 | 31.75 +/- 7.25 | 76.71 +/- 8.24 | 80.31 +/- 7.19 | 34.16 +/- 9.91 | 85.04 +/- 7.18 | 24.43 +/- 8.74 |
| bitflip | 20 | 50 | 5/5 | 31.00 +/- 5.65 | 79.55 +/- 6.79 | 82.35 +/- 6.17 | 41.92 +/- 9.88 | 86.30 +/- 6.16 | 21.60 +/- 7.18 |
| bitflip | 20 | 60 | 5/5 | 29.31 +/- 7.89 | 83.67 +/- 7.75 | 85.77 +/- 4.97 | 53.21 +/- 12.35 | 88.93 +/- 3.99 | 17.39 +/- 9.33 |
| bitflip | 20 | 70 | 5/5 | 29.17 +/- 7.27 | 85.04 +/- 7.26 | 86.85 +/- 4.86 | 57.64 +/- 12.84 | 89.66 +/- 3.92 | 15.97 +/- 8.80 |
| bitflip | 20 | 80 | 5/5 | 29.78 +/- 7.46 | 85.68 +/- 7.21 | 87.59 +/- 4.36 | 60.60 +/- 13.70 | 90.66 +/- 3.40 | 15.47 +/- 9.09 |
| bitflip | 20 | 90 | 5/5 | 29.85 +/- 9.11 | 85.99 +/- 8.38 | 87.59 +/- 4.82 | 63.66 +/- 17.36 | 90.24 +/- 3.83 | 15.05 +/- 10.85 |
| bitflip | 20 | 100 | 5/5 | 31.07 +/- 10.22 | 85.25 +/- 9.57 | 87.33 +/- 5.53 | 63.70 +/- 20.47 | 90.80 +/- 3.22 | 16.14 +/- 12.35 |
| bitflip | 30 | 90 | 5/5 | 37.42 +/- 8.08 | 86.26 +/- 6.88 | 87.38 +/- 4.56 | 73.18 +/- 12.51 | 90.14 +/- 3.69 | 15.37 +/- 10.53 |
| bitflip | 40 | 90 | 5/5 | 42.71 +/- 5.96 | 86.66 +/- 2.78 | 86.77 +/- 2.22 | 81.17 +/- 6.95 | 87.33 +/- 5.64 | 13.79 +/- 6.69 |
| bitflip | 50 | 90 | 5/5 | 49.94 +/- 3.93 | 86.14 +/- 3.37 | 86.14 +/- 3.35 | 85.57 +/- 4.89 | 86.73 +/- 3.62 | 14.44 +/- 6.21 |
| grover | 0 | 90 | 5/5 | 21.72 +/- 7.18 | 78.28 +/- 7.18 | N/A | 0.00 +/- 0.00 | N/A | 21.72 +/- 7.18 |
| grover | 5 | 90 | 5/5 | 23.35 +/- 9.71 | 80.64 +/- 9.91 | 85.21 +/- 6.53 | 23.21 +/- 12.97 | 90.28 +/- 4.84 | 19.86 +/- 10.32 |
| grover | 10 | 90 | 5/5 | 24.63 +/- 9.61 | 83.37 +/- 9.33 | 86.61 +/- 4.88 | 39.85 +/- 12.09 | 90.65 +/- 4.29 | 17.42 +/- 10.50 |
| grover | 20 | 0 | 5/5 | 21.40 +/- 6.81 | 78.60 +/- 6.81 | N/A | 0.00 +/- 0.00 | N/A | 21.40 +/- 6.81 |
| grover | 20 | 5 | 5/5 | 20.03 +/- 6.72 | 81.32 +/- 6.60 | 83.03 +/- 6.23 | 8.58 +/- 3.12 | 84.84 +/- 13.63 | 18.77 +/- 6.79 |
| grover | 20 | 10 | 5/5 | 21.10 +/- 4.96 | 81.35 +/- 4.83 | 82.46 +/- 4.31 | 14.84 +/- 4.06 | 83.67 +/- 8.54 | 18.75 +/- 5.08 |
| grover | 20 | 20 | 5/5 | 22.30 +/- 5.14 | 81.94 +/- 5.36 | 81.39 +/- 4.55 | 26.19 +/- 7.26 | 80.75 +/- 6.27 | 17.96 +/- 5.67 |
| grover | 20 | 30 | 5/5 | 24.29 +/- 5.37 | 82.00 +/- 4.68 | 82.27 +/- 2.73 | 34.04 +/- 6.68 | 82.58 +/- 7.05 | 18.03 +/- 5.64 |
| grover | 20 | 40 | 5/5 | 30.69 +/- 7.53 | 78.03 +/- 8.46 | 81.51 +/- 7.17 | 35.89 +/- 10.17 | 86.11 +/- 6.50 | 23.09 +/- 9.00 |
| grover | 20 | 50 | 5/5 | 31.40 +/- 5.21 | 79.69 +/- 6.16 | 83.20 +/- 5.48 | 41.99 +/- 8.66 | 88.15 +/- 4.94 | 21.75 +/- 6.54 |
| grover | 20 | 60 | 5/5 | 28.98 +/- 7.08 | 84.02 +/- 7.11 | 86.02 +/- 4.79 | 53.45 +/- 11.67 | 89.01 +/- 3.92 | 16.98 +/- 8.45 |
| grover | 20 | 70 | 5/5 | 29.25 +/- 6.53 | 85.10 +/- 6.61 | 87.03 +/- 4.50 | 57.23 +/- 11.60 | 90.05 +/- 3.38 | 15.98 +/- 7.94 |
| grover | 20 | 80 | 5/5 | 29.15 +/- 8.65 | 86.03 +/- 8.08 | 87.53 +/- 4.66 | 62.82 +/- 17.75 | 89.93 +/- 4.25 | 14.86 +/- 10.37 |
| grover | 20 | 90 | 5/5 | 30.30 +/- 10.88 | 85.54 +/- 10.28 | 87.31 +/- 6.09 | 63.99 +/- 19.30 | 90.24 +/- 3.82 | 15.61 +/- 13.14 |
| grover | 20 | 100 | 5/5 | 31.28 +/- 10.53 | 84.86 +/- 10.22 | 86.92 +/- 6.29 | 62.95 +/- 19.88 | 90.35 +/- 3.27 | 16.51 +/- 12.95 |
| grover | 30 | 90 | 5/5 | 36.84 +/- 8.16 | 87.10 +/- 7.58 | 88.11 +/- 5.24 | 74.90 +/- 13.70 | 90.57 +/- 2.42 | 14.36 +/- 11.11 |
| grover | 40 | 90 | 5/5 | 43.62 +/- 5.55 | 86.19 +/- 2.69 | 86.48 +/- 2.10 | 79.87 +/- 6.40 | 87.89 +/- 4.99 | 14.92 +/- 6.36 |
| grover | 50 | 90 | 5/5 | 48.91 +/- 3.99 | 86.79 +/- 4.02 | 86.77 +/- 4.00 | 87.02 +/- 5.76 | 86.34 +/- 3.72 | 12.80 +/- 6.91 |
| noise | 0 | 90 | 5/5 | 21.41 +/- 6.91 | 78.59 +/- 6.91 | N/A | 0.00 +/- 0.00 | N/A | 21.41 +/- 6.91 |
| noise | 5 | 90 | 5/5 | 22.03 +/- 7.32 | 81.98 +/- 7.38 | 86.01 +/- 4.96 | 23.01 +/- 10.51 | 90.48 +/- 5.45 | 18.46 +/- 7.73 |
| noise | 10 | 90 | 5/5 | 30.83 +/- 10.07 | 76.73 +/- 11.62 | 81.94 +/- 10.31 | 31.22 +/- 11.74 | 88.42 +/- 9.75 | 24.54 +/- 12.02 |
| noise | 20 | 0 | 5/5 | 19.58 +/- 8.36 | 80.42 +/- 8.36 | N/A | 0.00 +/- 0.00 | N/A | 19.58 +/- 8.36 |
| noise | 20 | 5 | 5/5 | 21.70 +/- 6.41 | 79.65 +/- 6.40 | 82.41 +/- 5.01 | 7.94 +/- 3.15 | 85.29 +/- 10.47 | 20.46 +/- 6.56 |
| noise | 20 | 10 | 5/5 | 21.49 +/- 4.86 | 81.00 +/- 4.65 | 82.54 +/- 3.76 | 14.58 +/- 3.69 | 84.22 +/- 8.20 | 19.13 +/- 4.94 |
| noise | 20 | 20 | 5/5 | 20.61 +/- 6.21 | 83.87 +/- 5.67 | 83.21 +/- 4.06 | 29.38 +/- 7.75 | 82.44 +/- 9.07 | 16.02 +/- 6.39 |
| noise | 20 | 30 | 5/5 | 23.57 +/- 7.37 | 82.82 +/- 6.42 | 82.96 +/- 4.28 | 36.78 +/- 10.88 | 83.10 +/- 10.17 | 17.18 +/- 7.68 |
| noise | 20 | 40 | 5/5 | 30.95 +/- 6.79 | 77.55 +/- 8.14 | 80.86 +/- 7.69 | 35.07 +/- 10.27 | 85.23 +/- 7.91 | 23.50 +/- 8.40 |
| noise | 20 | 50 | 5/5 | 29.81 +/- 5.99 | 80.96 +/- 5.82 | 83.51 +/- 4.89 | 43.58 +/- 7.33 | 87.09 +/- 7.42 | 20.07 +/- 6.80 |
| noise | 20 | 60 | 5/5 | 29.06 +/- 7.46 | 83.94 +/- 7.29 | 85.97 +/- 4.83 | 53.49 +/- 11.96 | 89.01 +/- 4.59 | 17.08 +/- 8.77 |
| noise | 20 | 70 | 5/5 | 29.88 +/- 7.21 | 84.49 +/- 7.43 | 86.69 +/- 5.10 | 56.82 +/- 14.67 | 90.11 +/- 3.80 | 16.73 +/- 8.91 |
| noise | 20 | 80 | 5/5 | 33.73 +/- 10.85 | 81.03 +/- 10.35 | 84.03 +/- 6.24 | 53.42 +/- 13.42 | 88.83 +/- 5.13 | 20.78 +/- 13.08 |
| noise | 20 | 90 | 5/5 | 32.91 +/- 9.85 | 82.85 +/- 9.44 | 85.56 +/- 5.79 | 57.34 +/- 15.24 | 90.03 +/- 3.98 | 18.91 +/- 11.97 |
| noise | 20 | 100 | 5/5 | 32.07 +/- 8.75 | 84.35 +/- 8.47 | 86.86 +/- 5.23 | 60.17 +/- 15.89 | 91.05 +/- 3.05 | 17.32 +/- 10.73 |
| noise | 30 | 90 | 5/5 | 37.31 +/- 7.52 | 86.21 +/- 6.60 | 87.27 +/- 4.55 | 72.74 +/- 10.73 | 89.86 +/- 3.71 | 15.33 +/- 9.89 |
| noise | 40 | 90 | 5/5 | 42.27 +/- 5.19 | 87.96 +/- 4.02 | 88.04 +/- 3.41 | 83.04 +/- 8.25 | 88.43 +/- 4.10 | 12.35 +/- 7.13 |
| noise | 50 | 90 | 5/5 | 50.39 +/- 2.63 | 85.17 +/- 3.62 | 85.19 +/- 3.63 | 84.07 +/- 3.58 | 86.20 +/- 5.03 | 15.82 +/- 3.92 |
| signflip | 0 | 90 | 5/5 | 21.66 +/- 7.21 | 78.34 +/- 7.21 | N/A | 0.00 +/- 0.00 | N/A | 21.66 +/- 7.21 |
| signflip | 5 | 90 | 5/5 | 22.32 +/- 8.99 | 81.69 +/- 9.09 | 85.85 +/- 5.78 | 23.36 +/- 11.14 | 90.48 +/- 4.94 | 18.77 +/- 9.51 |
| signflip | 10 | 90 | 5/5 | 24.89 +/- 9.28 | 83.23 +/- 9.00 | 86.81 +/- 4.66 | 40.36 +/- 15.28 | 91.26 +/- 4.00 | 17.64 +/- 10.14 |
| signflip | 20 | 0 | 5/5 | 21.66 +/- 7.21 | 78.34 +/- 7.21 | N/A | 0.00 +/- 0.00 | N/A | 21.66 +/- 7.21 |
| signflip | 20 | 5 | 5/5 | 20.95 +/- 6.87 | 80.42 +/- 6.97 | 82.88 +/- 7.01 | 8.50 +/- 3.99 | 85.44 +/- 12.47 | 19.69 +/- 7.08 |
| signflip | 20 | 10 | 5/5 | 21.03 +/- 4.99 | 81.30 +/- 4.77 | 81.67 +/- 3.75 | 14.54 +/- 3.59 | 82.08 +/- 8.16 | 18.74 +/- 5.06 |
| signflip | 20 | 20 | 5/5 | 22.54 +/- 5.09 | 81.56 +/- 5.27 | 80.73 +/- 5.41 | 25.55 +/- 7.25 | 79.77 +/- 8.76 | 18.30 +/- 5.57 |
| signflip | 20 | 30 | 5/5 | 24.10 +/- 5.96 | 82.29 +/- 5.34 | 82.65 +/- 3.34 | 34.74 +/- 7.22 | 83.06 +/- 7.48 | 17.77 +/- 6.30 |
| signflip | 20 | 40 | 5/5 | 30.15 +/- 7.65 | 78.29 +/- 8.59 | 81.16 +/- 7.38 | 36.18 +/- 10.81 | 84.96 +/- 7.21 | 22.63 +/- 9.13 |
| signflip | 20 | 50 | 5/5 | 31.01 +/- 4.35 | 79.98 +/- 5.03 | 83.24 +/- 4.68 | 41.94 +/- 6.69 | 87.83 +/- 5.19 | 21.35 +/- 5.36 |
| signflip | 20 | 60 | 5/5 | 28.92 +/- 7.51 | 84.06 +/- 7.47 | 86.01 +/- 5.02 | 53.81 +/- 12.43 | 88.94 +/- 4.39 | 16.92 +/- 8.92 |
| signflip | 20 | 70 | 5/5 | 28.84 +/- 7.84 | 85.55 +/- 7.69 | 87.35 +/- 4.92 | 59.05 +/- 14.06 | 90.16 +/- 3.65 | 15.46 +/- 9.42 |
| signflip | 20 | 80 | 5/5 | 29.11 +/- 8.20 | 85.91 +/- 7.56 | 87.30 +/- 4.39 | 61.96 +/- 15.74 | 89.51 +/- 4.69 | 14.91 +/- 9.76 |
| signflip | 20 | 90 | 5/5 | 30.74 +/- 10.71 | 85.12 +/- 10.03 | 87.07 +/- 5.81 | 62.81 +/- 18.43 | 90.29 +/- 3.48 | 16.15 +/- 12.89 |
| signflip | 20 | 100 | 5/5 | 31.43 +/- 9.01 | 84.95 +/- 8.29 | 87.20 +/- 4.74 | 61.76 +/- 17.46 | 90.95 +/- 3.49 | 16.55 +/- 10.79 |
| signflip | 30 | 90 | 5/5 | 38.64 +/- 8.07 | 84.88 +/- 6.95 | 86.33 +/- 4.68 | 70.62 +/- 12.36 | 89.86 +/- 3.94 | 17.21 +/- 10.55 |
| signflip | 40 | 90 | 5/5 | 42.17 +/- 6.00 | 87.00 +/- 3.52 | 87.01 +/- 3.13 | 81.99 +/- 7.32 | 87.08 +/- 6.16 | 13.06 +/- 7.00 |
| signflip | 50 | 90 | 5/5 | 49.17 +/- 3.46 | 86.83 +/- 3.55 | 86.82 +/- 3.52 | 86.80 +/- 5.08 | 86.65 +/- 3.21 | 13.01 +/- 6.05 |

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
