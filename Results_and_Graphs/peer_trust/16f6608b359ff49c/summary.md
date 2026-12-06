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
| bitflip | 0 | 90 | defense | 5/5 | 88.36 +/- 5.02 |
| bitflip | 0 | 90 | fedavg | 5/5 | 92.66 +/- 2.01 |
| bitflip | 5 | 90 | defense | 5/5 | 78.25 +/- 24.65 |
| bitflip | 5 | 90 | fedavg | 5/5 | 91.25 +/- 2.80 |
| bitflip | 10 | 90 | defense | 5/5 | 88.39 +/- 3.47 |
| bitflip | 10 | 90 | fedavg | 5/5 | 91.94 +/- 3.44 |
| bitflip | 20 | 0 | defense | 5/5 | 88.36 +/- 5.02 |
| bitflip | 20 | 0 | fedavg | 5/5 | 92.66 +/- 2.01 |
| bitflip | 20 | 5 | defense | 5/5 | 88.28 +/- 4.55 |
| bitflip | 20 | 5 | fedavg | 5/5 | 91.56 +/- 3.65 |
| bitflip | 20 | 10 | defense | 5/5 | 86.71 +/- 5.96 |
| bitflip | 20 | 10 | fedavg | 5/5 | 92.06 +/- 3.12 |
| bitflip | 20 | 20 | defense | 5/5 | 85.12 +/- 7.34 |
| bitflip | 20 | 20 | fedavg | 5/5 | 91.12 +/- 3.07 |
| bitflip | 20 | 30 | defense | 5/5 | 88.21 +/- 3.79 |
| bitflip | 20 | 30 | fedavg | 5/5 | 90.93 +/- 2.92 |
| bitflip | 20 | 40 | defense | 5/5 | 86.92 +/- 9.10 |
| bitflip | 20 | 40 | fedavg | 5/5 | 85.98 +/- 10.53 |
| bitflip | 20 | 50 | defense | 5/5 | 85.73 +/- 6.78 |
| bitflip | 20 | 50 | fedavg | 5/5 | 87.05 +/- 7.65 |
| bitflip | 20 | 60 | defense | 5/5 | 89.38 +/- 5.79 |
| bitflip | 20 | 60 | fedavg | 5/5 | 89.81 +/- 7.11 |
| bitflip | 20 | 70 | defense | 5/5 | 86.13 +/- 9.54 |
| bitflip | 20 | 70 | fedavg | 5/5 | 90.79 +/- 2.52 |
| bitflip | 20 | 80 | defense | 5/5 | 89.58 +/- 3.70 |
| bitflip | 20 | 80 | fedavg | 5/5 | 88.99 +/- 7.12 |
| bitflip | 20 | 90 | defense | 5/5 | 88.94 +/- 4.54 |
| bitflip | 20 | 90 | fedavg | 5/5 | 90.62 +/- 2.27 |
| bitflip | 20 | 100 | defense | 5/5 | 84.35 +/- 8.31 |
| bitflip | 20 | 100 | fedavg | 5/5 | 82.93 +/- 8.65 |
| bitflip | 30 | 90 | defense | 5/5 | 85.75 +/- 13.64 |
| bitflip | 30 | 90 | fedavg | 5/5 | 91.17 +/- 1.94 |
| bitflip | 40 | 90 | defense | 5/5 | 85.66 +/- 4.15 |
| bitflip | 40 | 90 | fedavg | 5/5 | 81.32 +/- 10.06 |
| bitflip | 50 | 90 | defense | 5/5 | 86.02 +/- 6.91 |
| bitflip | 50 | 90 | fedavg | 5/5 | 74.74 +/- 8.29 |
| grover | 0 | 90 | defense | 5/5 | 88.36 +/- 5.02 |
| grover | 0 | 90 | fedavg | 5/5 | 92.66 +/- 2.01 |
| grover | 5 | 90 | defense | 5/5 | 78.82 +/- 25.03 |
| grover | 5 | 90 | fedavg | 5/5 | 91.17 +/- 2.75 |
| grover | 10 | 90 | defense | 5/5 | 88.78 +/- 8.51 |
| grover | 10 | 90 | fedavg | 5/5 | 92.33 +/- 2.63 |
| grover | 20 | 0 | defense | 5/5 | 88.36 +/- 5.02 |
| grover | 20 | 0 | fedavg | 5/5 | 92.66 +/- 2.01 |
| grover | 20 | 5 | defense | 5/5 | 84.90 +/- 6.29 |
| grover | 20 | 5 | fedavg | 5/5 | 91.56 +/- 3.63 |
| grover | 20 | 10 | defense | 5/5 | 87.41 +/- 5.82 |
| grover | 20 | 10 | fedavg | 5/5 | 92.03 +/- 3.17 |
| grover | 20 | 20 | defense | 5/5 | 84.37 +/- 6.48 |
| grover | 20 | 20 | fedavg | 5/5 | 90.88 +/- 2.92 |
| grover | 20 | 30 | defense | 5/5 | 86.89 +/- 6.96 |
| grover | 20 | 30 | fedavg | 5/5 | 90.83 +/- 2.64 |
| grover | 20 | 40 | defense | 5/5 | 82.89 +/- 9.99 |
| grover | 20 | 40 | fedavg | 5/5 | 84.71 +/- 9.98 |
| grover | 20 | 50 | defense | 5/5 | 86.51 +/- 7.50 |
| grover | 20 | 50 | fedavg | 5/5 | 87.44 +/- 7.19 |
| grover | 20 | 60 | defense | 5/5 | 88.90 +/- 6.79 |
| grover | 20 | 60 | fedavg | 5/5 | 89.94 +/- 7.21 |
| grover | 20 | 70 | defense | 5/5 | 89.94 +/- 4.71 |
| grover | 20 | 70 | fedavg | 5/5 | 91.11 +/- 2.07 |
| grover | 20 | 80 | defense | 5/5 | 85.18 +/- 8.93 |
| grover | 20 | 80 | fedavg | 5/5 | 90.02 +/- 5.71 |
| grover | 20 | 90 | defense | 5/5 | 79.15 +/- 14.30 |
| grover | 20 | 90 | fedavg | 5/5 | 91.20 +/- 2.38 |
| grover | 20 | 100 | defense | 5/5 | 84.50 +/- 8.10 |
| grover | 20 | 100 | fedavg | 5/5 | 82.20 +/- 9.07 |
| grover | 30 | 90 | defense | 5/5 | 85.08 +/- 10.32 |
| grover | 30 | 90 | fedavg | 5/5 | 89.07 +/- 4.23 |
| grover | 40 | 90 | defense | 5/5 | 83.32 +/- 2.57 |
| grover | 40 | 90 | fedavg | 5/5 | 81.14 +/- 9.69 |
| grover | 50 | 90 | defense | 5/5 | 86.91 +/- 3.74 |
| grover | 50 | 90 | fedavg | 5/5 | 75.71 +/- 9.72 |
| noise | 0 | 90 | defense | 5/5 | 88.36 +/- 5.02 |
| noise | 0 | 90 | fedavg | 5/5 | 92.66 +/- 2.01 |
| noise | 5 | 90 | defense | 5/5 | 78.61 +/- 17.83 |
| noise | 5 | 90 | fedavg | 5/5 | 90.61 +/- 3.50 |
| noise | 10 | 90 | defense | 5/5 | 87.35 +/- 8.06 |
| noise | 10 | 90 | fedavg | 5/5 | 85.17 +/- 10.67 |
| noise | 20 | 0 | defense | 5/5 | 88.36 +/- 5.02 |
| noise | 20 | 0 | fedavg | 5/5 | 92.66 +/- 2.01 |
| noise | 20 | 5 | defense | 5/5 | 86.30 +/- 10.23 |
| noise | 20 | 5 | fedavg | 5/5 | 91.77 +/- 2.73 |
| noise | 20 | 10 | defense | 5/5 | 85.75 +/- 6.34 |
| noise | 20 | 10 | fedavg | 5/5 | 92.11 +/- 2.42 |
| noise | 20 | 20 | defense | 5/5 | 86.00 +/- 8.57 |
| noise | 20 | 20 | fedavg | 5/5 | 90.80 +/- 2.37 |
| noise | 20 | 30 | defense | 5/5 | 84.92 +/- 7.15 |
| noise | 20 | 30 | fedavg | 5/5 | 89.78 +/- 3.09 |
| noise | 20 | 40 | defense | 5/5 | 77.34 +/- 23.00 |
| noise | 20 | 40 | fedavg | 5/5 | 88.38 +/- 4.40 |
| noise | 20 | 50 | defense | 5/5 | 87.89 +/- 4.28 |
| noise | 20 | 50 | fedavg | 5/5 | 85.35 +/- 9.83 |
| noise | 20 | 60 | defense | 5/5 | 87.87 +/- 8.63 |
| noise | 20 | 60 | fedavg | 5/5 | 91.52 +/- 4.31 |
| noise | 20 | 70 | defense | 5/5 | 88.43 +/- 3.83 |
| noise | 20 | 70 | fedavg | 5/5 | 89.53 +/- 5.27 |
| noise | 20 | 80 | defense | 5/5 | 89.91 +/- 3.54 |
| noise | 20 | 80 | fedavg | 5/5 | 89.82 +/- 6.36 |
| noise | 20 | 90 | defense | 5/5 | 85.83 +/- 9.46 |
| noise | 20 | 90 | fedavg | 5/5 | 88.98 +/- 4.20 |
| noise | 20 | 100 | defense | 5/5 | 89.11 +/- 5.22 |
| noise | 20 | 100 | fedavg | 5/5 | 87.35 +/- 5.55 |
| noise | 30 | 90 | defense | 5/5 | 83.99 +/- 10.03 |
| noise | 30 | 90 | fedavg | 5/5 | 86.02 +/- 12.12 |
| noise | 40 | 90 | defense | 5/5 | 84.18 +/- 6.68 |
| noise | 40 | 90 | fedavg | 5/5 | 77.85 +/- 10.27 |
| noise | 50 | 90 | defense | 5/5 | 85.78 +/- 5.91 |
| noise | 50 | 90 | fedavg | 5/5 | 75.91 +/- 9.57 |
| signflip | 0 | 90 | defense | 5/5 | 88.36 +/- 5.02 |
| signflip | 0 | 90 | fedavg | 5/5 | 92.66 +/- 2.01 |
| signflip | 5 | 90 | defense | 5/5 | 80.18 +/- 25.63 |
| signflip | 5 | 90 | fedavg | 5/5 | 91.08 +/- 2.68 |
| signflip | 10 | 90 | defense | 5/5 | 88.52 +/- 7.89 |
| signflip | 10 | 90 | fedavg | 5/5 | 92.58 +/- 2.40 |
| signflip | 20 | 0 | defense | 5/5 | 88.36 +/- 5.02 |
| signflip | 20 | 0 | fedavg | 5/5 | 92.66 +/- 2.01 |
| signflip | 20 | 5 | defense | 5/5 | 88.16 +/- 7.19 |
| signflip | 20 | 5 | fedavg | 5/5 | 91.53 +/- 3.67 |
| signflip | 20 | 10 | defense | 5/5 | 88.69 +/- 4.21 |
| signflip | 20 | 10 | fedavg | 5/5 | 92.07 +/- 3.19 |
| signflip | 20 | 20 | defense | 5/5 | 86.42 +/- 6.21 |
| signflip | 20 | 20 | fedavg | 5/5 | 90.58 +/- 3.01 |
| signflip | 20 | 30 | defense | 5/5 | 85.90 +/- 7.26 |
| signflip | 20 | 30 | fedavg | 5/5 | 90.77 +/- 2.82 |
| signflip | 20 | 40 | defense | 5/5 | 84.43 +/- 8.45 |
| signflip | 20 | 40 | fedavg | 5/5 | 85.38 +/- 10.27 |
| signflip | 20 | 50 | defense | 5/5 | 85.44 +/- 7.00 |
| signflip | 20 | 50 | fedavg | 5/5 | 86.04 +/- 7.57 |
| signflip | 20 | 60 | defense | 5/5 | 87.69 +/- 5.26 |
| signflip | 20 | 60 | fedavg | 5/5 | 89.56 +/- 6.98 |
| signflip | 20 | 70 | defense | 5/5 | 90.91 +/- 3.52 |
| signflip | 20 | 70 | fedavg | 5/5 | 91.05 +/- 2.14 |
| signflip | 20 | 80 | defense | 5/5 | 89.83 +/- 3.28 |
| signflip | 20 | 80 | fedavg | 5/5 | 89.69 +/- 7.46 |
| signflip | 20 | 90 | defense | 5/5 | 85.26 +/- 8.31 |
| signflip | 20 | 90 | fedavg | 5/5 | 91.20 +/- 1.47 |
| signflip | 20 | 100 | defense | 5/5 | 88.77 +/- 3.97 |
| signflip | 20 | 100 | fedavg | 5/5 | 88.42 +/- 1.59 |
| signflip | 30 | 90 | defense | 5/5 | 85.53 +/- 10.67 |
| signflip | 30 | 90 | fedavg | 5/5 | 90.17 +/- 1.83 |
| signflip | 40 | 90 | defense | 5/5 | 85.11 +/- 4.20 |
| signflip | 40 | 90 | fedavg | 5/5 | 78.45 +/- 15.88 |
| signflip | 50 | 90 | defense | 5/5 | 84.58 +/- 7.28 |
| signflip | 50 | 90 | fedavg | 5/5 | 76.59 +/- 8.61 |

## Paired defense improvement

Positive values mean higher test accuracy with the defense, comparing matching seeds.

| Attack | q (%) | rho (%) | Paired seeds/expected | Gain (percentage points) |
|---|---:|---:|---:|---:|
| bitflip | 0 | 90 | 5/5 | -4.30 +/- 4.98 |
| bitflip | 5 | 90 | 5/5 | -13.00 +/- 22.60 |
| bitflip | 10 | 90 | 5/5 | -3.55 +/- 3.07 |
| bitflip | 20 | 0 | 5/5 | -4.30 +/- 4.98 |
| bitflip | 20 | 5 | 5/5 | -3.27 +/- 4.43 |
| bitflip | 20 | 10 | 5/5 | -5.34 +/- 3.88 |
| bitflip | 20 | 20 | 5/5 | -6.00 +/- 5.75 |
| bitflip | 20 | 30 | 5/5 | -2.72 +/- 2.16 |
| bitflip | 20 | 40 | 5/5 | 0.94 +/- 1.87 |
| bitflip | 20 | 50 | 5/5 | -1.32 +/- 1.65 |
| bitflip | 20 | 60 | 5/5 | -0.43 +/- 2.97 |
| bitflip | 20 | 70 | 5/5 | -4.66 +/- 7.58 |
| bitflip | 20 | 80 | 5/5 | 0.59 +/- 5.19 |
| bitflip | 20 | 90 | 5/5 | -1.68 +/- 3.14 |
| bitflip | 20 | 100 | 5/5 | 1.42 +/- 2.72 |
| bitflip | 30 | 90 | 5/5 | -5.42 +/- 11.91 |
| bitflip | 40 | 90 | 5/5 | 4.33 +/- 11.10 |
| bitflip | 50 | 90 | 5/5 | 11.28 +/- 12.11 |
| grover | 0 | 90 | 5/5 | -4.30 +/- 4.98 |
| grover | 5 | 90 | 5/5 | -12.34 +/- 22.99 |
| grover | 10 | 90 | 5/5 | -3.54 +/- 5.92 |
| grover | 20 | 0 | 5/5 | -4.30 +/- 4.98 |
| grover | 20 | 5 | 5/5 | -6.65 +/- 4.29 |
| grover | 20 | 10 | 5/5 | -4.63 +/- 4.34 |
| grover | 20 | 20 | 5/5 | -6.51 +/- 4.80 |
| grover | 20 | 30 | 5/5 | -3.93 +/- 4.86 |
| grover | 20 | 40 | 5/5 | -1.83 +/- 6.42 |
| grover | 20 | 50 | 5/5 | -0.94 +/- 2.77 |
| grover | 20 | 60 | 5/5 | -1.04 +/- 4.49 |
| grover | 20 | 70 | 5/5 | -1.17 +/- 3.40 |
| grover | 20 | 80 | 5/5 | -4.84 +/- 4.66 |
| grover | 20 | 90 | 5/5 | -12.06 +/- 15.36 |
| grover | 20 | 100 | 5/5 | 2.30 +/- 14.11 |
| grover | 30 | 90 | 5/5 | -3.99 +/- 7.51 |
| grover | 40 | 90 | 5/5 | 2.17 +/- 8.12 |
| grover | 50 | 90 | 5/5 | 11.20 +/- 8.05 |
| noise | 0 | 90 | 5/5 | -4.30 +/- 4.98 |
| noise | 5 | 90 | 5/5 | -12.01 +/- 14.83 |
| noise | 10 | 90 | 5/5 | 2.18 +/- 9.95 |
| noise | 20 | 0 | 5/5 | -4.30 +/- 4.98 |
| noise | 20 | 5 | 5/5 | -5.47 +/- 8.29 |
| noise | 20 | 10 | 5/5 | -6.37 +/- 5.20 |
| noise | 20 | 20 | 5/5 | -4.80 +/- 7.74 |
| noise | 20 | 30 | 5/5 | -4.86 +/- 4.75 |
| noise | 20 | 40 | 5/5 | -11.04 +/- 19.21 |
| noise | 20 | 50 | 5/5 | 2.54 +/- 5.76 |
| noise | 20 | 60 | 5/5 | -3.65 +/- 4.36 |
| noise | 20 | 70 | 5/5 | -1.10 +/- 6.05 |
| noise | 20 | 80 | 5/5 | 0.09 +/- 5.50 |
| noise | 20 | 90 | 5/5 | -3.14 +/- 5.52 |
| noise | 20 | 100 | 5/5 | 1.76 +/- 1.52 |
| noise | 30 | 90 | 5/5 | -2.03 +/- 5.08 |
| noise | 40 | 90 | 5/5 | 6.33 +/- 4.57 |
| noise | 50 | 90 | 5/5 | 9.87 +/- 5.51 |
| signflip | 0 | 90 | 5/5 | -4.30 +/- 4.98 |
| signflip | 5 | 90 | 5/5 | -10.90 +/- 23.71 |
| signflip | 10 | 90 | 5/5 | -4.07 +/- 5.58 |
| signflip | 20 | 0 | 5/5 | -4.30 +/- 4.98 |
| signflip | 20 | 5 | 5/5 | -3.37 +/- 4.70 |
| signflip | 20 | 10 | 5/5 | -3.38 +/- 2.64 |
| signflip | 20 | 20 | 5/5 | -4.16 +/- 3.82 |
| signflip | 20 | 30 | 5/5 | -4.87 +/- 5.76 |
| signflip | 20 | 40 | 5/5 | -0.95 +/- 3.17 |
| signflip | 20 | 50 | 5/5 | -0.59 +/- 3.24 |
| signflip | 20 | 60 | 5/5 | -1.87 +/- 3.78 |
| signflip | 20 | 70 | 5/5 | -0.14 +/- 2.01 |
| signflip | 20 | 80 | 5/5 | 0.14 +/- 5.62 |
| signflip | 20 | 90 | 5/5 | -5.94 +/- 9.02 |
| signflip | 20 | 100 | 5/5 | 0.35 +/- 3.80 |
| signflip | 30 | 90 | 5/5 | -4.64 +/- 9.88 |
| signflip | 40 | 90 | 5/5 | 6.65 +/- 16.34 |
| signflip | 50 | 90 | 5/5 | 8.00 +/- 11.59 |

## Validation detector

Each decision concerns one submitted client update. A positive prediction is a **rejected update**; downweighting without rejection does not count as a detection. Quarantine for insufficient peer evidence also counts as rejection, and is separately identified in clients.csv; it is not proof that a client is malicious. A ground-truth positive is a round where S1 was active or S2 changed the submitted delta. These labels are used only for evaluation after the decision.

- Frequency = (TP + FP) / all evaluated client-rounds.
- Accuracy = (TP + TN) / all evaluated client-rounds.
- Balanced accuracy = (recall + specificity) / 2.
- Precision = TP / (TP + FP); recall = TP / (TP + FN); FPR = FP / (FP + TN).

Undefined rates remain N/A. Per-rate sample counts in detector_summary.csv may be smaller than the number of completed runs. Ordinary accuracy can be high when attacks are rare; interpret it with balanced accuracy, precision, recall and FPR. Persistent-attacker identity metrics are separate columns in summary.csv.

| Attack | q (%) | rho (%) | Runs | Flag frequency (%) | Accuracy (%) | Balanced accuracy (%) | Precision (%) | Recall (%) | FPR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bitflip | 0 | 90 | 5/5 | 74.43 +/- 6.94 | 25.57 +/- 6.94 | N/A | 0.00 +/- 0.00 | N/A | 74.43 +/- 6.94 |
| bitflip | 5 | 90 | 5/5 | 76.54 +/- 4.04 | 27.87 +/- 3.80 | 59.47 +/- 1.34 | 6.12 +/- 0.23 | 94.53 +/- 3.10 | 75.60 +/- 4.13 |
| bitflip | 10 | 90 | 5/5 | 76.98 +/- 9.83 | 31.88 +/- 9.66 | 60.00 +/- 5.06 | 12.31 +/- 1.69 | 95.02 +/- 1.80 | 75.01 +/- 10.81 |
| bitflip | 20 | 0 | 5/5 | 74.43 +/- 6.94 | 25.57 +/- 6.94 | N/A | 0.00 +/- 0.00 | N/A | 74.43 +/- 6.94 |
| bitflip | 20 | 5 | 5/5 | 75.20 +/- 6.42 | 26.53 +/- 6.14 | 60.54 +/- 1.67 | 2.39 +/- 0.37 | 95.89 +/- 3.48 | 74.81 +/- 6.44 |
| bitflip | 20 | 10 | 5/5 | 76.41 +/- 8.70 | 26.92 +/- 8.41 | 60.31 +/- 3.77 | 4.55 +/- 0.39 | 96.31 +/- 2.06 | 75.68 +/- 8.91 |
| bitflip | 20 | 20 | 5/5 | 76.80 +/- 3.99 | 29.48 +/- 3.69 | 60.04 +/- 1.81 | 8.59 +/- 0.49 | 95.51 +/- 2.44 | 75.42 +/- 4.16 |
| bitflip | 20 | 30 | 5/5 | 77.28 +/- 3.56 | 31.59 +/- 3.43 | 60.25 +/- 1.74 | 12.03 +/- 0.73 | 95.80 +/- 2.65 | 75.29 +/- 3.83 |
| bitflip | 20 | 40 | 5/5 | 77.09 +/- 3.64 | 34.13 +/- 3.76 | 60.94 +/- 1.88 | 15.18 +/- 1.11 | 96.31 +/- 2.05 | 74.43 +/- 4.12 |
| bitflip | 20 | 50 | 5/5 | 78.63 +/- 3.49 | 34.80 +/- 3.49 | 60.24 +/- 1.59 | 17.84 +/- 1.11 | 96.12 +/- 1.83 | 75.64 +/- 3.99 |
| bitflip | 20 | 60 | 5/5 | 75.94 +/- 10.77 | 39.26 +/- 10.76 | 61.80 +/- 6.18 | 21.42 +/- 3.91 | 95.58 +/- 1.83 | 71.98 +/- 12.91 |
| bitflip | 20 | 70 | 5/5 | 76.07 +/- 9.16 | 40.52 +/- 9.26 | 62.32 +/- 5.51 | 23.03 +/- 3.56 | 96.27 +/- 1.48 | 71.64 +/- 11.20 |
| bitflip | 20 | 80 | 5/5 | 78.39 +/- 7.32 | 39.17 +/- 7.21 | 60.98 +/- 4.16 | 23.52 +/- 2.50 | 96.17 +/- 1.48 | 74.20 +/- 8.93 |
| bitflip | 20 | 90 | 5/5 | 78.06 +/- 7.62 | 40.04 +/- 7.28 | 61.16 +/- 4.24 | 24.39 +/- 2.43 | 95.98 +/- 1.56 | 73.67 +/- 9.27 |
| bitflip | 20 | 100 | 5/5 | 78.33 +/- 9.18 | 40.01 +/- 8.83 | 60.95 +/- 5.23 | 24.77 +/- 3.15 | 95.85 +/- 1.49 | 73.95 +/- 11.25 |
| bitflip | 30 | 90 | 5/5 | 80.19 +/- 5.51 | 46.85 +/- 4.84 | 61.09 +/- 3.17 | 35.37 +/- 2.14 | 95.83 +/- 1.64 | 73.65 +/- 7.34 |
| bitflip | 40 | 90 | 5/5 | 81.80 +/- 3.27 | 54.23 +/- 2.17 | 61.54 +/- 1.55 | 46.10 +/- 1.20 | 95.81 +/- 1.69 | 72.72 +/- 4.43 |
| bitflip | 50 | 90 | 5/5 | 80.37 +/- 5.76 | 63.27 +/- 4.01 | 63.81 +/- 3.92 | 57.86 +/- 2.90 | 94.43 +/- 2.85 | 66.80 +/- 9.37 |
| grover | 0 | 90 | 5/5 | 74.43 +/- 6.94 | 25.57 +/- 6.94 | N/A | 0.00 +/- 0.00 | N/A | 74.43 +/- 6.94 |
| grover | 5 | 90 | 5/5 | 77.13 +/- 2.91 | 27.28 +/- 2.65 | 59.15 +/- 0.94 | 6.07 +/- 0.16 | 94.53 +/- 3.10 | 76.22 +/- 2.92 |
| grover | 10 | 90 | 5/5 | 74.98 +/- 7.47 | 33.92 +/- 7.45 | 61.23 +/- 4.06 | 12.61 +/- 1.40 | 95.22 +/- 1.47 | 72.77 +/- 8.26 |
| grover | 20 | 0 | 5/5 | 74.43 +/- 6.94 | 25.57 +/- 6.94 | N/A | 0.00 +/- 0.00 | N/A | 74.43 +/- 6.94 |
| grover | 20 | 5 | 5/5 | 76.79 +/- 7.24 | 24.92 +/- 6.89 | 59.37 +/- 0.89 | 2.32 +/- 0.39 | 95.19 +/- 6.28 | 76.44 +/- 7.23 |
| grover | 20 | 10 | 5/5 | 74.56 +/- 7.02 | 28.81 +/- 6.72 | 61.58 +/- 3.07 | 4.67 +/- 0.31 | 96.90 +/- 2.20 | 73.74 +/- 7.17 |
| grover | 20 | 20 | 5/5 | 78.07 +/- 5.13 | 28.23 +/- 4.75 | 59.44 +/- 1.51 | 8.47 +/- 0.55 | 95.66 +/- 2.67 | 76.77 +/- 5.31 |
| grover | 20 | 30 | 5/5 | 76.99 +/- 3.96 | 31.88 +/- 3.76 | 60.41 +/- 1.64 | 12.08 +/- 0.71 | 95.80 +/- 2.13 | 74.97 +/- 4.26 |
| grover | 20 | 40 | 5/5 | 78.50 +/- 3.06 | 32.72 +/- 3.01 | 60.14 +/- 1.29 | 14.89 +/- 0.82 | 96.32 +/- 1.98 | 76.04 +/- 3.37 |
| grover | 20 | 50 | 5/5 | 77.99 +/- 4.78 | 35.56 +/- 4.78 | 60.86 +/- 2.22 | 18.09 +/- 1.39 | 96.54 +/- 1.59 | 74.81 +/- 5.49 |
| grover | 20 | 60 | 5/5 | 75.02 +/- 8.71 | 40.14 +/- 8.83 | 62.27 +/- 5.23 | 21.52 +/- 3.24 | 95.45 +/- 1.88 | 70.91 +/- 10.52 |
| grover | 20 | 70 | 5/5 | 74.73 +/- 8.94 | 41.84 +/- 8.96 | 63.10 +/- 5.26 | 23.41 +/- 3.51 | 96.22 +/- 1.50 | 70.02 +/- 10.89 |
| grover | 20 | 80 | 5/5 | 77.65 +/- 9.21 | 39.87 +/- 8.89 | 61.38 +/- 4.98 | 23.83 +/- 3.16 | 96.06 +/- 1.63 | 73.31 +/- 11.15 |
| grover | 20 | 90 | 5/5 | 81.09 +/- 9.96 | 36.97 +/- 9.49 | 59.21 +/- 5.50 | 23.55 +/- 2.83 | 95.88 +/- 1.72 | 77.47 +/- 12.11 |
| grover | 20 | 100 | 5/5 | 82.05 +/- 6.04 | 36.33 +/- 5.57 | 58.69 +/- 3.06 | 23.47 +/- 1.45 | 95.95 +/- 1.41 | 78.57 +/- 7.26 |
| grover | 30 | 90 | 5/5 | 81.56 +/- 5.67 | 45.56 +/- 4.93 | 60.22 +/- 3.16 | 34.82 +/- 2.10 | 95.97 +/- 1.64 | 75.53 +/- 7.51 |
| grover | 40 | 90 | 5/5 | 81.11 +/- 3.60 | 54.82 +/- 2.32 | 62.01 +/- 1.65 | 46.44 +/- 1.28 | 95.68 +/- 1.83 | 71.67 +/- 4.84 |
| grover | 50 | 90 | 5/5 | 81.00 +/- 4.45 | 62.20 +/- 2.62 | 62.76 +/- 2.51 | 57.07 +/- 2.03 | 93.98 +/- 2.87 | 68.46 +/- 6.63 |
| noise | 0 | 90 | 5/5 | 74.43 +/- 6.94 | 25.57 +/- 6.94 | N/A | 0.00 +/- 0.00 | N/A | 74.43 +/- 6.94 |
| noise | 5 | 90 | 5/5 | 78.71 +/- 4.06 | 25.66 +/- 3.72 | 58.11 +/- 0.57 | 5.92 +/- 0.09 | 94.13 +/- 3.18 | 77.91 +/- 4.10 |
| noise | 10 | 90 | 5/5 | 79.35 +/- 3.42 | 29.53 +/- 3.14 | 58.74 +/- 1.17 | 11.81 +/- 0.38 | 95.12 +/- 1.51 | 77.63 +/- 3.64 |
| noise | 20 | 0 | 5/5 | 74.43 +/- 6.94 | 25.57 +/- 6.94 | N/A | 0.00 +/- 0.00 | N/A | 74.43 +/- 6.94 |
| noise | 20 | 5 | 5/5 | 75.18 +/- 8.95 | 26.51 +/- 8.71 | 59.98 +/- 2.83 | 2.37 +/- 0.42 | 94.77 +/- 4.48 | 74.81 +/- 9.01 |
| noise | 20 | 10 | 5/5 | 75.61 +/- 5.73 | 27.72 +/- 5.37 | 60.71 +/- 1.81 | 4.57 +/- 0.30 | 96.27 +/- 2.23 | 74.85 +/- 5.80 |
| noise | 20 | 20 | 5/5 | 77.39 +/- 4.54 | 28.85 +/- 3.98 | 59.56 +/- 1.34 | 8.49 +/- 0.37 | 95.19 +/- 3.25 | 76.08 +/- 4.64 |
| noise | 20 | 30 | 5/5 | 78.23 +/- 4.67 | 30.68 +/- 4.66 | 59.84 +/- 2.29 | 11.93 +/- 0.98 | 95.99 +/- 2.12 | 76.32 +/- 5.11 |
| noise | 20 | 40 | 5/5 | 77.85 +/- 2.75 | 33.33 +/- 2.64 | 60.41 +/- 1.20 | 14.98 +/- 0.66 | 96.15 +/- 1.67 | 75.33 +/- 3.02 |
| noise | 20 | 50 | 5/5 | 77.60 +/- 3.49 | 35.83 +/- 3.45 | 60.85 +/- 1.55 | 18.08 +/- 1.08 | 96.13 +/- 1.69 | 74.44 +/- 3.99 |
| noise | 20 | 60 | 5/5 | 76.08 +/- 6.77 | 39.24 +/- 6.78 | 61.92 +/- 3.88 | 21.19 +/- 2.31 | 95.94 +/- 1.53 | 72.09 +/- 8.11 |
| noise | 20 | 70 | 5/5 | 76.42 +/- 10.51 | 40.13 +/- 10.33 | 62.04 +/- 5.83 | 22.98 +/- 3.88 | 96.17 +/- 1.59 | 72.08 +/- 12.68 |
| noise | 20 | 80 | 5/5 | 79.15 +/- 3.69 | 38.39 +/- 3.57 | 60.48 +/- 1.98 | 23.14 +/- 1.15 | 96.12 +/- 1.65 | 75.16 +/- 4.42 |
| noise | 20 | 90 | 5/5 | 80.00 +/- 4.03 | 38.00 +/- 3.83 | 59.79 +/- 2.30 | 23.59 +/- 1.10 | 95.73 +/- 1.54 | 76.15 +/- 4.87 |
| noise | 20 | 100 | 5/5 | 77.05 +/- 7.72 | 41.19 +/- 7.28 | 61.59 +/- 4.18 | 25.00 +/- 2.37 | 95.60 +/- 1.65 | 72.41 +/- 9.37 |
| noise | 30 | 90 | 5/5 | 81.38 +/- 8.62 | 45.72 +/- 8.07 | 60.32 +/- 5.45 | 35.09 +/- 3.84 | 95.93 +/- 1.53 | 75.29 +/- 11.83 |
| noise | 40 | 90 | 5/5 | 80.50 +/- 4.48 | 55.33 +/- 3.71 | 62.41 +/- 2.90 | 46.78 +/- 2.22 | 95.55 +/- 1.56 | 70.74 +/- 6.70 |
| noise | 50 | 90 | 5/5 | 81.76 +/- 4.57 | 61.72 +/- 3.01 | 62.29 +/- 2.90 | 56.72 +/- 2.34 | 94.27 +/- 2.74 | 69.68 +/- 7.14 |
| signflip | 0 | 90 | 5/5 | 74.43 +/- 6.94 | 25.57 +/- 6.94 | N/A | 0.00 +/- 0.00 | N/A | 74.43 +/- 6.94 |
| signflip | 5 | 90 | 5/5 | 74.87 +/- 3.70 | 29.52 +/- 3.63 | 60.24 +/- 2.19 | 6.25 +/- 0.36 | 94.33 +/- 3.35 | 73.86 +/- 3.85 |
| signflip | 10 | 90 | 5/5 | 74.57 +/- 7.52 | 34.35 +/- 7.46 | 61.51 +/- 3.96 | 12.69 +/- 1.36 | 95.32 +/- 1.28 | 72.30 +/- 8.30 |
| signflip | 20 | 0 | 5/5 | 74.43 +/- 6.94 | 25.57 +/- 6.94 | N/A | 0.00 +/- 0.00 | N/A | 74.43 +/- 6.94 |
| signflip | 20 | 5 | 5/5 | 74.64 +/- 10.35 | 27.07 +/- 10.00 | 60.47 +/- 2.21 | 2.40 +/- 0.39 | 95.19 +/- 6.28 | 74.25 +/- 10.39 |
| signflip | 20 | 10 | 5/5 | 75.21 +/- 9.02 | 28.16 +/- 8.66 | 61.21 +/- 3.48 | 4.65 +/- 0.38 | 96.84 +/- 2.80 | 74.42 +/- 9.21 |
| signflip | 20 | 20 | 5/5 | 76.24 +/- 3.44 | 30.02 +/- 2.98 | 60.27 +/- 1.02 | 8.63 +/- 0.46 | 95.36 +/- 3.23 | 74.83 +/- 3.47 |
| signflip | 20 | 30 | 5/5 | 77.87 +/- 4.78 | 30.96 +/- 4.40 | 59.82 +/- 1.25 | 11.92 +/- 0.71 | 95.60 +/- 2.69 | 75.97 +/- 5.04 |
| signflip | 20 | 40 | 5/5 | 78.22 +/- 3.41 | 32.98 +/- 3.52 | 60.25 +/- 1.57 | 14.94 +/- 1.01 | 96.23 +/- 1.55 | 75.73 +/- 3.84 |
| signflip | 20 | 50 | 5/5 | 77.65 +/- 3.89 | 35.86 +/- 4.10 | 60.97 +/- 2.41 | 18.13 +/- 1.32 | 96.39 +/- 1.62 | 74.45 +/- 4.62 |
| signflip | 20 | 60 | 5/5 | 77.55 +/- 7.19 | 37.73 +/- 7.13 | 60.97 +/- 4.08 | 20.77 +/- 2.23 | 95.82 +/- 1.81 | 73.88 +/- 8.58 |
| signflip | 20 | 70 | 5/5 | 75.70 +/- 7.00 | 40.83 +/- 6.98 | 62.44 +/- 4.07 | 22.94 +/- 2.48 | 96.11 +/- 1.57 | 71.23 +/- 8.50 |
| signflip | 20 | 80 | 5/5 | 78.51 +/- 8.32 | 39.07 +/- 8.14 | 60.94 +/- 4.66 | 23.54 +/- 2.79 | 96.22 +/- 1.36 | 74.34 +/- 10.13 |
| signflip | 20 | 90 | 5/5 | 78.95 +/- 8.35 | 39.15 +/- 7.91 | 60.60 +/- 4.54 | 24.14 +/- 2.56 | 95.98 +/- 1.56 | 74.78 +/- 10.12 |
| signflip | 20 | 100 | 5/5 | 78.56 +/- 5.90 | 39.86 +/- 5.75 | 60.93 +/- 3.51 | 24.57 +/- 1.91 | 96.05 +/- 1.34 | 74.19 +/- 7.28 |
| signflip | 30 | 90 | 5/5 | 79.63 +/- 6.21 | 47.41 +/- 5.47 | 61.49 +/- 3.58 | 35.65 +/- 2.45 | 95.83 +/- 1.75 | 72.85 +/- 8.28 |
| signflip | 40 | 90 | 5/5 | 79.91 +/- 6.75 | 55.90 +/- 5.60 | 62.87 +/- 4.35 | 47.26 +/- 3.67 | 95.53 +/- 2.00 | 69.78 +/- 10.13 |
| signflip | 50 | 90 | 5/5 | 83.33 +/- 5.17 | 60.11 +/- 3.06 | 60.71 +/- 2.94 | 55.64 +/- 2.04 | 94.22 +/- 2.74 | 72.81 +/- 7.91 |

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
