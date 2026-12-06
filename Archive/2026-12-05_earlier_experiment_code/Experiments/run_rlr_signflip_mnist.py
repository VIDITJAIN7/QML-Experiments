#!/usr/bin/env python3
"""
EXP-RLR: Robust Learning Rate defense vs Phase-Estimation Sign-Flip attack.

Attack : signflip (Phase-Estimation Sign-Flip Trojan)
Dataset: MNIST (quantum model, Dirichlet non-IID, alpha=0.9)
q      : 0.50  (50 % poisoning ratio → 5 attackers / 10 clients)
rho    : 0.90  (per-batch poisoning fraction, CULT default)

Aggregators evaluated:
  - rlr      (Robust Learning Rate — the defense under test)
  - fedavg   (baseline — no defense)
  - mudhog   (baseline — strongest existing defense in CULT)

Seeds : 1–5
Rounds: 100 (override with --epochs)

Output: CULT/results/exp_rlr_signflip/<agg>_signflip_q0.5_s<seed>.csv

Usage:
  python Experiments/run_rlr_signflip_mnist.py              # run all
  python Experiments/run_rlr_signflip_mnist.py --dry-run    # print commands only
  python Experiments/run_rlr_signflip_mnist.py --epochs 20  # quick test
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# Paths — resolve relative to this script so it works from any working dir
# ---------------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT    = os.path.dirname(SCRIPT_DIR)                   # QML/
CULT_ROOT    = os.path.join(REPO_ROOT, "CULT")
PARSER_PY    = os.path.join(CULT_ROOT, "parser.py")
RESULTS_ROOT = os.path.join(CULT_ROOT, "results")

# ---------------------------------------------------------------------------
# Experiment grid
# ---------------------------------------------------------------------------
ATTACK       = "signflip"
DATASET      = "mnist"
MODEL_TYPE   = "quantum"
LOADER_TYPE  = "dirichlet"
ALPHA        = 0.9
NUM_CLIENTS  = 10
Q            = 0.50          # 50 % poisoning ratio
RHO          = 0.90          # per-batch poisoning fraction
INNER_EPOCHS = 1
AGGREGATORS  = ["rlr", "fedavg", "mudhog"]
SEEDS        = [1, 2, 3, 4, 5]

# Map attack name → parser flag
N_ATTACKER_FLAG = {
    "grover":   "--n_attacker_grover",
    "noise":    "--n_attacker_noise",
    "bitflip":  "--n_attacker_bitflip",
    "signflip": "--n_attacker_signflip",
}


def n_attackers_for(q: float, n: int = NUM_CLIENTS) -> int:
    """Round q*n to nearest int, min 1 when q > 0."""
    k = int(round(q * n))
    if q > 0 and k == 0:
        k = 1
    return k


def csv_exists(path: str) -> bool:
    return os.path.exists(path) and os.path.getsize(path) > 0


def build_argv(
    aggregator: str,
    seed: int,
    epochs: int,
    csv_path: str,
) -> list[str]:
    """Build the full argv list for a single run."""
    n_atk = n_attackers_for(Q)
    tag = (f"exp_rlr|{DATASET}|{ATTACK}|{aggregator}"
           f"|q={Q}|rho={RHO}|seed={seed}")

    argv = [
        sys.executable, PARSER_PY,
        "--dataset",       DATASET,
        "--AR",            aggregator,
        "--model_type",    MODEL_TYPE,
        "--loader_type",   LOADER_TYPE,
        "--alpha",         str(ALPHA),
        "--num_clients",   str(NUM_CLIENTS),
        "--epochs",        str(epochs),
        "--inner_epochs",  str(INNER_EPOCHS),
        "--seed",          str(seed),
        "--poison_frac",   str(RHO),
        "--csv_log_path",  csv_path,
        "--log_norm_cosine",
        "--exp_tag",       tag,
        "--attacks",       f"quantum_{ATTACK}",
        N_ATTACKER_FLAG[ATTACK], str(n_atk),
    ]
    return argv


def run_one(csv_path: str, argv: list[str], dry_run: bool = False) -> int:
    """Run a single configuration, skipping if the CSV already exists."""
    if csv_exists(csv_path):
        print(f"[SKIP] {csv_path}")
        return 0
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    print(f"[RUN ] {csv_path}")
    if dry_run:
        print("       " + " ".join(argv))
        return 0
    return subprocess.call(argv, cwd=CULT_ROOT)


def main():
    ap = argparse.ArgumentParser(
        description="RLR defense vs sign-flip attack on MNIST (q=0.50)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print planned commands without executing them.")
    ap.add_argument("--epochs", type=int, default=100,
                    help="Number of global FL rounds (default: 100).")
    args = ap.parse_args()

    out_dir = os.path.join(RESULTS_ROOT, "exp_rlr_signflip")
    total, skipped, failed = 0, 0, 0

    for agg in AGGREGATORS:
        for seed in SEEDS:
            csv_path = os.path.join(
                out_dir,
                f"{agg}_{ATTACK}_q{Q}_s{seed}.csv",
            )
            argv = build_argv(
                aggregator=agg,
                seed=seed,
                epochs=args.epochs,
                csv_path=csv_path,
            )
            total += 1
            if csv_exists(csv_path):
                skipped += 1
            rc = run_one(csv_path, argv, dry_run=args.dry_run)
            if rc != 0:
                failed += 1
                print(f"[FAIL] exit code {rc}: {csv_path}")

    print(f"\n{'='*60}")
    print(f"EXP-RLR summary: {total} configs, "
          f"{skipped} skipped, {failed} failed")
    print(f"Results dir: {out_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
