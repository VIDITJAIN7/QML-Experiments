#!/usr/bin/env python3
"""CULT/MNIST experiment 4: phase-estimation sign-flip, phase=.25, mark=[1,0,1,0].

Uses the SAME QNet, detector, repair, split, grid and seeds as the other attacks.
Keep run_consistency_grover.py beside this file: it owns the shared engine.
Usage: python Experiments/run_consistency_signflip.py [--dry-run] [--device auto]
Run --help for the complete protocol, options and source-fidelity notes.
"""
from run_consistency_grover import main

if __name__ == "__main__":
    raise SystemExit(main("signflip"))
