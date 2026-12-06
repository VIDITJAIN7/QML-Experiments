#!/usr/bin/env python3
"""CULT/MNIST experiment 4: Sign-flip.

Calls experiment_common.main(), which imports PeerTrustDefense and
ClientValidator from peer_trust_defense.py. Keep all six Python files together.
Usage: python Experiments/run_consistency_signflip.py [--dry-run] [--device auto]
Run --help for the complete protocol, source-fidelity notes and options.
"""
from experiment_common import main

if __name__ == "__main__":
    raise SystemExit(main("signflip"))
