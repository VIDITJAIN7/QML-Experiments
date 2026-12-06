"""Local five-seed MNIST controls shared by the benchmark and its plots."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from Experiments.mnist_trust_grid.mnist_records import PROTOCOL_HASH, Run, read_curve

SEEDS = range(1, 6)
ARMS = ("fedavg", "defense")


def curves(output):
    """Read completed local controls. A partial arm retains its measured seed IDs."""
    root = output / "controls"
    result = {arm: {} for arm in ARMS}
    if not root.exists():
        return result
    protocol = root / "protocol.json"
    if not protocol.is_file() and not (root / "training").exists():
        return result
    reference = ROOT / "Results_and_Graphs/Non_persistent_attackers_tuned_def/protocol.json"
    spec = json.loads(protocol.read_text())
    if spec != json.loads(reference.read_text()) or spec["run_hash"] != PROTOCOL_HASH:
        raise ValueError(f"Incompatible clean-control protocol at {protocol}")
    for arm in ARMS:
        for seed in SEEDS:
            run = Run("clean", 0, 0, arm, seed)
            path = root / "training" / run.relative_path
            if (path / "complete.json").is_file():
                result[arm][seed], _ = read_curve(path, run, labelled=True)
    return result


def ensure(output):
    if all(len(seeds) == len(SEEDS) for seeds in curves(output).values()):
        print("All 10 local MNIST clean controls are complete.", flush=True)
        return
    launcher = ROOT / "Experiments/mnist_trust_grid/controls.py"
    subprocess.run([sys.executable, "-u", str(launcher), "--output", str(output)], check=True)
    if any(len(seeds) != len(SEEDS) for seeds in curves(output).values()):
        raise RuntimeError("The clean-control trainer returned with missing MNIST baselines")
