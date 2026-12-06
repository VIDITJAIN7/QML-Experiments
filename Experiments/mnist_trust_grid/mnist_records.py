"""Identity and measurement checks shared by the MNIST experiment and reports."""
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

ROUNDS = 100
# Scientific identity of the latest published MNIST calibration at the source revision.
PROTOCOL_HASH = "620559fab96fbf17b575510b12e98da843d876b8aba85eed77559605deb6b4ad"


@dataclass(frozen=True)
class Run:
    family: str
    client_pct: int
    activation_pct: int
    arm: str
    seed: int

    @property
    def group(self):
        return self.family, self.client_pct, self.activation_pct, self.arm

    @property
    def relative_path(self):
        q, rho = self.client_pct / 100, self.activation_pct / 100
        return Path("mnist") / self.family / f"q{q:g}_rho{rho:g}_s{self.seed}_{self.arm}"


def read_curve(path, run, labelled):
    import numpy as np
    info = json.loads((path / "run.json").read_text())
    observed = tuple(info[k] for k in ("dataset", "attack", "q", "rho", "arm", "seed"))
    expected = ("mnist", run.family, run.client_pct / 100, run.activation_pct / 100,
                run.arm, run.seed)
    roster = sorted(np.random.RandomState(run.seed).permutation(20)[:run.client_pct // 5])
    if observed != expected or info["persistent_ids"] != roster:
        raise ValueError(f"Unexpected settings or client roster at {path}")
    sizes = info["training_examples"], info["validation_examples"]
    if sizes != ((53_996, 6_004) if run.arm == "defense" else (60_000, 0)):
        raise ValueError(f"Unexpected MNIST training/holdout sizes at {path}")
    if labelled:
        label = json.loads((path / "label.json").read_text())
        fields = dict(run_hash=PROTOCOL_HASH, arm=run.arm, seed=run.seed,
                      trust_power=0.75 if run.arm == "defense" else None,
                      malicious_clients=len(roster))
        if any(k not in label or label[k] != v for k, v in fields.items()):
            raise ValueError(f"Unexpected calibration or run label at {path}")
    with (path / "rounds.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["round"]) for r in rows] != list(range(1, ROUNDS + 1)):
        raise ValueError(f"Expected exactly rounds 1 through {ROUNDS} at {path}")
    acc = [float(r["accuracy"]) for r in rows]
    done = json.loads((path / "complete.json").read_text())
    if (not all(0 <= v <= 100 for v in acc) or done["rounds"] != ROUNDS
            or not math.isclose(done["accuracy"], acc[-1], abs_tol=1e-4, rel_tol=0)):
        raise ValueError(f"Invalid test accuracy or completion marker at {path}")
    return acc, info["device"]
