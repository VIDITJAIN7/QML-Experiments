#!/usr/bin/env python3
"""CULT/MNIST experiment 1 (Grover), AND the shared implementation for all four.

Put all four run_consistency_*.py files together in QML-Experiments/Experiments/.
Run each script in turn; each already parallelizes its entire grid:
    python Experiments/run_consistency_grover.py --dry-run
    python Experiments/run_consistency_grover.py
    python Experiments/run_consistency_pauli.py
    python Experiments/run_consistency_bitflip.py
    python Experiments/run_consistency_signflip.py
    # Optional: run the four families with ONE shared worker pool:
    python Experiments/run_consistency_grover.py --all-attacks

Defaults: MNIST; original QNet and original attack QNodes; 4 data + 1 ancilla,
depth 6; K=20, alpha=.9, T=100, E=1; AdamW(lr=.001, weight_decay=.01);
128-sample batches with drop_last, as the original Dirichlet loader actually
uses (parser.py's --batch_size is not wired through that loader).
Five seeds (1..5), paired FedAvg and consistency-defense trajectories.

The default --sweep paper is the UNION, not the Cartesian product, of:
  Table 1: q={0,.05,.1,.2,.3,.4,.5}, rho=.9;
  Figure 2: rho={0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1}, q=.2.
That is 18 distinct settings x 5 seeds x 2 arms per attack = 180 trajectories.
Four experiment families therefore contain 720 training trajectories.
--sweep q or --sweep rho selects one axis; --sweep grid requests their product.
--q-values and --rho-values override the corresponding axis. The two arms
share initialization, data, persistent attacker identities, batch orders and
random streams, but each trains its OWN global-model trajectory. Final-seed
means/sample SDs, paired gains, and round-wise means are written to CSV.
Automatic outputs also include summary.md, detector_summary.csv, and headless
PNG/PDF graphs: accuracy_vs_q, accuracy_vs_rho, detector_validation, and
detector_over_rounds. Plots show means +/- sample SD across completed seeds;
partial groups are explicitly labelled n/expected. --summary-only regenerates
all summaries and plots without retraining (use the same scientific options).
Detector frequency means flagged client-rounds / evaluated client-rounds.
Detection accuracy, balanced accuracy, precision, recall and false-positive
rate use simulation ground truth AFTER decisions: S1 active OR S2 changed the
submitted delta. Persistent-attacker identity metrics are recorded separately.
Undefined rates (for example recall when no attacks occurred) remain missing.
Matched arms run on the same device. Hardware used in each round is recorded;
bitwise reproducibility across different CPU/GPU backends is not promised.
--arms defense omits the matched control if it is not wanted.

Shared defense (research hypothesis, not a validated protection): server-side
evaluation of each *submitted* delta on clean, balanced trusted data; class-wise
loss, harmful prediction flips, Jensen-Shannon change, and temporal EMA.
Disagreement alone never rejects a client. Suspicious deltas are rejected or
downweighted, accepted deltas are norm-clipped, then an independent trusted
guard set checks the aggregate with backtracking. If every step fails, keep
the previous model. This mitigates updates; it does NOT unlearn training data.
The detector receives no attacker IDs, activation bits, rho, or local labels.
Ground truth is used only AFTER its decision for evaluation metrics.

Trusted-data protocol: reserve 50/class for detection and 50/class for the
guard from MNIST TRAIN, exclude them from every client. TEST is evaluation
only. This is a necessary change from the paper's no-server-data experiment;
both arms use the same remaining 59,000 samples. A fixed split/partition seed
1 matches the original loader's fixed partition seed; the five run seeds vary
initialization, batch orders, attacks and optimization. No class relabelling,
duplicate-image voting, stochastic-shot claims or test-set tuning is used.
Analytic shots=None predictions are deterministic; repeats of a frozen model
would add no information. Temporal signals use newly trained updates.

Source fidelity: imports tasks.mnist.QNet and calls the original
Attacker_QuantumTrojan.getDelta ONCE per client-round, caching its result.
The training adapter preserves the original round-level S1 Bernoulli switch,
independent S2 switch/history/crafting, loss scaling and fresh random trojan
layer per round. In particular, upstream's fresh trojan weights are NOT in
the optimizer and the clean layer is restored before export. This source
quirk is deliberately preserved; this is not a silent repair of the attack.
Redundant diagnostic forward passes and per-batch host-to-device input transfers
are removed. --attack-weight-mode shared explicitly opts into a changed attack:
the trojan uses the clean layer's optimizable weights. Results are separated
by protocol hash. Do not mix this ablation with source-mode paper comparisons.

Linux/Threadripper + Ada: default auto uses one CUDA worker, if available, plus
independent CPU workers, capped at 24 total; 4 physical cores per worker.
All 5-wire statevectors use original batched default.qubit Torch backprop;
CUDA places both network and statevector operations on the GPU. Prepared
float32 MNIST is memory-mapped/shared on CPU and resident on CUDA (~274 MiB).
No DataLoader subprocesses; no nested process oversubscription. --jobs and
--threads tune throughput; --device cpu/cuda/hybrid selects scheduling.
FP32 classical layers, original quantum precision; no AMP/TF32 by default.
--fast-math opts into TF32/cuDNN benchmarking. Actual CPU/GPU crossover must
be benchmarked on your workstation; no hardware speedup is claimed here.

Runs resume from atomic checkpoints (default every 5 rounds), including
optimizer state, attack history, detector EMA and logs. A nonempty CSV is NOT
treated as completion. Outputs are isolated by full scientific-config/source
hash; interrupted runs cannot silently contaminate completed-run averages.
Only completed trajectories count. No incomplete group is labelled five-run.

Existing requirements: torch, torchvision, PennyLane, numpy, scikit-learn,
scipy, matplotlib. Tested against torch 2.7.1/PennyLane 0.41.1. For that PennyLane version,
autoray<0.8 may be needed. No additional ML/logging framework is introduced.

The GitHub QML-Experiments tree currently contains an unconfigured CULT gitlink;
a fresh checkout may have no tasks/mnist.py. Use an existing complete CULT
checkout via --cult-root, or explicitly obtain the authors' pinned source:
    git clone https://github.com/AakarM1/CULT-CircUit-Level-backdoor-Threat.git CULT
    git -C CULT checkout 30570586cfe2cc0984434da6cb1ec6a9483d86c5
These scripts never modify the repository's existing source files.

Source: https://github.com/AakarM1/CULT-CircUit-Level-backdoor-Threat
commit 30570586cfe2cc0984434da6cb1ec6a9483d86c5; paper section 6, Fig.2/Table 1.
User repository inspected at b124ee1bede5ec384753d52571bb3e9772813953.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import statistics
import sys
import time
import traceback

VERSION = "consistency-mnist-v1"
UPSTREAM_COMMIT = "30570586cfe2cc0984434da6cb1ec6a9483d86c5"
Q_VALUES = (0.0, .05, .1, .2, .3, .4, .5)
RHO_VALUES = (0.0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0)
ATTACKS = ("grover", "noise", "bitflip", "signflip")
TRIGGERS = {"grover": [1, 0, 1, 0], "noise": [.2, 1.3, 2., .5],
            "bitflip": [3, [1, 0, 1, 0]], "signflip": [.25, [1, 0, 1, 0]]}
SOURCE_FILES = ("tasks/mnist.py", "tasks/cifar.py", "clients.py", "clients_attackers.py",
                "dataloader.py", "utils/utils.py", "utils/backdoor_utils.py",
                "utils/backdoor_semantic_utils.py", "utils/blur_images.py")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def seed_for(seed, round_id=0, client=0, stream=0):
    # Independent of arm, worker count, grid ordering and defense computation.
    return int(digest([int(seed), int(round_id), int(client), int(stream)])[:8], 16)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        path.unlink(missing_ok=True)  # Never leave a summary from another seed selection.
        return
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    os.replace(tmp, path)


@contextlib.contextmanager
def file_lock(path, blocking=True):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def resolve_cult(explicit=None):
    roots = ([Path(explicit)] if explicit else [])
    for root in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent,
                 Path.cwd()):
        roots.extend([root / "CULT", root / "CULT-Original", root])
    for root in roots:
        if all((root / name).is_file() for name in SOURCE_FILES):
            return root.resolve()
    raise FileNotFoundError(
        "Complete CULT source not found. The public QML-Experiments CULT gitlink "
        "has no submodule URL. Pass --cult-root /path/to/complete/CULT (containing "
        "tasks/mnist.py and clients_attackers.py). The pinned clone commands are "
        "in this script's top docstring. No repository files were changed.")


def runtime(cult_root=None, threads=4, fast_math=False, cores=None):
    # Called before importing torch in every spawned process.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if cores and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cores))
    global torch, np, F, mnist, Trojan
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # Runtime may already be initialized by a self-test.
    torch.backends.cuda.matmul.allow_tf32 = fast_math
    torch.backends.cudnn.allow_tf32 = fast_math
    torch.backends.cudnn.benchmark = fast_math
    torch.backends.cudnn.deterministic = not fast_math
    torch.use_deterministic_algorithms(not fast_math)
    if cult_root is not None:
        root = str(cult_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        mnist = importlib.import_module("tasks.mnist")
        Trojan = importlib.import_module("clients_attackers").Attacker_QuantumTrojan
        if (mnist.n_qubits, mnist.n_wires, mnist.q_depth) != (4, 5, 6):
            raise ValueError("Expected original MNIST circuit: 4 data + 1 ancilla, depth 6.")
        if mnist.quantum_circuit.device.shots.total_shots is not None:
            raise ValueError("This experiment requires the original analytic shots=None circuit.")


def prepare_data(data_root, cache_root):
    """Cache EXACT torchvision PIL Resize/ToTensor/Normalize once, not per epoch."""
    import torchvision
    from torchvision import datasets, transforms
    import PIL
    key = digest({"torchvision": torchvision.__version__, "pillow": PIL.__version__,
                  "resize": [32, 32], "mean": .1307, "std": .3081})[:12]
    root = Path(cache_root) / f"mnist-{key}"
    root.mkdir(parents=True, exist_ok=True)
    with file_lock(root / ".prepare.lock"):
        marker = root / "complete.json"
        if marker.exists():
            metadata = json.loads(marker.read_text())
            if all((root / name).is_file() and (root / name).stat().st_size == size
                   for name, size in metadata["sizes"].items()):
                return root
        transform = transforms.Compose([transforms.Resize((32, 32)),
                                        transforms.ToTensor(),
                                        transforms.Normalize((.1307,), (.3081,))])
        for split, train in (("train", True), ("test", False)):
            dataset = datasets.MNIST(str(data_root), train=train, download=True,
                                     transform=transform)
            tmp = root / f"{split}_x.tmp.npy"
            x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                                         shape=(len(dataset), 1, 32, 32))
            for i in range(len(dataset)):
                x[i] = dataset[i][0].numpy()
            x.flush()
            del x
            os.replace(tmp, root / f"{split}_x.npy")
            ytmp = root / f"{split}_y.tmp.npy"
            np.save(ytmp, np.asarray(dataset.targets, dtype=np.int64))
            os.replace(ytmp, root / f"{split}_y.npy")
        atomic_json(marker, {"sizes": {p.name: p.stat().st_size for p in root.glob("*.npy")},
                             "transform": "PIL Resize32, ToTensor, Normalize(.1307,.3081)"})
    return root


def load_data(cache, device):
    # Copy-on-write mappings avoid readonly tensor warnings, share physical pages,
    # and protect the cached arrays. Code never mutates these tensors.
    arrays = [np.load(Path(cache) / f"{s}_{v}.npy", mmap_mode="c")
              for s in ("train", "test") for v in ("x", "y")]
    return tuple(torch.from_numpy(a).to(device) for a in arrays)


def split_data(labels, clients, alpha, probe_per_class, guard_per_class, split_seed):
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.RandomState(split_seed)
    probe, guard, remaining = [], [], []
    for klass in range(10):
        ids = np.flatnonzero(labels == klass)
        rng.shuffle(ids)
        n = probe_per_class + guard_per_class
        if len(ids) <= n:
            raise ValueError(f"Insufficient training samples of class {klass}.")
        probe.extend(ids[:probe_per_class])
        guard.extend(ids[probe_per_class:n])
        remaining.extend(ids[n:])
    # Original per-class Dirichlet proportions + categorical assignment, fixed
    # seed 1 by default. Apply it AFTER removing trusted training examples.
    rng = np.random.RandomState(split_seed)
    remaining = np.sort(remaining)
    parts = [[] for _ in range(clients)]
    for klass in range(10):
        ids = remaining[labels[remaining] == klass].copy()
        rng.shuffle(ids)
        probs = rng.dirichlet([alpha] * clients)
        assignment = rng.choice(clients, size=len(ids), p=probs)
        for cid in range(clients):
            parts[cid].extend(ids[assignment == cid].tolist())
    return [np.array(v, dtype=np.int64) for v in parts], np.array(probe), np.array(guard)


class TensorBatches:
    """Deterministic per-client shuffling; no transforms or worker spawn per batch."""
    def __init__(self, x, y, indices, batch_size):
        self.x, self.y = x, y
        self.ids = torch.as_tensor(indices, dtype=torch.long, device=x.device)
        self.batch_size = batch_size
        self.seed = 0

    def __len__(self):
        return len(self.ids) // self.batch_size

    def __iter__(self):
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        order = torch.randperm(len(self.ids), generator=generator).to(self.ids.device)
        ids = self.ids[order]
        for start in range(0, len(ids) - self.batch_size + 1, self.batch_size):
            take = ids[start:start + self.batch_size]
            yield self.x[take], self.y[take]


def state_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def move_optimizer(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            # Non-capturable AdamW keeps its step scalar on CPU.
            if isinstance(v, torch.Tensor) and k != "step":
                state[k] = v.to(device)


def train_client(client, base, round_id, cfg, seed, malicious):
    """Source-faithful training adapter; detector never calls this function."""
    client.model.load_state_dict(base)
    client.original_state = {k: v.clone() for k, v in base.items()}
    seed_all(seed_for(seed, round_id, client.cid, 1))
    clean = client.model.q_layer
    active = False
    trojan = None
    if malicious:
        client.round_index = round_id
        factory = getattr(client.model, f"q_layer_{client.attack_type}")
        params = client.trigger_params
        trojan = factory(params) if client.attack_type in ("grover", "noise") else factory(*params)
        if cfg["attack_weight_mode"] == "shared":
            trojan.weights = clean.weights
            # TorchLayer evaluates its qnode_weights mapping, not just the
            # registered attribute; keep both references on the same Parameter.
            trojan.qnode_weights["weights"] = clean.weights
        active = round_id > client.burn_in_rounds and random.random() <= client.poison_frac
    client.model.to(client.device).train()
    move_optimizer(client.optimizer, client.device)
    if trojan is not None:
        trojan.to(client.device)
    try:
        client.model.q_layer = trojan if active else clean
        for epoch in range(cfg["local_epochs"]):
            client.dataLoader.seed = seed_for(seed, round_id, client.cid, 100 + epoch)
            for x, y in client.dataLoader:
                client.optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(client.model(x), y)
                if active:
                    loss = loss * client.loss_scale_factor
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite local loss: client {client.cid}")
                loss.backward()
                client.optimizer.step()
    finally:
        client.model.q_layer = clean
        client.model.cpu()
    raw = {k: client.model.state_dict()[k].detach() - base[k] for k in base}
    if malicious:
        # Crucial: exactly one independent S2 draw/export. Same delta is evaluated,
        # logged and aggregated; no getDelta() calls inside the detector.
        delta = {k: v.detach().cpu().clone() for k, v in client.getDelta().items()}
        s2_changed = any(not torch.equal(raw[k], delta[k]) for k in raw)
    else:
        delta, s2_changed = raw, False
    return delta, {"s1_active": bool(active), "s2_changed": bool(s2_changed)}


def logits_for(model, x, batch_size):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch_size]).detach().cpu()
                          for i in range(0, len(x), batch_size)])


def class_losses(logits, labels):
    losses = F.cross_entropy(logits, labels, reduction="none")
    return torch.stack([losses[labels == c].mean() for c in range(10)])


def load_candidate(model, base, delta=None, scale=1.):
    state = base if delta is None else {k: base[k] + scale * delta[k] for k in base}
    model.load_state_dict(state)


def js_distance(p, q):
    p, q = p.clamp_min(1e-8), q.clamp_min(1e-8)
    m = .5 * (p + q)
    return .5 * ((p * (p / m).log()).sum(-1) + (q * (q / m).log()).sum(-1))


def robust_z(values, floor):
    median = np.median(values, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(values - median), axis=0), floor)
    return np.maximum(0., (values - median) / scale)


class ConsistencyDefense:
    """One common detector/mitigator. No access to adversary simulation metadata."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.ema = {}

    def score(self, ids, base_logits, candidate_logits, labels):
        base_class = class_losses(base_logits, labels)
        base_pred = base_logits.argmax(1)
        base_prob = base_logits.softmax(1)
        rows, class_delta = [], []
        for cid, logits in zip(ids, candidate_logits):
            if not torch.isfinite(logits).all():
                rows.append({"cid": cid, "invalid": True})
                class_delta.append(np.full(10, np.nan))
                continue
            d = (class_losses(logits, labels) - base_class).numpy()
            pred = logits.argmax(1)
            bad = ((base_pred == labels) & (pred != labels)).float().mean().item()
            good = ((base_pred != labels) & (pred == labels)).float().mean().item()
            rows.append({"cid": cid, "invalid": False, "mean_loss_delta": float(d.mean()),
                         "worst_class_loss_delta": float(d.max()),
                         "harmful_flip_rate": bad, "beneficial_flip_rate": good,
                         "disagreement": (base_pred != pred).float().mean().item(),
                         "js": js_distance(base_prob, logits.softmax(1)).mean().item(),
                         "class_loss_delta": d.tolist()})
            class_delta.append(d)
        valid = [i for i, row in enumerate(rows) if not row["invalid"]]
        if valid:
            matrix = np.array([class_delta[i] for i in valid])
            means = matrix.mean(1)
            # Class-specific robust comparison reduces punishment of legitimate
            # class specialization. Average the two largest positive class z's.
            class_z = np.sort(robust_z(matrix, self.cfg["class_floor"]), axis=1)[:, -2:].mean(1)
            loss_z = robust_z(means, self.cfg["loss_floor"])
            net_flips = np.array([rows[i]["harmful_flip_rate"] - rows[i]["beneficial_flip_rate"]
                                  for i in valid])
            flip_z = robust_z(net_flips, .01)
            js_z = robust_z(np.array([rows[i]["js"] for i in valid]), .0001)
            for j, i in enumerate(valid):
                row = rows[i]
                harmful = (means[j] > self.cfg["loss_floor"] or
                           (np.maximum(matrix[j], 0).mean() > self.cfg["class_floor"]
                            and net_flips[j] > .01))
                risk = min(50., float(max(loss_z[j], class_z[j]) + .25 * flip_z[j] + .25 * js_z[j]))
                if not harmful:
                    risk = 0.
                old = self.ema.get(str(row["cid"]), 0.)
                ema = self.cfg["ema_decay"] * old + (1. - self.cfg["ema_decay"]) * risk
                self.ema[str(row["cid"])] = ema
                rejected = bool(harmful and (risk >= self.cfg["threshold"] or
                                            ema >= self.cfg["temporal_threshold"]))
                weight = 0. if rejected else math.exp(-.5 * max(risk - 1., 0.) - .25 * ema)
                row.update(risk=risk, ema=ema, rejected=rejected, trust_weight=weight)
        for row in rows:
            if row["invalid"]:
                self.ema[str(row["cid"])] = self.cfg["threshold"]
                row.update(risk=50., ema=self.cfg["threshold"], rejected=True, trust_weight=0.)
        return rows

    def aggregate(self, model, base, deltas, ids, probe_x, probe_y, guard_x, guard_y, batch_size):
        load_candidate(model, base)
        base_logits = logits_for(model, probe_x, batch_size)
        candidate_logits = []
        for delta in deltas:
            if not all(torch.isfinite(v).all() for v in delta.values()):
                candidate_logits.append(torch.full_like(base_logits, float("nan")))
            else:
                load_candidate(model, base, delta)
                candidate_logits.append(logits_for(model, probe_x, batch_size))
        rows = self.score(ids, base_logits, candidate_logits, probe_y)
        weights = np.array([row["trust_weight"] for row in rows])
        norms = np.array([math.sqrt(sum(float(v.double().square().sum()) for v in d.values()))
                          if not row["invalid"] else float("inf")
                          for d, row in zip(deltas, rows)])
        accepted = weights > 0
        aggregate = {k: torch.zeros_like(v) for k, v in base.items()}
        if accepted.any():
            cap = max(float(np.median(norms[accepted])) * self.cfg["clip_multiplier"], 1e-12)
            weights /= weights.sum()
            for i in np.flatnonzero(accepted):
                clip = float(min(1., cap / max(norms[i], 1e-12)))
                for k in aggregate:
                    aggregate[k].add_(deltas[i][k], alpha=float(weights[i]) * clip)
                rows[i]["norm_clip"] = clip
        for i, row in enumerate(rows):
            row["aggregation_weight"] = float(weights[i])
            row.setdefault("norm_clip", 0.)
        # Guard has different images from the detection set. Test data is absent.
        load_candidate(model, base)
        old_class = class_losses(logits_for(model, guard_x, batch_size), guard_y)
        chosen, guard_change = 0., 0.
        if accepted.any():
            for scale in (1., .5, .25, .125):
                load_candidate(model, base, aggregate, scale)
                new_class = class_losses(logits_for(model, guard_x, batch_size), guard_y)
                change = new_class - old_class
                if (torch.isfinite(change).all() and
                        change.mean() <= self.cfg["guard_tolerance"] and
                        change.max() <= self.cfg["guard_class_tolerance"]):
                    chosen, guard_change = scale, float(change.mean())
                    break
        load_candidate(model, base, aggregate, chosen)
        return state_cpu(model), rows, {"server_step": chosen, "guard_loss_delta": guard_change}


def evaluate(model, x, y, batch_size):
    logits = logits_for(model, x, batch_size)
    labels = y.detach().cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite global test logits.")
    pred = logits.argmax(1)
    per_class = [float((pred[labels == c] == c).float().mean() * 100) for c in range(10)]
    return {"test_accuracy": float((pred == labels).float().mean() * 100),
            "test_loss": float(F.cross_entropy(logits, labels)),
            "test_macro_accuracy": statistics.mean(per_class),
            "test_min_class_accuracy": min(per_class), "test_per_class_accuracy": per_class}


def confusion(rows, truth):
    tp = sum(row["rejected"] and truth[row["cid"]] for row in rows)
    fp = sum(row["rejected"] and not truth[row["cid"]] for row in rows)
    fn = sum(not row["rejected"] and truth[row["cid"]] for row in rows)
    tn = sum(not row["rejected"] and not truth[row["cid"]] for row in rows)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn)


def rates(counts):
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    total = tp + fp + fn + tn
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {"precision": tp / (tp + fp) if tp + fp else None,
            "recall": recall,
            "fpr": fp / (fp + tn) if fp + tn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "accuracy": (tp + tn) / total if total else None,
            "balanced_accuracy": (recall + specificity) / 2
            if recall is not None and specificity is not None else None,
            "flagged_frequency": (tp + fp) / total if total else None,
            "attack_frequency": (tp + fn) / total if total else None}


def checkpoint(path, round_id, global_state, clients, detector, metrics, details):
    payload = {"round": round_id, "global": global_state,
               "optimizers": [cpu_tree(c.optimizer.state_dict()) for c in clients],
               "attack_history": [getattr(c, "honest_history", []) for c in clients],
               "ema": detector.ema, "metrics": metrics, "details": details}
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_arm(attack, q, rho, seed, arm, cfg, data, device):
    run_id = f"q{q:g}_rho{rho:g}_s{seed}_{arm}"
    folder = Path(cfg["output"]) / attack / run_id
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "complete.json"
    with file_lock(folder / ".run.lock", blocking=False):
        if complete.exists():
            result = json.loads(complete.read_text())
            if result["protocol_hash"] != cfg["protocol_hash"] or result["rounds"] != cfg["rounds"]:
                raise ValueError(f"Completion/config mismatch in {folder}")
            return result
        seed_all(seed_for(seed, stream=0))
        x, y, tx, ty = data
        parts, probe, guard = split_data(y.cpu().numpy(), cfg["clients"], cfg["alpha"],
                                        cfg["probe_per_class"], cfg["guard_per_class"],
                                        cfg["split_seed"])
        if any(len(p) < cfg["batch_size"] for p in parts):
            raise ValueError("A client has fewer than one full batch; lower --batch-size.")
        rng = np.random.RandomState(seed_for(seed, stream=2))
        n_mal = round(q * cfg["clients"])
        malicious = set(rng.permutation(cfg["clients"])[:n_mal].tolist())
        model = mnist.QNet().to(device)
        global_state = state_cpu(model)
        initial_hash = hashlib.sha256(b"".join(v.numpy().tobytes() for v in global_state.values())).hexdigest()
        clients = []
        for cid, part in enumerate(parts):
            local = mnist.QNet()
            local.load_state_dict(global_state)
            loader = TensorBatches(x, y, part, cfg["batch_size"])
            optimizer = torch.optim.AdamW(local.parameters(), lr=cfg["lr"],
                                           weight_decay=cfg["weight_decay"])
            if cid in malicious:
                client = Trojan(cid, local, loader, optimizer, F.cross_entropy, device,
                                inner_epochs=cfg["local_epochs"], attack_type=attack,
                                trigger_params=TRIGGERS[attack], poison_frac=rho,
                                num_attackers=n_mal)
            else:
                # Original base Client constructor; overridden training is above.
                Client = importlib.import_module("clients").Client
                client = Client(cid, local, loader, optimizer, F.cross_entropy, device,
                                inner_epochs=cfg["local_epochs"])
            clients.append(client)
        probe_ids = torch.as_tensor(probe, device=x.device)
        guard_ids = torch.as_tensor(guard, device=x.device)
        probe_x, probe_y = x[probe_ids], y[probe_ids].cpu()
        guard_x, guard_y = x[guard_ids], y[guard_ids].cpu()
        detector = ConsistencyDefense(cfg)
        cp = folder / "checkpoint.pt"
        metrics, details, start = [], [], 1
        if cp.exists():
            # Only load our locally generated checkpoint, never a downloaded one.
            saved = torch.load(cp, map_location="cpu", weights_only=True)
            global_state = saved["global"]
            start = saved["round"] + 1
            metrics, details, detector.ema = saved["metrics"], saved["details"], saved["ema"]
            for client, opt, history in zip(clients, saved["optimizers"], saved["attack_history"]):
                client.optimizer.load_state_dict(opt)
                if client.cid in malicious:
                    client.honest_history = history
        atomic_json(folder / "run.json", {
            "protocol_hash": cfg["protocol_hash"], "attack": attack, "q": q, "rho": rho,
            "seed": seed, "arm": arm, "device": device, "initial_hash": initial_hash,
            "malicious_ids_evaluation_only": sorted(malicious),
            "client_sizes": [len(p) for p in parts],
            "split_hash": digest([p.tolist() for p in parts] + [probe.tolist(), guard.tolist()]),
            "probe_indices": probe.tolist(), "guard_indices": guard.tolist(),
            "attack_weight_mode": cfg["attack_weight_mode"], "resume_round": start})
        for round_id in range(start, cfg["rounds"] + 1):
            tic = time.perf_counter()
            deltas, events = [], {}
            for client in clients:
                delta, event = train_client(client, global_state, round_id, cfg, seed,
                                            client.cid in malicious)
                deltas.append(delta)
                events[client.cid] = event
            if arm == "defense":
                new_state, decisions, info = detector.aggregate(
                    model, global_state, deltas, list(range(cfg["clients"])),
                    probe_x, probe_y, guard_x, guard_y, cfg["eval_batch_size"])
            else:
                if not all(torch.isfinite(v).all() for d in deltas for v in d.values()):
                    raise FloatingPointError("Nonfinite FedAvg update; run is failed, not averaged.")
                # Original Server.FedAvg: uniform mean of client deltas.
                delta = {k: torch.stack([d[k] for d in deltas]).mean(0) for k in global_state}
                load_candidate(model, global_state, delta)
                new_state = state_cpu(model)
                decisions = [{"cid": c.cid, "rejected": False,
                              "aggregation_weight": 1. / len(clients)} for c in clients]
                info = {"server_step": 1., "guard_loss_delta": None}
            global_state = new_state
            # Ground-truth access begins here, after aggregation has finished.
            identity = {c.cid: c.cid in malicious for c in clients}
            activity = {cid: ev["s1_active"] or ev["s2_changed"] for cid, ev in events.items()}
            ident_counts, active_counts = confusion(decisions, identity), confusion(decisions, activity)
            for row in decisions:
                details.append(dict(row, round=round_id, malicious=identity[row["cid"]],
                                    **events[row["cid"]]))
            row = {"round": round_id, "device": device,
                   "n_flagged": sum(d["rejected"] for d in decisions),
                   "n_active": sum(activity.values()), **info,
                   **{f"identity_{k}": v for k, v in {**ident_counts, **rates(ident_counts)}.items()},
                   **{f"active_{k}": v for k, v in {**active_counts, **rates(active_counts)}.items()}}
            if round_id % cfg["eval_every"] == 0 or round_id == cfg["rounds"]:
                row.update(evaluate(model, tx, ty, cfg["eval_batch_size"]))
            row["seconds"] = time.perf_counter() - tic
            metrics.append(row)
            if round_id % cfg["checkpoint_every"] == 0 or round_id == cfg["rounds"]:
                checkpoint(cp, round_id, global_state, clients, detector, metrics, details)
                write_csv(folder / "rounds.csv", metrics)
                write_csv(folder / "clients.csv", details)
            if round_id % 10 == 0 or round_id == cfg["rounds"]:
                print(f"[{device} {attack} {run_id}] round {round_id}/{cfg['rounds']} "
                      f"accuracy={row.get('test_accuracy', 'not evaluated')} flags={row['n_flagged']}", flush=True)
        cumulative = {}
        for prefix in ("identity", "active"):
            counts = {k: sum(row[f"{prefix}_{k}"] for row in metrics) for k in ("tp", "fp", "fn", "tn")}
            cumulative.update({f"{prefix}_{k}": v for k, v in {**counts, **rates(counts)}.items()})
        last = metrics[-1]
        result = {"protocol_hash": cfg["protocol_hash"], "attack": attack, "q": q, "rho": rho,
                  "seed": seed, "arm": arm, "device": device, "rounds": cfg["rounds"],
                  "devices_used": sorted(set(r["device"] for r in metrics)),
                  "initial_hash": initial_hash, **cumulative,
                  **{k: v for k, v in last.items() if k.startswith("test_")},
                  "seconds": sum(r["seconds"] for r in metrics),
                  "skipped_rounds": sum(r["server_step"] == 0 for r in metrics)}
        torch.save(global_state, folder / "final_model.pt")
        atomic_json(complete, result)  # LAST: successful, fully evaluated trajectory only.
        cp.unlink(missing_ok=True)
        return result


def stats(values):
    values = [float(v) for v in values if v is not None and math.isfinite(v)]
    n = len(values)
    if not n:
        return {"n": 0, "mean": None, "std": None, "ci95_halfwidth": None}
    sd = statistics.stdev(values) if n > 1 else None
    from scipy.stats import t
    ci = float(t.ppf(.975, n - 1)) * sd / math.sqrt(n) if n > 1 else None
    return {"n": n, "mean": statistics.mean(values), "std": sd, "ci95_halfwidth": ci}


def render_figures(cfg, rows, curves):
    """Render completed-run statistics only; safe on Linux without a display."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    root = Path(cfg["output"])
    stems = ("accuracy_vs_q", "accuracy_vs_rho", "detector_validation", "detector_over_rounds")
    for stem in stems:
        for ext in ("png", "pdf"):
            (root / f"{stem}.{ext}").unlink(missing_ok=True)
    if not rows:
        return []
    names = {"grover": "Grover", "noise": "Pauli rotation",
             "bitflip": "Bit-flip", "signflip": "Sign-flip"}
    colors = {"grover": "#31688e", "noise": "#d97706",
              "bitflip": "#21918c", "signflip": "#98568d"}
    fixed_q, fixed_rho = cfg["fixed_q"], cfg["fixed_rho"]
    slices = [
        ("q", "rho", fixed_rho, "Malicious clients q (%)", f"rho = {fixed_rho:.0%}"),
        ("rho", "q", fixed_q, "Poisoning probability rho (%)", f"q = {fixed_q:.0%}"),
    ]
    saved = []

    def save(fig, stem, footer):
        fig.text(.5, .015, footer, ha="center", va="bottom", fontsize=8, color="#475569")
        fig.tight_layout(rect=(0, .075, 1, .95))
        for ext in ("png", "pdf"):
            tmp = root / f".{stem}.{os.getpid()}.tmp"
            fig.savefig(tmp, format=ext, dpi=180, bbox_inches="tight", facecolor="white")
            os.replace(tmp, root / f"{stem}.{ext}")
        plt.close(fig)
        saved.append(stem)

    def draw(ax, group, x_key, metric, label, color, factor=1., x_factor=100., offset=7):
        ordered = sorted(group, key=lambda r: r[x_key])
        available = [r for r in ordered if r.get(f"{metric}_mean") is not None]
        if not available:
            return False
        counts = {(r.get(f"{metric}_n", r["n_completed"]), r["n_expected"]) for r in available}
        uniform_partial = len(counts) == 1 and next(iter(counts))[0] < next(iter(counts))[1]
        if uniform_partial:
            n, expected = next(iter(counts))
            label += f" (n={n}/{expected})"
        # NaNs leave a gap at undefined metrics (e.g. no positives => no recall).
        x = [r[x_key] * x_factor for r in ordered]
        y = [r[f"{metric}_mean"] * factor if r.get(f"{metric}_mean") is not None
             else float("nan") for r in ordered]
        sd = [(r.get(f"{metric}_std") or 0.) * factor for r in ordered]
        if x_key == "round":
            ax.plot(x, y, color=color, label=label, linewidth=1.6,
                    marker="o" if len(x) == 1 else None)
            ax.fill_between(x, [a - b for a, b in zip(y, sd)],
                            [a + b for a, b in zip(y, sd)], color=color, alpha=.10)
            annotate = available[-1:]  # Avoid labels on all 100 rounds.
        else:
            ax.errorbar(x, y, yerr=sd, color=color, label=label,
                        marker="o", markersize=4, linewidth=1.5, capsize=2)
            annotate = available
        for r in ([] if uniform_partial else annotate):
            n = r.get(f"{metric}_n", r["n_completed"])
            if n < r["n_expected"]:
                ax.annotate(f"{n}/{r['n_expected']}",
                            (r[x_key] * x_factor, r[f"{metric}_mean"] * factor),
                            xytext=(0, offset), textcoords="offset points",
                            ha="center", fontsize=7, color=color)
        return True

    def finish_axis(ax, xlabel, ylabel, bounded=True):
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.20)
        ax.spines[["top", "right"]].set_visible(False)
        if bounded:
            # Include a zero baseline without clipping a sample-SD interval.
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(-2., lo), max(102., hi))
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, loc="best", frameon=False)
        else:
            ax.text(.5, .5, "No defined completed-run results", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9)

    common_footer = ("Mean +/- 1 sample SD across completed seeds; SD requires n >= 2.\n"
                     "Labels n/expected identify partial groups. Incomplete trajectories are excluded.")
    with plt.rc_context({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 9}):
        for axis, fixed, anchor, xlabel, setting in slices:
            subset = [r for r in rows if math.isclose(r[fixed], anchor)]
            present = [a for a in ATTACKS if any(r["attack"] == a for r in subset)]
            if not present:
                continue
            columns = min(2, len(present))
            nrows = math.ceil(len(present) / columns)
            fig, axes = plt.subplots(nrows, columns, squeeze=False,
                                     figsize=(6 * columns, 4 * nrows))
            fig.suptitle(f"MNIST test accuracy - {setting} - {cfg['rounds']} rounds", fontsize=14)
            for ax, attack in zip(axes.flat, present):
                group = [r for r in subset if r["attack"] == attack]
                for arm, label, color, offset in (
                        ("fedavg", "FedAvg", "#64748b", -13),
                        ("defense", "Consistency defense", "#007f86", 8)):
                    draw(ax, [r for r in group if r["arm"] == arm], axis,
                         "test_accuracy", label, color, offset=offset)
                ax.set_title(names[attack])
                ax.set_xticks(sorted({r[axis] * 100 for r in subset}))
                finish_axis(ax, xlabel, "Test accuracy (%)")
            for ax in list(axes.flat)[len(present):]:
                ax.set_visible(False)
            save(fig, f"accuracy_vs_{axis}", common_footer)

        defense_rows = [r for r in rows if r["arm"] == "defense"]
        if defense_rows:
            fig, axes = plt.subplots(2, 3, figsize=(17, 9))
            fig.suptitle("Validation detector: frequency and correctness", fontsize=15)
            metrics = [
                ("active_flagged_frequency", "Flagged client-rounds (%)"),
                ("active_accuracy", "Detection accuracy (%)"),
                ("active_balanced_accuracy", "Balanced detection accuracy (%)"),
            ]
            for row_index, (axis, fixed, anchor, xlabel, setting) in enumerate(slices):
                subset = [r for r in defense_rows if math.isclose(r[fixed], anchor)]
                for col, (metric, ylabel) in enumerate(metrics):
                    ax = axes[row_index, col]
                    for attack in ATTACKS:
                        draw(ax, [r for r in subset if r["attack"] == attack],
                             axis, metric, names[attack], colors[attack], factor=100.)
                    ax.set_title(setting)
                    if subset:
                        ax.set_xticks(sorted({r[axis] * 100 for r in subset}))
                    finish_axis(ax, xlabel, ylabel)
            save(fig, "detector_validation",
                 common_footer + "\nTruth: S1 active or S2 modified the submitted update. "
                 "Balanced accuracy is omitted when either ground-truth class is absent.")

        defense_curves = [r for r in curves if r["arm"] == "defense"]
        reference = [r for r in defense_curves
                     if math.isclose(r["q"], fixed_q) and math.isclose(r["rho"], fixed_rho)]
        # A single-setting smoke test can still produce its temporal diagnostic.
        if not reference and len({(r["q"], r["rho"]) for r in defense_curves}) == 1:
            reference = defense_curves
        if reference:
            q, rho = reference[0]["q"], reference[0]["rho"]
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            fig.suptitle(f"Validation detector by round - q = {q:.0%}, rho = {rho:.0%}", fontsize=14)
            for ax, metric, ylabel in zip(axes,
                    ("active_flagged_frequency", "active_accuracy"),
                    ("Flagged updates per round (%)", "Detection accuracy (%)")):
                for attack in ATTACKS:
                    draw(ax, [r for r in reference if r["attack"] == attack],
                         "round", metric, names[attack], colors[attack],
                         factor=100., x_factor=1.)
                finish_axis(ax, "Federated round", ylabel)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                if len({r["round"] for r in reference}) == 1:
                    ax.set_xticks([reference[0]["round"]])
            save(fig, "detector_over_rounds", common_footer +
                 "\nFrequency is the fraction of updates rejected, not recall. "
                 "Ground truth is accessed only after the detector decides.")
    return saved


def write_summary_report(cfg, rows, paired, completed, expected, figures):
    def fmt(row, metric, factor=1.):
        if row is None or row.get(f"{metric}_mean") is None:
            return "N/A"
        value = row[f"{metric}_mean"] * factor
        sd = row.get(f"{metric}_std")
        return f"{value:.2f}" + (f" +/- {sd * factor:.2f}" if sd is not None else " (SD undefined)")

    lines = [
        "# MNIST circuit-attack experiment summary", "",
        f"Completed trajectories: **{completed}/{expected}**. "
        f"Requested seeds per setting: **{len(cfg['seeds'])}**; rounds: **{cfg['rounds']}**.",
        "Only completed trajectories enter means. Every table reports its actual sample count. "
        "Unstarted groups are absent; a partial group is not a finished five-run result.", "",
        "Values are mean +/- sample standard deviation across seeds; CSV files also contain "
        "Student-t 95% confidence-interval half-widths. Percent units are used below.", "",
        "The trusted probe and guard samples come from MNIST training data and are excluded "
        "from client training in both arms. Test images only measure classification performance. "
        "This is an experimental defense; no protection guarantee is implied.", "",
        "The ratio grid follows Table 1 and Figure 2. Figure 2 used MUD-HoG in the paper; "
        "these experiments use a paired FedAvg control and the new defense, so their numbers "
        "are not an exact reproduction of that figure.", "",
        "## Classification results", "",
        "| Attack | q (%) | rho (%) | Arm | Completed/expected | Test accuracy (%) |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['attack']} | {r['q'] * 100:g} | {r['rho'] * 100:g} | {r['arm']} | "
                     f"{r['n_completed']}/{r['n_expected']} | {fmt(r, 'test_accuracy')} |")
    lines += ["", "## Paired defense improvement", "",
              "Positive values mean higher test accuracy with the defense, comparing matching seeds.", "",
              "| Attack | q (%) | rho (%) | Paired seeds/expected | Gain (percentage points) |",
              "|---|---:|---:|---:|---:|"]
    for r in paired:
        value = "N/A" if r["mean"] is None else f"{r['mean']:.2f}"
        if r["std"] is not None:
            value += f" +/- {r['std']:.2f}"
        lines.append(f"| {r['attack']} | {r['q'] * 100:g} | {r['rho'] * 100:g} | "
                     f"{r['n']}/{r['expected']} | {value} |")
    lines += ["", "## Validation detector", "",
              "Each decision concerns one submitted client update. A positive prediction is a "
              "**rejected update**; downweighting without rejection does not count as a detection. "
              "A ground-truth positive is a round where S1 was active or S2 changed the submitted "
              "delta. These labels are used only for evaluation after the decision.", "",
              "- Frequency = (TP + FP) / all evaluated client-rounds.",
              "- Accuracy = (TP + TN) / all evaluated client-rounds.",
              "- Balanced accuracy = (recall + specificity) / 2.",
              "- Precision = TP / (TP + FP); recall = TP / (TP + FN); FPR = FP / (FP + TN).", "",
              "Undefined rates remain N/A. Per-rate sample counts in detector_summary.csv may be "
              "smaller than the number of completed runs. Ordinary accuracy can be high when "
              "attacks are rare; interpret it with balanced accuracy, precision, recall and FPR. "
              "Persistent-attacker identity metrics are separate columns in summary.csv.", "",
              "| Attack | q (%) | rho (%) | Runs | Flag frequency (%) | Accuracy (%) | "
              "Balanced accuracy (%) | Precision (%) | Recall (%) | FPR (%) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["arm"] != "defense":
            continue
        vals = " | ".join(fmt(r, f"active_{metric}", 100.) for metric in (
            "flagged_frequency", "accuracy", "balanced_accuracy", "precision", "recall", "fpr"))
        lines.append(f"| {r['attack']} | {r['q'] * 100:g} | {r['rho'] * 100:g} | "
                     f"{r['n_completed']}/{r['n_expected']} | {vals} |")
    lines += ["", "## Graphs", ""]
    for stem in figures:
        lines += [f"### {stem.replace('_', ' ').capitalize()}", "",
                  f"![{stem}]({stem}.png)", "", f"[Vector PDF]({stem}.pdf)", ""]
    if not figures:
        lines += ["No completed results are available for plotting.", ""]
    lines += ["## Machine-readable outputs", "",
              "- summary.csv: full per-setting statistics, per-class accuracy and detection rates.",
              "- detector_summary.csv: defense-only detection statistics and event totals.",
              "- paired_defense_gain_pp.csv: paired improvement across matching seeds.",
              "- round_means.csv: learning curves and per-round detector statistics.",
              "- runs.csv: final results for every completed trajectory.",
              "- Each run folder: rounds.csv, clients.csv, final_model.pt and configuration.", ""]
    path = Path(cfg["output"]) / "summary.md"
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, path)
    print(f"Summary: {completed}/{expected} completed trajectories; "
          f"{len(figures)} graph(s) in PNG and PDF. Open {path}", flush=True)


def summarize(cfg, jobs):
    """Use expected jobs only; never mix other configs, stale seeds, or partial runs."""
    records, rounds = [], []
    for attack, q, rho, seed in jobs:
        for arm in cfg["arms"]:
            folder = Path(cfg["output"]) / attack / f"q{q:g}_rho{rho:g}_s{seed}_{arm}"
            marker = folder / "complete.json"
            if marker.exists():
                result = json.loads(marker.read_text())
                if result["protocol_hash"] == cfg["protocol_hash"] and result["rounds"] == cfg["rounds"]:
                    for prefix in ("identity", "active"):
                        result.update({f"{prefix}_{k}": v for k, v in
                                       rates({k: result[f"{prefix}_{k}"]
                                              for k in ("tp", "fp", "fn", "tn")}).items()})
                    records.append(result)
                    with (folder / "rounds.csv").open() as f:
                        for r in csv.DictReader(f):
                            for prefix in ("identity", "active"):
                                r.update({f"{prefix}_{k}": v for k, v in
                                          rates({k: int(r[f"{prefix}_{k}"])
                                                 for k in ("tp", "fp", "fn", "tn")}).items()})
                            rounds.append(dict(r, attack=attack, q=q, rho=rho, seed=seed, arm=arm))
    grouped = {}
    for record in records:
        key = tuple(record[k] for k in ("attack", "q", "rho", "arm"))
        grouped.setdefault(key, []).append(record)
    rows = []
    measures = ("test_accuracy", "test_loss", "test_macro_accuracy", "test_min_class_accuracy",
                "identity_precision", "identity_recall", "identity_fpr", "identity_f1",
                "identity_accuracy", "identity_balanced_accuracy",
                "active_precision", "active_recall", "active_fpr", "active_f1",
                "active_accuracy", "active_balanced_accuracy",
                "active_flagged_frequency", "active_attack_frequency", "seconds", "skipped_rounds")
    for key, group in sorted(grouped.items()):
        row = dict(zip(("attack", "q", "rho", "arm"), key))
        row.update(n_completed=len(group), n_expected=len(cfg["seeds"]),
                   complete=len(group) == len(cfg["seeds"]))
        for kind in ("tp", "fp", "fn", "tn"):
            row[f"active_{kind}_total"] = sum(r[f"active_{kind}"] for r in group)
        row["client_rounds_total"] = sum(row[f"active_{k}_total"] for k in ("tp", "fp", "fn", "tn"))
        row["flagged_updates_total"] = row["active_tp_total"] + row["active_fp_total"]
        for measure in measures:
            row.update({f"{measure}_{k}": v for k, v in stats([r.get(measure) for r in group]).items()})
        for klass in range(10):
            row.update({f"class_{klass}_accuracy_{k}": v for k, v in
                        stats([r["test_per_class_accuracy"][klass] for r in group]).items()})
        # Matched q=0 baseline, if present. Never substitute another arm.
        controls = {r["seed"]: r for r in grouped.get((key[0], 0., cfg["fixed_rho"], key[3]), [])}
        drops = [controls[r["seed"]]["test_accuracy"] - r["test_accuracy"]
                 for r in group if r["seed"] in controls]
        row.update({f"accuracy_drop_pp_{k}": v for k, v in stats(drops).items()})
        rows.append(row)
    paired = []
    for (attack, q, rho, arm), group in sorted(grouped.items()):
        if arm != "defense":
            continue
        control = {r["seed"]: r for r in grouped.get((attack, q, rho, "fedavg"), [])}
        gains = [r["test_accuracy"] - control[r["seed"]]["test_accuracy"]
                 for r in group if r["seed"] in control]
        paired.append(dict(attack=attack, q=q, rho=rho, expected=len(cfg["seeds"]),
                           complete=len(gains) == len(cfg["seeds"]), **stats(gains)))
    round_groups = {}
    for row in rounds:
        key = (row["attack"], row["q"], row["rho"], row["arm"], int(row["round"]))
        round_groups.setdefault(key, []).append(row)
    curves = []
    for key, group in sorted(round_groups.items()):
        row = dict(zip(("attack", "q", "rho", "arm", "round"), key))
        row.update(n_completed=len(group), n_expected=len(cfg["seeds"]))
        for measure in ("test_accuracy", "test_loss", "n_flagged", "n_active", "server_step",
                        "active_flagged_frequency", "active_attack_frequency",
                        "active_accuracy", "active_balanced_accuracy", "active_precision",
                        "active_recall", "active_fpr"):
            values = [float(r[measure]) for r in group if r.get(measure) not in (None, "")]
            row.update({f"{measure}_{k}": v for k, v in stats(values).items()})
        curves.append(row)
    root = Path(cfg["output"])
    write_csv(root / "runs.csv", records)
    write_csv(root / "summary.csv", rows)
    write_csv(root / "paired_defense_gain_pp.csv", paired)
    write_csv(root / "round_means.csv", curves)
    detector_rows = [{k: v for k, v in row.items()
                      if k in ("attack", "q", "rho", "n_completed", "n_expected", "complete",
                               "client_rounds_total", "flagged_updates_total") or k.startswith("active_")}
                     for row in rows if row["arm"] == "defense"]
    write_csv(root / "detector_summary.csv", detector_rows)
    figures = render_figures(cfg, rows, curves)
    write_summary_report(cfg, rows, paired, len(records), len(jobs) * len(cfg["arms"]), figures)
    return len(records)


def physical_cores():
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    seen, result = set(), []
    for cpu in allowed:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = ((topology / "physical_package_id").read_text().strip(),
                   (topology / "core_id").read_text().strip())
        except OSError:
            key = ("unknown", cpu)
        if key not in seen:
            seen.add(key)
            result.append(cpu)
    return result


def worker(task_queue, result_queue, cfg, device, cores):
    try:
        runtime(cfg["cult_root"], cfg["threads"], cfg["fast_math"], cores)
        data = load_data(cfg["cache"], device)
    except Exception:
        result_queue.put(("fatal", None, traceback.format_exc()))
        return
    while True:
        job = task_queue.get()
        if job is None:
            return
        try:
            # Keep matched arms on the same worker/device; they remain independent.
            for arm in cfg["arms"]:
                run_arm(*job, arm, cfg, data, device)
            result_queue.put(("ok", job, ""))
        except Exception:
            result_queue.put(("failed", job, traceback.format_exc()))


def make_grid(args):
    qs = tuple(args.q_values) if args.q_values is not None else Q_VALUES
    rhos = tuple(args.rho_values) if args.rho_values is not None else RHO_VALUES
    if args.sweep == "q":
        settings = {(q, args.fixed_rho) for q in qs}
    elif args.sweep == "rho":
        settings = {(args.fixed_q, rho) for rho in rhos}
    elif args.sweep == "grid":
        settings = {(q, rho) for q in qs for rho in rhos}
    else:
        settings = {(q, args.fixed_rho) for q in qs} | {(args.fixed_q, rho) for rho in rhos}
    if any(not 0 <= q < 1 or not 0 <= rho <= 1 for q, rho in settings):
        raise ValueError("Require 0 <= q < 1 and 0 <= rho <= 1.")
    if any(abs(q * args.clients - round(q * args.clients)) > 1e-8 for q, _ in settings):
        raise ValueError("q * clients must be an integer: do not round 5% into 10%.")
    return sorted(settings)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cult-root", type=Path)
    p.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent / "CULT/data")
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "Results_and_Graphs/consistency")
    p.add_argument("--cache-root", type=Path)
    p.add_argument("--sweep", choices=["paper", "q", "rho", "grid"], default="paper")
    p.add_argument("--q-values", type=float, nargs="+")
    p.add_argument("--rho-values", type=float, nargs="+")
    p.add_argument("--fixed-q", type=float, default=.2)
    p.add_argument("--fixed-rho", type=float, default=.9)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--arms", choices=["both", "defense", "fedavg"], default="both")
    p.add_argument("--all-attacks", action="store_true")
    p.add_argument("--rounds", "--epochs", type=int, default=100)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--clients", type=int, default=20)
    p.add_argument("--alpha", type=float, default=.9)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--probe-per-class", type=int, default=50)
    p.add_argument("--guard-per-class", type=int, default=50)
    p.add_argument("--split-seed", type=int, default=1)
    p.add_argument("--threshold", type=float, default=3.5)
    p.add_argument("--temporal-threshold", type=float, default=2.5)
    p.add_argument("--ema-decay", type=float, default=.75)
    p.add_argument("--loss-floor", type=float, default=.01)
    p.add_argument("--class-floor", type=float, default=.03)
    p.add_argument("--clip-multiplier", type=float, default=1.5)
    p.add_argument("--guard-tolerance", type=float, default=.002)
    p.add_argument("--guard-class-tolerance", type=float, default=.05)
    p.add_argument("--attack-weight-mode", choices=["source", "shared"], default="source")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "hybrid"], default="auto")
    p.add_argument("--jobs", type=int, default=0, help="0: up to 24 workers, limited by physical cores.")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cuda-workers", type=int, default=1)
    p.add_argument("--checkpoint-every", type=int, default=5)
    p.add_argument("--fast-math", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    return p.parse_args(argv)


def main(attack="grover", argv=None):
    args = parse_args(argv)
    if attack not in ATTACKS:
        raise ValueError(attack)
    for field in ("rounds", "local_epochs", "clients", "batch_size", "eval_batch_size", "eval_every",
                  "probe_per_class", "guard_per_class", "threads", "cuda_workers", "checkpoint_every"):
        if getattr(args, field) < 1:
            raise ValueError(f"--{field.replace('_', '-')} must be positive.")
    if (not 0 <= args.ema_decay < 1 or args.jobs < 0 or len(args.seeds) != len(set(args.seeds))
            or args.alpha <= 0 or args.lr <= 0 or args.weight_decay < 0
            or min(args.threshold, args.temporal_threshold, args.loss_floor,
                   args.class_floor, args.clip_multiplier) <= 0
            or min(args.guard_tolerance, args.guard_class_tolerance) < 0):
        raise ValueError("Invalid hyperparameters or duplicate seeds.")
    settings = make_grid(args)
    attacks = ATTACKS if args.all_attacks else (attack,)
    jobs = [(a, q, rho, seed) for a in attacks for q, rho in settings for seed in args.seeds]
    summary_jobs = [(a, q, rho, seed) for a in ATTACKS for q, rho in settings for seed in args.seeds]
    arms = ["fedavg", "defense"] if args.arms == "both" else [args.arms]
    print(f"{len(attacks)} attack family/families; {len(settings)} settings; "
          f"{len(args.seeds)} seeds; {len(jobs) * len(arms)} training trajectories.")
    if args.dry_run:
        print(json.dumps({"attacks": attacks, "q_rho_settings": settings, "seeds": args.seeds,
                          "arms": arms, "circuit": "4+1 wires; depth=6", "clients": args.clients,
                          "rounds": args.rounds, "trusted_train_reserved":
                          10 * (args.probe_per_class + args.guard_per_class)}, indent=2))
        return 0
    cult = resolve_cult(args.cult_root)
    runtime(cult, args.threads, args.fast_math)
    import pennylane
    import torchvision
    source_hashes = {name: hashlib.sha256((cult / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    cfg = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    cfg["arms"] = arms
    cfg["cult_root"] = str(cult)
    scientific = {k: cfg[k] for k in (
        "rounds", "local_epochs", "clients", "alpha", "lr", "weight_decay", "batch_size",
        "eval_batch_size", "eval_every", "probe_per_class", "guard_per_class", "split_seed",
        "threshold", "temporal_threshold", "ema_decay", "loss_floor", "class_floor",
        "clip_multiplier", "guard_tolerance", "guard_class_tolerance", "attack_weight_mode", "fast_math")}
    scientific.update(version=VERSION, source_hashes=source_hashes,
                      driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      torch=torch.__version__, pennylane=pennylane.__version__, torchvision=torchvision.__version__)
    cfg["protocol_hash"] = digest(scientific)
    cfg["output"] = str(args.output.resolve() / cfg["protocol_hash"][:16])
    Path(cfg["output"]).mkdir(parents=True, exist_ok=True)
    atomic_json(Path(cfg["output"]) / "protocol.json", dict(scientific, protocol_hash=cfg["protocol_hash"],
                                                           source_commit_reference=UPSTREAM_COMMIT))
    # One scheduler per protocol output. Prevent accidental over-subscription and
    # summary races when someone launches all four entrypoints concurrently.
    with file_lock(Path(cfg["output"]) / ".scheduler.lock", blocking=False):
        if args.summary_only:
            count = summarize(cfg, summary_jobs)
            print(f"Summarized {count} completed trajectories in {cfg['output']}")
            return 0
        cuda = torch.cuda.is_available()
        mode = ("hybrid" if cuda else "cpu") if args.device == "auto" else args.device
        if mode in ("cuda", "hybrid") and not cuda:
            raise RuntimeError("CUDA requested but unavailable. Install CUDA-enabled PyTorch or use --device cpu.")
        cores = physical_cores()
        capacity = max(1, len(cores) // args.threads)
        nworkers = args.jobs or (args.cuda_workers if mode == "cuda" else min(24, capacity))
        nworkers = min(nworkers, len(jobs))
        if nworkers > capacity:
            raise ValueError("jobs * threads exceeds available physical cores; reduce --jobs or --threads.")
        n_cuda = 0 if mode == "cpu" else (nworkers if mode == "cuda" else min(args.cuda_workers, nworkers))
        devices = ["cuda:0"] * n_cuda + ["cpu"] * (nworkers - n_cuda)
        cfg["cache"] = str(prepare_data(args.data_root.resolve(),
                                       (args.cache_root or args.data_root / ".consistency_cache").resolve()))
        hardware = {"python": sys.version, "cpu_workers": nworkers - n_cuda,
                    "cuda_workers": n_cuda, "threads_per_worker": args.threads,
                    "physical_cores_available": len(cores), "cuda_build": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(0) if cuda else None,
                    "mode": mode, "planned_jobs": jobs, "arms": arms}
        atomic_json(Path(cfg["output"]) / f"launch_{time.time_ns()}.json", hardware)
        print(f"Starting {nworkers - n_cuda} CPU + {n_cuda} CUDA workers; output {cfg['output']}", flush=True)
        ctx = mp.get_context("spawn")
        tasks, results = ctx.Queue(), ctx.Queue()
        for job in jobs:
            tasks.put(job)
        for _ in devices:
            tasks.put(None)
        workers = [ctx.Process(target=worker, args=(tasks, results, cfg, dev,
                   cores[i * args.threads:(i + 1) * args.threads])) for i, dev in enumerate(devices)]
        for process in workers:
            process.start()
        completed, failed = 0, []
        try:
            while completed < len(jobs):
                try:
                    status, job, error = results.get(timeout=2)
                except queue.Empty:
                    if any(p.exitcode not in (None, 0) for p in workers):
                        raise RuntimeError("A worker crashed; checkpoints remain resumable.")
                    if not any(p.is_alive() for p in workers):
                        raise RuntimeError("Workers exited before all jobs reported completion.")
                    continue
                if status == "fatal":
                    raise RuntimeError(error)
                completed += 1
                if status == "failed":
                    failed.append({"job": job, "error": error})
                    print(error, file=sys.stderr, flush=True)
                print(f"[{completed}/{len(jobs)}] {status}: {job}", flush=True)
        finally:
            for process in workers:
                if process.is_alive() and completed < len(jobs):
                    process.terminate()
                process.join()
            atomic_json(Path(cfg["output"]) / f"failures_{time.time_ns()}.json", failed)
            count = summarize(cfg, summary_jobs)
            print(f"Summarized {count} completed trajectories; {len(failed)} failed jobs. {cfg['output']}")
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main("grover"))
