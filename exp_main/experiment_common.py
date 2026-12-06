#!/usr/bin/env python3
"""Four CULT/MNIST attack experiments with dynamic trust and CLIENT peer checks.

Keep all SIX Python files together in QML-Experiments/Experiments/:
  run_consistency_{grover,pauli,bitflip,signflip}.py: four thin entrypoints.
  experiment_common.py: training, source attacks, data, scheduling and plots.
  peer_trust_defense.py: PeerTrustDefense, ClientValidator and defence helpers.
Each entrypoint selects an attack and calls this runner; this runner imports the
shared defence. The defence module does not import any experiment code.

Run from the repository root:
    python Experiments/run_consistency_grover.py --all-attacks --dry-run
    python Experiments/run_consistency_grover.py --all-attacks
Or run each entrypoint in turn: grover, pauli, bitflip, signflip.
--arms defense runs just the defended trajectories. --summary-only rebuilds
summaries/graphs using the same scientific options without training.

Defaults: original upstream MNIST QNet/QNodes, 4 data qubits + 1 ancilla, depth
6; 20 clients, Dirichlet alpha=.9; 100 rounds, 1 local epoch; AdamW .001,
weight_decay=.01; batch_size=128 and drop_last as upstream loader uses.
Five seeds (1..5); paired independent FedAvg/defence trajectories share the
initial state, partition, local holdouts, attacker IDs, batch orders and attack
random streams. No test images, true attacker IDs, poisoning probability or
activation bits are available to the defence. Test data is offline evaluation.

Default paper sweep is the UNION of q={0,.05,.1,.2,.3,.4,.5}, rho=.9 and
rho={0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1}, q=.2. It has 18 settings, 5 seeds
and 2 arms = 180 trajectories per attack / 720 across four attacks.
--sweep q/rho/grid and --q-values/--rho-values customize the grid.
Figure 2 of CULT used MUD-HoG; here FedAvg is the matched control, not a
reproduction of that figure's aggregation method.

NO SERVER VALIDATION DATA:
All 60,000 MNIST training examples are assigned to clients by upstream-style
Dirichlet partitioning. Each client reserves roughly 10% of ITS OWN examples,
stratified by locally available classes. Those examples remain private to the
ClientValidator instance and are excluded from local training in BOTH arms.
No centrally reserved clean examples, server probe, guard dataset, or server
inference for defence decisions is used. Missing classes stay unsupported.
Local data is not assumed IID or guaranteed clean. The original four CULT
attacks poison circuits/updates and leave the stored MNIST labels unchanged.
This is a single-workstation simulation of logical clients, not a network
implementation or a cryptographic privacy protocol. The simulator necessarily
loads/caches MNIST on the workstation; a deployed ClientValidator lives on the
corresponding client device.

PROPOSED HYBRID (adaptation; not an exact reproduction of either source paper):
1. All client model trust scores start at .5, reviewer credibility at 1.
2. FFL+AD-style two-medoid clustering nominates suspicious models. Higher prior
   trust/credibility and self-reported performance nominate provisional reviewers;
   self-reports alone NEVER increase model trust or certify a client as clean.
3. DBSCAN groups update vectors. Up to two largest clusters provide centroids;
   inverse-distance/prior-trust weighting forms candidate aggregates. Reviewers
   compare them on their LOCAL holdouts. The server receives aggregate class
   loss/accuracy changes and class counts, never private images or labels.
4. A rotating committee (6 default) checks low-trust/suspect models and audits
   EVERY committee member each round, with >=3 distinct peer reviewers per
   reviewed model, never the owner itself. Bootstrap rounds audit every model.
   A rotating sample of other high-trust models is audited as well.
5. Peer scoring uses class-balanced, credibility-weighted robust medians of
   paired candidate-minus-global losses and accuracy changes on each reviewer's
   OWN examples. Absent classes are excluded; a supported class needs >=2 peers.
   No review quorum => no positive certification; the requested model is
   quarantined pending sufficient evidence, without inventing a trust score.
6. Credible peer evidence updates model trust with faster loss than recovery.
   Reviewer credibility is updated by leave-one-out agreement on overlapping
   classes. Trusted clients' updates are also DBSCAN-clustered every round.
   Within-committee DBSCAN outliers receive all available peer reviews before
   their votes can approve low-trust models. Peer-verified harmful reviewers are
   blocked for the current round. Cluster size is never proof of cleanliness.
7. Immediately harmful or sufficiently low-trust updates receive zero weight.
   Others receive trust raised to --trust-power (default 2) times a bounded
   geometry factor. Norm clipping limits
   oversized updates. Zero accepted weight retains the previous global model.
   Low-trust clients are rechecked and can regain trust after favorable evidence.

Source A: Gupta, Markowsky & Das, "Is Performance Fairness Achievable in Presence
of Attackers Under Federated Learning?", ECAI 2023, DOI 10.3233/FAIA230365.
We adapt its two-stage suspect nomination/client verification, not its fairness
boosting objective. Its original procedure has NO persistent trust history.
Source B: Shi et al., "Robust Quantum Federated Learning Against Colluding and
Non-Colluding Byzantine Attacks", TIFS 2026, DOI 10.1109/TIFS.2026.3714274.
We adapt DBSCAN/two-centroid references. Its original candidate selection uses
SERVER validation data; here that selection is explicitly moved to clients.

Threat assumptions: no known-clean reviewers or clean bootstrap are supplied.
Trust means estimated credibility, not verified absence of a backdoor.
Peer consensus needs sufficiently honest, independently supported reviewers.
Colluding reviewers, attacks dormant on local holdouts, and non-IID divergence
can evade or confuse this hybrid. The 50% attacker setting remains a stress
test; no honest-majority guarantee is claimed. No inherited paper theorem or
published performance result is claimed for this hybrid.
--report-policy honest (default) reproduces CULT's original model/update-only
attack: all validation statistics are honestly computed, including on malicious
clients. --report-policy collude adds falsified self/peer reports by malicious
clients; its coalition knowledge stays entirely in the adversarial CLIENT
simulator and never enters the server algorithm. Compare these protocols
separately. The defence still audits reviewers in both cases.

Original attack implementation is imported from the pinned CULT source.
getDelta() is called ONCE per malicious client-round. The training adapter
preserves the upstream S1 Bernoulli switch, independent S2 history/crafting,
loss scaling, fresh trojan weights outside the optimizer, and clean quantum
layer restoration before export. --attack-weight-mode shared is an explicitly
changed attack ablation; do not mix it with the default source-faithful mode.

Linux/96-core Threadripper + Ada: auto schedules one CUDA worker plus CPU
workers, up to 24 total, 4 physical cores each. Batched default.qubit Torch
backprop preserves the original circuits; float32 classical layers, original
quantum precision. No DataLoader subprocesses or nested worker pools. Cached
MNIST is memory-mapped/shared on CPU and resident on CUDA (~274 MiB).
--jobs/--threads/--cuda-workers tune scheduling. --fast-math opts into TF32.
--cuda-threads sets the host cores for each GPU worker independently.
--clean-backend analytic batches the exact clean RX/CNOT readout.
Peer checks are batched, global predictions cached once per reviewer-round.
Actual CPU/GPU throughput is hardware-dependent and must be benchmarked.

Atomic resumable checkpoints include model/optimizer state, attack histories,
model trust, reviewer credibility and peer logs. Every scientific config/source
has its own output hash. Only completed trajectories enter the seed means.
Outputs: summary.md, summary.csv, detector_summary.csv, runs.csv,
paired_defense_gain_pp.csv, round_means.csv, and PNG/PDF figures
accuracy_vs_q/rho, detector_validation, detector_over_rounds, trust_over_rounds.
Per-run clients.csv records trust/credibility, committee membership and cluster
flags; peer_reports.csv records individual validation messages; rounds.csv
records request counts, validation image counts, extra communication bytes,
peer evaluation time, server logic time and overall round time.
Detector graphs distinguish flag frequency, accuracy, balanced accuracy,
precision/recall/FPR. Simulation truth is attached only AFTER defence decisions.

Requirements already used by the repository: torch, torchvision, PennyLane,
numpy, scipy, scikit-learn, matplotlib. For PennyLane .41.1, autoray<.8 may
be needed. Test dependencies: pytest. No extra production framework.
Needs a complete CULT checkout (tasks/mnist.py, clients_attackers.py, etc.).
If the repository's CULT gitlink is empty, obtain the upstream pinned source:
    git clone https://github.com/AakarM1/CULT-CircUit-Level-backdoor-Threat.git CULT
    git -C CULT checkout 30570586cfe2cc0984434da6cb1ec6a9483d86c5
Or pass --cult-root /path/to/complete/CULT. Existing source files are unmodified.
"""
from __future__ import annotations

import argparse
import contextlib
from copy import deepcopy
import csv
import hashlib
import importlib
from itertools import chain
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

import peer_trust_defense as defence_module
from peer_trust_defense import (
    PeerTrustDefense, ClientValidator, digest, seed_for, logits_for,
    load_candidate, weighted_median, kmedoid_suspects, density_clusters,
)

RESULTS_ROOT = Path(__file__).resolve().parent / "results"
VERSION = "peer-trust-mnist-v3-modular"
UPSTREAM_COMMIT = "30570586cfe2cc0984434da6cb1ec6a9483d86c5"
Q_VALUES = (0.0, .05, .1, .2, .3, .4, .5)
RHO_VALUES = (0.0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0)
ATTACKS = ("grover", "noise", "bitflip", "signflip")
TRIGGERS = {"grover": [1, 0, 1, 0], "noise": [.2, 1.3, 2., .5],
            "bitflip": [3, [1, 0, 1, 0]], "signflip": [.25, [1, 0, 1, 0]]}
SOURCE_FILES = ("tasks/mnist.py", "tasks/cifar.py", "clients.py", "clients_attackers.py",
                "dataloader.py", "utils/utils.py", "utils/backdoor_utils.py",
                "utils/backdoor_semantic_utils.py", "utils/blur_images.py")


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


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_tensor_file(path, value):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_directory(path.parent)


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
        f.flush()
        os.fsync(f.fileno())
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


def split_data(labels, clients, alpha, local_val_fraction, split_seed):
    """Partition ALL training examples, then reserve validation inside each client."""
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.RandomState(split_seed)
    parts = [[] for _ in range(clients)]
    for klass in range(10):
        ids = np.flatnonzero(labels == klass)
        rng.shuffle(ids)
        probs = rng.dirichlet([alpha] * clients)
        assignment = rng.choice(clients, size=len(ids), p=probs)
        for cid in range(clients):
            parts[cid].extend(ids[assignment == cid].tolist())
    training, validation = [], []
    for cid, part in enumerate(parts):
        local_rng = np.random.RandomState(seed_for(split_seed, client=cid, stream=200))
        train_ids, val_ids = [], []
        part = np.asarray(part, dtype=np.int64)
        for klass in range(10):
            ids = part[labels[part] == klass].copy()
            local_rng.shuffle(ids)
            nval = min(max(1, int(round(len(ids) * local_val_fraction))), len(ids) - 1) if len(ids) > 1 else 0
            val_ids.extend(ids[:nval])
            train_ids.extend(ids[nval:])
        training.append(np.array(train_ids, dtype=np.int64))
        validation.append(np.array(val_ids, dtype=np.int64))
    return training, validation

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
        if not len(self):
            return
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        order = torch.randperm(len(self.ids), generator=generator).to(self.ids.device)
        ids = self.ids[order[:len(self) * self.batch_size]]
        images = self.x.index_select(0, ids)
        labels = self.y.index_select(0, ids)
        yield from zip(images.split(self.batch_size), labels.split(self.batch_size))


def make_model(cfg):
    model = mnist.QNet()
    if cfg.get("clean_backend", "pennylane") == "analytic":
        from clean_readout import CleanReadout
        model.q_layer = CleanReadout(model.q_layer)
    return model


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
    model = client.training_model
    model.load_state_dict(base)
    client.original_state = base
    seed_all(seed_for(seed, round_id, client.cid, 1))
    clean = model.q_layer
    active = False
    trojan = None
    if malicious:
        client.round_index = round_id
        factory = getattr(model, f"q_layer_{client.attack_type}")
        params = client.trigger_params
        trojan = factory(params) if client.attack_type in ("grover", "noise") else factory(*params)
        if cfg["attack_weight_mode"] == "shared":
            trojan.weights = clean.weights
            # TorchLayer evaluates its qnode_weights mapping, not just the
            # registered attribute; keep both references on the same Parameter.
            trojan.qnode_weights["weights"] = clean.weights
        active = round_id > client.burn_in_rounds and random.random() <= client.poison_frac
    model.train()
    if trojan is not None:
        trojan.to(client.device)
    try:
        model.q_layer = trojan if active else clean
        losses = []
        for epoch in range(cfg["local_epochs"]):
            client.dataLoader.seed = seed_for(seed, round_id, client.cid, 100 + epoch)
            for x, y in client.dataLoader:
                client.optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x), y)
                if active:
                    loss = loss * client.loss_scale_factor
                losses.append(loss.detach())
                loss.backward()
                client.optimizer.step()
        if not torch.isfinite(torch.stack(losses)).all():
            raise FloatingPointError(f"Nonfinite local loss: client {client.cid}")
    finally:
        model.q_layer = clean
    if model is not client.model:
        # CULT exports on CPU. Keep its model/history there and the training
        # parameters and their optimizer together on the GPU throughout.
        client.model.load_state_dict(model.state_dict())
    raw = {k: v.detach().cpu() - base[k] for k, v in client.model.state_dict().items()}
    if malicious:
        # Crucial: exactly one independent S2 draw/export. Same delta is evaluated,
        # logged and aggregated; no getDelta() calls inside the detector.
        delta = {k: v.detach().cpu().clone() for k, v in client.getDelta().items()}
        s2_changed = any(not torch.equal(raw[k], delta[k]) for k in raw)
    else:
        delta, s2_changed = raw, False
    return delta, {"s1_active": bool(active), "s2_changed": bool(s2_changed)}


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


def checkpoint(path, round_id, global_state, clients, detector, metrics, details, peer_reports):
    payload = {"round": round_id, "global": global_state,
               "optimizers": [cpu_tree(c.optimizer.state_dict()) for c in clients],
               "attack_history": [getattr(c, "honest_history", []) for c in clients],
               "detector": detector.state_dict(), "metrics": metrics, "details": details,
               "peer_reports": peer_reports}
    save_tensor_file(path, payload)


def run_folder(root, attack, q, rho, seed, arm):
    return Path(root) / attack / f"q{q:g}_rho{rho:g}_s{seed}_{arm}"


def run_arm(attack, q, rho, seed, arm, cfg, data, device):
    folder = run_folder(cfg["output"], attack, q, rho, seed, arm)
    run_id = folder.name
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
        parts, local_validation = split_data(y.cpu().numpy(), cfg["clients"], cfg["alpha"],
                                             cfg["local_val_fraction"], cfg["split_seed"])
        if any(len(v) < cfg["min_class_samples"] for v in local_validation):
            raise ValueError("A client has insufficient local validation data.")
        if any(len(p) < cfg["batch_size"] for p in parts):
            raise ValueError("A client has fewer than one full batch; lower --batch-size.")
        rng = np.random.RandomState(seed_for(seed, stream=2))
        n_mal = round(q * cfg["clients"])
        malicious = set(rng.permutation(cfg["clients"])[:n_mal].tolist())
        model = make_model(cfg).to(device)
        global_state = state_cpu(model)
        initial_hash = hashlib.sha256(b"".join(v.numpy().tobytes() for v in global_state.values())).hexdigest()
        clients = []
        for cid, part in enumerate(parts):
            local = make_model(cfg).to(device)
            local.load_state_dict(global_state)
            loader = TensorBatches(x, y, part, cfg["batch_size"])
            optimizer = torch.optim.AdamW(local.parameters(), lr=cfg["lr"],
                                           weight_decay=cfg["weight_decay"])
            if cid in malicious:
                export_model = deepcopy(local).cpu() if torch.device(device).type == "cuda" else local
                client = Trojan(cid, export_model, loader, optimizer, F.cross_entropy, device,
                                inner_epochs=cfg["local_epochs"], attack_type=attack,
                                trigger_params=TRIGGERS[attack], poison_frac=rho,
                                num_attackers=n_mal)
            else:
                # Original base Client constructor; overridden training is above.
                Client = importlib.import_module("clients").Client
                client = Client(cid, local, loader, optimizer, F.cross_entropy, device,
                                inner_epochs=cfg["local_epochs"])
            client.training_model = local
            clients.append(client)
        scratch = make_model(cfg).to(device)
        validators = {cid: ClientValidator(cid, x, y, indices, scratch, cfg, seed,
                                          coalition=malicious, adversarial=cid in malicious)
                      for cid, indices in enumerate(local_validation)}
        detector = PeerTrustDefense(cfg)
        peer_reports = []
        def evaluate_peer(reviewer, state, owner, round_id, tag, members):
            return validators[reviewer].evaluate(global_state, state, round_id, tag, owner, members)
        cp = folder / "checkpoint.pt"
        metrics, details, start = [], [], 1
        if cp.exists():
            # Only load our locally generated checkpoint, never a downloaded one.
            saved = torch.load(cp, map_location="cpu", weights_only=True)
            global_state = saved["global"]
            start = saved["round"] + 1
            metrics, details = saved["metrics"], saved["details"]
            detector.load_state_dict(saved["detector"])
            peer_reports = saved["peer_reports"]
            for client, opt, history in zip(clients, saved["optimizers"], saved["attack_history"]):
                client.optimizer.load_state_dict(opt)
                move_optimizer(client.optimizer, client.device)
                if client.cid in malicious:
                    client.honest_history = history
        atomic_json(folder / "run.json", {
            "protocol_hash": cfg["protocol_hash"], "attack": attack, "q": q, "rho": rho,
            "seed": seed, "arm": arm, "device": device, "initial_hash": initial_hash,
            "malicious_ids_evaluation_only": sorted(malicious),
            "client_sizes": [len(p) for p in parts],
            "split_hash": digest([p.tolist() for p in parts + local_validation]),
            "local_validation_sizes": [len(v) for v in local_validation],
            "server_validation_samples": 0, "report_policy": cfg["report_policy"],
            "attack_weight_mode": cfg["attack_weight_mode"], "resume_round": start})
        for round_id in range(start, cfg["rounds"] + 1):
            tic = time.perf_counter()
            deltas, events = [], {}
            for client in clients:
                delta, event = train_client(client, global_state, round_id, cfg, seed,
                                            client.cid in malicious)
                deltas.append(delta)
                events[client.cid] = event
            train_seconds = time.perf_counter() - tic
            defence_start = time.perf_counter()
            if arm == "defense":
                before_images = sum(v.image_evaluations for v in validators.values())
                new_state, decisions, info = detector.aggregate(
                    global_state, deltas, list(range(cfg["clients"])), round_id, evaluate_peer)
                peer_reports.extend(detector.last_reports)
                info["peer_eval_images"] = sum(v.image_evaluations for v in validators.values()) - before_images
            else:
                if not all(torch.isfinite(v).all() for d in deltas for v in d.values()):
                    raise FloatingPointError("Nonfinite FedAvg update; run is failed, not averaged.")
                # Original Server.FedAvg: uniform mean of client deltas.
                delta = {k: torch.stack([d[k] for d in deltas]).mean(0) for k in global_state}
                load_candidate(model, global_state, delta)
                new_state = state_cpu(model)
                decisions = [{"cid": c.cid, "rejected": False,
                              "aggregation_weight": 1. / len(clients)} for c in clients]
                info = {"server_step": 1., "review_tasks": 0, "peer_seconds": 0.,
                        "communication_bytes_extra": 0, "peer_eval_images": 0,
                        "mean_trust": None, "mean_credibility": None, "committee_size": 0}
            aggregation_seconds = time.perf_counter() - defence_start
            info["server_logic_seconds"] = max(0., aggregation_seconds - info["peer_seconds"])
            info["train_seconds"] = train_seconds
            global_state = new_state
            model.load_state_dict(global_state)
            # Ground-truth access begins here, after aggregation has finished.
            identity = {c.cid: c.cid in malicious for c in clients}
            activity = {cid: ev["s1_active"] or ev["s2_changed"] for cid, ev in events.items()}
            ident_counts, active_counts = confusion(decisions, identity), confusion(decisions, activity)
            for row in decisions:
                details.append(dict(row, round=round_id, malicious=identity[row["cid"]],
                                    **events[row["cid"]]))
            def trust_mean(malicious_group):
                values = [d["trust_score"] for d in decisions if "trust_score" in d
                          and identity[d["cid"]] == malicious_group]
                return statistics.mean(values) if values else None
            row = {"round": round_id, "device": device,
                   "n_flagged": sum(d["rejected"] for d in decisions),
                   "n_active": sum(activity.values()), **info,
                   "benign_trust": trust_mean(False), "malicious_trust": trust_mean(True),
                   **{f"identity_{k}": v for k, v in {**ident_counts, **rates(ident_counts)}.items()},
                   **{f"active_{k}": v for k, v in {**active_counts, **rates(active_counts)}.items()}}
            if round_id % cfg["eval_every"] == 0 or round_id == cfg["rounds"]:
                row.update(evaluate(model, tx, ty, cfg["eval_batch_size"]))
            row["seconds"] = time.perf_counter() - tic
            metrics.append(row)
            if round_id % cfg["checkpoint_every"] == 0 or round_id == cfg["rounds"]:
                checkpoint(cp, round_id, global_state, clients, detector, metrics, details, peer_reports)
                write_csv(folder / "rounds.csv", metrics)
            if round_id % 10 == 0 or round_id == cfg["rounds"]:
                print(f"[{device} {attack} {run_id}] round {round_id}/{cfg['rounds']} "
                      f"accuracy={row.get('test_accuracy', 'not evaluated')} flags={row['n_flagged']}", flush=True)
        # A restart can land just after saving the last round. Publish the CSVs
        # from the checkpoint in that case as well, before marking completion.
        write_csv(folder / "rounds.csv", metrics)
        write_csv(folder / "clients.csv", details)
        write_csv(folder / "peer_reports.csv", peer_reports)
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
                  "skipped_rounds": sum(r["server_step"] == 0 for r in metrics),
                  "train_seconds": sum(r["train_seconds"] for r in metrics),
                  "peer_seconds": sum(r["peer_seconds"] for r in metrics),
                  "server_logic_seconds": sum(r["server_logic_seconds"] for r in metrics),
                  "review_tasks": sum(r["review_tasks"] for r in metrics),
                  "peer_eval_images": sum(r["peer_eval_images"] for r in metrics),
                  "communication_bytes_extra": sum(r["communication_bytes_extra"] for r in metrics),
                  "mean_trust": last["mean_trust"], "mean_credibility": last["mean_credibility"],
                  "benign_trust": last["benign_trust"], "malicious_trust": last["malicious_trust"]}
        save_tensor_file(folder / "final_model.pt", global_state)
        atomic_json(complete, result)  # LAST: successful, fully evaluated trajectory only.
        sync_directory(folder)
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
    stems = ("accuracy_vs_q", "accuracy_vs_rho", "detector_validation",
             "detector_over_rounds", "trust_over_rounds")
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
                        ("defense", "Peer trust defense", "#007f86", 8)):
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
            fig.suptitle("Peer trust detector: frequency and correctness", fontsize=15)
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
            fig.suptitle(f"Peer trust detector by round - q = {q:.0%}, rho = {rho:.0%}", fontsize=14)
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
            present = [a for a in ATTACKS if any(r["attack"] == a for r in reference)]
            cols = min(2, len(present))
            fig, axes = plt.subplots(math.ceil(len(present) / cols), cols, squeeze=False,
                                     figsize=(6 * cols, 4 * math.ceil(len(present) / cols)))
            fig.suptitle(f"Dynamic trust - q = {q:.0%}, rho = {rho:.0%}", fontsize=14)
            for ax, attack in zip(axes.flat, present):
                group = [r for r in reference if r["attack"] == attack]
                for metric, label, color in (
                        ("benign_trust", "Benign model trust", "#007f86"),
                        ("malicious_trust", "Malicious model trust", "#d97706"),
                        ("mean_credibility", "Reviewer credibility (all clients)", "#64748b")):
                    draw(ax, group, "round", metric, label, color, x_factor=1.)
                ax.axhline(cfg["trust_high"], color="#94a3b8", linestyle="--",
                           linewidth=.8, label="High-trust threshold")
                ax.set_title(names[attack])
                finish_axis(ax, "Federated round", "Trust / credibility", bounded=False)
                ax.set_ylim(-.02, 1.02)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                if len({r["round"] for r in group}) == 1:
                    ax.set_xticks([group[0]["round"]])
            for ax in list(axes.flat)[len(present):]:
                ax.set_visible(False)
            save(fig, "trust_over_rounds", common_footer +
                 "\nBenign/malicious labels group results for evaluation only; "
                 "the trust algorithm does not receive them.")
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
        f"Server validation samples: **0**. Client-local holdout fraction: **{cfg['local_val_fraction']:.0%}**. "
        f"Report policy: **{cfg['report_policy']}**. Each client keeps its own holdout private; "
        "the server receives aggregate statistics only. Both arms use the same local training/holdout split. "
        "Test images only measure classification performance.", "",
        "This is a proposed hybrid of FFL+AD-style peer verification, dynamic trust, and DBSCAN "
        "audits of client/reviewer models. Gupta et al. (ECAI 2023, DOI 10.3233/FAIA230365) do not "
        "use persistent trust history. Shi et al. (TIFS 2026, DOI 10.1109/TIFS.2026.3714274) use a "
        "server validation set; this adaptation moves that comparison to clients. Their published "
        "guarantees/results do not apply automatically to this hybrid. Reviewers start unverified; "
        "sufficiently honest and independently supported reviewers are required, and 50% corruption "
        "remains a stress test.", "",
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
              "Quarantine for insufficient peer evidence also counts as rejection, and is separately "
              "identified in clients.csv; it is not proof that a client is malicious. "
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
              "- Each run folder: rounds.csv, clients.csv, peer_reports.csv, final_model.pt and configuration.",
              "- clients.csv: model trust, reviewer credibility, committee membership and cluster flags.",
              "- peer_reports.csv: round/owner/reviewer-tagged aggregate statistics; no private examples.",
              "- Timing/communication columns: local training seconds, client validation seconds, "
              "server logic seconds, validation image counts, request counts and extra protocol bytes.", ""]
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
            folder = run_folder(cfg["output"], attack, q, rho, seed, arm)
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
                "active_flagged_frequency", "active_attack_frequency", "seconds", "skipped_rounds",
                "mean_trust", "mean_credibility", "benign_trust", "malicious_trust",
                "train_seconds", "peer_seconds", "server_logic_seconds", "review_tasks",
                "peer_eval_images", "communication_bytes_extra")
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
        timing = [100. * (r["seconds"] / control[r["seed"]]["seconds"] - 1.)
                  for r in group if r["seed"] in control and control[r["seed"]]["seconds"] > 0
                  and r["devices_used"] == control[r["seed"]]["devices_used"]]
        paired.append(dict(attack=attack, q=q, rho=rho, expected=len(cfg["seeds"]),
                           complete=len(gains) == len(cfg["seeds"]), **stats(gains),
                           **{f"runtime_overhead_pct_{k}": v for k, v in stats(timing).items()}))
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
                        "active_recall", "active_fpr", "mean_trust", "mean_credibility",
                        "benign_trust", "malicious_trust", "train_seconds", "peer_seconds",
                        "server_logic_seconds", "review_tasks", "peer_eval_images",
                        "communication_bytes_extra", "committee_size", "trusted_cluster_noise",
                        "trusted_cluster_extra_audits", "reviewers_blocked", "quarantined_unverified"):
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
    expected = len(jobs) * len(cfg["arms"])
    write_summary_report(cfg, rows, paired, len(records), expected, figures)
    if cfg.get("round_accuracy_plots") and len(records) == expected:
        from plot_consistency_rounds import main as plot_rounds
        plot_rounds(["--results", cfg["output"]])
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


def worker_cores(cores, n_cpu, n_cuda, cpu_threads, cuda_threads):
    if n_cpu * cpu_threads + n_cuda * cuda_threads > len(cores):
        raise ValueError("The requested workers need more physical cores than are available.")
    gpu_order = cores
    gpus = list(Path("/proc/driver/nvidia/gpus").glob("*")) if n_cuda else []
    if len(gpus) == 1:
        try:
            locality = Path("/sys/bus/pci/devices") / gpus[0].name / "local_cpus"
            mask = int(locality.read_text().replace(",", ""), 16)
            gpu_order = sorted(cores, key=lambda cpu: not mask & (1 << cpu))
        except (OSError, ValueError):
            pass
    gpu_cores = gpu_order[:n_cuda * cuda_threads]
    cpu_cores = [c for c in cores if c not in gpu_cores]
    return ([gpu_cores[i * cuda_threads:(i + 1) * cuda_threads] for i in range(n_cuda)] +
            [cpu_cores[i * cpu_threads:(i + 1) * cpu_threads] for i in range(n_cpu)])


def resume_assignments(jobs, cfg, devices):
    """Finish an interrupted pair on its original device if that device is available."""
    preferred = [[] for _ in devices]
    shared = []
    for job in jobs:
        folders = [run_folder(cfg["output"], *job, arm) for arm in cfg["arms"]]
        started = next((p / "run.json" for p in folders if (p / "run.json").exists()), None)
        if started and not all((p / "complete.json").exists() for p in folders):
            device = json.loads(started.read_text())["device"]
            slots = [i for i, dev in enumerate(devices) if dev == device]
            if slots:
                preferred[min(slots, key=lambda i: len(preferred[i]))].append(job)
                continue
        shared.append(job)
    return shared, preferred


def worker(task_queue, result_queue, cfg, device, cores, resume_jobs):
    try:
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        runtime(cfg["cult_root"], len(cores), cfg["fast_math"], cores)
        data = load_data(cfg["cache"], device)
    except Exception:
        result_queue.put(("fatal", None, traceback.format_exc()))
        return
    for job in chain(resume_jobs, iter(task_queue.get, None)):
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
    p.add_argument("--output", type=Path, default=RESULTS_ROOT / "consistency")
    p.add_argument("--cache-root", type=Path)
    p.add_argument("--sweep", choices=["paper", "q", "rho", "grid"], default="paper")
    p.add_argument("--q-values", type=float, nargs="+")
    p.add_argument("--rho-values", type=float, nargs="+")
    p.add_argument("--fixed-q", type=float, default=.2)
    p.add_argument("--fixed-rho", type=float, default=.9)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--arms", choices=["both", "defense-first", "defense", "fedavg"], default="both",
                   help="Run one arm or both paired arms. defense-first starts each pair with the defense.")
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
    p.add_argument("--split-seed", type=int, default=1)
    p.add_argument("--local-val-fraction", type=float, default=.1)
    p.add_argument("--validation-samples", type=int, default=128)
    p.add_argument("--min-class-samples", type=int, default=2)
    p.add_argument("--committee-size", type=int, default=6)
    p.add_argument("--reviewers-per-model", type=int, default=3)
    p.add_argument("--bootstrap-rounds", type=int, default=3)
    p.add_argument("--initial-trust", type=float, default=.5)
    p.add_argument("--trust-rise", type=float, default=.1)
    p.add_argument("--trust-fall", type=float, default=.4)
    p.add_argument("--trust-stop", type=float, default=.2)
    p.add_argument("--trust-review", type=float, default=.6)
    p.add_argument("--trust-high", type=float, default=.7)
    p.add_argument("--trust-power", type=float, default=2.)
    p.add_argument("--harm-reject", type=float, default=.2)
    p.add_argument("--loss-scale", type=float, default=.1)
    p.add_argument("--class-loss-scale", type=float, default=.25)
    p.add_argument("--accuracy-scale", type=float, default=.1)
    p.add_argument("--audit-fraction", type=float, default=.2)
    p.add_argument("--dbscan-eps", type=float, default=0., help="0: adaptive k-neighbor-distance radius.")
    p.add_argument("--dbscan-min-samples", type=int, default=3)
    p.add_argument("--dbscan-eps-factor", type=float, default=1.25)
    p.add_argument("--cluster-margin", type=float, default=.01)
    p.add_argument("--clip-multiplier", type=float, default=1.5)
    p.add_argument("--report-policy", choices=["honest", "collude"], default="honest")
    p.add_argument("--attack-weight-mode", choices=["source", "shared"], default="source")
    p.add_argument("--clean-backend", choices=["pennylane", "analytic"], default="pennylane",
                   help="Evaluate the clean RX/CNOT circuit with PennyLane or batched phase differences.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "hybrid"], default="auto")
    p.add_argument("--jobs", type=int, default=0, help="0: up to 24 workers, limited by physical cores.")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cuda-workers", type=int, default=1)
    p.add_argument("--cuda-threads", type=int, help="Host cores per CUDA worker (default: --threads).")
    p.add_argument("--checkpoint-every", type=int, default=5)
    p.add_argument("--fast-math", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--round-accuracy-plots", action="store_true",
                   help="Generate the four round-by-round clean-baseline figures for the full paper sweep.")
    return p.parse_args(argv)


def main(attack="grover", argv=None):
    args = parse_args(argv)
    if attack not in ATTACKS:
        raise ValueError(attack)
    for field in ("rounds", "local_epochs", "clients", "batch_size", "eval_batch_size", "eval_every",
                  "validation_samples", "min_class_samples", "committee_size", "reviewers_per_model",
                  "dbscan_min_samples", "threads", "cuda_workers", "checkpoint_every"):
        if getattr(args, field) < 1:
            raise ValueError(f"--{field.replace('_', '-')} must be positive.")
    if any(not math.isfinite(v) for v in vars(args).values() if isinstance(v, float)):
        raise ValueError("Numerical options must be finite.")
    args.committee_size = min(args.committee_size, args.clients)
    if (args.jobs < 0 or (args.cuda_threads is not None and args.cuda_threads < 1)
            or len(args.seeds) != len(set(args.seeds)) or args.alpha <= 0
            or args.lr <= 0 or args.weight_decay < 0 or args.clients < 4
            or not 0 < args.local_val_fraction < .5 or args.reviewers_per_model < 3
            or args.committee_size <= args.reviewers_per_model or args.bootstrap_rounds < 0
            or not 0 < args.trust_stop < args.initial_trust < args.trust_high < 1
            or not args.trust_stop < args.trust_review <= 1
            or not 0 < args.trust_rise <= 1 or not 0 < args.trust_fall <= 1
            or not 0 < args.harm_reject < 1 or not 0 < args.audit_fraction <= 1
            or min(args.loss_scale, args.class_loss_scale, args.accuracy_scale,
                   args.trust_power, args.dbscan_eps_factor, args.clip_multiplier) <= 0
            or args.dbscan_eps < 0 or args.cluster_margin < 0 or args.dbscan_min_samples < 2):
        raise ValueError("Invalid hyperparameters, insufficient independent reviewers, or duplicate seeds.")
    settings = make_grid(args)
    attacks = ATTACKS if args.all_attacks else (attack,)
    jobs = [(a, q, rho, seed) for a in attacks for q, rho in settings for seed in args.seeds]
    summary_jobs = [(a, q, rho, seed) for a in ATTACKS for q, rho in settings for seed in args.seeds]
    if args.arms == "both":
        arms = ["fedavg", "defense"]
    elif args.arms == "defense-first":
        arms = ["defense", "fedavg"]
    else:
        arms = [args.arms]
    if args.round_accuracy_plots and (
            attacks != ATTACKS or len(arms) != 2 or len(args.seeds) != 5
            or args.rounds != 100 or args.eval_every != 1 or args.report_policy != "honest"
            or set(settings) != ({(q, .9) for q in Q_VALUES} | {(.2, rho) for rho in RHO_VALUES})):
        raise ValueError("Round accuracy figures require the full 100-round, five-seed paper comparison.")
    print(f"{len(attacks)} attack family/families; {len(settings)} settings; "
          f"{len(args.seeds)} seeds; {len(jobs) * len(arms)} training trajectories.")
    if args.dry_run:
        print(json.dumps({"attacks": attacks, "q_rho_settings": settings, "seeds": args.seeds,
                          "arms": arms, "circuit": "4+1 wires; depth=6", "clients": args.clients,
                          "rounds": args.rounds, "server_validation_samples": 0,
                          "client_local_validation_fraction": args.local_val_fraction,
                          "committee_size": args.committee_size,
                          "reviewers_per_model": args.reviewers_per_model,
                          "report_policy": args.report_policy}, indent=2))
        return 0
    cult = resolve_cult(args.cult_root)
    runtime(cult, args.threads, args.fast_math)
    import pennylane
    import torchvision
    import sklearn
    source_hashes = {name: hashlib.sha256((cult / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    cfg = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    cfg["arms"] = arms
    cfg["cult_root"] = str(cult)
    scientific = {k: cfg[k] for k in ('rounds', 'local_epochs', 'clients', 'alpha', 'lr', 'weight_decay', 'batch_size', 'eval_batch_size', 'eval_every', 'local_val_fraction', 'validation_samples', 'min_class_samples', 'split_seed', 'committee_size', 'reviewers_per_model', 'bootstrap_rounds', 'initial_trust', 'trust_rise', 'trust_fall', 'trust_stop', 'trust_review', 'trust_high', 'trust_power', 'harm_reject', 'loss_scale', 'class_loss_scale', 'accuracy_scale', 'audit_fraction', 'dbscan_eps', 'dbscan_min_samples', 'dbscan_eps_factor', 'cluster_margin', 'clip_multiplier', 'report_policy', 'attack_weight_mode', 'fast_math')}
    scientific.update(version=VERSION, source_hashes=source_hashes,
                      clean_backend=args.clean_backend,
                      driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      defense_sha256=hashlib.sha256(Path(defence_module.__file__).read_bytes()).hexdigest(),
                      torch=torch.__version__, pennylane=pennylane.__version__, torchvision=torchvision.__version__, sklearn=sklearn.__version__)
    if args.clean_backend == "analytic":
        scientific["clean_readout_sha256"] = hashlib.sha256(
            Path(__file__).with_name("clean_readout.py").read_bytes()).hexdigest()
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
        cuda_threads = args.cuda_threads or args.threads
        max_cuda = min(args.cuda_workers, len(jobs)) if mode != "cpu" else 0
        if mode == "cuda":
            default_jobs = max_cuda
        else:
            default_jobs = min(24, max_cuda + (len(cores) - max_cuda * cuda_threads) // args.threads)
        nworkers = min(args.jobs or max(1, default_jobs), len(jobs))
        n_cuda = nworkers if mode == "cuda" else min(max_cuda, nworkers)
        devices = ["cuda:0"] * n_cuda + ["cpu"] * (nworkers - n_cuda)
        affinities = worker_cores(cores, nworkers - n_cuda, n_cuda, args.threads, cuda_threads)
        cfg["cache"] = str(prepare_data(args.data_root.resolve(),
                                       (args.cache_root or args.data_root / ".consistency_cache").resolve()))
        # Mix settings across the queue so device assignment and early results
        # span the sweep. Training randomness is derived independently per job.
        random.Random(0).shuffle(jobs)
        hardware = {"python": sys.version, "cpu_workers": nworkers - n_cuda,
                    "cuda_workers": n_cuda, "threads_per_worker": args.threads,
                    "cuda_host_threads": cuda_threads, "worker_affinities": affinities,
                    "physical_cores_available": len(cores), "cuda_build": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(0) if cuda else None,
                    "mode": mode, "planned_jobs": jobs, "arms": arms}
        atomic_json(Path(cfg["output"]) / f"launch_{time.time_ns()}.json", hardware)
        print(f"Starting {nworkers - n_cuda} CPU + {n_cuda} CUDA workers; output {cfg['output']}", flush=True)
        ctx = mp.get_context("spawn")
        tasks, results = ctx.Queue(), ctx.Queue()
        shared, preferred = resume_assignments(jobs, cfg, devices)
        for job in shared:
            tasks.put(job)
        for _ in devices:
            tasks.put(None)
        workers = [ctx.Process(target=worker, args=(tasks, results, cfg, dev, group, resume_jobs))
                   for dev, group, resume_jobs in zip(devices, affinities, preferred)]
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
