"""Measure MNIST robustness to intermittent Gaussian noise on client uploads."""
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import experiment_common as core
from paper_comparison import ROOT, TUNED, load_dataset

REFERENCE = ROOT / "Results_and_Graphs/paper_comparison"
OUT = ROOT / "Results_and_Graphs/mnist_communication_faults"
PERCENTAGES = (0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
SIGMA = 0.01  # Absolute noise SD in model parameter units for all transmissions.


def fault_schedule(seed, rnd):
    import numpy as np
    rng = np.random.default_rng(core.seed_for(seed, rnd, stream=810))
    eligible = sorted(rng.choice(20, size=4, replace=False).tolist())
    active = [cid for cid in eligible if rng.random() < .5]
    return eligible, active


def transmit(delta, percent, seed, rnd, cid):
    """Alter an exact fraction of randomly selected coordinates after local training."""
    import torch
    if percent == 0:
        return 0
    size = sum(v.numel() for v in delta.values())
    count = round(size * percent / 100)
    gen = torch.Generator().manual_seed(core.seed_for(seed, rnd, cid, 811))
    order = torch.randperm(size, generator=gen)
    noise = SIGMA * torch.randn(size, generator=gen)
    offset = 0
    errors = torch.zeros_like(noise)
    indices = order[:count]
    errors[indices] = noise[indices]
    for value in delta.values():
        value.add_(errors[offset:offset + value.numel()].reshape_as(value))
        offset += value.numel()
    return count


def initialize(core_queue):
    global DATA, CONFIG
    cores = core_queue.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    core.runtime(core.resolve_cult(), len(cores), False, cores)
    core.torch.__future__.set_swap_module_params_on_conversion(True)
    DATA = load_dataset("mnist")
    CONFIG = json.loads(TUNED.read_text())


def run(job):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from clients import Client
    from dataloader import dirichletLoader
    from tasks import mnist
    from torch.utils.data import DataLoader, Subset

    seed, percent, arm = job
    path = OUT / arm / f"pct{percent:03d}_s{seed}"
    path.mkdir(exist_ok=True, parents=True)
    if (path / "complete.json").exists():
        return
    core.seed_all(seed)
    train, x, y, test_x, test_y = DATA
    train_ids, valid_ids = core.split_data(y.numpy(), 20, .9, .1, 1)
    class Labels:
        targets = y
        def __len__(self):
            return len(self.targets)
    partitions = dirichletLoader(20, Labels(), alpha=.9).partition_list
    parts = train_ids if arm == "peer_trust" else partitions
    model = mnist.QNet()
    base = core.state_cpu(model)
    clients = []
    for cid, ids in enumerate(parts):
        net = mnist.QNet()
        loader = DataLoader(Subset(train, ids), batch_size=128, shuffle=True, drop_last=True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
        clients.append(Client(cid, net, loader, optimizer, F.cross_entropy, "cpu", inner_epochs=1))

    detector = core.PeerTrustDefense(CONFIG)
    if arm == "peer_trust":
        scratch = mnist.QNet()
        validators = [core.ClientValidator(cid, x[ids], y[ids], np.arange(len(ids)), scratch, CONFIG, seed)
                      for cid, ids in enumerate(valid_ids)]
        def review(reviewer, state, owner, rnd, tag, members):
            return validators[reviewer].evaluate(base, state, rnd, tag, owner, members)

    core.atomic_json(path / "run.json", dict(seed=seed, affected_update_pct=percent, arm=arm,
                     training_examples=sum(map(len, parts)), validation_examples=
                     sum(map(len, valid_ids)) if arm == "peer_trust" else 0))
    check = path / "checkpoint.pt"
    rows = []
    if check.exists():
        saved = torch.load(check, map_location="cpu", weights_only=True)
        base, rows = saved["global"], saved["rows"]
        for client, state in zip(clients, saved["optimizers"]):
            client.optimizer.load_state_dict(state)
        detector.load_state_dict(saved["defense"])
        torch.set_rng_state(saved["torch_rng"])
        random.setstate(saved["python_rng"])
        state = saved["numpy_rng"]
        np.random.set_state((state[0], np.array(state[1], dtype=np.uint32), *state[2:]))
    reference = None
    if percent == 0 and arm == "fedavg":
        earlier = REFERENCE / "mnist/clean" / f"q0_rho0_s{seed}_fedavg/rounds.csv"
        with earlier.open() as stream:
            reference = [float(r["accuracy"]) for r in csv.DictReader(stream)]
        if len(reference) != 100:
            raise ValueError("Expected all 100 earlier clean rounds")
    for rnd in range(len(rows) + 1, 101):
        eligible, active = fault_schedule(seed, rnd)
        updates = []
        affected = 0
        for client in clients:
            client.model.load_state_dict(base)
            client.train()
            delta = {k: v - base[k] for k, v in client.model.state_dict().items()}
            if client.cid in active:
                affected += transmit(delta, percent, seed, rnd, client.cid)
            if not all(torch.isfinite(v).all() for v in delta.values()):
                raise FloatingPointError("Nonfinite client update")
            updates.append(delta)
        if arm == "peer_trust":
            base, decisions, _ = detector.aggregate(base, updates, list(range(20)), rnd, review)
            rejected = sum(d["rejected"] for d in decisions)
        else:
            base = {k: v + torch.stack([d[k] for d in updates]).mean(0) for k, v in base.items()}
            rejected = 0
        model.load_state_dict(base)
        accuracy = core.evaluate(model, test_x, test_y, 128)["test_accuracy"]
        if not math.isfinite(accuracy):
            raise FloatingPointError("Nonfinite test accuracy")
        row = dict(round=rnd, accuracy=accuracy, eligible_clients=eligible,
                   activated_clients=active, affected_coordinates=affected, rejected=rejected)
        if reference is not None:
            row["previous_clean_difference_pp"] = accuracy - reference[rnd-1]
        rows.append(row)
        if rnd == 1 or rnd % 5 == 0:
            if rnd < 100:
                state = np.random.get_state()
                core.save_tensor_file(check, {"global": base, "rows": rows,
                    "optimizers": [c.optimizer.state_dict() for c in clients],
                    "defense": detector.state_dict(), "torch_rng": torch.get_rng_state(),
                    "python_rng": random.getstate(),
                    "numpy_rng": (state[0], state[1].tolist(), *state[2:])})
            core.write_csv(path / "rounds.csv", rows)
    core.save_tensor_file(path / "final_model.pt", base)
    core.atomic_json(path / "complete.json", rows[-1])
    check.unlink(missing_ok=True)


def main():
    reference = json.loads((REFERENCE / "protocol.json").read_text())
    for filename, expected in reference["scientific_source_sha256"].items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source differs from the previous run: {filename}")
    protocol = {key: reference[key] for key in ("release", "rounds", "clients", "participation",
        "dirichlet_alpha", "partition_seed", "seeds", "optimizer", "learning_rate", "weight_decay",
        "local_epochs", "local_batch_size", "drop_last", "full_data_fedavg",
        "local_validation_fraction_defense", "tuned_defense", "scientific_source_sha256")}
    protocol.update(dataset=reference["datasets"]["mnist"], dataset_name="MNIST", device="cpu",
        eligible_clients_drawn_each_round=4, activation_probability=.5,
        affected_update_percentages=PERCENTAGES, noise_standard_deviation=SIGMA,
        noise="Independent zero-mean Gaussian noise applied to uniformly selected upload coordinates",
        paired="Same eligibility, activation, coordinate order, and noise draws across arms and percentages within each seed",
        checkpoint_rounds="Round 1 and every five rounds", planned_runs=120,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    jobs = [(s, p, a) for s in protocol["seeds"] for p in PERCENTAGES for a in ("fedavg","peer_trust")]
    ctx = mp.get_context("spawn")
    cores = core.physical_cores()[:88]
    groups = [cores[i:i+4] for i in range(0, len(cores), 4)]
    with core.file_lock(OUT / ".lock", blocking=False):
        manifest = OUT / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError("An existing run has a different protocol")
        core.atomic_json(manifest, protocol)
        queue = ctx.Queue()
        for group in groups:
            queue.put(group)
        with ProcessPoolExecutor(len(groups), mp_context=ctx, initializer=initialize, initargs=(queue,)) as pool:
            for _ in pool.map(run, jobs):
                pass
        core.atomic_json(OUT / "complete.json", dict(completed=len(jobs), rounds_per_run=100))

if __name__ == "__main__":
    main()
