"""Local three-arm CULT benchmark, using the released dataset models and client training."""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import experiment_common as core
import mnist_baselines

ROOT = Path(__file__).resolve().parents[1]
OUT = core.RESULTS_ROOT
HISTORICAL_RESULTS = ROOT / "Results_and_Graphs/paper_comparison"
MNIST_STUDY = ROOT / "Results_and_Graphs/Non_persistent_attackers_tuned_def"
TUNED = ROOT / "Results_and_Graphs/peer_trust_tuned/0eba996ffbfe3237/protocol.json"
ATTACKS = core.ATTACKS
QS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
RHOS = core.RHO_VALUES
SEEDS = range(1, 6)


def load_config(dataset):
    parent = json.loads(TUNED.read_text())
    parent_identity = core.digest({k: v for k, v in parent.items()
                                   if k not in ("protocol_hash", "source_commit_reference")})
    if parent_identity != parent["protocol_hash"]:
        raise ValueError("The parent calibration identity does not match its settings")
    if dataset == "cifar":
        return parent
    if dataset != "mnist":
        raise ValueError(f"Unknown dataset: {dataset}")
    protocol = json.loads((MNIST_STUDY / "protocol.json").read_text())
    selected = json.loads((MNIST_STUDY / protocol["calibration"]).read_text())
    identity = core.digest({k: v for k, v in protocol.items() if k != "run_hash"})
    if (identity != protocol["run_hash"] or protocol["dataset"] != "MNIST"
            or selected["parent_protocol"] != parent["protocol_hash"]
            or selected["previous"] != parent["trust_power"]
            or selected["parameter"] != "trust_power" or selected["selected"] != 0.75
            or selected["selected"] != protocol["defence"]["trust_power"]
            or any(parent[k] != v for k, v in protocol["previous_defence"].items())):
        raise ValueError("The published MNIST defense calibration does not match its parent")
    return dict(parent, **protocol["defence"], protocol_hash=identity)


def calibration_record(cfg, arm):
    if arm == "fedavg":
        return {"aggregation": "FedAvg"}
    if arm != "defense":
        raise ValueError(f"Unknown aggregation arm: {arm}")
    return {"aggregation": "PeerTrustDefense", "trust_power": cfg["trust_power"],
            "calibration_protocol": cfg["protocol_hash"]}


def check_record(path, dataset, cfg, arm=None):
    info = json.loads((path / "run.json").read_text())
    identity = calibration_record(cfg, info["arm"])
    if (info["dataset"] != dataset or (arm is not None and info["arm"] != arm)
            or info.get("aggregation_config") != identity):
        raise ValueError(f"Incompatible measurement or checkpoint in {path}")
    complete = path / "complete.json"
    if complete.is_file() and json.loads(complete.read_text()).get("aggregation_config") != identity:
        raise ValueError(f"Completion marker calibration differs at {complete}")
    return info


def jobs():
    # Run all four attack families early. The same clean control applies to every family.
    settings = [(0.2, 0.9), (0.2, 0.3), (0.05, 0.9), (0.5, 0.9)]
    settings += [s for s in sorted({(q, .9) for q in QS} | {(.2, r) for r in RHOS}) if s not in settings]
    for seed in SEEDS:
        yield "clean", 0., 0., seed, "fedavg"
        for q, rho in settings:
            for attack in ATTACKS:
                for arm in ("fedavg", "defense"):
                    yield attack, q, rho, seed, arm


def folder(dataset, job):
    attack, q, rho, seed, arm = job
    return OUT / dataset / attack / f"q{q:g}_rho{rho:g}_s{seed}_{arm}"


def load_dataset(name):
    import torch
    from torchvision import datasets, transforms
    from torch.utils.data import TensorDataset
    if name == "mnist":
        cache = core.prepare_data(ROOT/"data", ROOT/"data/.consistency_cache")
        x, y, tx, ty = core.load_data(cache, "cpu")
        return TensorDataset(x, y), x, y, tx, ty
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,)*3, (.5,)*3)])
    train = datasets.CIFAR10(ROOT/"data", train=True, transform=transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), norm]))
    test = datasets.CIFAR10(ROOT/"data", train=False, transform=norm)
    # Use the release's per-image transform for local validation and test images.
    def normalized(arr):
        return torch.stack([norm(im) for im in arr])
    return train, normalized(train.data), torch.tensor(train.targets), normalized(test.data), torch.tensor(test.targets)


def run(dataset, job, device, data, cfg, target):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    from clients import Client
    from tasks import cifar, mnist
    attack, q, rho, seed, arm = job
    path = folder(dataset, job)
    path.mkdir(parents=True, exist_ok=True)
    identity = calibration_record(cfg, arm)
    if any((path / name).exists() for name in ("complete.json", "checkpoint.pt", "run.json")):
        check_record(path, dataset, cfg, arm)
    if (path/"complete.json").exists():
        return
    task = mnist if dataset == "mnist" else cifar
    core.seed_all(seed)
    train, val_x, y, tx, ty = data
    full, reserved = core.split_data(y.numpy(), 20, .9, .1, 1)
    # Recreate the authors' seed-1 partition in its original order for full-data FedAvg.
    from dataloader import dirichletLoader
    class Labels:
        targets = y
        def __len__(self):
            return len(self.targets)
    partitions = dirichletLoader(20, Labels(), alpha=.9).partition_list
    parts = full if arm == "defense" else partitions
    malicious = set(np.random.RandomState(seed).permutation(20)[:round(q*20)].tolist())
    model = task.QNet()
    base = core.state_cpu(model)
    clients = []
    for cid, ids in enumerate(parts):
        net = task.QNet()
        loader = DataLoader(Subset(train, ids), batch_size=128, shuffle=True, drop_last=True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
        if cid in malicious:
            if dataset == "cifar":
                # Adapt the two released one-argument factories to their QNodes' signatures.
                # The training client passes period/phase and marked state separately.
                net.q_layer_bitflip = lambda period, mask: task.qml.qnn.TorchLayer(
                    task.qnode_bitflip(period, mask), {"weights": (4, 8)})
                net.q_layer_signflip = lambda phase, mask: task.qml.qnn.TorchLayer(
                    task.qnode_signflip(phase, mask), {"weights": (4, 8)})
            client = core.Trojan(cid, net, loader, optimizer, F.cross_entropy, device,
                                inner_epochs=1, attack_type=attack, trigger_params=core.TRIGGERS[attack],
                                poison_frac=rho, num_attackers=len(malicious))
        else:
            client = Client(cid, net, loader, optimizer, F.cross_entropy, device, inner_epochs=1)
        clients.append(client)
    detector = core.PeerTrustDefense(cfg)
    validators = {}
    if arm == "defense":
        scratch = task.QNet().to(device)
        for cid, ids in enumerate(reserved):
            validators[cid] = core.ClientValidator(cid, val_x[ids].to(device), y[ids].to(device),
                np.arange(len(ids)), scratch, cfg, seed)
    model.to(device)
    core.atomic_json(path/"run.json", dict(dataset=dataset, attack=attack,q=q,rho=rho,seed=seed,arm=arm,
        aggregation_config=identity, persistent_ids=sorted(malicious),training_examples=sum(map(len,parts)),
        validation_examples=sum(map(len,reserved)) if arm=="defense" else 0, device=device))
    cp = path/"checkpoint.pt"
    rows = []
    if cp.exists():
        saved = torch.load(cp, map_location="cpu", weights_only=True)
        if saved.get("aggregation_config") != identity:
            raise ValueError(f"Checkpoint calibration differs at {cp}")
        base, rows = saved["global"], saved["rows"]
        for c, opt, history in zip(clients,saved["opts"],saved["history"]):
            c.optimizer.load_state_dict(opt)
            core.move_optimizer(c.optimizer,device)
            if c.cid in malicious:
                c.honest_history, c.round_index = history, len(rows)
        detector.load_state_dict(saved["detector"])
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng"])
        state=saved["numpy_rng"]
        np.random.set_state((state[0],np.asarray(state[1],dtype=np.uint32),*state[2:]))
        del saved
    test_x, test_y = tx.to(device), ty
    for rnd in range(len(rows)+1,target+1):
        deltas=[]
        for c in clients:
            c.model.load_state_dict(base)
            c.train()
            if c.cid in malicious:
                update=c.getDelta()
            else:
                update={k:v-base[k] for k,v in c.model.state_dict().items()}
            if not all(torch.isfinite(t).all() for t in update.values()):
                raise FloatingPointError("Nonfinite client update")
            deltas.append(update)
        if arm=="defense":
            def review(reviewer,state,owner,round_id,tag,members):
                return validators[reviewer].evaluate(base,state,round_id,tag,owner,members)
            base, decisions, _ = detector.aggregate(base,deltas,list(range(20)),rnd,review)
            flagged=sum(r["rejected"] for r in decisions)
        else:
            base={k:v+torch.stack([d[k] for d in deltas]).mean(0) for k,v in base.items()}
            flagged=0
        del deltas
        model.load_state_dict(base)
        score=core.evaluate(model,test_x,test_y,128)["test_accuracy"]
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite accuracy")
        rows.append(dict(round=rnd,accuracy=score,rejected=flagged))
        if rnd==1 or rnd%5==0 or rnd==target:
            state=np.random.get_state()
            if rnd<100:
                core.save_tensor_file(cp,dict(global_state_version=1,aggregation_config=identity,**{"global":base},rows=rows,
                    opts=[core.cpu_tree(c.optimizer.state_dict()) for c in clients],
                    history=[getattr(c,"honest_history",[]) for c in clients],detector=detector.state_dict(),
                    python_rng=random.getstate(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if device.startswith("cuda") else None,
                    numpy_rng=(state[0],state[1].tolist(),*state[2:])))
            core.write_csv(path/"rounds.csv",rows)
            if rnd==100:
                core.save_tensor_file(path/"final_model.pt",base)
                core.atomic_json(path/"complete.json",dict(rounds=100,accuracy=score,aggregation_config=identity))
                core.sync_directory(path)
                cp.unlink(missing_ok=True)


def worker(dataset, queue, device, cores):
    if device=="cpu":
        os.environ["CUDA_VISIBLE_DEVICES"]=""
    core.runtime(core.resolve_cult(),len(cores),False,cores)
    # Honor optimizer references when released clients move their models to/from CUDA.
    core.torch.__future__.set_swap_module_params_on_conversion(True)
    data=load_dataset(dataset)
    cfg=load_config(dataset)
    for job,target in iter(queue.get,None):
        p=folder(dataset,job)
        with core.file_lock(p/".lock"):
            try:
                run(dataset,job,device,data,cfg,target)
            except Exception:
                import traceback
                core.atomic_json(p/"failure.json",{"error":traceback.format_exc()})
                raise


def outstanding(dataset, tasks, cfg):
    """Moving the output directory does not resubmit already archived jobs."""
    pending = []
    archived = 0
    for job in tasks:
        path = folder(dataset, job)
        if (path / "complete.json").is_file():
            check_record(path, dataset, cfg, job[-1])
        elif (path / "checkpoint.pt").is_file():
            check_record(path, dataset, cfg, job[-1])
            pending.append(job)
        elif (HISTORICAL_RESULTS / path.relative_to(OUT) / "complete.json").is_file():
            archived += 1
        else:
            pending.append(job)
    return pending, archived


def run_comparison(dataset, cfg):
    # MNIST clean records come from the paired control trainer, once per arm and seed.
    tasks = [job for job in jobs() if dataset != "mnist" or job[0] != "clean"]
    pending, archived = outstanding(dataset, tasks, cfg)
    print(f"{dataset}: {len(tasks)-archived-len(pending)} local completions; "
          f"{archived} historical completions excluded from local results; "
          f"{len(pending)} pending.", flush=True)
    if not pending:
        return
    cores=core.physical_cores()
    groups=[cores[i:i+4] for i in range(0,88,4)] if dataset=="mnist" else [cores[88:96]]
    device="cpu" if dataset=="mnist" else "cuda:0"
    ctx=mp.get_context("spawn")
    queue=ctx.Queue()
    # First produce an observed curve for each family and more than one probability.
    # Keep the number of simultaneously parked large CIFAR checkpoints bounded.
    for job in pending[:17]:
        if not (folder(dataset,job)/"rounds.csv").exists():
            queue.put((job,1))
    for job in pending:
        queue.put((job,100))
    for _ in groups: queue.put(None)
    print(f"{dataset} {len(pending)}/{len(tasks)} trajectories pending; {len(groups)} workers on {device}",flush=True)
    procs=[ctx.Process(target=worker,args=(dataset,queue,device,g)) for g in groups]
    for proc in procs: proc.start()
    while any(p.is_alive() for p in procs):
        if any(p.exitcode not in (None,0) for p in procs):
            for p in procs:
                if p.is_alive(): p.terminate()
            raise RuntimeError(f"Worker failed in {dataset}; see failure.json")
        time.sleep(2)
    if any(p.exitcode for p in procs) or any(not (folder(dataset,j)/"complete.json").exists() for j in pending):
        raise RuntimeError("Incomplete sweep")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["mnist", "cifar"])
    parser.add_argument("--baselines-only", action="store_true",
                        help="Train/resume the ten clean MNIST controls and refresh the graphs")
    args = parser.parse_args()
    if args.baselines_only and args.dataset != "mnist":
        parser.error("--baselines-only is available for MNIST")
    OUT.mkdir(parents=True, exist_ok=True)
    with core.file_lock(OUT / f".{args.dataset}.lock", blocking=False):
        cfg = load_config(args.dataset)
        core.atomic_json(OUT / args.dataset / "calibration.json",
                         dict(dataset=args.dataset, **calibration_record(cfg, "defense")))
        if args.dataset == "mnist":
            mnist_baselines.ensure(OUT)
        if not args.baselines_only:
            run_comparison(args.dataset, cfg)
        if args.dataset == "mnist":
            plotter = Path(__file__).with_name("plot_paper_comparison.py")
            subprocess.run([sys.executable, str(plotter)], check=True)


if __name__=="__main__":
    main()
