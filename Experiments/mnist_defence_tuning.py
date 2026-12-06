"""Choose a trust aggregation exponent using clean recovery from recorded 90% endpoints."""
import csv
import hashlib
import json
import multiprocessing as mp
import os
import statistics
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import experiment_common as core
import paper_comparison as benchmark

NAME = "Non_persistent_attackers_tuned_def"
OUT = benchmark.ROOT / "Results_and_Graphs" / NAME
ARCHIVE = benchmark.ROOT / "Results_and_Graphs/paper_comparison"
TRACES = benchmark.TUNED.parent
PILOT = OUT / "calibration"
FAMILIES = {"grover": "Grover", "noise": "Pauli rotation", "bitflip": "Bit-flip", "signflip": "Sign-flip"}
SHARES = (5, 10, 20, 30, 40, 50)
ACTIVATIONS = (50, 90, 100)
SEEDS = (1, 2, 3, 4, 5)
POWERS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
PREVIOUS = 1.0
METRICS = ("accuracy_pct", "macro_precision_pct")


def read_json(path):
    return json.loads(path.read_text())


def check_manifest(path, obj):
    if path.exists() and read_json(path) != json.loads(json.dumps(obj)):
        raise ValueError(f"Existing experiment settings differ at {path}")
    core.atomic_json(path, obj)


def initialise(queue, make_pilot_split):
    global DATA, CONFIG, PILOT_DATA
    cores = queue.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    core.runtime(core.resolve_cult(), len(cores), False, cores)
    core.torch.__future__.set_swap_module_params_on_conversion(True)
    DATA = benchmark.load_dataset("mnist")
    CONFIG = read_json(benchmark.TUNED)
    if make_pilot_split:
        PILOT_DATA = pilot_split(DATA[2].numpy())


@contextmanager
def pool_for(workers, make_pilot_split=False):
    cpus = core.physical_cores()
    groups = [cpus[i:i+4] for i in range(0, len(cpus), 4)][:workers]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    for group in groups:
        queue.put(group)
    with ProcessPoolExecutor(len(groups), mp_context=ctx, initializer=initialise,
                             initargs=(queue, make_pilot_split)) as pool:
        yield pool
    queue.close()


def pilot_split(labels):
    import numpy as np
    train, reserved = core.split_data(labels, 20, .9, .1, 1)
    reviewers, selection, confirmation = [], [], []
    for cid, ids in enumerate(reserved):
        local = []
        rng = np.random.default_rng(core.seed_for(913, client=cid))
        for digit in range(10):
            group = rng.permutation(ids[labels[ids] == digit])
            # About 1/2 of each client/class for peer review, 1/4 for each scoring fold.
            first, second, third, fourth = np.array_split(group, 4)
            local.extend(first.tolist() + third.tolist())
            selection.extend(second.tolist())
            confirmation.extend(fourth.tolist())
        reviewers.append(np.asarray(local, dtype=np.int64))
    partition = np.concatenate(train + reviewers + [np.asarray(selection), np.asarray(confirmation)])
    if not np.array_equal(np.sort(partition), np.arange(len(labels))):
        raise ValueError("Invalid MNIST calibration split")
    archive_hash = core.digest([a.tolist() for a in train + reserved])
    return train, reviewers, {"selection": np.asarray(selection), "confirmation": np.asarray(confirmation)}, archive_hash


def digit_metrics(model, x, y):
    import torch
    logits = core.logits_for(model, x, 128)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite validation prediction")
    cm = torch.bincount(y.cpu() * 10 + logits.argmax(1), minlength=100).reshape(10, 10).double()
    if not (cm.sum(1) > 0).all():
        raise ValueError("Missing digit in evaluation set")
    return dict(accuracy_pct=float(100 * cm.diag().sum() / cm.sum()),
                macro_precision_pct=float(100 * (cm.diag() / cm.sum(0).clamp_min(1)).mean()))


def saved_reputation(path):
    with (path / "clients.csv").open() as stream:
        last = [r for r in csv.DictReader(stream) if r["round"] == "100"]
    if sorted(int(r["cid"]) for r in last) != list(range(20)):
        raise ValueError(f"Incomplete final client records at {path}")
    return {"trust": {r["cid"]: float(r["trust_score"]) for r in last},
            "credibility": {r["cid"]: float(r["reviewer_credibility"]) for r in last}}


def clean_local_epoch(base, x, y, train, seed):
    """Share the same honest uploads and fresh AdamW states among all candidates."""
    import torch
    local = core.make_model(CONFIG)
    updates = []
    for cid, ids in enumerate(train):
        local.load_state_dict(base)
        local.train()
        optimizer = torch.optim.AdamW(local.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
        batches = core.TensorBatches(x, y, ids, CONFIG["batch_size"])
        batches.seed = core.seed_for(seed, 101, cid, 100)
        for images, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(local(images), labels)
            loss.backward()
            optimizer.step()
        updates.append({name: value - base[name] for name, value in local.state_dict().items()})
    return updates


def score_checkpoint(job):
    import torch
    family, pct, seed, fold, powers = job
    path = TRACES / family / f"q{pct/100:g}_rho0.9_s{seed}_defense"
    result = PILOT / fold / family / f"clients{pct:02d}_seed{seed}.json"
    if result.exists():
        rows = read_json(result)
        if [r["trust_power"] for r in rows] != list(powers):
            raise ValueError(f"Power grid changed at {result}")
        return rows
    train, reviewers, folds, split_hash = PILOT_DATA
    meta, finished = read_json(path / "run.json"), read_json(path / "complete.json")
    if (finished["protocol_hash"], finished["rounds"], meta["split_hash"], meta["arm"], meta["attack"],
        meta["q"], meta["rho"], meta["seed"]) != (CONFIG["protocol_hash"], 100, split_hash, "defense",
                                                  family, pct/100, .9, seed):
        raise ValueError(f"Calibration archive mismatch at {path}")
    core.seed_all(seed)
    base = torch.load(path / "final_model.pt", map_location="cpu", weights_only=True)
    prior = saved_reputation(path)
    _, x, y, _, _ = DATA
    updates = clean_local_epoch(base, x, y, train, seed)
    scratch = core.make_model(CONFIG)
    validators = [core.ClientValidator(cid, x, y, ids, scratch, CONFIG, seed)
                  for cid, ids in enumerate(reviewers)]
    raw_reports = {}
    def review(reviewer, state, owner, rnd, tag, members):
        # Individual client states are identical across powers. Cluster candidates can differ.
        key = (reviewer, tag)
        if owner is not None and key in raw_reports:
            return raw_reports[key]
        report = validators[reviewer].evaluate(base, state, rnd, tag, owner, members)
        if owner is not None:
            raw_reports[key] = report
        return report

    rows = []
    score_x, score_y = x[folds[fold]], y[folds[fold]]
    for power in powers:
        defense = core.PeerTrustDefense(dict(CONFIG, trust_power=power))
        defense.load_state_dict(prior)
        state, _, _ = defense.aggregate(base, updates, list(range(20)), 101, review)
        scratch.load_state_dict(state)
        rows.append(dict(archive_family=family, archive_client_pct=pct, seed=seed, fold=fold,
                         trust_power=power, validation_images=len(score_y),
                         **digit_metrics(scratch, score_x, score_y)))
    core.atomic_json(result, rows)
    return rows


def summarize(rows):
    return {name: statistics.mean(r[name] for r in rows) for name in METRICS}


def tune():
    config = read_json(benchmark.TUNED)
    if config["trust_power"] != PREVIOUS:
        raise ValueError("Archived weight does not match the prespecified reference")
    spec = dict(experiment=NAME, archive=str(TRACES.relative_to(benchmark.ROOT)),
                archive_protocol=config["protocol_hash"], source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                activation_pct=90, seed_selection=[1,2,3], seed_confirmation=[4,5], candidate_powers=POWERS,
                method="One additional honest local epoch from each recorded round-100 checkpoint; fresh AdamW moments; restored final trust and credibility. No malicious updates in the recovery step.",
                validation="Disjoint peer-review, selection and confirmation folds of the original client validation images. These images were available for validation during the original run. Official test images excluded from tuning.",
                precision="Mean across all ten digit classes, assigning zero precision to a class with zero predictions.",
                decision="Maximize the smaller of the two mean selection-fold improvements over the incumbent, then the mean improvement, then prefer the power nearest the incumbent. Fixed non-incumbent challenger; report unconfirmed changes explicitly.")
    selected_path = PILOT / "selected_weights.json"
    with core.file_lock(PILOT / ".lock", blocking=False):
        check_manifest(PILOT / "design.json", spec)
        if selected_path.exists():
            return read_json(selected_path)
        def jobs(seeds, fold, powers):
            return [(a, p, s, fold, powers) for s in seeds for a in FAMILIES for p in SHARES]
        with pool_for(16, make_pilot_split=True) as pool:
            fit = [r for group in pool.map(score_checkpoint, jobs(SEEDS[:3], "selection", POWERS)) for r in group]
            by_power = {p:summarize([r for r in fit if r["trust_power"] == p]) for p in POWERS}
            old = by_power[PREVIOUS]
            def rank(p):
                gains = [by_power[p][k]-old[k] for k in METRICS]
                return min(gains), statistics.mean(gains), -abs(p-PREVIOUS)
            chosen = max((p for p in POWERS if p != PREVIOUS), key=rank)
            core.atomic_json(PILOT / "selection_lock.json", dict(trust_power=chosen, selection=by_power))
            check = [r for group in pool.map(score_checkpoint, jobs(SEEDS[3:], "confirmation", (PREVIOUS, chosen)))
                     for r in group]
        core.write_csv(PILOT / "validation_scores.csv", fit + check)
        confirmation_old = summarize([r for r in check if r["trust_power"] == PREVIOUS])
        confirmation_new = summarize([r for r in check if r["trust_power"] == chosen])
        selected = dict(parameter="trust_power", previous=PREVIOUS, selected=chosen,
                        selection_cases_per_power=len(fit)//len(POWERS), confirmation_cases_per_power=len(check)//2,
                        selection_previous=old, selection_selected=by_power[chosen],
                        confirmation_previous=confirmation_old, confirmation_selected=confirmation_new,
                        confirmation_delta_pp={k:confirmation_new[k]-confirmation_old[k] for k in METRICS},
                        parent_protocol=config["protocol_hash"])
        core.atomic_json(selected_path, selected)
        return selected


if __name__ == "__main__":
    print(json.dumps(tune(), indent=2), flush=True)
