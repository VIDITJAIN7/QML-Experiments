"""Run the named MNIST clean controls and score the available archived checkpoints."""
import argparse
import contextlib
import hashlib
import inspect
import io
import json
import statistics
import traceback
from concurrent.futures import as_completed
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import experiment_common as core
import mnist_defence_tuning as tuning
import paper_comparison as benchmark
from mnist_defence_tuning import ACTIVATIONS, ARCHIVE, FAMILIES, NAME, SEEDS, SHARES, read_json
from report_mnist_tuned_defence import ARMS, ATTEMPT, OUT, attack_index, control_path, curve, previous_clean, publish


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    choice = read_json(tuning.PILOT / "selected_weights.json")
    if ATTEMPT:
        tuning.check_manifest(OUT / "calibration/selected_weights.json", choice)
    parent = read_json(benchmark.TUNED)
    old = read_json(ARCHIVE/"protocol.json")
    for relative, digest in old["scientific_source_sha256"].items():
        if hashlib.sha256((benchmark.ROOT/relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archived training source differs: {relative}")
    prior_weights = old["tuned_defense"]
    if choice["parent_protocol"] != parent["protocol_hash"] or any(parent[k]!=v for k,v in prior_weights.items()):
        raise ValueError("Prior defence protocol mismatch")
    weights = dict(prior_weights, trust_power=choice["selected"])
    protocol = {k:old[k] for k in ("release","rounds","clients","participation","dirichlet_alpha","partition_seed",
                                   "optimizer","learning_rate","weight_decay","local_epochs","local_batch_size",
                                   "drop_last","full_data_fedavg","local_validation_fraction_defense")}
    protocol.update(experiment=NAME, dataset="MNIST", seeds=SEEDS, requested_activation_pct=ACTIVATIONS,
                    requested_malicious_client_pct=SHARES, families=FAMILIES, defence=weights,
                    calibration="calibration/selected_weights.json",
                    source_role="Fresh training uses honest clients only. Plotted attacked trajectories come from archived fixed-identity runs.",
                    fresh_controls=10, checkpoint="Round 1 and every fifth round; global model, optimizer, trust, and RNG state.",
                    precision="Round-100 macro-average of per-digit precision on all 10,000 official MNIST test images.",
                    previous_defence=prior_weights, source_sha256=old["scientific_source_sha256"])
    protocol["run_hash"] = core.digest(protocol)
    tuning.check_manifest(OUT/"protocol.json",protocol)
    return protocol


def clean_run(job):
    seed, arm = job
    path = control_path(seed, arm)
    protocol = read_json(OUT/"protocol.json")
    cfg = dict(tuning.CONFIG, **protocol["defence"])
    cfg["protocol_hash"] = protocol["run_hash"]
    # Each worker uses the original training loop with an empty malicious-client set.
    benchmark.OUT = OUT/"training"
    with core.file_lock(path/".lock"), (path/"training.log").open("a", buffering=1) as log:
        label = dict(experiment=NAME, seed=seed, arm=arm, role="fresh clean baseline", malicious_clients=0,
                     run_hash=protocol["run_hash"], trust_power=cfg["trust_power"] if arm=="defense" else None)
        tuning.check_manifest(path/"label.json",label)
        if not (path/"complete.json").exists():
            checkpoint = path/"checkpoint.pt"
            saved_round = 0
            if checkpoint.is_file():
                saved = core.torch.load(checkpoint, map_location="cpu", weights_only=True)
                rounds = [row["round"] for row in saved["rows"]]
                if not 1 <= len(rounds) < 100 or rounds != list(range(1, len(rounds) + 1)):
                    raise ValueError(f"Invalid clean round sequence at {checkpoint}")
                if saved["global_state_version"] != 1 or len(saved["opts"]) != protocol["clients"]:
                    raise ValueError(f"Incompatible clean checkpoint at {checkpoint}")
                saved_round = len(rounds)
                del saved
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                print(now(), f"Starting round {saved_round + 1} after saved round {saved_round}",
                      json.dumps(label), flush=True)
                benchmark.run("mnist", ("clean",0.,0.,seed,arm), "cpu", tuning.DATA, cfg, 100)
                print(now(), "Round 100 complete",flush=True)
        if arm == "fedavg":
            import numpy as np
            if not np.allclose(curve(path),curve(previous_clean(seed,arm)),rtol=0,atol=1e-4):
                raise ValueError(f"Fresh clean FedAvg diverged from the reference for seed {seed}")
    return seed, arm


@lru_cache(maxsize=1)
def evaluation_signature():
    # Computed once per evaluation worker from the tensors and code it actually uses.
    images, labels = tuning.DATA[-2:]
    if len(images) != 10_000 or len(labels) != 10_000:
        raise ValueError("Expected the full MNIST test set")
    inputs = hashlib.sha256()
    for tensor in (images, labels):
        array = tensor.detach().cpu().contiguous().numpy()
        inputs.update(str((array.shape, array.dtype.str)).encode())
        inputs.update(memoryview(array).cast("B"))
    return core.digest({
        "test_samples": inputs.hexdigest(),
        "model_source": hashlib.sha256(Path(core.mnist.__file__).read_bytes()).hexdigest(),
        "logits": inspect.getsource(core.logits_for),
        "metrics": inspect.getsource(tuning.digit_metrics),
        "torch": core.torch.__version__,
        "pennylane": core.mnist.qml.__version__,
    })


def valid_scores(scores, accuracy):
    return (isinstance(scores, dict) and set(scores) == set(tuning.METRICS)
            and all(isinstance(value, (int, float)) and 0 <= value <= 100 for value in scores.values())
            and abs(scores["accuracy_pct"] - accuracy) <= 1e-4)


def score_final(job):
    import torch
    path, role, family, pct, activation, seed, arm = job
    labels = dict(source_directory=str(path.relative_to(benchmark.ROOT)), source_role=role, family=family,
                  activation_pct=activation, malicious_client_pct=pct, seed=seed, method=arm)
    marker = read_json(path/"complete.json")
    if marker.get("rounds", marker.get("round")) != 100:
        raise ValueError(f"Round 100 has not completed at {path}")
    weights = (path/"final_model.pt").read_bytes()
    inputs = core.digest([labels, hashlib.sha256(weights).hexdigest(), evaluation_signature()])
    cache = (OUT / "evaluation_checkpoints" / role.replace(" ", "_") / family
             / f"activation_{activation:03d}_share_{pct:02d}_seed_{seed}_{arm}.json")
    try:
        saved = read_json(cache)
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        saved = None
    if isinstance(saved, dict) and saved.get("inputs") == inputs:
        metrics = saved.get("metrics")
        if valid_scores(metrics, marker["accuracy"]) and saved.get("checksum") == core.digest(metrics):
            return dict(labels, **metrics)
    model = core.mnist.QNet()
    model.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
    metrics = tuning.digit_metrics(model,*tuning.DATA[-2:])
    if not valid_scores(metrics, marker["accuracy"]):
        raise ValueError(f"Checkpoint disagrees with the recorded final accuracy at {path}")
    core.atomic_json(cache, dict(inputs=inputs, checksum=core.digest(metrics), labels=labels, metrics=metrics))
    core.sync_directory(cache.parent)
    return dict(labels, **metrics)


def score_jobs():
    for seed in SEEDS:
        for arm in ARMS:
            yield control_path(seed,arm),"fresh clean control","clean",0,0,seed,arm
            yield previous_clean(seed,arm),"previous clean reference","clean",0,0,seed,arm
    for row in attack_index(read_json(OUT / "protocol.json")):
        arm = "defense" if row["requested_method"] == "retuned_peer_trust" else "fedavg"
        fields = (row["family"], row["malicious_client_pct"], row["activation_pct"], row["seed"], arm)
        if row["current_source"]:
            yield (benchmark.ROOT / row["current_source"], row["requested_status"], *fields)
        if row["previous_reference"]:
            yield (benchmark.ROOT / row["previous_reference"], "archived previous defence", *fields)


def clean_comparison(scores):
    rows = []
    for arm in ARMS:
        group = [r for r in scores if r["family"]=="clean" and r["method"]==arm]
        old = {r["seed"]:r for r in group if r["source_role"]=="previous clean reference"}
        new = {r["seed"]:r for r in group if r["source_role"]=="fresh clean control"}
        if set(old)!=set(SEEDS) or set(new)!=set(SEEDS):
            raise ValueError("Incomplete clean endpoint comparison")
        row = dict(method=arm,seeds=len(SEEDS))
        for metric in tuning.METRICS:
            row[f"previous_{metric}"] = statistics.mean(old[s][metric] for s in SEEDS)
            row[f"fresh_{metric}"] = statistics.mean(new[s][metric] for s in SEEDS)
            row[f"paired_{metric}_difference_pp"] = statistics.mean(new[s][metric]-old[s][metric] for s in SEEDS)
        rows.append(row)
    core.write_csv(OUT/"clean_round100_comparison.csv",rows)


def train_and_report():
    status = OUT/"status.json"
    with core.file_lock(OUT/".training.lock",blocking=False):
        prepare()
        summary_path = OUT / "graph_status.json"
        report = read_json(summary_path) if summary_path.exists() else {}
        if "requested_suite_status" not in report:
            report = publish(final=False)
        jobs = [(s,a) for s in SEEDS for a in ARMS]
        models = list(score_jobs())
        previous = read_json(status) if status.is_file() else {}
        stage = dict(experiment=NAME, attempt=ATTEMPT or "original", stage="training clean controls", planned_clean_runs=len(jobs),
                     concurrent_evaluation="scoring archived final models", final_models_total=len(models),
                     new_attacked_runs=0, started_utc=previous.get("started_utc", now()), last_launch_utc=now())
        stage.update({k:report[k] for k in ("requested_suite_status","requested_seed_runs","matching_seed_runs","missing_seed_runs")})
        try:
            with tuning.pool_for(len(jobs) + 1) as pool:
                core.atomic_json(status,stage)
                futures = [pool.submit(clean_run,job) for job in jobs]
                # Archived weights can already be evaluated while the fresh controls are training.
                scored = {job: pool.submit(score_final, job) for job in models if job[1] != "fresh clean control"}
                for n,future in enumerate(as_completed(futures),1):
                    seed,arm = future.result()
                    print(now(), "Clean control complete",seed,arm,flush=True)
                    core.atomic_json(status,dict(stage,finished_clean_runs=n))
                for job in models:
                    if job not in scored:
                        scored[job] = pool.submit(score_final, job)
                stage.update(stage="scoring final models", finished_clean_runs=len(jobs))
                stage.pop("concurrent_evaluation")
                core.atomic_json(status,stage)
                scores = []
                for job in models:
                    scores.append(scored[job].result())
                    if len(scores) % 25 == 0:
                        core.atomic_json(status,dict(stage, final_models_scored=len(scores)))
            core.write_csv(OUT/"endpoint_scores.csv",scores)
            clean_comparison(scores)
            result = publish(final=True)
            core.atomic_json(status,dict(stage, **result, finished_utc=now(), final_models_scored=len(scores)))
            print(now(),"Finished",json.dumps(result),flush=True)
        except Exception:
            core.atomic_json(status,dict(stage, stage="failed", time_utc=now(), error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true",help="Validate weights and publish a comparison from verified saved runs.")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        print(json.dumps(publish(final=False)),flush=True)
    else:
        train_and_report()
