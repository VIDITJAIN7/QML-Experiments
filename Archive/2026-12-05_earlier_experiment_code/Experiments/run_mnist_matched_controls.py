"""Run paired, attack-free MNIST controls for each activation comparison."""
import contextlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import experiment_common as core
import paper_comparison as benchmark

OUTPUT = benchmark.ROOT / "Results_and_Graphs/mnist_persistent_activation_comparison"
ACTIVATION_PCTS = (90, 50, 100)
ARMS = {"fedavg": "FedAvg", "defense": "Tuned peer-trust"}
SEED = 1


def control_root(activation):
    return OUTPUT / f"activation_{activation:03d}" / "clean_controls"


def control_path(activation, arm):
    return control_root(activation) / "mnist" / "clean" / f"q0_rho0_s{SEED}_{arm}"


def train_control(job):
    activation, arm, cores = job
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    path = control_path(activation, arm)
    path.mkdir(parents=True, exist_ok=True)
    with core.file_lock(path / ".lock"), (path / "training.log").open("a", buffering=1) as log:
        if (path / "complete.json").is_file():
            return
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            core.runtime(core.resolve_cult(), len(cores), False, cores)
            core.torch.__future__.set_swap_module_params_on_conversion(True)
            data = benchmark.load_dataset("mnist")
            config = json.loads(benchmark.TUNED.read_text())
            # The benchmark's output root is process-local. Historical runs stay in their own folder.
            benchmark.OUT = control_root(activation)
            label = {"experiment_activation_pct": activation, "arm": ARMS[arm], "control": "clean",
                     "malicious_clients": 0, "seed": SEED, "rounds": 100, "dataset": "MNIST"}
            core.atomic_json(path / "label.json", label)
            print(datetime.now(timezone.utc).isoformat(), "Starting or resuming", json.dumps(label), flush=True)
            benchmark.run("mnist", ("clean", 0., 0., SEED, arm), "cpu", data, config, 100)
            print(datetime.now(timezone.utc).isoformat(), "Completed", (path / "complete.json").read_text(),
                  flush=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with core.file_lock(OUTPUT / ".controls.lock", blocking=False):
        cpus = core.physical_cores()
        groups = [cpus[i:i + 4] for i in range(0, min(len(cpus), 24), 4)]
        pairs = [(act, arm) for act in ACTIVATION_PCTS for arm in ARMS]
        # Process one batch at a time so two jobs never receive the same core group concurrently.
        with ProcessPoolExecutor(len(groups), mp_context=mp.get_context("spawn")) as executor:
            for start in range(0, len(pairs), len(groups)):
                batch = [(*pair, cores) for pair, cores in zip(pairs[start:], groups)]
                list(executor.map(train_control, batch))
        core.atomic_json(OUTPUT / "clean_controls_complete.json", {"completed": len(pairs), "seed": SEED})


if __name__ == "__main__":
    main()
