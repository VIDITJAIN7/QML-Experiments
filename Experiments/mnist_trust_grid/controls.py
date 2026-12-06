"""Train or resume the ten clean paired MNIST controls on a Linux workstation."""
import argparse
import hashlib
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import study
from study import core, paper, tuning

GIB = 1 << 30
RAM_RESERVE = 10 * GIB
VRAM_RESERVE = 5 * GIB
SCRIPT = Path(__file__).resolve()


def ram_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Linux MemAvailable is unavailable")


def gpu_free():
    # The scheduler addresses the first physical NVIDIA GPU on this single-GPU host.
    result = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.free",
         "--format=csv,noheader,nounits"], text=True, capture_output=True, check=True)
    return int(result.stdout.strip()) * 1024**2


def verify_sources(p):
    for relative, expected in p["source_sha256"].items():
        if hashlib.sha256((paper.ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"MNIST training source differs: {relative}")
    cult = core.resolve_cult()
    for relative, expected in tuning.read_json(paper.TUNED)["source_hashes"].items():
        if hashlib.sha256((cult / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Pinned CULT source differs: {cult / relative}")
    return cult


def train(output, run, device, cores):
    path = output / "controls/training" / run.relative_path
    with core.file_lock(path / ".lock"):
        p = study.protocol()
        cult = verify_sources(p)
        core.runtime(cult, len(cores), fast_math=False, cores=cores)
        core.torch.__future__.set_swap_module_params_on_conversion(True)
        if device.startswith("cuda"):
            free, total = core.torch.cuda.mem_get_info(0)
            # Leave room beyond the requested reserve for allocations outside PyTorch.
            budget = free - VRAM_RESERVE - GIB
            if budget < GIB:
                raise RuntimeError("Insufficient GPU memory for a worker and the 5 GiB reserve")
            core.torch.cuda.set_per_process_memory_fraction(budget / total, 0)
        config = dict(tuning.read_json(paper.TUNED), **p["defence"], protocol_hash=p["run_hash"])
        label = dict(run_hash=p["run_hash"], arm=run.arm, seed=run.seed, malicious_clients=0,
                     trust_power=config["trust_power"] if run.arm == "defense" else None,
                     device=device, role="fresh clean baseline")
        tuning.check_manifest(path / "label.json", label)
        paper.OUT = output / "controls/training"
        clean_job = ("clean", 0.0, 0.0, run.seed, run.arm)
        try:
            if not (path / "complete.json").is_file():
                print(f"Starting or resuming seed={run.seed} arm={run.arm} device={device} "
                      f"cores={cores} torch={core.torch.__version__}", flush=True)
                paper.run("mnist", clean_job, device, paper.load_dataset("mnist"), config, study.ROUNDS)
            curve, _ = study.read_curve(path, run, labelled=True)
            (path / "failure.json").unlink(missing_ok=True)
            print(f"Round {study.ROUNDS} clean test accuracy = {curve[-1]:.3f}%", flush=True)
        except Exception:
            import traceback
            core.atomic_json(path / "failure.json", {"error": traceback.format_exc()})
            raise


def choose_devices(seeds, workers, use_cuda):
    # Keep both arms on the same numerical backend, even after an interruption.
    return {str(seed): ("cuda:0" if use_cuda and i % workers == 0 else "cpu")
            for i, seed in enumerate(seeds)}


def terminate(children):
    for proc in children:
        if proc.poll() is None:
            proc.terminate()
    for proc in children:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def supervise(args, output):
    p = study.protocol()
    verify_sources(p)
    root = output / "controls"
    with core.file_lock(root / ".launcher.lock", blocking=False):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                            handlers=[logging.FileHandler(root / "launcher.log"),
                                      logging.StreamHandler()])
        tuning.check_manifest(root / "protocol.json", p)
        runs = [r for r in study.grid() if r.family == "clean"]
        pending = []
        for run in runs:
            path = root / "training" / run.relative_path
            if (path / "complete.json").is_file():
                study.read_curve(path, run, labelled=True)
            else:
                pending.append(run)
        if not pending:
            logging.info("All 10 clean controls are complete.")
            return
        cores = core.physical_cores()
        threads = min(args.threads, len(cores))
        groups = [cores[i:i+threads] for i in range(0, len(cores)-threads+1, threads)]
        memory_slots = max(0, (ram_available() - RAM_RESERVE) // (args.ram_per_worker_gib * GIB))
        worker_count = min(len(groups), args.workers, memory_slots, len(runs))
        if not worker_count:
            raise RuntimeError("Insufficient memory for a worker and the 10 GiB reserve")
        use_cuda = bool(not args.cpu_only and shutil.which("nvidia-smi"))
        if use_cuda:
            try:
                torch_probe = subprocess.run(
                    [sys.executable, "-c",
                     "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID"))
                use_cuda = torch_probe.returncode == 0 and gpu_free() >= VRAM_RESERVE + 2 * GIB
            except (ValueError, subprocess.CalledProcessError):
                use_cuda = False
        placement = root / "devices.json"
        if placement.exists():
            devices = tuning.read_json(placement)
            if any(devices[str(r.seed)] == "cuda:0" for r in pending) and not use_cuda:
                raise RuntimeError("A pending pair was assigned to CUDA. Restore GPU availability "
                                   "or choose a fresh output directory for a CPU-only rerun.")
        else:
            devices = choose_devices(tuning.SEEDS, worker_count, use_cuda)
            core.atomic_json(placement, devices)
        children = {}
        logging.info("%d clean runs pending, up to %d workers, %d physical cores per worker. Devices: %s",
                     len(pending), worker_count, threads, devices)
        try:
            while pending or children:
                for proc, (run, _) in list(children.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    if code != 0:
                        raise RuntimeError(f"Seed {run.seed}, {run.arm} exited {code}. "
                                           f"See {root/'training'/run.relative_path/'training.log'}")
                    logging.info("Finished seed=%d arm=%s", run.seed, run.arm)
                    del children[proc]
                if ram_available() < RAM_RESERVE:
                    raise RuntimeError("System RAM entered the 10 GiB reserve; stopped at the last checkpoint")
                gpu_busy = any(devices[str(r.seed)] == "cuda:0" for r, _ in children.values())
                if gpu_busy and gpu_free() < VRAM_RESERVE:
                    raise RuntimeError("GPU entered the 5 GiB reserve; stopped at the last checkpoint")
                used = {slot for _, slot in children.values()}
                for slot in range(worker_count):
                    if slot in used:
                        continue
                    job = next((r for r in pending if devices[str(r.seed)] == "cpu" or not gpu_busy), None)
                    if job is None:
                        break
                    device = devices[str(job.seed)]
                    gpu_busy |= device == "cuda:0"
                    path = root / "training" / job.relative_path
                    path.mkdir(parents=True, exist_ok=True)
                    argv = [sys.executable, "-u", str(SCRIPT), "--output", str(output), "--worker",
                            str(job.seed), job.arm, device, ",".join(map(str, groups[slot]))]
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0" if device == "cuda:0" else "",
                               CUDA_DEVICE_ORDER="PCI_BUS_ID")
                    with (path / "training.log").open("a") as log:
                        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL,
                                                stdout=log, stderr=subprocess.STDOUT)
                    logging.info("Started seed=%d arm=%s device=%s pid=%d", job.seed, job.arm, device, proc.pid)
                    children[proc] = job, slot
                    pending.remove(job)
                if children:
                    time.sleep(1)
        except (Exception, KeyboardInterrupt):
            logging.exception("Control run interrupted")
            raise
        finally:
            terminate(children)


def launch_scope(args):
    budget = ram_available() - RAM_RESERVE
    if budget < args.ram_per_worker_gib * GIB:
        raise SystemExit("Insufficient available RAM after reserving 10 GiB")
    if not shutil.which("systemd-run"):
        raise SystemExit("Fresh training needs systemd-run for an aggregate RAM cap. "
                         "The plan and report commands can run without systemd.")
    cmd = ["systemd-run", "--user", "--scope", "--quiet",
           f"--property=MemoryMax={budget}", "--property=MemorySwapMax=0",
           sys.executable, "-u", str(SCRIPT), *sys.argv[1:], "--in-scope"]
    os.execvp(cmd[0], cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=study.OUT)
    ap.add_argument("--workers", type=int, default=10, help="Maximum independent trajectories")
    ap.add_argument("--threads", type=int, default=4, help="Physical CPU cores per worker")
    ap.add_argument("--ram-per-worker-gib", type=int, default=8, help="RAM estimate used for admission")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--in-scope", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = ap.parse_args()
    output = args.output.resolve()
    if min(args.workers, args.threads, args.ram_per_worker_gib) <= 0:
        ap.error("Worker, thread and memory limits must be positive")
    if args.worker:
        seed, arm, device, cpu_list = args.worker
        if int(seed) not in tuning.SEEDS or arm not in study.ARMS or device not in ("cpu", "cuda:0"):
            ap.error("Invalid clean-control worker")
        train(output, study.Run("clean", 0, 0, arm, int(seed)), device,
              [int(c) for c in cpu_list.split(",")])
    elif args.in_scope:
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        supervise(args, output)
    else:
        launch_scope(args)


if __name__ == "__main__":
    main()
