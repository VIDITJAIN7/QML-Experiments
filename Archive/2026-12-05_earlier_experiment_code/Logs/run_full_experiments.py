#!/usr/bin/env python3
"""Run the unchanged default experiment sweep and persist its log and status."""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "Logs"


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def main():
    LOGS.mkdir(exist_ok=True)
    with (LOGS / ".full_runner.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        command = [str(ROOT / ".venv/bin/python"), "-u",
                   "Experiments/run_consistency_grover.py", "--all-attacks",
                   "--data-root", str(ROOT / "data")]
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_path = LOGS / f"consistency_full_{stamp}.log"
        status_path = LOGS / "full_run_status.json"
        status = dict(status="starting", supervisor_pid=os.getpid(), command=command,
                      started_utc=utc_now(), log=str(log_path),
                      expected_trajectories=720, expected_paired_jobs=360,
                      rounds_per_trajectory=100, completed_paired_jobs=0)

        def save():
            status["updated_utc"] = utc_now()
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(status, indent=2) + "\n")
            os.replace(tmp, status_path)

        save()
        started = time.perf_counter()
        with log_path.open("w", buffering=1) as log:
            log.write(f"Started UTC: {status['started_utc']}\n")
            log.write(f"Working directory: {ROOT}\nCommand: {shlex.join(command)}\n\n")
            env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            status.update(status="running", training_pid=process.pid)
            save()
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                status["last_output"] = line.rstrip()
                if "; output " in line and line.startswith("Starting "):
                    status["results_directory"] = line.split("; output ", 1)[1].strip()
                match = re.match(r"\[(\d+)/(\d+)\] (ok|failed):", line)
                if match:
                    status["completed_paired_jobs"] = int(match[1])
                    status["expected_paired_jobs"] = int(match[2])
                    if match[3] == "failed":
                        status["failed_paired_jobs"] = status.get("failed_paired_jobs", 0) + 1
                save()
            code = process.wait()
            status.update(status="completed" if code == 0 else "failed", exit_code=code,
                          finished_utc=utc_now(), elapsed_seconds=time.perf_counter() - started)
            result_root = status.get("results_directory")
            if result_root:
                status["completed_trajectories"] = len(list(Path(result_root).glob("*/*/complete.json")))
                status["summary"] = str(Path(result_root) / "summary.md")
            save()
            log.write(f"\nFinished UTC: {status['finished_utc']}\nExit code: {code}\n")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
