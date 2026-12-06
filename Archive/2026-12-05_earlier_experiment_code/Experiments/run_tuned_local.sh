#!/usr/bin/env bash
# Start or resume the 100-round paired sweep on the local Threadripper / RTX workstation.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
unit=qml-peer-trust-tuned
if systemctl --user is-active --quiet "$unit.service"; then
    echo "Training is running. See $root/Logs/tuned_local.log"
    exit 0
fi
mkdir -p "$root/Logs"
exec systemd-run --user --collect --unit="$unit" --service-type=exec \
    --description="Tuned MNIST peer-trust sweep" --working-directory="$root" \
    --property=Restart=on-failure --property=RestartSec=30s \
    --property=StartLimitIntervalSec=10min --property=StartLimitBurst=3 \
    --property="StandardOutput=append:$root/Logs/tuned_local.log" --property=StandardError=inherit \
    --setenv=MPLBACKEND=Agg "$root/.venv/cuda/bin/python" -u Experiments/run_consistency_grover.py \
    --all-attacks --sweep paper --seeds 1 2 3 4 5 --rounds 100 --arms defense-first \
    --data-root data --output Results_and_Graphs/peer_trust_tuned --round-accuracy-plots \
    --clean-backend analytic --device hybrid --jobs 30 --threads 4 --cuda-workers 8 --cuda-threads 1 \
    --trust-rise 0.20 --trust-fall 0.30 --trust-stop 0.15 --trust-power 1.0 \
    --loss-scale 0.20 --class-loss-scale 0.50 --accuracy-scale 0.20 --harm-reject 0.15 \
    --checkpoint-every 2
