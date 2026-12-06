#!/usr/bin/env bash
# Start or resume the clean controls and the evaluation of saved MNIST models.
set -euo pipefail

project="$(cd -- "$(dirname -- "$0")/.." && pwd)"
output="$project/Results_and_Graphs/Non_persistent_attackers_tuned_def"
unit=qml-non-persistent-attackers-tuned-def.service
attempt="${1:-}"
if (( $# > 1 )) || [[ -n "$attempt" && ! "$attempt" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,48}$ ]]; then
    echo "Usage: $0 [rerun-name]" >&2
    exit 2
fi
if [[ -n "$attempt" ]]; then
    output="$output/reruns/$attempt"
    unit="qml-mnist-defence-$attempt.service"
fi
mkdir -p "$output"
exec 9>"$output/.launch.lock"
flock 9

if systemctl --user is-failed --quiet "$unit"; then
    systemctl --user reset-failed "$unit"
fi
if [[ "$(systemctl --user show "$unit" --property=LoadState --value)" == loaded ]]; then
    systemctl --user start "$unit"
else
    systemd-run --user --collect --unit="$unit" --working-directory="$project" \
        --setenv="MNIST_DEFENCE_ATTEMPT=$attempt" \
        --property=Type=exec --property=Restart=on-failure --property=RestartSec=45s \
        --property=StartLimitIntervalSec=10min --property=StartLimitBurst=3 \
        --property="StandardOutput=append:$output/experiment.log" --property=StandardError=inherit \
        "$project/.venv/cuda/bin/python" -u Experiments/run_mnist_retuned_defence.py
fi
systemctl --user show "$unit" --property=ActiveState --property=MainPID
