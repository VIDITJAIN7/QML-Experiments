#!/usr/bin/env bash
# Resume both dataset queues and refresh the four comparison reports.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
python="$root/.venv/cuda/bin/python"
start() {
    local name="$1" script="$2"
    shift 2
    if systemctl --user is-active --quiet "qml-paper-$name.service"; then return; fi
    systemd-run --user --collect --unit="qml-paper-$name" --working-directory="$root" \
        --property=Restart=on-failure --property=RestartSec=45s \
        --property=StartLimitIntervalSec=10min --property=StartLimitBurst=3 \
        --property="StandardOutput=append:$root/Logs/paper_$name.log" --property=StandardError=inherit \
        "$python" -u "$script" "$@"
}
start mnist Experiments/paper_comparison.py mnist
start cifar Experiments/paper_comparison.py cifar
start graphs Experiments/plot_paper_comparison.py --watch
