"""Select one outstanding MNIST study setting and save its calibrated configuration."""
import argparse
from dataclasses import asdict
from pathlib import Path

import study
from study import core, tuning


def select_run(pending):
    prompts = [
        ("family", "Circuit family", tuning.FAMILIES),
        ("client_pct", "Malicious clients (%)", {}),
        ("activation_pct", "Activation rate (%)", {}),
        ("arm", "Defense", {"fedavg": "OFF", "defense": "ON"}),
        ("seed", "Paired seed", {}),
    ]
    for field, prompt, labels in prompts:
        values = list(dict.fromkeys(getattr(run, field) for run in pending))
        choices = {str(value).casefold(): value for value in values}
        choices.update({labels[v].casefold(): v for v in values if v in labels})
        display = ", ".join(labels.get(v, str(v)) for v in values)
        while True:
            answer = input(f"{prompt} [{display}] (q to quit): ").strip().casefold()
            if answer in ("q", "quit"):
                return None
            if answer in choices:
                break
            print(f"Enter one of the displayed choices: {display}")
        pending = [run for run in pending if getattr(run, field) == choices[answer]]
    return pending[0]


def settings(run, protocol):
    # The parent and selected calibration are the same ones used in clean training.
    cfg = study.calibrated_config(protocol)
    return {
        "dataset": protocol["dataset"], "model": "CULT MNIST QNet",
        "release": protocol["release"], "protocol_hash": cfg["protocol_hash"],
        "condition": asdict(run), "rounds": protocol["rounds"], "clients": protocol["clients"],
        "aggregation": "PeerTrustDefense" if run.arm == "defense" else "FedAvg",
        "defense_parameters": ({key: cfg[key] for key in protocol["defence"]}
                               if run.arm == "defense" else None),
        "measurement_status": "planned",
    }


def prepare_one(output, records):
    protocol = study.protocol()
    roots = study.sources(output, records)
    pending = [r for r in study.grid() if r.family != "clean"
               and study.measured_record(roots, r) is None]
    print(f"{len(pending)} of 720 attack-condition trajectories lack a verified measurement.")
    if not pending:
        return None
    run = select_run(pending)
    if run is None:
        return None
    path = output / "manual_settings" / run.relative_path / "settings.json"
    with core.file_lock(path.with_suffix(".lock")):
        tuning.check_manifest(path, settings(run, protocol))
    print(f"Saved the settings for one MNIST trajectory to {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=study.OUT)
    parser.add_argument("--records", type=Path, action="append", default=[],
                        help="Additional labelled study to check for completed measurements")
    args = parser.parse_args()
    try:
        prepare_one(args.output.resolve(), [p.resolve() for p in args.records])
    except (EOFError, KeyboardInterrupt):
        print("\nSelection cancelled.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
