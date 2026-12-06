"""Report clean controls and saved MNIST trajectories by activation and client share."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import experiment_common as core
from paper_comparison import ROOT, TUNED
from run_mnist_matched_controls import ACTIVATION_PCTS, ARMS, OUTPUT, SEED, control_path

ARCHIVE = ROOT / "Results_and_Graphs/paper_comparison"
ATTACKS = {"grover": "Grover", "noise": "Pauli rotation", "bitflip": "Bit-flip", "signflip": "Sign-flip"}
STYLES = {5: ("#0072B2", "o"), 10: ("#C46105", "^"), 20: ("#008571", "s"),
          30: ("#A2488E", "D"), 40: ("#654CA4", "v"), 50: ("#C33E43", "P")}


def read_curve(folder):
    with (folder / "rounds.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    points = [float(r["accuracy"]) for r in rows]
    if [int(r["round"]) for r in rows] != list(range(1, len(points) + 1)):
        raise ValueError(f"Nonconsecutive rounds in {folder}")
    if len(points) > 100 or any(not math.isfinite(v) or not 0 <= v <= 100 for v in points):
        raise ValueError(f"Invalid measurements in {folder}")
    return points


def measurement(activation, family, pct, arm):
    clean = family == "clean"
    ref = control_path(activation, arm) if clean else (
        ARCHIVE / "mnist" / family / f"q{pct/100:g}_rho{activation/100:g}_s{SEED}_{arm}")
    key = f"act{activation:03d}_{family}_clients{pct:02d}_{arm}_s{SEED}"
    row = dict(run_id=key, experiment_activation_pct=activation, dataset="MNIST", seed=SEED,
               model_condition="clean control" if clean else "persistent clients",
               family=family, method=ARMS[arm], malicious_client_pct=pct,
               malicious_client_count=pct//5, total_clients=20,
               circuit_activation_pct=0 if clean else activation,
               persistent_client_ids=[], source_directory="", status="", rounds_observed=0,
               round100_accuracy_pct=None)
    if not (ref / "rounds.csv").exists():
        row["status"] = "clean control pending measurement" if clean else "unmeasured"
        return row, []
    run = json.loads((ref / "run.json").read_text())
    ids = run["persistent_ids"]
    if (run["dataset"], run["attack"], run["q"], run["rho"], run["seed"], run["arm"]) != (
            "mnist", family, pct / 100, row["circuit_activation_pct"] / 100, SEED, arm):
        raise ValueError(f"Run label mismatch in {ref}")
    if len(set(ids)) != len(ids) or len(ids) != pct//5 or any(i not in range(20) for i in ids):
        raise ValueError(f"Invalid client IDs in {ref}")
    if clean and json.loads((ref / "label.json").read_text())["experiment_activation_pct"] != activation:
        raise ValueError(f"Control experiment label mismatch in {ref}")
    complete = (ref / "complete.json").is_file()
    points = read_curve(ref)
    if complete:
        end = json.loads((ref / "complete.json").read_text())
        if end["rounds"] != 100 or len(points) != 100 or points[-1] != end["accuracy"]:
            raise ValueError(f"Inconsistent final measurement in {ref}")
    if not clean and not complete:
        raise ValueError(f"Incomplete historical trajectory in {ref}")
    row.update(persistent_client_ids=ids, source_directory=str(ref.relative_to(ROOT)),
               rounds_observed=len(points), round100_accuracy_pct=points[-1] if complete else None,
               status=("fresh clean control complete" if complete else "fresh clean control in progress")
                      if clean else "archived attack run complete")
    return row, points


def plot_graph(activation, family, curves):
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.45), sharey=True)
    fig.subplots_adjust(left=.072, right=.983, top=.77, bottom=.265, wspace=.13)
    fig.text(.072, .935, f"{ATTACKS[family]}   ·   {activation}% circuit activation",
             size=22, weight="bold", color="#172839")
    fig.text(.072, .873, f"MNIST   ·   20 clients   ·   Malicious identities fixed across rounds   ·   Seed {SEED}",
             size=12, color="#3b4c59")
    for ax, arm in zip(axes, ARMS):
        for i, (pct, (color, marker)) in enumerate(STYLES.items()):
            curve = curves[activation, family, pct, arm]
            if curve:
                ax.plot(range(1, len(curve)+1), curve, color=color, marker=marker,
                        lw=1.65, ms=4, markevery=(i, 13))
        clean = curves[activation, "clean", 0, arm]
        if clean:
            ax.plot(range(1, len(clean)+1), clean, color="#1e242a", ls="--", lw=2,
                    marker="." if len(clean) == 1 else None)
        ax.set_title("FedAvg  ·  No defence" if arm == "fedavg" else "Tuned trust-score defence",
                     loc="left", fontsize=14, fontweight="bold")
        ax.set(xlim=(1, 100), ylim=(0, 100), xticks=[1, 20, 40, 60, 80, 100],
               yticks=[0, 20, 40, 60, 80, 100], xlabel="Federated training round")
        ax.grid(axis="y", alpha=.23)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%)")
    handles = [Line2D([], [], color="#1e242a", ls="--", lw=2, label="Clean (0/20)")]
    unknown = []
    for pct, (color, marker) in STYLES.items():
        if any(curves[activation, family, pct, arm] for arm in ARMS):
            handles.append(Line2D([], [], color=color, marker=marker, ms=4.5,
                                  label=f"{pct}% ({pct//5}/20)"))
        else:
            unknown.append(f"{pct}%")
    fig.legend(handles=handles, ncol=len(handles), loc="lower center", bbox_to_anchor=(.52,.079),
               fontsize=10.2, frameon=False, title="Malicious clients")
    footer = ("Unmeasured client shares: " + ", ".join(unknown) + ".") if unknown else "All six client shares measured."
    control_rounds = min(len(curves[activation, "clean", 0, arm]) for arm in ARMS)
    if control_rounds < 100:
        footer += f" Clean controls in progress (both through round {control_rounds})."
    fig.text(.072,.043,footer,size=10.5,color="#4a5964")
    path = OUTPUT / "graphs" / f"activation_{activation:03d}" / f"{family}_accuracy_by_round.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=160, facecolor="white")
    plt.close(fig)
    os.replace(temp, path)
    return path


def render():
    rows, measured_rounds, curves, rosters = [], [], {}, {}
    for act in ACTIVATION_PCTS:
        conditions = [("clean", 0)] + [(a, p) for a in ATTACKS for p in STYLES]
        for family, pct in conditions:
            for arm in ARMS:
                row, points = measurement(act, family, pct, arm)
                rows.append(row)
                curves[act, family, pct, arm] = points
                if points:
                    ids = row["persistent_client_ids"]
                    if ids != rosters.setdefault(pct, ids):
                        raise ValueError(f"Unpaired client sets at {pct}%")
                for rnd, acc in enumerate(points, 1):
                    measured_rounds.append(dict(run_id=row["run_id"], round=rnd, test_accuracy_pct=acc))
    core.write_csv(OUTPUT / "run_index.csv", rows)
    core.write_csv(OUTPUT / "accuracy_by_round.csv", measured_rounds)
    images = [plot_graph(act, family, curves) for act in ACTIVATION_PCTS for family in ATTACKS]
    meta = json.loads((ARCHIVE / "protocol.json").read_text())
    sha = hashlib.sha256((ROOT / "CULT-Original/clients_attackers.py").read_bytes()).hexdigest()
    if (sha != hashlib.sha256((ROOT / "CULT/clients_attackers.py").read_bytes()).hexdigest()
            or sha != json.loads(TUNED.read_text())["source_hashes"]["clients_attackers.py"]):
        raise ValueError("CULT source verification failed")
    protocol = {k:meta[k] for k in ("paper", "release", "rounds", "clients", "participation",
                                     "dirichlet_alpha", "partition_seed", "optimizer", "learning_rate",
                                     "weight_decay", "local_epochs", "local_batch_size", "drop_last",
                                     "local_validation_fraction_defense", "tuned_defense")}
    protocol.update(dataset="MNIST", seed=SEED, circuit_activation_percentages=ACTIVATION_PCTS,
                    malicious_client_percentages=list(STYLES), methods=ARMS, persistent_clients=True,
                    control_convention="One fresh, attack-free control per method per experiment, reused across the four plots.",
                    measurement="Clean MNIST test-set accuracy each round, percent, one seed per condition.",
                    activation_semantics="Nominal probability of using the attack circuit per malicious client-round. Inactive local training uses the clean circuit. The release makes a separate stochastic decision for the outgoing update. Actual circuit activations were not logged by the archived runner.",
                    supplied_attack_source="CULT-Original/clients_attackers.py",
                    archived_runner_attack_source="CULT/clients_attackers.py",
                    attack_source_sha256=sha, expected_conditions=len(rows), plots=len(images),
                    historical_attack_conditions=sum(r["status"] == "archived attack run complete" for r in rows),
                    unmeasured_attack_conditions=sum(r["status"] == "unmeasured" for r in rows),
                    newly_completed_controls=sum(r["status"] == "fresh clean control complete" for r in rows))
    core.atomic_json(OUTPUT / "protocol.json", protocol)
    bundle = OUTPUT / "mnist_accuracy_graphs.zip"
    with ZipFile(bundle.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED) as archive:
        for path in images + [OUTPUT/name for name in ("run_index.csv", "accuracy_by_round.csv", "protocol.json")]:
            archive.write(path, path.relative_to(OUTPUT))
    os.replace(bundle.with_suffix(".tmp"), bundle)
    return protocol["newly_completed_controls"] == len(ACTIVATION_PCTS) * len(ARMS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow-clean-controls", action="store_true")
    args = parser.parse_args()
    with core.file_lock(OUTPUT / ".report.lock", blocking=False):
        while True:
            if render() or not args.follow_clean_controls:
                break
            time.sleep(45)
