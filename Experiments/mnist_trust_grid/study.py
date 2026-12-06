"""Plan the paired MNIST grid and report completed benchmark measurements."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))
import experiment_common as core
import mnist_defence_tuning as tuning
import paper_comparison as paper

OUT = paper.ROOT / "Results_and_Graphs" / "mnist_trust_grid"
ARMS = ("fedavg", "defense")
ROUNDS = 100
# Scientific identity of the latest published MNIST calibration at the source revision.
PROTOCOL_HASH = "620559fab96fbf17b575510b12e98da843d876b8aba85eed77559605deb6b4ad"


@dataclass(frozen=True)
class Run:
    family: str
    client_pct: int
    activation_pct: int
    arm: str
    seed: int

    @property
    def group(self):
        return self.family, self.client_pct, self.activation_pct, self.arm

    @property
    def relative_path(self):
        q, rho = self.client_pct / 100, self.activation_pct / 100
        return Path("mnist") / self.family / f"q{q:g}_rho{rho:g}_s{self.seed}_{self.arm}"


def grid():
    conditions = [("clean", 0, 0)]
    conditions.extend(itertools.product(tuning.FAMILIES, tuning.SHARES, tuning.ACTIVATIONS))
    return [Run(*condition, arm, seed) for condition in conditions
            for arm in ARMS for seed in tuning.SEEDS]


def protocol():
    p = tuning.read_json(tuning.OUT / "protocol.json")
    identity = core.digest({k: v for k, v in p.items() if k != "run_hash"})
    selection = tuning.read_json(tuning.PILOT / "selected_weights.json")
    parent = tuning.read_json(paper.TUNED)
    parent_hash = core.digest({k: v for k, v in parent.items()
                               if k not in ("protocol_hash", "source_commit_reference")})
    if (identity != p["run_hash"] or identity != PROTOCOL_HASH
            or selection["selected"] != p["defence"]["trust_power"]
            or parent_hash != parent["protocol_hash"] or parent_hash != selection["parent_protocol"]):
        raise ValueError("The selected calibration or MNIST protocol differs from this study")
    return p


def calibrated_config(p):
    """Apply the named MNIST calibration to its published parent settings."""
    return dict(tuning.read_json(paper.TUNED), **p["defence"], protocol_hash=p["run_hash"])


def verify_reference():
    """Only the scientifically compatible full-data FedAvg archive is eligible."""
    legacy = tuning.read_json(tuning.ARCHIVE / "protocol.json")
    current = protocol()
    shared = ("release", "rounds", "clients", "participation", "dirichlet_alpha",
              "partition_seed", "seeds", "optimizer", "learning_rate", "weight_decay",
              "local_epochs", "local_batch_size", "drop_last", "full_data_fedavg")
    if (any(legacy[k] != current[k] for k in shared)
            or legacy["scientific_source_sha256"] != current["source_sha256"]
            or not legacy["persistent_attackers"]):
        raise ValueError("The paper-comparison protocol is incompatible with this grid")


def write_table(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_curve(path, run, labelled):
    import numpy as np
    info = tuning.read_json(path / "run.json")
    observed = tuple(info[k] for k in ("dataset", "attack", "q", "rho", "arm", "seed"))
    expected = ("mnist", run.family, run.client_pct / 100, run.activation_pct / 100,
                run.arm, run.seed)
    roster = sorted(np.random.RandomState(run.seed).permutation(20)[:run.client_pct // 5])
    if observed != expected or info["persistent_ids"] != roster:
        raise ValueError(f"Unexpected settings or client roster at {path}")
    sizes = info["training_examples"], info["validation_examples"]
    if sizes != ((53_996, 6_004) if run.arm == "defense" else (60_000, 0)):
        raise ValueError(f"Unexpected MNIST training/holdout sizes at {path}")
    if labelled:
        label = tuning.read_json(path / "label.json")
        fields = dict(run_hash=PROTOCOL_HASH, arm=run.arm, seed=run.seed,
                      trust_power=0.75 if run.arm == "defense" else None,
                      malicious_clients=len(roster))
        if any(k not in label or label[k] != v for k, v in fields.items()):
            raise ValueError(f"Unexpected calibration or run label at {path}")
    with (path / "rounds.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["round"]) for r in rows] != list(range(1, ROUNDS + 1)):
        raise ValueError(f"Expected exactly rounds 1 through {ROUNDS} at {path}")
    acc = [float(r["accuracy"]) for r in rows]
    done = tuning.read_json(path / "complete.json")
    if (not all(0 <= v <= 100 for v in acc) or done["rounds"] != ROUNDS
            or not math.isclose(done["accuracy"], acc[-1], abs_tol=1e-4, rel_tol=0)):
        raise ValueError(f"Invalid test accuracy or completion marker at {path}")
    return acc, info["device"]


def sources(output, supplied):
    verify_reference()
    roots = []
    for root in dict.fromkeys([output / "controls", *supplied, tuning.OUT]):
        if root == output / "controls" and not root.exists():
            continue
        if tuning.read_json(root / "protocol.json") != protocol():
            raise ValueError(f"Different scientific protocol at {root}")
        roots.append((root / "training", True))
    roots.append((tuning.ARCHIVE, False))
    return roots


def measured_record(roots, run):
    for root, labelled in roots:
        if not labelled and run.arm != "fedavg":
            continue
        path = root / run.relative_path
        if (path / "complete.json").is_file():
            curve, device = read_curve(path, run, labelled)
            return path, labelled, curve, device
    return None


def aggregate(curves):
    if set(curves) != set(tuning.SEEDS):
        return None
    rounds = zip(*(curves[seed] for seed in tuning.SEEDS), strict=True)
    return [(statistics.mean(values), statistics.stdev(values)) for values in rounds]


def draw_graphs(output, series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from report_mnist_tuned_defence import COLORS, MARKERS, BASE_COLORS

    output.mkdir(parents=True, exist_ok=True)
    x = np.arange(1, ROUNDS + 1)
    for family, title in tuning.FAMILIES.items():
        for activation in tuning.ACTIVATIONS:
            fig, axes = plt.subplots(1, 2, sharey=True, figsize=(13, 6))
            fig.subplots_adjust(left=.07, right=.985, top=.81, bottom=.23, wspace=.10)
            fig.suptitle(f"MNIST  |  {title}  |  {activation}% activation",
                         x=.07, ha="left", weight="bold", fontsize=17)
            fig.text(.07, .885, "Mean clean-test accuracy across five paired seeds. Shading shows ±1 sample SD.")
            seen = set()
            for i, (ax, arm) in enumerate(zip(axes, ARMS)):
                count = 0
                for j, share in enumerate((*tuning.SHARES, 0)):
                    base = share == 0
                    key = ("clean", 0, 0, arm) if base else (family, share, activation, arm)
                    if key not in series:
                        continue
                    mu, sd = np.array(series[key]).T
                    col = BASE_COLORS[i] if base else COLORS[j]
                    ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=.11, linewidth=0)
                    ax.plot(x, mu, color=col, ls=":" if base else "-", lw=2.3 if base else 1.45,
                            marker=None if base else MARKERS[j], ms=3, markevery=(j+1, 16))
                    if not base:
                        seen.add(share)
                        count += 1
                name = "Defense OFF · FedAvg" if i == 0 else "Defense ON · Peer trust (0.75)"
                ax.set(title=name, xlabel="Federated rounds completed", xlim=(1, ROUNDS),
                       ylim=(0, 100), xticks=[1, 20, 40, 60, 80, 100])
                ax.grid(axis="y", alpha=.2)
                ax.spines[["right", "top"]].set_visible(False)
                status = f"{count}/6 client fractions measured"
                if ("clean", 0, 0, arm) not in series:
                    status += " · clean baseline missing"
                ax.text(.02, .03, status, transform=ax.transAxes, fontsize=9,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.88))
            axes[0].set_ylabel("Official MNIST test accuracy (%)")
            handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], ms=4,
                              label=f"{share}% ({share//5}/20 clients)")
                       for i, share in enumerate(tuning.SHARES) if share in seen]
            handles.extend(Line2D([], [], color=BASE_COLORS[i], ls=":", lw=2.3,
                                  label=f"Clean {'FedAvg' if i == 0 else 'peer trust'}")
                           for i, arm in enumerate(ARMS) if ("clean", 0, 0, arm) in series)
            if handles:
                fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
            file = output / f"{family}_activation_{activation:03}.png"
            tmp = file.with_suffix(".tmp")
            fig.savefig(tmp, format="png", dpi=150)
            plt.close(fig)
            tmp.replace(file)


def report(output, records):
    roots = sources(output, records)
    index, groups = [], defaultdict(dict)
    for run in grid():
        row = dict(**asdict(run), status="missing", device="", source_role="", source="")
        record = measured_record(roots, run)
        if record is not None:
            path, labelled, curve, device = record
            groups[run.group][run.seed] = curve
            role = "labelled study" if labelled else "archived FedAvg"
            row.update(status="complete", device=device, source_role=role, source=str(path.resolve()))
        index.append(row)
    series = {k: result for k, curves in groups.items()
              if (result := aggregate(curves)) is not None}
    summary = []
    for (family, pct, activation, arm), stats in series.items():
        for rnd, (mu, sd) in enumerate(stats, 1):
            summary.append(dict(family=family, client_pct=pct, activation_pct=activation,
                                arm=arm, seeds=len(tuning.SEEDS), round=rnd,
                                mean_accuracy_pct=mu, sample_sd_pp=sd))
    cols = ("family", "client_pct", "activation_pct", "arm", "seeds", "round",
            "mean_accuracy_pct", "sample_sd_pp")
    write_table(output / "coverage.csv", tuple(index[0]), index)
    write_table(output / "accuracy_by_round.csv", cols, summary)
    write_table(output / "round100.csv", cols, (row for row in summary if row["round"] == ROUNDS))
    draw_graphs(output / "graphs", series)
    counts = Counter(row["status"] for row in index)
    print(f"{counts['complete']}/{len(index)} measured trajectories; {counts['missing']} missing; "
          f"{len(series)}/146 complete five-seed curves. Outputs: {output}", flush=True)
    return counts["missing"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("plan", "report"))
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--records", type=Path, action="append", default=[],
                    help="Additional labelled study root holding protocol.json and training/mnist")
    ap.add_argument("--require-complete", action="store_true",
                    help="Return status 2 after reporting if any of the 730 trajectories is missing")
    args = ap.parse_args()
    output = args.output.resolve()
    with core.file_lock(output / ".report.lock", blocking=False):
        protocol()
        runs = [asdict(run) for run in grid()]
        write_table(output / "manifest.csv", tuple(runs[0]), runs)
        if args.command == "plan":
            print(f"{len(runs)} trajectories: 4 × 36 × 5 attack runs + 2 × 5 controls. "
                  f"Manifest: {output/'manifest.csv'}")
            return 0
        missing = report(output, [p.resolve() for p in args.records])
        return 2 if missing and args.require_complete else 0


if __name__ == "__main__":
    raise SystemExit(main())
