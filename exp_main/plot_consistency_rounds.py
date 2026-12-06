#!/usr/bin/env python3
"""Plot the completed q sweep without changing or rerunning any experiment.

Run with the project's .venv Python. Outputs four PNG/SVG figures, a short
plain-text report, and CSVs containing the plotted means and final comparisons.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiment_common import RESULTS_ROOT

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "Results_and_Graphs/peer_trust/16f6608b359ff49c"
ATTACKS = {"grover": "Grover", "noise": "Pauli rotation",
           "bitflip": "Bit-flip", "signflip": "Sign-flip"}
Q_VALUES = (0., .05, .10, .20, .30, .40, .50)
COLORS = ("#555555", "#0072B2", "#D55E00", "#009E73",
          "#8D3BA8", "#C9184A", "#9A7200")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
PAPER_URL = "https://arxiv.org/html/2605.27416v1#S6.SS3"


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def spread_labels(values, gap=4., low=5., high=98.):
    """Separate endpoint labels; leader lines retain the true endpoint position."""
    order = sorted(range(len(values)), key=values.__getitem__)
    positions = [max(low, values[order[0]])]
    for index in order[1:]:
        positions.append(max(values[index], positions[-1] + gap))
    if positions[-1] > high:
        positions[-1] = high
        for i in range(len(positions) - 2, -1, -1):
            positions[i] = min(positions[i], positions[i + 1] - gap)
    return dict(zip(order, positions))


def draw_figure(attack, groups, output, rho, expected_seeds, clients):
    fig, axes = plt.subplots(1, 2, figsize=(21, 10), sharex=True, sharey=True)
    fig.subplots_adjust(left=.058, right=.875, top=.80, bottom=.25, wspace=.43)
    fig.suptitle(f"{ATTACKS[attack]} attack | Accuracy over training rounds",
                 x=.058, y=.965, ha="left", fontsize=25, fontweight="bold", color="#142433")
    fig.text(.058, .905,
             f"MNIST  |  {clients} clients  |  Attack activation rho = {rho:.0%}  |  "
             f"Mean of {expected_seeds} completed seeds per line",
             fontsize=15, color="#435365")
    baselines = (("fedavg", "#20272e", "Clean FedAvg"),
                 ("defense", "#a61169", "Clean peer trust"))
    for ax, arm, title in zip(axes, ("fedavg", "defense"),
                              ("Without defence: FedAvg", "With peer-trust defence")):
        endpoints = []
        for q, color, marker in zip(Q_VALUES[1:], COLORS[1:], MARKERS[1:]):
            rows = groups[(attack, q, arm)]
            x = [int(r["round"]) for r in rows]
            y = [float(r["test_accuracy_mean"]) for r in rows]
            ax.plot(x, y, color=color, lw=2.6, alpha=.96, marker=marker,
                    markevery=(3 + Q_VALUES.index(q), 14), ms=5.8,
                    markeredgecolor="white", markeredgewidth=.7, zorder=3)
            sd = [float(r["test_accuracy_std"]) for r in rows]
            ax.fill_between(x, [v-d for v, d in zip(y, sd)], [v+d for v, d in zip(y, sd)],
                            color=color, alpha=.10, linewidth=0)
            endpoints.append((y[-1], f"q={q:.0%}: {y[-1]:.1f}%", color))
        for control_arm, color, label in baselines:
            rows = groups[(attack, 0., control_arm)]
            x = [int(r["round"]) for r in rows]
            y = [float(r["test_accuracy_mean"]) for r in rows]
            sd = [float(r["test_accuracy_std"]) for r in rows]
            ax.fill_between(x, [v-d for v, d in zip(y, sd)], [v+d for v, d in zip(y, sd)],
                            color=color, alpha=.10, linewidth=0)
            ax.plot(x, y, color=color, lw=2.8, linestyle=":", zorder=5)
            endpoints.append((y[-1], f"{label}: {y[-1]:.1f}%", color))
        positions = spread_labels([item[0] for item in endpoints])
        for i, (value, label, color) in enumerate(endpoints):
            ax.annotate(label, xy=(100, value), xytext=(1.035, positions[i]),
                        textcoords=ax.get_yaxis_transform(), color=color,
                        fontsize=10.5, fontweight="bold", va="center", ha="left",
                        arrowprops=dict(arrowstyle="-", color=color, lw=.9, alpha=.75),
                        annotation_clip=False)
        ax.set_title(title, fontsize=18, fontweight="bold", loc="left", pad=15)
        ax.set(xlim=(1, 100), ylim=(0, 100), xlabel="Federated training round")
        ax.set_xticks([1, 20, 40, 60, 80, 100])
        ax.set_yticks(range(0, 101, 10))
        ax.tick_params(labelsize=12)
        ax.xaxis.label.set_size(15)
        ax.grid(axis="y", color="#CBD2D9", alpha=.60, lw=.7)
        ax.grid(axis="x", color="#E2E6EA", alpha=.55, lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#87919C")
    axes[0].set_ylabel("MNIST test accuracy (%)", fontsize=15)
    axes[1].tick_params(labelleft=True)
    handles = [Line2D([], [], color=c, marker=m, lw=2.6, markersize=6,
                      label=f"q={q:.0%} ({round(q * clients)}/{clients} attackers)")
               for q, c, m in zip(Q_VALUES[1:], COLORS[1:], MARKERS[1:])]
    handles.extend(Line2D([], [], color=color, lw=2.8, linestyle=":", label=label)
                   for _, color, label in baselines)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .107),
               ncol=4, frameon=False, fontsize=12, handlelength=3,
               columnspacing=2.1, labelspacing=1.25)
    fig.text(.058, .061,
             "Colour identifies the attacker percentage in both panels. "
             "Right-hand labels give round-100 accuracy.", fontsize=11.5, color="#435365")
    fig.text(.058, .028,
             "Dotted lines show both clean baselines from this study. Shading shows ±1 seed standard deviation.",
             fontsize=10.8, color="#435365")
    name = "pauli" if attack == "noise" else attack
    base = output / f"{name}_accuracy_vs_rounds"
    fig.savefig(base.with_suffix(".png"), dpi=220, facecolor="white")
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    return [base.with_suffix(".png"), base.with_suffix(".svg")]


def report_text(runs, protocol, final_rows):
    def mean(records, field):
        return statistics.mean(r[field] for r in records)

    def table(headers, rows):
        text_rows = [[str(v) for v in row] for row in [headers, *rows]]
        widths = [max(len(row[i]) for row in text_rows) for i in range(len(headers))]
        def line(row):
            return "  ".join(str(v).ljust(w) for v, w in zip(row, widths))
        return [line(headers), line(["-" * w for w in widths]), *[line(r) for r in rows]]

    overall, stress = [], []
    for attack, label in ATTACKS.items():
        subset = [r for r in runs if r["attack"] == attack]
        fa = [r for r in subset if r["arm"] == "fedavg"]
        de = [r for r in subset if r["arm"] == "defense"]
        tp = sum(r["active_tp"] for r in de)
        fn = sum(r["active_fn"] for r in de)
        fp = sum(r["identity_fp"] for r in de)
        tn = sum(r["identity_tn"] for r in de)
        a, b = mean(fa, "test_accuracy"), mean(de, "test_accuracy")
        overall.append([label, f"{a:.2f}", f"{b:.2f}", f"{b-a:+.2f}",
                        f"{100*tp/(tp+fn):.2f}", f"{100*fp/(fp+tn):.2f}"])
        row = next(r for r in final_rows if r["attack"] == attack and r["q"] == .5)
        stress.append([label, f"{row['fedavg_accuracy_mean']:.2f}",
                       f"{row['defense_accuracy_mean']:.2f}", f"{row['gain_pp']:+.2f}"])
    all_fa = [r for r in runs if r["arm"] == "fedavg"]
    all_de = [r for r in runs if r["arm"] == "defense"]
    a, b = mean(all_fa, "test_accuracy"), mean(all_de, "test_accuracy")
    tp = sum(r["active_tp"] for r in all_de); fn = sum(r["active_fn"] for r in all_de)
    fp = sum(r["identity_fp"] for r in all_de); tn = sum(r["identity_tn"] for r in all_de)
    overall.append(["All attacks", f"{a:.2f}", f"{b:.2f}", f"{b-a:+.2f}",
                    f"{100*tp/(tp+fn):.2f}", f"{100*fp/(fp+tn):.2f}"])
    settings = {}
    for r in runs:
        key = (r["attack"], r["q"], r["rho"])
        settings.setdefault(key, {}).setdefault(r["arm"], []).append(r["test_accuracy"])
    wins = sum(statistics.mean(v["defense"]) > statistics.mean(v["fedavg"])
               for v in settings.values())
    clean = {arm: statistics.mean(r["test_accuracy"] for r in runs
                                 if r["q"] == 0 and r["rho"] == .9 and r["arm"] == arm)
             for arm in ("fedavg", "defense")}
    return "\n".join([
        "QFL / MNIST - SIMPLE METRICS AND RESULTS", "",
        "Completed: 720/720 trajectories, 100 rounds each, zero failed jobs.",
        "Each setting has 5 seeds, 20 clients, and paired FedAvg/defence runs.", "",
        "PAPER ATTACK ACTIVATION",
        "CULT paper, section 6.3: rho=0.90 (90%) was selected for its main experiments.",
        "Our plotted attacker-percentage sweep also uses rho=90%: it is not higher.",
        "Our separate activation sweep includes 100%, which is 10 percentage points higher.",
        "The upstream CLI default of 80% differs from the paper's experimental choice.",
        "Source: " + PAPER_URL, "",
        "HOW TO READ THE FOUR GRAPHS",
        "One figure per attack, with FedAvg and defence shown side by side.",
        "All attacker percentages are included: q=0%, 5%, 10%, 20%, 30%, 40%, 50%.",
        "Colours/markers identify q; every point is the mean of 5 completed seeds.",
        "Dotted lines show clean FedAvg and peer trust at q=0%. Shading shows ±1 seed standard deviation.",
        "Endpoint labels give final accuracy. No smoothing or retraining was applied.", "",
        "METRICS",
        "q: fraction of malicious clients; q=20% means 4 attackers out of 20.",
        "rho: attack probability per malicious-client round. The upstream code uses",
        "     separate random switches for circuit poisoning and eligible update crafting.",
        "Round: each client trains locally, then the server combines submitted updates.",
        "Accuracy: percent of 10,000 normal test digits predicted correctly; higher is better.",
        "FedAvg: equal-weight averaging, without the peer-trust defence.",
        "Defence: peer validation and trust-weighted filtering/aggregation.",
        "Gain (pp): defence accuracy minus FedAvg accuracy, in percentage points.",
        "Catch active (%): actively attacked client-round updates that were rejected.",
        "Reject honest (%): nonattacker client-round updates rejected; lower is better.", "",
        "OVERALL FINAL RESULTS - ALL 18 SETTINGS, NOT JUST THE PLOTTED q SWEEP",
        "Accuracy columns average 90 completed trajectories per method and attack.",
        "Detection rates pool update decisions; their denominators differ from accuracy.",
        *table(["Attack", "FedAvg %", "Defence %", "Gain pp", "Catch active %", "Reject honest %"], overall),
        "", "HEAVY ATTACK EXAMPLE - q=50%, rho=90%, MEAN OF FIVE SEEDS",
        *table(["Attack", "FedAvg %", "Defence %", "Gain pp"], stress), "",
        "MEANING",
        f"Defence improved mean accuracy in {wins} of {len(settings)} comparisons.",
        f"With no attack, FedAvg reached {clean['fedavg']:.2f}% and defence reached {clean['defense']:.2f}% "
        f"({clean['defense']-clean['fedavg']:+.2f} percentage points relative to FedAvg).",
        f"Across all settings, the defence rejected {100*fp/(fp+tn):.2f}% of honest updates.",
        "Five-seed results can vary widely. Curves and averages do not prove universal",
        "robustness. These runs used honest validation reports and measured normal",
        "test accuracy; colluding reports and triggered attack success were not evaluated.", "",
        "PROVENANCE",
        "Protocol: " + protocol["protocol_hash"],
        "Source files: ../round_means.csv, ../runs.csv, ../summary.md, ../protocol.json.",
        "Paper comparison concerns activation probability, not an exact numerical reproduction.",
        f"Python source: {Path(__file__).resolve().relative_to(ROOT).as_posix()} (repository root).", ""
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    source = args.results.resolve()
    output = (args.output or RESULTS_ROOT / "consistency"
              / source.name / "round_accuracy_graphs").resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((source / "protocol.json").read_text())
    if protocol["rounds"] != 100:
        raise ValueError("This figure layout expects the completed 100-round protocol.")
    with (source / "round_means.csv").open() as f:
        raw = list(csv.DictReader(f))
    groups, plotted = {}, []
    for row in raw:
        q, rho = float(row["q"]), float(row["rho"])
        if not math.isclose(rho, .9, abs_tol=1e-12) or q not in Q_VALUES:
            continue
        if (int(row["n_completed"]) != 5 or int(row["n_expected"]) != 5
                or int(row["test_accuracy_n"]) != 5):
            raise ValueError("All plotted means must contain the five completed seeds.")
        value = float(row["test_accuracy_mean"])
        if not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError("Invalid accuracy value.")
        groups.setdefault((row["attack"], q, row["arm"]), []).append(row)
        plotted.append(dict(attack=row["attack"], q=q, rho=rho, arm=row["arm"],
                            round=int(row["round"]), n_seeds=5, accuracy_mean=value,
                            accuracy_std=float(row["test_accuracy_std"])))
    runs = [json.loads(p.read_text()) for p in source.glob("*/*/complete.json")]
    if len(runs) != 720 or any(r["protocol_hash"] != protocol["protocol_hash"] for r in runs):
        raise ValueError("Expected all 720 completed trajectories from this protocol.")
    final_rows = []
    for attack in ATTACKS:
        for q in Q_VALUES:
            final = dict(attack=attack, q=q, rho=.9, n_seeds=5)
            for arm in ("fedavg", "defense"):
                records = sorted(groups[(attack, q, arm)], key=lambda r: int(r["round"]))
                groups[(attack, q, arm)] = records
                if [int(r["round"]) for r in records] != list(range(1, 101)):
                    raise ValueError("A curve is missing rounds or contains duplicates.")
                completed = [r for r in runs if r["attack"] == attack and r["q"] == q
                             and r["rho"] == .9 and r["arm"] == arm]
                if len(completed) != 5:
                    raise ValueError("Missing final seed results.")
                accuracy = statistics.mean(r["test_accuracy"] for r in completed)
                if not math.isclose(accuracy, float(records[-1]["test_accuracy_mean"]), abs_tol=1e-9):
                    raise ValueError("Curve endpoint differs from final run results.")
                final[f"{arm}_accuracy_mean"] = accuracy
                final[f"{arm}_accuracy_std"] = statistics.stdev(r["test_accuracy"] for r in completed)
            final["gain_pp"] = final["defense_accuracy_mean"] - final["fedavg_accuracy_mean"]
            final_rows.append(final)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    files = []
    for attack in ATTACKS:
        files.extend(draw_figure(attack, groups, output, .9, 5, protocol["clients"]))
    write_csv(output / "plotted_round_accuracy.csv", plotted)
    write_csv(output / "q_sweep_final_accuracy.csv", final_rows)
    (output / "metrics_and_summary.txt").write_text(report_text(runs, protocol, final_rows))
    manifest = dict(protocol_hash=protocol["protocol_hash"], q_values=Q_VALUES, rho=.9,
                    rounds=100, seeds_per_curve=5, figures=4, curve_groups=len(groups),
                    plotted_points=len(plotted), all_endpoints_match_complete_results=True,
                    paper_source=PAPER_URL,
                    input_sha256={name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                                  for name in ("round_means.csv", "runs.csv", "protocol.json")},
                    figure_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (output / "plot_validation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), "figures": 4, "curve_groups": len(groups),
                      "points": len(plotted), "endpoint_validation": "passed"}, indent=2))


if __name__ == "__main__":
    main()
