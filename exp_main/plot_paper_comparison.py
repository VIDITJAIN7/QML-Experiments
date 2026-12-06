"""Plot local MNIST/CIFAR test accuracy and the paired MNIST clean controls."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
import os
import time
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from experiment_common import atomic_json, file_lock, write_csv
import mnist_baselines
from paper_comparison import ATTACKS, OUT, QS, RHOS, SEEDS, check_record, jobs, load_config

LABELS = dict(grover="Grover", noise="Pauli rotation", bitflip="Bit-flip", signflip="Sign-flip")
DATASETS = {"mnist": "MNIST", "cifar": "CIFAR-10"}
BASE_STYLES = {"fedavg": ("#20272e", "Clean FedAvg (OFF)"),
               "defense": ("#a61169", "Clean peer trust (ON, 0.75)")}
ACTIVATIONS = (.5, .9, 1.0)


def paired_summary(values):
    if values.keys() != set(SEEDS):
        return None
    data = [values[seed] for seed in SEEDS]
    return float(np.mean(data)), float(np.std(data, ddof=1))


def read_results(output, configs):
    # series -> round -> seed -> accuracy; duplicate seeds must never count as repeats.
    records = defaultdict(lambda: defaultdict(dict))
    complete_seeds = defaultdict(set)
    totals = {}
    for dataset in DATASETS:
        started = completed = rounds = 0
        for f in sorted((output / dataset).glob("*/*/rounds.csv")):
            if dataset == "mnist" and f.parent.parent.name == "clean":
                continue  # MNIST baselines have a single authoritative local source.
            spec = check_record(f.parent, dataset, configs[dataset])
            key = (dataset, spec["attack"], spec["q"], spec["rho"], spec["arm"])
            seed = spec["seed"]
            if seed not in SEEDS:
                raise ValueError(f"Unexpected seed at {f}")
            with f.open() as stream:
                rows = list(csv.DictReader(stream))
            if not rows:
                continue
            indices = [int(row["round"]) for row in rows]
            if len(rows) > 100 or indices != list(range(1, len(rows) + 1)):
                raise ValueError(f"Invalid round sequence at {f}")
            for rnd, row in zip(indices, rows):
                value = float(row["accuracy"])
                bucket = records[key][rnd]
                if seed in bucket or not 0 <= value <= 100:
                    raise ValueError(f"Duplicate seed or invalid accuracy at {f}")
                bucket[seed] = value
            if f.with_name("complete.json").is_file():
                if len(rows) != 100:
                    raise ValueError(f"Incomplete 100-round trajectory at {f}")
                complete_seeds[key].add(seed)
                completed += 1
            started += 1
            rounds += len(rows)
        expected = sum(1 for job in jobs() if dataset != "mnist" or job[0] != "clean")
        if dataset == "mnist":
            expected += len(mnist_baselines.ARMS) * len(SEEDS)
            for arm, seeds in mnist_baselines.curves(output).items():
                key = (dataset, "clean", 0., 0., arm)
                for seed, trajectory in seeds.items():
                    for rnd, value in enumerate(trajectory, 1):
                        records[key][rnd][seed] = value
                    complete_seeds[key].add(seed)
                    started += 1
                    completed += 1
                    rounds += len(trajectory)
        totals[dataset] = dict(planned=expected, started_with_measurements=started,
                               complete=completed, measured_rounds=rounds)
    curves, means = {}, []
    for key, by_round in sorted(records.items()):
        points = []
        for rnd, values in sorted(by_round.items()):
            summary = paired_summary(values)
            if summary is None:
                continue
            mean, sd = summary
            points.append((rnd, mean, sd))
            means.append(dict(zip(("dataset", "attack", "q", "rho", "arm"), key),
                              round=rnd, seeds=len(SEEDS), mean_accuracy=mean, sample_sd_pp=sd))
        if points:
            curves[key] = np.asarray(points).T
    return curves, means, complete_seeds, totals


def draw(ax, curve, color, **style):
    if curve is None:
        return False
    rounds, means, sd = curve
    ax.fill_between(rounds, means - sd, means + sd, color=color, alpha=.10, linewidth=0)
    ax.plot(rounds, means, color=color, **style)
    return True


def figure(curves, attack, axis, stamp, configs, activation=None):
    varying_q = axis == "q"
    values = QS if varying_q else RHOS
    datasets = ("mnist",) if activation is not None else tuple(DATASETS)
    rho_fixed = .9 if activation is None else activation
    fixed = f"{rho_fixed:.0%} activation" if varying_q else "20% malicious clients"
    varying = "malicious-client fraction" if varying_q else "activation probability"
    fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 6.3 if activation is not None else 9),
                             squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.98, bottom=.22, top=.80, hspace=.30, wspace=.10)
    fig.suptitle(f"{LABELS[attack]}  |  {fixed}", x=.07, ha="left", weight="bold", fontsize=19)
    fig.text(.07, .885, f"Five paired seeds (1–5)  ·  Mean ± one sample SD  ·  {stamp}", fontsize=11)
    colors = plt.get_cmap("turbo")(np.linspace(.05, .92, len(values)))
    markers = ("o", "s", "^", "D", "v", "P")
    baseline_legend = {}
    for i, dataset in enumerate(datasets):
        for j, arm in enumerate(("fedavg", "defense")):
            ax = axes[i, j]
            n = 0
            for k, value in enumerate(values):
                q, rho = (value, rho_fixed) if varying_q else (.2, value)
                n += draw(ax, curves.get((dataset, attack, q, rho, arm)), colors[k],
                          lw=1.55, marker=markers[k % len(markers)], ms=3, markevery=(k+3, 17))
            for baseline in mnist_baselines.ARMS if dataset == "mnist" else ("fedavg",):
                color, label = BASE_STYLES[baseline]
                present = draw(ax, curves.get((dataset, "clean", 0., 0., baseline)), color,
                               ls=":", lw=2.4, zorder=4)
                if present:
                    baseline_legend[baseline] = Line2D([], [], color=color, ls=":", lw=2.4, label=label)
            name = "FedAvg · OFF" if arm == "fedavg" else f"Peer trust · ON ({configs[dataset]['trust_power']:g})"
            ax.set_title(f"{DATASETS[dataset]}  ·  {name}", loc="left", fontsize=13)
            ax.set(xlim=(1, 100), ylim=(0, 100), xticks=[1, 20, 40, 60, 80, 100])
            ax.text(.02, .03, f"{n}/{len(values)} settings with five-seed data",
                    transform=ax.transAxes, fontsize=9, bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.22)
            if j == 0:
                ax.set_ylabel("Test accuracy (%)")
            if i == len(datasets)-1:
                ax.set_xlabel("Federated rounds completed")
    handles = [Line2D([], [], color=c, marker=markers[i % len(markers)], ms=4, label=f"{v:.0%}")
               for i, (v, c) in enumerate(zip(values, colors))]
    handles.extend(baseline_legend.values())
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .01), ncol=min(7, len(handles)),
               frameon=False, title=varying.capitalize() + " and clean baselines")
    return fig


def save_page(fig, pdf, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        pdf.savefig(fig)
        tmp = path.with_suffix(".tmp")
        fig.savefig(tmp, format="png", dpi=135)
        os.replace(tmp, path)
    finally:
        plt.close(fig)


def render():
    target = OUT / "graphs"
    with file_lock(target / ".render.lock"):
        configs = {dataset: load_config(dataset) for dataset in DATASETS}
        curves, means, complete, totals = read_results(OUT, configs)
        write_csv(target / "plotted_means.csv", means)
        coverage = []
        for attack in ATTACKS:
            for rho in ACTIVATIONS:
                for q in QS:
                    for arm in mnist_baselines.ARMS:
                        seeds = complete.get(("mnist", attack, q, rho, arm), set())
                        coverage.append(dict(family=attack, activation_pct=round(rho*100),
                                             client_pct=round(q*100), arm=arm, complete_seeds=len(seeds),
                                             missing_seeds=" ".join(str(s) for s in SEEDS if s not in seeds)))
        write_csv(target / "mnist_fraction_coverage.csv", coverage)
        stamp = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%d %b %Y %H:%M Dubai")
        for attack in ATTACKS:
            pdf = target / f"{attack}.pdf"
            with PdfPages(pdf.with_suffix(".tmp")) as pages:
                for axis in ("rho", "q"):
                    fig = figure(curves, attack, axis, stamp, configs)
                    save_page(fig, pages, target / f"{attack}_{axis}.png")
                for rho in ACTIVATIONS:
                    fig = figure(curves, attack, "q", stamp, configs, activation=rho)
                    path = target / "mnist" / f"activation_{round(100*rho):03}" / f"{attack}.png"
                    save_page(fig, pages, path)
            os.replace(pdf.with_suffix(".tmp"), pdf)
        finished = all(v["complete"] == v["planned"] for v in totals.values())
        atomic_json(target / "progress.json", dict(datasets=totals, updated=stamp, complete=finished))
        return finished


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        if render() or not args.watch:
            break
        time.sleep(60)
