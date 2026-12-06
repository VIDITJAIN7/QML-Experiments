"""Publish five-seed MNIST curves, with archived and newly measured series identified."""
import csv
import os
import re
from collections import defaultdict
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import experiment_common as core
from mnist_defence_tuning import ACTIVATIONS, ARCHIVE, FAMILIES, NAME, OUT as EXPERIMENT_ROOT, SEEDS, SHARES, read_json
from paper_comparison import ROOT

ARMS = ("fedavg", "defense")
COLORS = ("#216A98", "#B86700", "#00826E", "#6655A3", "#CB4D35", "#5F792A")
MARKERS = ("o", "^", "s", "D", "v", "P")
BASE_COLORS = ("#171C24", "#AD146C")
ATTEMPT = os.environ.get("MNIST_DEFENCE_ATTEMPT", "")
if ATTEMPT and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,48}", ATTEMPT):
    raise ValueError("Invalid MNIST rerun name")
OUT = EXPERIMENT_ROOT / "reruns" / ATTEMPT if ATTEMPT else EXPERIMENT_ROOT


def archive_path(family, pct, activation, seed, arm):
    return ARCHIVE / "mnist" / family / f"q{pct/100:g}_rho{activation/100:g}_s{seed}_{arm}"


def control_path(seed, arm):
    return OUT / "training/mnist/clean" / f"q0_rho0_s{seed}_{arm}"


def previous_clean(seed, arm):
    if arm == "fedavg":
        return archive_path("clean", 0, 0, seed, arm)
    return ROOT / "Results_and_Graphs/mnist_communication_faults/peer_trust" / f"pct000_s{seed}"


def matching_record(protocol, family, pct, activation, seed, arm):
    """Find an already completed record with the identical scientific protocol."""
    relative = archive_path(family, pct, activation, seed, arm).relative_to(ARCHIVE)
    for root in dict.fromkeys((OUT, EXPERIMENT_ROOT)):
        path = root / "training" / relative
        if not (path / "complete.json").is_file():
            continue
        label = read_json(path / "label.json")
        expected = dict(run_hash=protocol["run_hash"], seed=seed, arm=arm,
                        malicious_clients=protocol["clients"] * pct // 100,
                        trust_power=protocol["defence"]["trust_power"] if arm == "defense" else None)
        if all(label.get(k) == v for k, v in expected.items()):
            return path
    return None


def validate_record(path, family, pct, activation, seed, arm, rosters):
    data = read_json(path / "run.json")
    values = (data["dataset"], data["attack"], data["q"], data["rho"], data["seed"], data["arm"])
    if values != ("mnist", family, pct / 100, activation / 100, seed, arm):
        raise ValueError(f"Mislabeled run in {path}")
    if not (path / "final_model.pt").is_file() or read_json(path / "complete.json").get("rounds") != 100:
        raise ValueError(f"Missing round-100 model in {path}")
    ids = data["persistent_ids"]
    if (len(ids) != pct // 5 or len(set(ids)) != len(ids) or any(i not in range(20) for i in ids)
            or ids != rosters.setdefault((seed, pct), ids)):
        raise ValueError(f"Client roster mismatch in {path}")
    return ids


def attack_index(protocol):
    """Inventory completed files. Historical defended runs remain references."""
    rosters = {}
    for act in ACTIVATIONS:
        for family in FAMILIES:
            for pct in SHARES:
                for arm in ARMS:
                    for seed in SEEDS:
                        archive = archive_path(family, pct, act, seed, arm)
                        previous = archive if (archive / "complete.json").is_file() else None
                        current = matching_record(protocol, family, pct, act, seed, arm)
                        role = "unmeasured"
                        if current is not None:
                            role = "matching retuned defence" if arm == "defense" else "matching FedAvg"
                        elif previous is not None and arm == "fedavg":
                            current, role = previous, "archived unchanged FedAvg"
                        ids = []
                        for path in dict.fromkeys((previous, current)):
                            if path is not None:
                                ids = validate_record(path, family, pct, act, seed, arm, rosters)
                        yield dict(activation_pct=act, family=family, malicious_client_pct=pct, seed=seed,
                                   requested_method="retuned_peer_trust" if arm == "defense" else arm,
                                   requested_status=role,
                                   current_source=str(current.relative_to(ROOT)) if current else "",
                                   previous_reference=str(previous.relative_to(ROOT)) if previous and arm == "defense" else "",
                                   archived_fixed_client_ids=ids)


def curve(path):
    complete = read_json(path / "complete.json")
    with (path / "rounds.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["round"]) for r in rows] != list(range(1,101)):
        raise ValueError(f"Missing measurements in {path}")
    values = np.array([float(r["accuracy"]) for r in rows])
    if (not np.all((values >= 0) & (values <= 100)) or complete.get("rounds",complete.get("round")) != 100
            or abs(complete["accuracy"]-values[-1]) > 1e-4):
        raise ValueError(f"Invalid final accuracy in {path}")
    if rows[0].get("affected_coordinates") is not None and any(int(r["affected_coordinates"]) for r in rows):
        raise ValueError(f"Expected a clean reference in {path}")
    return values


def draw(activation, family, means, clean, trust_power):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), sharey=True)
    fig.subplots_adjust(left=.067, right=.983, top=.77, bottom=.285, wspace=.11)
    fig.text(.067,.942,f"{FAMILIES[family]}   ·   {activation}% circuit activation",
             fontsize=22, weight="bold", color="#182A39")
    fig.text(.067,.875,"MNIST test accuracy   ·   Means across five seeds   ·   20 clients with fixed identities",
             fontsize=12, color="#394D5D")
    rounds = np.arange(1,101)
    titles = ("Defence off  ·  FedAvg", f"Defence on  ·  trust exponent {trust_power:g}")
    for ax, arm, title in zip(axes, ARMS, titles):
        available = [p for p in SHARES if (activation, family, p, arm) in means]
        for i, pct in enumerate(SHARES):
            values = means.get((activation,family,pct,arm))
            if values is not None:
                ax.plot(rounds,values,color=COLORS[i],lw=1.55,marker=MARKERS[i],ms=3.8,markevery=(i+4,15))
        for i, color in enumerate(BASE_COLORS):
            if clean[i] is not None:
                ax.plot(rounds,clean[i],color=color,ls=":",lw=2.4,zorder=4,
                        marker=("o","+")[i],ms=4,markerfacecolor="white",markevery=(9*i,21))
        if not available:
            ax.text(.5,.36,"No five-seed attack results available",transform=ax.transAxes,
                    ha="center",va="center",fontsize=11,color="#42515C",
                    bbox=dict(facecolor="white",edgecolor="#D8DFE3",boxstyle="round,pad=.55"))
        ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=11)
        ax.set(xlim=(1,100),ylim=(0,100),xticks=[1,20,40,60,80,100],yticks=range(0,101,20),
               xlabel="Federated training round")
        ax.grid(axis="y",alpha=.24)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%)")
    baseline_labels = ("Clean FedAvg", "Clean tuned defence")
    handles = [Line2D([],[],color=c,ls=":",lw=2.4,label=label)
               for values,c,label in zip(clean,BASE_COLORS,baseline_labels) if values is not None]
    for i,pct in enumerate(SHARES):
        if any((activation,family,pct,arm) in means for arm in ARMS):
            handles.append(Line2D([],[],color=COLORS[i],marker=MARKERS[i],ms=4,label=f"{pct}%  ({pct//5}/20)"))
    if handles:
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.083),ncol=min(4,len(handles)),
                   frameon=False,fontsize=10.2,title="Clean baselines and malicious-client shares")
    counts = [sum((activation,family,p,arm) in means for p in SHARES) for arm in ARMS]
    fig.text(.067,.032,f"Five-seed attacker shares available     Defence off  {counts[0]} of {len(SHARES)}"
             f"      ·      Defence on  {counts[1]} of {len(SHARES)}",fontsize=10,color="#405563")
    path = OUT / "graphs" / f"activation_{activation:03d}" / f"{family}_accuracy_by_round.png"
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fig.savefig(tmp,format="png",dpi=155,facecolor="white")
    plt.close(fig)
    os.replace(tmp,path)
    return path


def publish(final=False):
    selected = read_json(OUT / "calibration/selected_weights.json")
    protocol = read_json(OUT / "protocol.json")
    supplied = {}
    scores_file = OUT / "endpoint_scores.csv"
    if final:
        with scores_file.open() as stream:
            supplied = {r["source_directory"]: r for r in csv.DictReader(stream)}
    means, index, trajectories, endpoints = {}, [], [], []
    def add_series(activation, family, pct, method, sources, role):
        values = np.stack([curve(source) for source in sources])
        if values.shape != (len(SEEDS), 100):
            raise ValueError("All five seeds are required for a curve")
        label = dict(activation_pct=activation,family=family,malicious_client_pct=pct,method=method,source_role=role,seeds=len(SEEDS))
        mean = values.mean(axis=0)
        for rnd, value in enumerate(mean,1):
            trajectories.append(dict(label,round=rnd,mean_accuracy_pct=float(value)))
        end = dict(label,mean_accuracy_pct=float(mean[-1]),accuracy_sd_across_seeds_pp=float(values[:,-1].std(ddof=1)))
        if final:
            prec = np.array([float(supplied[str(path.relative_to(ROOT))]["macro_precision_pct"]) for path in sources])
            end.update(mean_macro_precision_pct=float(prec.mean()),macro_precision_sd_across_seeds_pp=float(prec.std(ddof=1)))
        endpoints.append(end)
        return mean

    clean, fresh_count = [], 0
    for arm in ARMS:
        sources = []
        fresh_in_arm = 0
        for seed in SEEDS:
            source = matching_record(protocol, "clean", 0, 0, seed, arm)
            fresh = source == control_path(seed, arm)
            if final and not fresh:
                raise ValueError(f"Missing fresh clean control for {arm}, seed {seed}")
            if source:
                validate_record(source, "clean", 0, 0, seed, arm, {})
                sources.append(source)
            fresh_in_arm += int(fresh)
            status = "measured" if fresh else ("previous matching clean control" if source else "pending")
            index.append(dict(activation_pct=0,family="clean",malicious_client_pct=0,seed=seed,
                              requested_method=arm,requested_status=status,
                              current_source=str(source.relative_to(ROOT)) if source else "",previous_reference=""))
        fresh_count += fresh_in_arm
        role = "fresh clean control" if fresh_in_arm == len(SEEDS) else "matching clean control"
        clean.append(add_series(0,"clean",0,arm,sources,role) if len(sources) == len(SEEDS) else None)

    groups = defaultdict(list)
    for row in attack_index(protocol):
        index.append(row)
        if row["current_source"]:
            arm = "defense" if row["requested_method"] == "retuned_peer_trust" else "fedavg"
            groups[row["activation_pct"], row["family"], row["malicious_client_pct"], arm].append(row)
    for key, group in groups.items():
        if {r["seed"] for r in group} == set(SEEDS) and len(group) == len(SEEDS):
            sources = [ROOT / r["current_source"] for r in group]
            roles = sorted({r["requested_status"] for r in group})
            means[key] = add_series(*key, sources, " / ".join(roles))
    for row in trajectories:
        t=row["round"]-1
        row.update(vs_clean_fedavg_pp=row["mean_accuracy_pct"]-clean[0][t] if clean[0] is not None else None,
                   vs_clean_defence_pp=row["mean_accuracy_pct"]-clean[1][t] if clean[1] is not None else None)
    for row in endpoints:
        row.update(vs_clean_fedavg_pp=row["mean_accuracy_pct"]-clean[0][-1] if clean[0] is not None else None,
                   vs_clean_defence_pp=row["mean_accuracy_pct"]-clean[1][-1] if clean[1] is not None else None)
    core.write_csv(OUT/"run_index.csv",index)
    core.write_csv(OUT/"accuracy_by_round.csv",trajectories)
    core.write_csv(OUT/"round100_summary.csv",endpoints)
    figures = [draw(act,family,means,clean,selected["selected"]) for act in ACTIVATIONS for family in FAMILIES]
    matched = sum(bool(r["current_source"]) for r in index)
    coverage = []
    for act in ACTIVATIONS:
        for arm in ("fedavg", "retuned_peer_trust"):
            rows = [r for r in index if r["activation_pct"] == act and r["requested_method"] == arm]
            coverage.append(dict(activation_pct=act, method=arm, required=len(rows),
                                 matched=sum(bool(r["current_source"]) for r in rows),
                                 previous_defence_references=sum(bool(r["previous_reference"]) for r in rows)))
    info = dict(name=NAME, attempt=ATTEMPT or "original", stage="clean controls and model scoring complete" if final else "comparison from available records",
                requested_suite_status="complete" if matched==len(index) else "incomplete",
                requested_seed_runs=len(index), matching_seed_runs=matched, missing_seed_runs=len(index)-matched,
                attack_coverage_by_activation=coverage,
                plots=len(figures), averaging="arithmetic mean over seeds 1–5 for every plotted point",
                new_clean_runs_complete=fresh_count,
                historical_fedavg_seed_runs=sum(r["requested_status"]=="archived unchanged FedAvg" for r in index),
                historical_prior_defence_seed_runs=sum(bool(r.get("previous_reference")) and r["family"]!="clean" for r in index),
                newly_trained_attacked_seed_runs=0, selected_trust_power=selected["selected"],
                fresh_series="Fresh training covers clean controls. Historical defended scores are labeled separately in endpoint_scores.csv.",
                archived_attacker_identities="fixed within each seed and trajectory")
    core.atomic_json(OUT/"graph_status.json",info)
    files = figures + [OUT/n for n in ("run_index.csv","accuracy_by_round.csv","round100_summary.csv","graph_status.json",
                                        "protocol.json","calibration/selected_weights.json")]
    if final:
        files.extend((scores_file, OUT/"clean_round100_comparison.csv"))
    bundle = OUT/"accuracy_graphs.zip"
    with ZipFile(bundle.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(f, f.relative_to(OUT))
    os.replace(bundle.with_suffix(".tmp"), bundle)
    return info
