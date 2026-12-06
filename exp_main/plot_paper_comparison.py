"""Refresh four local reports from this sweep's atomically published round measurements."""
import argparse
import csv
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
from paper_comparison import ATTACKS, OUT, QS, RHOS, check_record, jobs, load_config
from experiment_common import atomic_json, write_csv

LABELS = dict(grover="Grover", noise="Pauli rotation", bitflip="Bit-flip", signflip="Sign-flip")
DATASETS = {"mnist":"MNIST","cifar":"CIFAR-10"}


def figure(records, attack, axis, finished, stamp, configs):
    probabilities = RHOS if axis=="rho" else QS
    fig, axes=plt.subplots(2,2,figsize=(14,9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.98,bottom=.19,top=.84,wspace=.1,hspace=.28)
    varying="poisoning probability" if axis=="rho" else "malicious-client percentage"
    fixed="20% malicious clients" if axis=="rho" else "90% poisoning probability"
    fig.text(.075,.955,f"{LABELS[attack]}  |  Accuracy by {varying}",fontsize=21,weight="bold")
    status="Five-seed means" if finished else "Preliminary means over available seeds (1–5)"
    fig.text(.075,.905,f"{fixed}   ·   {status}   ·   {stamp}",fontsize=12)
    colors=plt.get_cmap("turbo")(np.linspace(.05,.92,len(probabilities)))
    def draw(ax, key, **style):
        values=records.get(key,{})
        if not values:return False
        rounds=sorted(values)
        ax.plot(rounds,[np.mean(values[r]) for r in rounds],**style)
        return True
    for i,(dataset,display) in enumerate(DATASETS.items()):
        for j,(arm,method) in enumerate((("fedavg","FedAvg"),("defense","Tuned peer-trust"))):
            ax=axes[i,j]
            present=False
            for k,p in enumerate(probabilities):
                q,rho=(.2,p) if axis=="rho" else (p,.9)
                present |= draw(ax,(dataset,attack,q,rho,arm),color=colors[k],linewidth=1.65,
                                marker=["o","s","^","D"][k%4],markersize=3.8,markevery=8)
            clean=draw(ax,(dataset,"clean",0.,0.,"fedavg"),color="#222222",linestyle="--",marker="x",markevery=9,linewidth=1.9)
            if not present:
                ax.text(.49,.48,"Awaiting attack measurements" if clean else "Awaiting first measurement",
                        ha="center",transform=ax.transAxes,color="#65727e")
            if arm == "defense":
                method += f" ({configs[dataset]['trust_power']:g})"
            ax.set_title(f"{display}  ·  {method}",loc="left",fontsize=13,weight="bold")
            ax.set(xlim=(0,101),ylim=(0,100),xticks=[1,20,40,60,80,100])
            ax.grid(axis="y",alpha=.22); ax.spines[["top","right"]].set_visible(False)
            if j==0:ax.set_ylabel("Test accuracy (%)")
            if i==1:ax.set_xlabel("Federated training round")
    handles=[Line2D([],[],color=c,marker=["o","s","^","D"][i%4],ms=4,label=f"{p:.0%}") for i,(c,p) in enumerate(zip(colors,probabilities))]
    handles.append(Line2D([],[],color="#222222",ls="--",label="Clean FedAvg"))
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.012),
               ncol=7,frameon=False,title=varying.capitalize())
    return fig


def render():
    target=OUT/"graphs"
    target.mkdir(exist_ok=True,parents=True)
    records=defaultdict(lambda:defaultdict(list))
    rows=[]; totals={}
    configs = {dataset: load_config(dataset) for dataset in DATASETS}
    expected=len(list(jobs()))
    for dataset in DATASETS:
        complete=0; started=0; saved=0
        for f in (OUT/dataset).glob("*/*/rounds.csv"):
            spec = check_record(f.parent, dataset, configs[dataset])
            with f.open() as stream:
                series = list(csv.DictReader(stream))
            if not series:continue
            started+=1; saved+=len(series); complete+=int(f.with_name("complete.json").is_file())
            key=(dataset,spec["attack"],spec["q"],spec["rho"],spec["arm"])
            for r in series: records[key][int(r["round"])].append(float(r["accuracy"]))
        totals[dataset]=dict(planned=expected,started_with_measurements=started,complete=complete,
                             measured_rounds=saved)
    finished=all(v["complete"]==expected for v in totals.values())
    stamp=datetime.now(ZoneInfo("Asia/Dubai")).strftime("%d %b %Y %H:%M Dubai")
    for key,curve in sorted(records.items()):
        for rnd, vals in sorted(curve.items()):
            rows.append(dict(zip(("dataset","attack","q","rho","arm"),key),round=rnd,
                        seeds=len(vals),mean_accuracy=float(np.mean(vals))))
    write_csv(target/"plotted_means.csv",rows)
    for attack in ATTACKS:
        pdf=target/f"{attack}.pdf"
        with PdfPages(pdf.with_suffix(".tmp")) as pages:
            for axis in ("rho","q"):
                fig=figure(records,attack,axis,finished,stamp,configs)
                pages.savefig(fig)
                outfile=target/f"{attack}_{axis}.png"
                fig.savefig(outfile.with_suffix(".tmp"),format="png",dpi=135)
                os.replace(outfile.with_suffix(".tmp"),outfile)
                plt.close(fig)
        os.replace(pdf.with_suffix(".tmp"),pdf)
    atomic_json(target/"progress.json",dict(datasets=totals,updated=stamp,complete=finished))
    return finished


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    while True:
        if render() or not args.watch:break
        time.sleep(60)
