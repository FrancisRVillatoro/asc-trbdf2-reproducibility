"""Regenerate manuscript tables and work-precision plots from individual runs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter
import numpy as np

CASES = {"coupled": "Coupled ODE", "RD32": "Reaction–diffusion, 32",
         "RD128": "Reaction–diffusion, 128", "AllenCahn96": "Allen–Cahn, 96"}
TEX_NAMES = ["Coupled ODE", "RD32", "RD128", "Allen--Cahn96"]
GOALS = [1e-5, 1e-8]


def read_json(path):
    return json.loads(path.read_text())


def collect(raw, goal, method, elapsed, expected):
    groups = defaultdict(list)
    errors = {}
    for row in raw:
        key = row["case"], row[goal], row[method]
        groups[key].append(1000 * row[elapsed])
        assert row["error"] == errors.setdefault(key, row["error"])
    points = {}
    for key, values in groups.items():
        assert len(values) == expected
        low, median, high = np.percentile(values, [25, 50, 75])
        points[key] = (errors[key], low, median, high)
    return points


def read_campaigns(root):
    pilot = root/"pilot"/"measurements"
    return [
        (collect(read_json(pilot/"timings.json"), "target", "method", "total", 7),
         "rational", "radau"),
        (collect(read_json(pilot/"adaptive_match_timings.json"), "ASC_Itol", "method", "total", 5),
         "controlled", "radau_abs"),
        (collect(read_json(root/"esdirk"/"timings.json"), "target", "method", "seconds", 7),
         "rational", "esdirk"),
        (collect(read_json(root/"history"/"timings.json"), "target", "method", "total", 7),
         "ASC", "AP7"),
        (collect(read_json(root/"analytic"/"coste_jacobiano.json")["raw"], "budget", "mode", "seconds", 7),
         "A4", "J2"),
    ]


def write_ratio_table(campaigns, sections):
    rows = [r"\begin{tabular}{llrrrrr}\toprule",
            r"System & Setting & Radau$^{f}$ & Radau$^{a}$ & ESDIRK & History & Local $J$ \\",
            r"\midrule"]
    for label, name in zip(TEX_NAMES, CASES):
        for goal in GOALS:
            cells = [label if goal == GOALS[0] else "", "loose" if goal == GOALS[0] else "tight"]
            for group, primary, comparator in campaigns:
                if (name,goal,primary) in group:
                    ratio = group[name,goal,primary][2]/group[name,goal,comparator][2]
                    cells.append(f"{ratio:.2f}")
                else:
                    cells.append("--")
            rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\bottomrule\end{tabular}")
    (sections/"time_comparison.tex").write_text("\n".join(rows)+"\n")


def write_order_table(root, sections):
    data = read_json(root/"analytic"/"check_unknown_split.json")["max_nodal_errors"]
    rows = [r"\begin{tabular}{rrrrr}\toprule",
            r"$N$ & Initial $J$, four sweeps & Rate & Local $J$, two sweeps & Rate \\",
            r"\midrule"]
    for a,b in zip(data["initial_J_4_sweeps"],data["updated_J_2_sweeps"]):
        cells = [str(a["N"])]
        for row in [a,b]:
            m,p = f'{float(row["error"]):.3e}'.split('e')
            cells.extend([f'${m}\\times10^{{{int(p)}}}$',
                          "--" if row["order"] is None else f'{row["order"]:.3f}'])
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\bottomrule\end{tabular}")
    (sections/"observed_order.tex").write_text("\n".join(rows)+"\n")


def plot(campaigns, figures):
    plt.rcParams.update({"font.size":8, "pdf.fonttype":42, "font.family":"DejaVu Sans"})
    fig, axes = plt.subplots(2,2,figsize=(6.8,4.9),layout="constrained")
    colors = ["#005E73","#A34413"]
    for ax,(name,title) in zip(axes.flat,CASES.items()):
        for i,(group,primary,comparator) in enumerate(campaigns[:2]):
            for side,m in enumerate((primary,comparator)):
                points = np.array([group[name,g,m] for g in GOALS])
                error,lo,median,hi = points.T
                ax.errorbar(error,median,yerr=[median-lo,hi-median],
                            color=colors[side],fmt="o" if side==0 else "s",
                            linestyle="--" if i==0 else "-",mfc="white" if i==0 else colors[side],
                            ms=4.8,lw=1.2,elinewidth=1,capsize=2)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.set_title(title,fontsize=10,loc="left",weight="bold")
        ax.xaxis.set_major_locator(LogLocator(numticks=5))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        low_y,high_y=ax.get_ylim()
        ticks=[n for n in (2,5,10,20,50,100,200,500) if low_y<=n<=high_y]
        ax.set_yticks(ticks,[str(n) for n in ticks])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(which="major",alpha=.24,linewidth=.55)
        ax.spines[["top","right"]].set_visible(False)
    for a in axes[:,0]:a.set_ylabel("Elapsed time (ms)")
    for a in axes[1]:a.set_xlabel("Sampled trajectory error")
    handles=[Line2D([],[],color=colors[0],marker="o",linestyle="",label="Four sweeps"),
             Line2D([],[],color=colors[1],marker="s",linestyle="",label="Radau IIA"),
             Line2D([],[],color="0.2",linestyle="--",label="Fixed ASC mesh"),
             Line2D([],[],color="0.2",linestyle="-",label="Adaptive ASC mesh")]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,fontsize=8,frameon=False)
    fig.savefig(figures/"work_precision.pdf",bbox_inches="tight",pad_inches=.03)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="folder containing pilot, analytic, history and esdirk")
    parser.add_argument("--paper",type=Path,required=True,help="output folder containing sections and figures")
    args=parser.parse_args()
    sections=args.paper/"sections"; figures=args.paper/"figures"
    for folder in [sections,figures]:folder.mkdir(exist_ok=True,parents=True)
    campaigns=read_campaigns(args.data)
    write_ratio_table(campaigns,sections)
    write_order_table(args.data,sections)
    plot(campaigns,figures)


if __name__ == "__main__":
    main()
