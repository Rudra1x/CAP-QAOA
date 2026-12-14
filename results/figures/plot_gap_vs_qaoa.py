"""
plot_gap_vs_qaoa.py
===================
Does the encoding's normalized gap predict QAOA success?

x: normalized gap of the optimum in the encoding
   (E_next - E_opt) / (E_max - E_min), from results/penalty_weights.json
y: enrichment over random, P(opt) / P(opt, random), exact, from the
   landscape scans

Panels: (a) practical objective (expected profit, no knowledge of optimum)
        (b) ceiling objective (P(opt), uses the optimum)
Markers: circle p=1, square p=2. Colour: rule-based vs per-instance weight.
Hollow: encoding invalid (optimum not the ground state), drawn at the left.

Outputs: results/figures/fig_gap_vs_qaoa.pdf
         results/gap_vs_qaoa.csv
Usage:   python results/figures/plot_gap_vs_qaoa.py
"""

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT    = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
FORMS   = {"squared_rule": ("Rule-based weight", "#1a6faf"),
           "squared_oracle": ("Per-instance weight (ceiling)", "#e07b39")}
OBJS    = {"exp_profit_ar": "(a) Practical objective: expected profit",
           "p_optimal": "(b) Ceiling objective: P(optimal)"}

mpl.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True,
                     "grid.linestyle": "--", "grid.alpha": 0.4,
                     "savefig.bbox": "tight"})

pw = json.load(open(RESULTS / "penalty_weights.json"))
names = pw["split"]["test"] + pw["split"]["train"]

rows = []
for name in names:
    for form in FORMS:
        f = RESULTS / f"landscape_summary_{name}_{form}.json"
        if not f.exists():
            print(f"missing scan: {name} {form}")
            continue
        s = json.load(open(f))
        enc = pw["evaluation"][form][name]
        base = s["baseline"]["p_optimal"]
        for key, r in s["results"].items():
            p, obj = key.split("_", 1)
            rows.append({"instance": name, "set": "test" if name in pw["split"]["test"] else "train",
                         "formulation": form, "objective": obj, "p": int(p[1]),
                         "valid": enc["valid"], "rank": enc["rank_of_optimum"],
                         "norm_gap": enc["norm_gap"], "p_optimal": r["p_optimal"],
                         "enrichment": r["p_optimal"] / base,
                         "p_feasible": r["p_feasible"],
                         "exp_profit_ar": r["exp_profit_ar"]})

if not rows:
    raise SystemExit("No scan results found — run tests/sweep_gap.py first.")

with open(RESULTS / "gap_vs_qaoa.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

valid_gaps = [r["norm_gap"] for r in rows if r["valid"] and r["norm_gap"] > 0]
x_invalid = min(valid_gaps) / 4 if valid_gaps else 1e-5

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)
for ax, (obj, title) in zip(axes, OBJS.items()):
    for form, (label, color) in FORMS.items():
        for p, marker in ((1, "o"), (2, "s")):
            pts = [r for r in rows if r["objective"] == obj
                   and r["formulation"] == form and r["p"] == p]
            for r in pts:
                x = r["norm_gap"] if r["valid"] else x_invalid
                y = max(r["enrichment"], 1e-2)
                ax.scatter(x, y, marker=marker, s=28, linewidths=1.0,
                           edgecolors=color,
                           facecolors=color if r["valid"] else "none")
    ax.axhline(1.0, color="black", lw=0.7, ls=":")
    ax.axvline(x_invalid * 2, color="grey", lw=0.6, ls="--")
    ax.text(x_invalid, 1.2e-2, "invalid\nencoding",
            fontsize=7, ha="center", va="bottom", color="grey")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Normalized gap of the optimum")
    ax.set_title(title, fontsize=9)
axes[0].set_ylabel("Enrichment over random, P(opt) / P(opt, random)")

handles = [plt.Line2D([], [], color=c, marker="o", ls="", label=l) for l, c in FORMS.values()]
handles += [plt.Line2D([], [], color="k", marker="o", ls="", mfc="none", label="p = 1"),
            plt.Line2D([], [], color="k", marker="s", ls="", mfc="none", label="p = 2")]
axes[1].legend(handles=handles, fontsize=7, loc="lower right")

out = RESULTS / "figures" / "fig_gap_vs_qaoa.pdf"
fig.savefig(out); plt.close(fig)

print(f"\n{'objective':<15} {'p':>2} {'n':>3} {'Spearman rho':>13} {'p-value':>9}")
for obj in OBJS:
    for p in (1, 2):
        pts = [r for r in rows if r["objective"] == obj and r["p"] == p
               and r["valid"] and r["norm_gap"] > 0]
        if len(pts) >= 4:
            rho, pv = spearmanr([r["norm_gap"] for r in pts],
                                [r["enrichment"] for r in pts])
            print(f"{obj:<15} {p:>2} {len(pts):>3} {rho:>13.3f} {pv:>9.3g}")
        else:
            print(f"{obj:<15} {p:>2} {len(pts):>3} {'too few points':>13}")

n_inv = sum(1 for r in rows if not r["valid"] and r["objective"] == "exp_profit_ar" and r["p"] == 1)
print(f"\nInvalid-encoding scans (plotted hollow, excluded from rho): {n_inv}")
print(f"Saved: {out}\n       {RESULTS / 'gap_vs_qaoa.csv'}")
