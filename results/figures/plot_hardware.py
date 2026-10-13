"""
plot_hardware.py
================
Generates all paper figures from hardware and simulation results.

Figures produced:
    fig1_ar_vs_qubits.pdf       — AR vs qubit count (3 tiers)
    fig2_spsa_convergence.pdf   — Hybrid SPSA AR per QPU call (3 seeds)
    fig3_transpilation.pdf      — Logical vs physical gate overhead
    fig4_mitigation.pdf         — Bare vs DD-mitigated SPSA
    fig5_mixer_ablation.pdf     — XY vs X mixer n_repaired

Usage
-----
    python results/figures/plot_hardware.py
    python results/figures/plot_hardware.py --fig 1
    python results/figures/plot_hardware.py --fig 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

FIGURES_DIR = _ROOT / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── IEEE style ────────────────────────────────────────────────────────────────

def setup_style():
    mpl.rcParams.update({
        "font.family":        "serif",
        "font.serif":         ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size":          9,
        "axes.titlesize":     9,
        "axes.labelsize":     9,
        "xtick.labelsize":    8,
        "ytick.labelsize":    8,
        "legend.fontsize":    8,
        "lines.linewidth":    1.4,
        "axes.linewidth":     0.8,
        "axes.grid":          True,
        "grid.linestyle":     "--",
        "grid.linewidth":     0.4,
        "grid.alpha":         0.5,
        "xtick.direction":    "in",
        "ytick.direction":    "in",
        "legend.framealpha":  0.9,
        "legend.edgecolor":   "0.8",
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.02,
    })

def save(fig, name):
    path = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(str(path), format="pdf", dpi=300)
    print(f"  Saved: {path}")
    plt.close(fig)

def single(h=2.8): return (3.5, h)
def double(h=3.0): return (7.16, h)


# ── Known results (hardcoded from experiments) ────────────────────────────────

QUBITS       = [20,     28,     52,     80]
LABELS       = ["n=5\n(20q)", "n=7\n(28q)", "n=13\n(52q)", "n=20\n(80q)"]
MILP_AR      = [1.0000, 1.0000, 1.0000, 1.0000]
SIM_AR       = [1.0000, 1.0000, 1.0000, 0.7008]
HW_FIXED_AR  = [0.8809, 0.7336, 0.0793, 0.0000]

# Hybrid SPSA — n5 only (3 seeds)
SPSA_SEEDS   = [0, 1, 2]
SPSA_BARE_AR = [0.9034, 0.9602, 0.9632]
SPSA_DD_AR   = [0.9632, 0.9413, 0.9108]

# Transpilation overhead
LOGICAL_GATES  = [176,  274,  664,   1301]
PHYSICAL_GATES = [2320, 4145, 12013, 26385]
CIRCUIT_DEPTHS = [591,  735,  1619,  2853]

# Ablation 2 — XY vs X mixer (statevector, n=5)
XY_NREP = 0.0
X_NREP  = 1021.5


# ── Figure 1 — AR vs qubit count ──────────────────────────────────────────────

def fig1_ar_vs_qubits():
    """
    Three-tier AR comparison across qubit counts.
    Primary result figure — goes in Section VI of paper.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=single(h=3.0))

    x = np.arange(len(QUBITS))

    # MILP — flat reference line
    ax.plot(x, MILP_AR, color="#2a9d40", linewidth=1.4,
            marker="s", markersize=5, label="Classical MILP", zorder=5)

    # Noise model simulation
    ax.plot(x, SIM_AR, color="#e07b39", linewidth=1.4,
            marker="o", markersize=5, label="IQM noise model (simulation)", zorder=4)

    # Hardware fixed params
    ax.plot(x, HW_FIXED_AR, color="#c0392b", linewidth=1.4,
            marker="^", markersize=5, linestyle="--",
            label="Hardware — fixed params", zorder=3)

    # Hardware hybrid SPSA (n5 only)
    ax.scatter([0], [np.mean(SPSA_BARE_AR)],
               color="#c0392b", marker="*", s=80, zorder=6,
               label=f"Hardware — hybrid SPSA (n=5)")

    # Noise cliff annotation
    ax.axvspan(1.5, 2.5, alpha=0.08, color="red", label="NISQ noise cliff")

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_xlabel("Problem size")
    ax.set_ylabel("Approximation ratio")
    ax.set_ylim(-0.05, 1.08)
    ax.axhline(1.0, color="black", linewidth=0.6, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_title("AR across problem scales — three-tier comparison", pad=4)

    save(fig, "fig1_ar_vs_qubits")


# ── Figure 2 — Hybrid SPSA convergence ───────────────────────────────────────

def fig2_spsa_convergence():
    """
    AR per QPU call for hybrid SPSA, all 3 seeds.
    Shows the optimizer learning on real hardware.
    """
    setup_style()

    # Load iteration logs from saved CSV files
    spsa_dir = _ROOT / "results" / "exp6_hybrid_spsa" / "ibm_marrakesh"
    bare_iters = list(spsa_dir.glob("*bare*_iters.csv"))

    if not bare_iters:
        print("  No hybrid SPSA iteration logs found. "
              "Run exp6_hybrid_spsa.py --mode bare first.")
        return

    fig, axes = plt.subplots(1, 2, figsize=double(h=3.0), sharey=True)

    milp_opt = 287.3339
    colors   = ["#1a6faf", "#e07b39", "#2a9d40"]
    seed_labels = ["Seed 0", "Seed 1", "Seed 2"]

    for ax, (mode, glob_pat, title) in zip(axes, [
        ("bare",      "*bare*_iters.csv",      "Bare SPSA on hardware"),
        ("mitigated", "*mitigated*_iters.csv", "SPSA + DD on hardware"),
    ]):
        iters_files = list(spsa_dir.glob(glob_pat))
        if not iters_files:
            ax.text(0.5, 0.5, f"No {mode} data", transform=ax.transAxes,
                    ha="center", va="center")
            continue

        # Merge all iters CSVs for this mode
        dfs = [pd.read_csv(f) for f in iters_files]
        df  = pd.concat(dfs, ignore_index=True)
        df  = df[df["mode"] == mode] if "mode" in df.columns else df

        for seed, color, label in zip(SPSA_SEEDS, colors, seed_labels):
            seed_df = df[df["seed"] == seed].sort_values("call")
            if seed_df.empty:
                continue
            # Running best AR
            best_so_far = (seed_df["profit"] / milp_opt).clip(0, 1).cummax()
            ax.plot(seed_df["call"].values, best_so_far.values,
                    color=color, label=label, linewidth=1.2, alpha=0.9)
            ax.fill_between(seed_df["call"].values,
                            0, best_so_far.values,
                            color=color, alpha=0.05)

        ax.axhline(1.0, color="black", linewidth=0.6,
                   linestyle="--", alpha=0.5, label="MILP optimal")
        ax.set_xlabel("QPU call")
        ax.set_ylabel("Best AR so far")
        ax.set_ylim(0.4, 1.08)
        ax.set_title(title, pad=4)
        ax.legend(loc="lower right", fontsize=7)

        panel = "(a)" if mode == "bare" else "(b)"
        ax.text(-0.16, 1.05, panel, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top")

    fig.suptitle("Hybrid SPSA convergence on real quantum hardware — n=5 (20q)",
                 fontsize=9, y=1.01)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig2_spsa_convergence")


# ── Figure 3 — Transpilation overhead ────────────────────────────────────────

def fig3_transpilation():
    """
    Logical vs physical gate counts — explains hardware-simulation gap.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=single(h=2.8))

    x     = np.arange(len(QUBITS))
    width = 0.35

    bars1 = ax.bar(x - width/2, LOGICAL_GATES, width,
                   label="Logical gates", color="#2a9d40", alpha=0.85)
    bars2 = ax.bar(x + width/2, PHYSICAL_GATES, width,
                   label="Physical gates (after SWAP routing)",
                   color="#c0392b", alpha=0.85)

    # Overhead labels
    for i, (lg, pg) in enumerate(zip(LOGICAL_GATES, PHYSICAL_GATES)):
        overhead = pg / lg
        ax.text(x[i] + width/2, pg + 300, f"{overhead:.1f}×",
                ha="center", va="bottom", fontsize=7, color="#c0392b")

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_xlabel("Problem size")
    ax.set_ylabel("Gate count")
    ax.set_title("Transpilation overhead: logical vs physical gates", pad=4)
    ax.legend(fontsize=7)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: f"{int(v):,}"
    ))

    save(fig, "fig3_transpilation")


# ── Figure 4 — Bare vs DD mitigation ─────────────────────────────────────────

def fig4_mitigation():
    """
    Bare SPSA vs DD-mitigated SPSA — AR and variance comparison.
    """
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=double(h=2.5))

    labels   = ["Bare\nSPSA", "SPSA\n+ DD"]
    means    = [np.mean(SPSA_BARE_AR), np.mean(SPSA_DD_AR)]
    stds     = [np.std(SPSA_BARE_AR),  np.std(SPSA_DD_AR)]
    colors   = ["#1a6faf", "#7d3c98"]

    x = np.arange(2)

    # Panel (a): Mean AR
    ax = axes[0]
    bars = ax.bar(x, means, color=colors, alpha=0.85,
                  yerr=stds, capsize=4,
                  error_kw={"linewidth": 0.9, "ecolor": "black"})
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean approximation ratio")
    ax.set_ylim(0.85, 1.02)
    ax.axhline(1.0, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_title("Mean AR ± std", pad=4)
    ax.text(-0.18, 1.05, "(a)", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top")

    # Annotate values
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2,
                mean + std + 0.003,
                f"{mean:.4f}", ha="center", va="bottom", fontsize=7.5)

    # Panel (b): Variance (std)
    ax2 = axes[1]
    ax2.bar(x, stds, color=colors, alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Std of approximation ratio")
    ax2.set_title("AR variance (lower = more consistent)", pad=4)
    ax2.text(-0.18, 1.05, "(b)", transform=ax2.transAxes,
             fontsize=9, fontweight="bold", va="top")

    for bar, std in zip(ax2.patches, stds):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 std + 0.001,
                 f"{std:.4f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Error mitigation: bare SPSA vs SPSA + DD — n=5 hardware",
                 fontsize=9, y=1.01)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig4_mitigation")


# ── Figure 5 — Mixer ablation ─────────────────────────────────────────────────

def fig5_mixer_ablation():
    """
    XY mixer vs X mixer — n_repaired comparison.
    The starkest finding in the paper.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=single(h=2.8))

    labels  = ["XY mixer\n(ours)", "X mixer\n(standard)"]
    values  = [XY_NREP, X_NREP]
    colors  = ["#2a9d40", "#c0392b"]
    x       = np.arange(2)

    bars = ax.bar(x, values, color=colors, alpha=0.85, width=0.5)

    # Annotate
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                val + 15,
                f"{val:.0f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean infeasible shots (of 1024)")
    ax.set_ylim(0, 1150)
    ax.set_title(
        "Ablation 2: Mixer comparison — infeasible shots\n"
        "n=5 (20q), statevector, 20 seeds",
        pad=4
    )

    # Percentage annotation
    ax.text(0, XY_NREP + 60, "0.0%\ninfeasible",
            ha="center", fontsize=8, color="#2a9d40")
    ax.text(1, X_NREP + 60, "99.8%\ninfeasible",
            ha="center", fontsize=8, color="#c0392b")

    ax.axhline(1024, color="black", linewidth=0.5,
               linestyle=":", alpha=0.4, label="Total shots = 1024")
    ax.legend(fontsize=7)

    save(fig, "fig5_mixer_ablation")


# ── CLI ───────────────────────────────────────────────────────────────────────

FIGS = {
    "1": fig1_ar_vs_qubits,
    "2": fig2_spsa_convergence,
    "3": fig3_transpilation,
    "4": fig4_mitigation,
    "5": fig5_mixer_ablation,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate paper figures from hardware results."
    )
    parser.add_argument("--fig", choices=["1","2","3","4","5"],
                        help="Generate one specific figure. Omit for all.")
    args = parser.parse_args()

    setup_style()

    if args.fig:
        print(f"Generating Figure {args.fig}...")
        FIGS[args.fig]()
    else:
        print("Generating all 5 paper figures...")
        for name, fn in FIGS.items():
            print(f"  Figure {name}...")
            fn()

    print(f"\nAll figures saved to: {FIGURES_DIR}")