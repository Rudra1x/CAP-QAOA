"""
plot_exp3.py
============
Generates paper-ready figures for Experiment 3: CVaR alpha sweep.

Figures produced:
    exp3_ar_vs_alpha.pdf    — line plot: mean AR ± std band vs alpha
                               x-axis: alpha (log scale)
                               shows sweet spot and degradation at extremes
    exp3_std_vs_alpha.pdf   — line plot: std AR vs alpha
                               shows variance increases at very low alpha

Usage
-----
    python results/figures/plot_exp3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

from results.figures.plot_utils import (
    setup_style, COLORS, BACKEND_LABELS,
    single_col, double_col,
    load_experiment,
    save_figure,
)

EXP_NAME    = "exp3_cvar_alpha_sweep"
BACKEND     = "iqm_noise"
ALPHA_VALUES = [0.05, 0.10, 0.20, 0.30, 0.50, 1.0]


# ── Figure 1: Mean AR ± std band vs alpha ─────────────────────────────────────

def plot_ar_vs_alpha() -> None:
    setup_style()

    try:
        df = load_experiment(EXP_NAME, backend=BACKEND)
    except FileNotFoundError:
        print(f"No data found for {EXP_NAME}/{BACKEND}. Run exp3 first.")
        return

    means, stds, bests = [], [], []
    for alpha in ALPHA_VALUES:
        sub = df[df["cvar_alpha"] == alpha]["approximation_ratio"]
        means.append(sub.mean() if len(sub) > 0 else 0.0)
        stds.append(sub.std()   if len(sub) > 0 else 0.0)
        bests.append(sub.max()  if len(sub) > 0 else 0.0)

    means = np.array(means)
    stds  = np.array(stds)
    bests = np.array(bests)
    x     = np.array(ALPHA_VALUES)

    fig, ax = plt.subplots(figsize=single_col(height=2.8))

    # Mean ± std band
    ax.plot(x, means, color=COLORS["iqm_noise"], linewidth=1.4,
            marker="o", markersize=4, label="Mean AR")
    ax.fill_between(x, (means - stds).clip(0, 1), (means + stds).clip(0, 1),
                    color=COLORS["iqm_noise"], alpha=0.15, label="±1 std")

    # Best AR line
    ax.plot(x, bests, color=COLORS["iqm_noise"], linewidth=0.8,
            linestyle="--", marker="^", markersize=3, alpha=0.6,
            label="Best AR")

    # Mark our default α=0.1
    ax.axvline(0.10, color="black", linewidth=0.8, linestyle=":",
               alpha=0.6, label="α=0.1 (default)")

    # Standard QAOA (α=1.0) reference label
    ax.annotate("Standard\nQAOA", xy=(1.0, means[-1]),
                xytext=(0.75, means[-1] - 0.03),
                fontsize=7, ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.6))

    ax.set_xscale("log")
    ax.set_xlabel("CVaR quantile α")
    ax.set_ylabel("Approximation ratio")
    ax.set_title(
        f"Exp 3: AR vs CVaR α — {BACKEND_LABELS.get(BACKEND, BACKEND)}", pad=4
    )
    ax.set_ylim(0.7, 1.05)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.set_xticks(ALPHA_VALUES)
    ax.set_xticklabels([str(a) for a in ALPHA_VALUES], rotation=30)
    ax.legend(loc="lower left", fontsize=7)
    ax.axhline(1.0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)

    save_figure(fig, "exp3_ar_vs_alpha")
    plt.close(fig)


# ── Figure 2: Std AR vs alpha — shows variance at extremes ───────────────────

def plot_std_vs_alpha() -> None:
    setup_style()

    try:
        df = load_experiment(EXP_NAME, backend=BACKEND)
    except FileNotFoundError:
        print(f"No data found for {EXP_NAME}/{BACKEND}. Run exp3 first.")
        return

    stds = []
    for alpha in ALPHA_VALUES:
        sub = df[df["cvar_alpha"] == alpha]["approximation_ratio"]
        stds.append(sub.std() if len(sub) > 0 else 0.0)

    fig, ax = plt.subplots(figsize=single_col(height=2.5))

    ax.plot(ALPHA_VALUES, stds, color=COLORS["iqm_noise"],
            linewidth=1.4, marker="o", markersize=4)
    ax.axvline(0.10, color="black", linewidth=0.8, linestyle=":",
               alpha=0.6, label="α=0.1 (default)")
    ax.set_xscale("log")
    ax.set_xlabel("CVaR quantile α")
    ax.set_ylabel("Std approximation ratio")
    ax.set_title("Exp 3: AR variance vs CVaR α", pad=4)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.set_xticks(ALPHA_VALUES)
    ax.set_xticklabels([str(a) for a in ALPHA_VALUES], rotation=30)
    ax.legend(fontsize=7)

    save_figure(fig, "exp3_std_vs_alpha")
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating Exp 3 figures...")
    plot_ar_vs_alpha()
    plot_std_vs_alpha()
    print("Done. Figures saved to results/figures/")