"""
plot_exp7.py
============
Generates paper-ready figures for Experiment 7: Circuit depth.

Figures produced:
    exp7_depth_ar.pdf       — grouped bar: AR by p × backend
                               shows noise gap widening at p=2
    exp7_depth_repaired.pdf — grouped bar: n_repaired by p × backend
                               shows infeasibility grows with depth
    exp7_cvar_p2.pdf        — bar: CVaR vs standard QAOA at p=2, iqm_noise
                               the critical test of whether CVaR matters at depth

Usage
-----
    python results/figures/plot_exp7.py --backend iqm_noise
    python results/figures/plot_exp7.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

from results.figures.plot_utils import (
    setup_style, COLORS, BACKEND_LABELS,
    single_col, double_col,
    load_experiment,
    save_figure, ar_yaxis,
)

EXP_NAME  = "exp7_circuit_depth"
P_VALUES  = [1, 2]
BACKENDS  = ["statevector", "iqm_noise"]


# ── Figure 1: AR by depth and backend ────────────────────────────────────────

def plot_depth_ar(backends: list[str]) -> None:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=double_col(height=2.8), sharey=True)

    for ax, metric, ylabel, title, plabel in zip(
        axes,
        ["approximation_ratio", "n_repaired"],
        ["Approximation ratio", "Mean n_repaired"],
        ["Exp 7: AR by circuit depth", "Infeasible shots by circuit depth"],
        ["(a)", "(b)"],
    ):
        x     = np.arange(len(P_VALUES))
        width = 0.35

        for b_idx, backend in enumerate(backends):
            try:
                df = load_experiment(EXP_NAME, backend=backend)
            except FileNotFoundError:
                continue

            means, stds = [], []
            for p in P_VALUES:
                sub = df[df["p"] == p][metric]
                means.append(sub.mean() if len(sub) > 0 else 0.0)
                stds.append(sub.std()   if len(sub) > 0 else 0.0)

            offset = (b_idx - (len(backends) - 1) / 2) * width
            ax.bar(x + offset, means, width,
                   label    = BACKEND_LABELS.get(backend, backend),
                   color    = COLORS.get(backend, "#888888"),
                   alpha    = 0.85,
                   yerr     = stds,
                   capsize  = 3,
                   error_kw = {"linewidth": 0.8, "ecolor": "black"})

        ax.set_xticks(x)
        ax.set_xticklabels([f"p={p}" for p in P_VALUES])
        ax.set_xlabel("Circuit depth (p)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=4)
        ax.text(-0.18, 1.05, plabel, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top")

        if metric == "approximation_ratio":
            ar_yaxis(ax, y_min=0.7)
            ax.legend(loc="lower left", fontsize=7)

    fig.tight_layout(w_pad=0.5)
    save_figure(fig, "exp7_depth_ar")
    plt.close(fig)


# ── Figure 2: CVaR ablation at p=2 ───────────────────────────────────────────

def plot_cvar_p2() -> None:
    """
    CVaR α=0.1 vs standard QAOA α=1.0 at p=2, iqm_noise.
    This is the test that could not be done at p=1.
    """
    setup_style()

    try:
        df = load_experiment(
            f"{EXP_NAME}_cvar_ablation_p2", backend="iqm_noise"
        )
    except FileNotFoundError:
        print("  No CVaR ablation p=2 data — run exp7 with iqm_noise first.")
        return

    fig, axes = plt.subplots(1, 2, figsize=double_col(height=2.8), sharey=False)

    alpha_labels = ["CVaR\n(α=0.1)", "Standard\n(α=1.0)"]
    x = np.arange(2)

    for ax, metric, ylabel, title, plabel in zip(
        axes,
        ["approximation_ratio", "n_repaired"],
        ["Approximation ratio", "Mean n_repaired"],
        ["CVaR vs Standard QAOA at p=2 — AR",
         "CVaR vs Standard QAOA at p=2 — infeasible shots"],
        ["(a)", "(b)"],
    ):
        means, stds = [], []
        for alpha in [0.1, 1.0]:
            sub = df[df["cvar_alpha"] == alpha][metric]
            means.append(sub.mean() if len(sub) > 0 else 0.0)
            stds.append(sub.std()   if len(sub) > 0 else 0.0)

        colors = [COLORS["iqm_noise"]] * 2
        ax.bar(x, means, color=colors, alpha=0.85,
               yerr=stds, capsize=3,
               error_kw={"linewidth": 0.8, "ecolor": "black"})
        ax.set_xticks(x)
        ax.set_xticklabels(alpha_labels)
        ax.set_xlabel("CVaR setting")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=4)
        ax.text(-0.18, 1.05, plabel, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top")

        if metric == "approximation_ratio":
            ar_yaxis(ax, y_min=0.7)

    fig.tight_layout(w_pad=0.5)
    save_figure(fig, "exp7_cvar_p2")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backend", choices=["statevector", "iqm_noise"])
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()

    backends = ["statevector", "iqm_noise"] if args.all else [args.backend]
    print(f"Generating Exp 7 figures for: {backends}")

    plot_depth_ar(backends)
    if "iqm_noise" in backends:
        plot_cvar_p2()

    print("Done. Figures saved to results/figures/")