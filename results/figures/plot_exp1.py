"""
plot_exp1.py
============
Generates paper-ready figures for Experiment 1: Optimizer comparison.

Figures produced:
    exp1_ar_boxplot.pdf        — box plot: AR distribution per optimizer
                                  panels: statevector | iqm_noise
    exp1_ar_bar.pdf            — bar chart: mean AR ± std per optimizer
    exp1_convergence.pdf       — convergence curves: AR vs iteration
                                  lines: each optimizer, iqm_noise only

Usage
-----
After running exp1:
    python results/figures/plot_exp1.py --backend iqm_noise
    python results/figures/plot_exp1.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

from results.figures.plot_utils import (
    setup_style, COLORS, HATCHES, BACKEND_LABELS, OPTIMIZER_ORDER,
    single_col, double_col,
    load_experiment, load_iters,
    save_figure, add_panel_label, ar_yaxis, box_plot, error_bar_plot,
)

EXP_NAME = "exp1_optimizer_comparison"


# ── Figure 1: Box plot — AR distribution per optimizer ───────────────────────

def plot_ar_boxplot(backends: list[str]) -> None:
    """
    Box plot: one panel per backend, one box per optimizer.
    Shows full AR distribution across 20 runs.
    """
    setup_style()
    n_panels = len(backends)
    fig, axes = plt.subplots(
        1, n_panels,
        figsize=double_col(height=3.0),
        sharey=True,
    )
    if n_panels == 1:
        axes = [axes]

    panel_labels = ["(a)", "(b)", "(c)"]

    for ax, backend, plabel in zip(axes, backends, panel_labels):
        try:
            df = load_experiment(EXP_NAME, backend=backend)
        except FileNotFoundError:
            ax.set_title(f"{BACKEND_LABELS.get(backend, backend)}\n(no data)")
            continue

        # Collect AR values per optimizer in canonical order
        present_opts = [o for o in OPTIMIZER_ORDER if o in df["optimizer"].values]
        data   = {o: df[df["optimizer"] == o]["approximation_ratio"].values
                  for o in present_opts}
        colors = {o: COLORS.get(o, "#888888") for o in present_opts}

        box_plot(ax, data, colors=colors)
        ar_yaxis(ax, y_min=0.6)
        ax.set_title(BACKEND_LABELS.get(backend, backend), pad=4)
        ax.set_xlabel("Optimizer")
        add_panel_label(ax, plabel)

        if ax == axes[0]:
            ax.set_ylabel("Approximation ratio")

    fig.tight_layout(w_pad=0.4)
    save_figure(fig, "exp1_ar_boxplot")
    plt.close(fig)


# ── Figure 2: Bar chart — Mean AR ± std per optimizer ────────────────────────

def plot_ar_bar(backends: list[str]) -> None:
    """
    Grouped bar chart: mean AR ± std for each optimizer across backends.
    """
    setup_style()
    n_opts    = len(OPTIMIZER_ORDER)
    n_back    = len(backends)
    x         = np.arange(n_opts)
    bar_width = 0.7 / max(n_back, 1)

    fig, ax = plt.subplots(figsize=double_col(height=3.0))

    for b_idx, backend in enumerate(backends):
        try:
            df = load_experiment(EXP_NAME, backend=backend)
        except FileNotFoundError:
            continue

        means, stds = [], []
        for opt in OPTIMIZER_ORDER:
            sub = df[df["optimizer"] == opt]["approximation_ratio"]
            means.append(sub.mean() if len(sub) > 0 else 0.0)
            stds.append(sub.std()  if len(sub) > 0 else 0.0)

        offset = (b_idx - (n_back - 1) / 2) * bar_width
        bars   = ax.bar(
            x + offset, means, bar_width,
            label   = BACKEND_LABELS.get(backend, backend),
            color   = COLORS.get(backend, "#888888"),
            alpha   = 0.85,
            yerr    = stds,
            capsize = 3,
            error_kw = {"linewidth": 0.8, "ecolor": "black"},
        )
        for bar, opt in zip(bars, OPTIMIZER_ORDER):
            bar.set_hatch(HATCHES.get(opt, ""))

    ar_yaxis(ax, y_min=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(OPTIMIZER_ORDER, rotation=30, ha="right")
    ax.set_xlabel("Optimizer")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_title("Exp 1: Mean approximation ratio by optimizer", pad=4)

    save_figure(fig, "exp1_ar_bar")
    plt.close(fig)


# ── Figure 3: Convergence curves — iqm_noise only ────────────────────────────

def plot_convergence(backend: str = "iqm_noise") -> None:
    """
    Convergence curves: mean AR vs iteration for each optimizer.
    Shows how quickly each optimizer approaches the optimal.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=single_col(height=2.8))

    for opt in OPTIMIZER_ORDER:
        try:
            iters_df = load_iters(EXP_NAME, backend=backend, key_value=opt)
        except Exception:
            continue
        if iters_df.empty:
            continue

        # For each iteration index, compute mean AR across runs
        # Using best_profit_so_far (objective) as proxy for AR
        # (milp_optimal is constant — read from meta or from runs df)
        try:
            runs_df     = load_experiment(EXP_NAME, backend=backend, key_value=opt)
            milp_opt    = runs_df["milp_optimal"].iloc[0]
        except Exception:
            continue

        # Group by iteration, compute mean AR
        iters_df["ar_proxy"] = (iters_df["objective"] / milp_opt).clip(0, 1)
        grouped = iters_df.groupby("iteration")["ar_proxy"]
        mean_ar = grouped.mean()
        std_ar  = grouped.std().fillna(0)
        iters   = mean_ar.index.values

        ax.plot(iters, mean_ar.values,
                color=COLORS.get(opt, "#888888"), label=opt,
                linewidth=1.2)
        ax.fill_between(iters,
                        (mean_ar - std_ar).clip(0, 1),
                        (mean_ar + std_ar).clip(0, 1),
                        color=COLORS.get(opt, "#888888"), alpha=0.1)

    ax.axhline(1.0, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_xlabel("Optimizer iteration")
    ax.set_ylabel("Approximation ratio (proxy)")
    ax.set_title(f"Exp 1: Convergence — {BACKEND_LABELS.get(backend, backend)}")
    ax.legend(loc="lower right", ncol=2, fontsize=7)
    ax.set_ylim(0.4, 1.05)

    save_figure(fig, "exp1_convergence")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Exp 1 figures for CAP-QAOA paper."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backend", choices=["statevector", "iqm_noise"],
                       help="Backend to plot results for.")
    group.add_argument("--all", action="store_true",
                       help="Plot results from all available backends.")
    args = parser.parse_args()

    if args.all:
        backends = ["statevector", "iqm_noise"]
    else:
        backends = [args.backend]

    print(f"Generating Exp 1 figures for backends: {backends}")
    print(f"Output: results/figures/")

    plot_ar_boxplot(backends)
    plot_ar_bar(backends)

    # Convergence: iqm_noise only (primary result)
    if "iqm_noise" in backends:
        plot_convergence(backend="iqm_noise")

    print("\nDone. Figures saved as PDF to results/figures/")
