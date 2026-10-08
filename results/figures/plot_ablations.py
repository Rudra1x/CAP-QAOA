"""
plot_ablations.py
=================
Generates paper-ready figures for Ablation 1 and Ablation 2.

Ablation 1 figures:
    ablation1_cvar_bar.pdf      — grouped bar: AR by α × backend
                                   clearly shows α=1.0 degrading on iqm_noise

Ablation 2 figures:
    ablation2_mixer_bar.pdf     — grouped bar: AR and n_repaired by mixer × backend
                                   clearly shows XY mixer reducing infeasible shots

Usage
-----
    python results/figures/plot_ablations.py --ablation 1
    python results/figures/plot_ablations.py --ablation 2
    python results/figures/plot_ablations.py --all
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
    setup_style, COLORS, BACKEND_LABELS,
    single_col, double_col,
    load_experiment,
    save_figure, ar_yaxis,
)

BACKENDS = ["statevector", "iqm_noise"]


# ── Ablation 1: CVaR vs standard QAOA ────────────────────────────────────────

def plot_ablation1() -> None:
    setup_style()

    fig, axes = plt.subplots(1, 2, figsize=double_col(height=2.8), sharey=True)
    panel_labels = ["(a) AR", "(b) n_repaired (iqm_noise only)"]

    # Panel (a): grouped bar — AR by alpha and backend
    ax = axes[0]
    alpha_labels = ["CVaR\n(α=0.1)", "Standard\nQAOA (α=1.0)"]
    x      = np.arange(2)
    width  = 0.35

    for b_idx, backend in enumerate(BACKENDS):
        try:
            df = load_experiment("ablation1_no_cvar", backend=backend)
        except FileNotFoundError:
            continue

        means, stds = [], []
        for alpha in [0.1, 1.0]:
            sub = df[df["cvar_alpha"] == alpha]["approximation_ratio"]
            means.append(sub.mean() if len(sub) > 0 else 0.0)
            stds.append(sub.std()   if len(sub) > 0 else 0.0)

        offset = (b_idx - 0.5) * width
        ax.bar(x + offset, means, width,
               label    = BACKEND_LABELS.get(backend, backend),
               color    = COLORS.get(backend, "#888888"),
               alpha    = 0.85,
               yerr     = stds,
               capsize  = 3,
               error_kw = {"linewidth": 0.8, "ecolor": "black"})

    ar_yaxis(ax, y_min=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(alpha_labels)
    ax.set_xlabel("CVaR setting")
    ax.legend(loc="lower left", fontsize=7)
    ax.set_title("Ablation 1: CVaR vs Standard QAOA", pad=4)
    ax.text(-0.18, 1.05, "(a)", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top")

    # Panel (b): n_repaired on iqm_noise only
    ax2 = axes[1]
    try:
        df_noise = load_experiment("ablation1_no_cvar", backend="iqm_noise")
        reps, labels_b = [], []
        for alpha, lbl in [(0.1, "CVaR\n(α=0.1)"), (1.0, "Standard\n(α=1.0)")]:
            sub = df_noise[df_noise["cvar_alpha"] == alpha]["n_repaired"]
            reps.append(sub.mean() if len(sub) > 0 else 0.0)
            labels_b.append(lbl)

        x2     = np.arange(len(reps))
        colors = [COLORS["iqm_noise"]] * len(reps)
        ax2.bar(x2, reps, color=colors, alpha=0.85)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(labels_b)
        ax2.set_ylabel("Mean n_repaired (per 256 shots)")
        ax2.set_xlabel("CVaR setting")
        ax2.set_title("Infeasible shots — IQM noise model", pad=4)
        ax2.yaxis.set_label_position("right")
        ax2.yaxis.tick_right()
    except FileNotFoundError:
        ax2.text(0.5, 0.5, "No iqm_noise data", transform=ax2.transAxes,
                 ha="center", va="center")

    ax2.text(-0.12, 1.05, "(b)", transform=ax2.transAxes,
             fontsize=9, fontweight="bold", va="top")

    fig.tight_layout(w_pad=0.5)
    save_figure(fig, "ablation1_cvar_bar")
    plt.close(fig)


# ── Ablation 2: X mixer vs XY mixer ──────────────────────────────────────────

def _load_ablation2(backend: str) -> pd.DataFrame:
    """Load ablation2 results from CSV in results/ablation2_no_xy_mixer/backend/."""
    abl_dir = Path(_ROOT) / "results" / "ablation2_no_xy_mixer" / backend
    if not abl_dir.exists():
        raise FileNotFoundError(f"No ablation2 data for backend={backend}")
    csvs = list(abl_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSVs in {abl_dir}")
    return pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)


def plot_ablation2() -> None:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=double_col(height=2.8))

    mixer_labels  = {"xy": "XY mixer\n(ours)", "x": "X mixer\n(standard)"}
    mixer_colors  = {"xy": COLORS["statevector"], "x": COLORS["iqm_noise"]}

    for panel_idx, (ax, metric, ylabel, title) in enumerate(zip(
        axes,
        ["approximation_ratio", "n_repaired"],
        ["Approximation ratio",  "Mean n_repaired"],
        ["Ablation 2: AR by mixer", "Infeasible shots by mixer"],
    )):
        x     = np.arange(2)
        width = 0.35

        for b_idx, backend in enumerate(BACKENDS):
            try:
                df = _load_ablation2(backend)
            except FileNotFoundError:
                continue

            means, stds = [], []
            for mixer in ["xy", "x"]:
                sub = df[df["mixer"] == mixer][metric]
                means.append(sub.mean() if len(sub) > 0 else 0.0)
                stds.append(sub.std()   if len(sub) > 0 else 0.0)

            offset = (b_idx - 0.5) * width
            ax.bar(x + offset, means, width,
                   label    = BACKEND_LABELS.get(backend, backend),
                   color    = COLORS.get(backend, "#888888"),
                   alpha    = 0.85,
                   yerr     = stds,
                   capsize  = 3,
                   error_kw = {"linewidth": 0.8, "ecolor": "black"})

        ax.set_xticks(x)
        ax.set_xticklabels([mixer_labels["xy"], mixer_labels["x"]])
        ax.set_xlabel("Mixer type")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=4)

        if metric == "approximation_ratio":
            ar_yaxis(ax, y_min=0.6)
            ax.legend(loc="lower right", fontsize=7)

        label_char = "(a)" if panel_idx == 0 else "(b)"
        ax.text(-0.18, 1.05, label_char, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top")

    fig.tight_layout(w_pad=0.5)
    save_figure(fig, "ablation2_mixer_bar")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ablation", choices=["1", "2"],
                       help="Which ablation to plot.")
    group.add_argument("--all", action="store_true",
                       help="Plot both ablations.")
    args = parser.parse_args()

    ablations = ["1", "2"] if args.all else [args.ablation]

    for abl in ablations:
        print(f"Generating Ablation {abl} figures...")
        if abl == "1":
            plot_ablation1()
        else:
            plot_ablation2()

    print("Done. Figures saved to results/figures/")