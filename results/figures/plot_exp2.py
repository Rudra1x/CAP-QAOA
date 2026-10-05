"""
plot_exp2.py
============
Generates paper-ready figures for Experiment 2: Warm-start comparison.

Figures produced:
    exp2_ar_bar.pdf         — grouped bar: mean AR ± std per warm-start,
                               two groups (statevector | iqm_noise)
    exp2_convergence.pdf    — convergence curves: mean AR vs iteration
                               three lines (none | milp | gw) on iqm_noise
    exp2_iters_to_opt.pdf   — bar: mean iterations to reach AR ≥ 0.95
                               per warm-start strategy

Usage
-----
    python results/figures/plot_exp2.py --backend iqm_noise
    python results/figures/plot_exp2.py --all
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
    load_experiment, load_iters,
    save_figure, add_panel_label, ar_yaxis,
)

EXP_NAME    = "exp2_warmstart_comparison"
WARM_STARTS = ["none", "milp", "gw"]

WARMSTART_LABELS = {
    "none": "Random",
    "milp": "MILP",
    "gw":   "GW (SDP)",
}

WARMSTART_COLORS = {
    "none": COLORS["none"],
    "milp": COLORS["milp"],
    "gw":   COLORS["gw"],
}


# ── Figure 1: Grouped bar — mean AR per warm-start × backend ─────────────────

def plot_ar_bar(backends: list[str]) -> None:
    setup_style()
    n_ws   = len(WARM_STARTS)
    n_back = len(backends)
    x      = np.arange(n_ws)
    width  = 0.7 / max(n_back, 1)

    fig, ax = plt.subplots(figsize=single_col(height=2.8))

    for b_idx, backend in enumerate(backends):
        try:
            df = load_experiment(EXP_NAME, backend=backend)
        except FileNotFoundError:
            continue

        means, stds = [], []
        for ws in WARM_STARTS:
            sub = df[df["warm_start"] == ws]["approximation_ratio"]
            means.append(sub.mean() if len(sub) > 0 else 0.0)
            stds.append(sub.std()   if len(sub) > 0 else 0.0)

        offset = (b_idx - (n_back - 1) / 2) * width
        ax.bar(
            x + offset, means, width,
            label    = BACKEND_LABELS.get(backend, backend),
            color    = COLORS.get(backend, "#888888"),
            alpha    = 0.85,
            yerr     = stds,
            capsize  = 3,
            error_kw = {"linewidth": 0.8, "ecolor": "black"},
        )

    ar_yaxis(ax, y_min=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([WARMSTART_LABELS[w] for w in WARM_STARTS])
    ax.set_xlabel("Warm-start strategy")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("Exp 2: Mean approximation ratio by warm-start", pad=4)

    save_figure(fig, "exp2_ar_bar")
    plt.close(fig)


# ── Figure 2: Convergence curves — iqm_noise ─────────────────────────────────

def plot_convergence(backend: str = "iqm_noise") -> None:
    setup_style()
    fig, ax = plt.subplots(figsize=single_col(height=2.8))

    try:
        runs_df  = load_experiment(EXP_NAME, backend=backend)
        milp_opt = runs_df["milp_optimal"].iloc[0]
    except (FileNotFoundError, IndexError):
        print(f"  No data for {EXP_NAME}/{backend}")
        return

    for ws in WARM_STARTS:
        try:
            iters_df = load_iters(EXP_NAME, backend=backend, key_value=ws)
        except Exception:
            continue
        if iters_df.empty:
            continue

        iters_df["ar_proxy"] = (iters_df["objective"] / milp_opt).clip(0, 1)
        grouped = iters_df.groupby("iteration")["ar_proxy"]
        mean_ar = grouped.mean()
        std_ar  = grouped.std().fillna(0)

        ax.plot(
            mean_ar.index.values, mean_ar.values,
            color = WARMSTART_COLORS.get(ws, "#888888"),
            label = WARMSTART_LABELS.get(ws, ws),
            linewidth = 1.4,
        )
        ax.fill_between(
            mean_ar.index.values,
            (mean_ar - std_ar).clip(0, 1),
            (mean_ar + std_ar).clip(0, 1),
            color = WARMSTART_COLORS.get(ws, "#888888"),
            alpha = 0.12,
        )

    ax.axhline(1.0, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_xlabel("Optimizer iteration")
    ax.set_ylabel("Approximation ratio")
    ax.set_title(
        f"Exp 2: Convergence — {BACKEND_LABELS.get(backend, backend)}", pad=4
    )
    ax.legend(loc="lower right", fontsize=7)
    ax.set_ylim(0.5, 1.05)

    save_figure(fig, "exp2_convergence")
    plt.close(fig)


# ── Figure 3: Iterations to reach AR ≥ 0.95 ──────────────────────────────────

def plot_iters_to_target(
    backend:   str   = "iqm_noise",
    target_ar: float = 0.95,
) -> None:
    """
    For each warm-start strategy, compute the mean iteration number at which
    the run first achieves AR ≥ target_ar. Shows how fast each strategy
    converges to near-optimal.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=single_col(height=2.5))

    try:
        runs_df  = load_experiment(EXP_NAME, backend=backend)
        milp_opt = runs_df["milp_optimal"].iloc[0]
    except (FileNotFoundError, IndexError):
        print(f"  No data for {EXP_NAME}/{backend}")
        return

    means, stds, labels = [], [], []

    for ws in WARM_STARTS:
        ws_runs = runs_df[runs_df["warm_start"] == ws]
        try:
            iters_df = load_iters(EXP_NAME, backend=backend, key_value=ws)
        except Exception:
            continue
        if iters_df.empty:
            continue

        iters_df["ar_proxy"] = (iters_df["objective"] / milp_opt).clip(0, 1)

        # Per run: find first iteration where AR ≥ target_ar
        first_reach = []
        for run_id in iters_df["run_id"].unique():
            run_log = iters_df[iters_df["run_id"] == run_id].sort_values("iteration")
            reached = run_log[run_log["ar_proxy"] >= target_ar]
            if len(reached) > 0:
                first_reach.append(reached["iteration"].iloc[0])
            else:
                # Never reached — use max iterations as penalty
                first_reach.append(run_log["iteration"].max())

        means.append(float(np.mean(first_reach)))
        stds.append(float(np.std(first_reach)))
        labels.append(WARMSTART_LABELS.get(ws, ws))

    x = np.arange(len(labels))
    colors = [WARMSTART_COLORS.get(ws, "#888888") for ws in WARM_STARTS[:len(labels)]]

    ax.bar(x, means, color=colors, alpha=0.85,
           yerr=stds, capsize=3,
           error_kw={"linewidth": 0.8, "ecolor": "black"})
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(f"Iterations to AR ≥ {target_ar}")
    ax.set_xlabel("Warm-start strategy")
    ax.set_title(
        f"Exp 2: Convergence speed — {BACKEND_LABELS.get(backend, backend)}", pad=4
    )

    save_figure(fig, "exp2_iters_to_target")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Exp 2 figures for CAP-QAOA paper."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backend", choices=["statevector", "iqm_noise"])
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()

    backends = ["statevector", "iqm_noise"] if args.all else [args.backend]

    print(f"Generating Exp 2 figures for backends: {backends}")
    print(f"Output: results/figures/")

    plot_ar_bar(backends)

    primary = "iqm_noise" if "iqm_noise" in backends else backends[0]
    plot_convergence(backend=primary)
    plot_iters_to_target(backend=primary)

    print("\nDone. Figures saved to results/figures/")