"""
plot_exp5.py
============
Generates paper-ready figures for Experiment 5: Problem scaling.

Figures produced:
    exp5_scaling_ar.pdf      — line plot: mean AR vs qubit count
                               two lines per contention (statevector | iqm_noise)
                               this is the headline result figure
    exp5_noise_gap.pdf       — bar chart: AR gap (statevector - iqm_noise)
                               per qubit count and contention value

Usage
-----
    python results/figures/plot_exp5.py --backend iqm_noise
    python results/figures/plot_exp5.py --all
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
    load_index,
    save_figure, ar_yaxis,
)

EXP_NAME    = "exp5_problem_scaling"
QUBIT_SIZES = [12, 20, 28, 52]
LABELS      = {12: "XS\n(12q)", 20: "S\n(20q)",
               28: "M\n(28q)", 52: "L\n(52q)"}
CONTENTIONS = [0.7, 0.9]

CONTENTION_STYLE = {
    0.7: {"linestyle": "-",  "marker": "o"},
    0.9: {"linestyle": "--", "marker": "s"},
}


def _load_scaling_data(backend: str) -> dict:
    """
    Load all Exp 5 results for a given backend.
    Returns {(qubits, contention): (mean_ar, std_ar)}.
    """
    import pandas as pd

    index   = load_index()
    results = {}

    for qubits in QUBIT_SIZES:
        for contention in CONTENTIONS:
            c_str    = str(contention).replace(".", "")
            n_items  = qubits // 4
            exp_key  = f"{EXP_NAME}_n{n_items}_c{c_str}"

            entries = [
                e for e in index
                if e["experiment"] == exp_key
                and e["backend"] == backend
            ]
            if not entries:
                continue

            dfs = []
            for entry in entries:
                csv_path = Path(_ROOT) / "results" / entry["runs_file"]
                if csv_path.exists():
                    dfs.append(pd.read_csv(csv_path))

            if not dfs:
                continue

            df   = pd.concat(dfs, ignore_index=True)
            mean = df["approximation_ratio"].mean()
            std  = df["approximation_ratio"].std()
            results[(qubits, contention)] = (mean, std)

    return results


# ── Figure 1: AR vs qubit count ───────────────────────────────────────────────

def plot_scaling_ar(backends: list[str]) -> None:
    setup_style()
    fig, axes = plt.subplots(
        1, len(CONTENTIONS),
        figsize=double_col(height=3.0),
        sharey=True,
    )

    panel_labels = ["(a)", "(b)"]

    for ax, contention, plabel in zip(axes, CONTENTIONS, panel_labels):
        for backend in backends:
            data = _load_scaling_data(backend)
            xs, means, stds = [], [], []

            for qubits in QUBIT_SIZES:
                key = (qubits, contention)
                if key in data:
                    xs.append(qubits)
                    means.append(data[key][0])
                    stds.append(data[key][1])

            if not xs:
                continue

            xs    = np.array(xs)
            means = np.array(means)
            stds  = np.array(stds)
            color = COLORS.get(backend, "#888888")

            ax.plot(xs, means,
                    color=color,
                    label=BACKEND_LABELS.get(backend, backend),
                    linewidth=1.4,
                    **CONTENTION_STYLE.get(contention, {}))
            ax.fill_between(xs, (means - stds).clip(0, 1),
                            (means + stds).clip(0, 1),
                            color=color, alpha=0.12)

        ar_yaxis(ax, y_min=0.5)
        ax.set_xticks(QUBIT_SIZES)
        ax.set_xticklabels([LABELS[q] for q in QUBIT_SIZES], fontsize=7)
        ax.set_xlabel("Problem size (qubits)")
        ax.set_title(f"Contention = {contention}", pad=4)

        if ax == axes[0]:
            ax.set_ylabel("Approximation ratio")
            ax.legend(loc="lower left", fontsize=7)

        ax.text(-0.18, 1.05, plabel, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top")

    fig.suptitle("Exp 5: AR vs problem size", y=1.01, fontsize=9)
    fig.tight_layout(w_pad=0.4)
    save_figure(fig, "exp5_scaling_ar")
    plt.close(fig)


# ── Figure 2: Noise gap (statevector AR - iqm_noise AR) ──────────────────────

def plot_noise_gap() -> None:
    setup_style()

    sv_data   = _load_scaling_data("statevector")
    noise_data = _load_scaling_data("iqm_noise")

    if not sv_data or not noise_data:
        print("  Need both statevector and iqm_noise data for gap plot.")
        return

    fig, ax = plt.subplots(figsize=single_col(height=2.8))

    x      = np.arange(len(QUBIT_SIZES))
    width  = 0.35

    for c_idx, contention in enumerate(CONTENTIONS):
        gaps = []
        for qubits in QUBIT_SIZES:
            key = (qubits, contention)
            sv_ar    = sv_data.get(key,    (1.0, 0))[0]
            noise_ar = noise_data.get(key, (0.0, 0))[0]
            gaps.append(sv_ar - noise_ar)

        offset = (c_idx - 0.5) * width
        color  = COLORS["statevector"] if c_idx == 0 else COLORS["iqm_noise"]
        ax.bar(x + offset, gaps, width,
               label=f"c={contention}",
               color=color, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[q] for q in QUBIT_SIZES], fontsize=7)
    ax.set_xlabel("Problem size (qubits)")
    ax.set_ylabel("AR gap (noiseless − noise model)")
    ax.set_title("Exp 5: Noise-induced AR degradation", pad=4)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.legend(fontsize=7)

    save_figure(fig, "exp5_noise_gap")
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Exp 5 figures for CAP-QAOA paper."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backend", choices=["statevector", "iqm_noise"])
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()

    backends = ["statevector", "iqm_noise"] if args.all else [args.backend]
    print(f"Generating Exp 5 figures for backends: {backends}")

    plot_scaling_ar(backends)
    if len(backends) == 2:
        plot_noise_gap()

    print("Done. Figures saved to results/figures/")