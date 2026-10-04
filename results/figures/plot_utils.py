"""
plot_utils.py
=============
Shared plotting utilities for CAP-QAOA paper figures.

IEEE conference format:
    Single column: 3.5 × 2.5 inches
    Double column: 7.16 × 4.5 inches
    Font: 9pt (matches IEEE body text)
    Format: PDF (vector — no DPI issues for submission)
    Color: accessible palette, also distinguishable in grayscale

Usage
-----
from results.figures.plot_utils import (
    setup_style, COLORS, HATCHES, BACKEND_LABELS, OPTIMIZER_ORDER,
    load_experiment, load_index,
    single_col, double_col, save_figure,
)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

RESULTS_ROOT = str(_ROOT / "results")

# ── Figure sizes (inches) — IEEE column widths ────────────────────────────────

def single_col(height: float = 2.5) -> tuple[float, float]:
    """Single-column figure: 3.5 × height inches."""
    return (3.5, height)


def double_col(height: float = 3.5) -> tuple[float, float]:
    """Double-column figure: 7.16 × height inches."""
    return (7.16, height)


# ── Color palette ─────────────────────────────────────────────────────────────
# Accessible (colorblind-friendly) and distinguishable in grayscale with hatches.

COLORS = {
    # Optimizers
    "SPSA":       "#1a6faf",   # deep blue
    "COBYLA":     "#e07b39",   # orange
    "ADAM":       "#2a9d40",   # green
    "AMSGrad":    "#c0392b",   # red
    "Powell":     "#7d3c98",   # purple
    "LBFGS":      "#7f5a34",   # brown
    "NelderMead": "#c0a020",   # dark gold
    # Warm-start strategies
    "none":       "#aaaaaa",   # grey
    "milp":       "#1a6faf",   # blue
    "gw":         "#2a9d40",   # green
    "qsim":       "#e07b39",   # orange
    "milp_qsim":  "#7d3c98",   # purple
    # Backends
    "statevector": "#2a9d40",  # green (noiseless)
    "iqm_noise":   "#e07b39",  # orange (noise model)
    "iqm_garnet":  "#c0392b",  # red (hardware)
    "iqm_emerald": "#7d3c98",  # purple (hardware)
    # General
    "ideal":       "#2a9d40",
    "noise_model": "#e07b39",
    "hardware":    "#c0392b",
}

# Hatching for grayscale / print accessibility
HATCHES = {
    "SPSA":       "",
    "COBYLA":     "///",
    "ADAM":       "...",
    "AMSGrad":    "xxx",
    "Powell":     "\\\\\\",
    "LBFGS":      "ooo",
    "NelderMead": "+++",
    "none":       "",
    "milp":       "///",
    "gw":         "...",
    "qsim":       "xxx",
    "milp_qsim":  "\\\\\\",
}

# Standard display labels for backends
BACKEND_LABELS = {
    "statevector": "Ideal (noiseless)",
    "iqm_noise":   "IQM Garnet noise model",
    "iqm_garnet":  "IQM Garnet hardware",
    "iqm_emerald": "IQM Emerald hardware",
    "ibm_noise":   "IBM noise model",
    "ibm_hw":      "IBM hardware",
}

# Canonical optimizer ordering for all Exp 1 plots (best to worst expected)
OPTIMIZER_ORDER = ["SPSA", "ADAM", "AMSGrad", "Powell", "LBFGS",
                   "COBYLA", "NelderMead"]

# Canonical warm-start ordering for Exp 2
WARMSTART_ORDER = ["milp_qsim", "milp", "gw", "qsim", "none"]


# ── Style setup ───────────────────────────────────────────────────────────────

def setup_style() -> None:
    """
    Apply IEEE-appropriate matplotlib style.

    Call once at the top of every plot script before creating any figures.
    """
    mpl.rcParams.update({
        # Font
        "font.family":        "serif",
        "font.serif":         ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size":          9,
        "axes.titlesize":     9,
        "axes.labelsize":     9,
        "xtick.labelsize":    8,
        "ytick.labelsize":    8,
        "legend.fontsize":    8,
        "legend.title_fontsize": 8,
        # Lines
        "lines.linewidth":    1.2,
        "axes.linewidth":     0.8,
        "patch.linewidth":    0.6,
        # Grid
        "axes.grid":          True,
        "grid.linestyle":     "--",
        "grid.linewidth":     0.4,
        "grid.alpha":         0.5,
        # Ticks
        "xtick.direction":    "in",
        "ytick.direction":    "in",
        "xtick.major.size":   3,
        "ytick.major.size":   3,
        # Figure
        "figure.dpi":         150,
        "savefig.dpi":        300,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.02,
        # Other
        "legend.framealpha":  0.85,
        "legend.edgecolor":   "0.8",
    })


# ── Save figure ───────────────────────────────────────────────────────────────

def save_figure(
    fig,
    name:         str,
    results_root: str = RESULTS_ROOT,
    formats:      list[str] = None,
) -> list[str]:
    """
    Save figure to results/figures/ as PDF (and optionally PNG).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    name : str
        Filename without extension. E.g. 'exp1_optimizer_comparison'.
    results_root : str
    formats : list[str], optional
        Default ['pdf']. Add 'png' for quick preview.

    Returns
    -------
    list[str] — saved file paths.
    """
    if formats is None:
        formats = ["pdf"]

    fig_dir = Path(results_root) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for fmt in formats:
        fpath = fig_dir / f"{name}.{fmt}"
        fig.savefig(str(fpath), format=fmt)
        saved.append(str(fpath))
        print(f"  Saved: {fpath}")

    return saved


# ── Data loading ──────────────────────────────────────────────────────────────

def load_experiment(
    exp_name:     str,
    backend:      Optional[str] = None,
    key_value:    Optional[str] = None,
    results_root: str           = RESULTS_ROOT,
) -> pd.DataFrame:
    """Load all matching run CSVs and return as one DataFrame."""
    from src.experiment_runner import load_experiment as _load
    return _load(exp_name, backend, key_value, results_root)


def load_index(results_root: str = RESULTS_ROOT) -> list[dict]:
    """Load master results index."""
    path = Path(results_root) / "index.json"
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def load_iters(
    exp_name:     str,
    backend:      str,
    key_value:    str,
    results_root: str = RESULTS_ROOT,
) -> pd.DataFrame:
    """Load iteration-level log for one run set."""
    index = load_index(results_root)
    entries = [
        e for e in index
        if e["experiment"] == exp_name
        and e["backend"]   == backend
        and e["key_value"] == key_value
    ]
    if not entries:
        return pd.DataFrame()
    iters_path = Path(results_root) / entries[-1]["iters_file"]
    return pd.read_csv(iters_path) if iters_path.exists() else pd.DataFrame()


# ── Common plot elements ──────────────────────────────────────────────────────

def add_panel_label(ax, label: str, x: float = -0.18, y: float = 1.05) -> None:
    """Add bold panel label e.g. '(a)' to an axes — IEEE multi-panel style."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top")


def ar_yaxis(ax, y_min: float = 0.5) -> None:
    """Standard y-axis for approximation ratio plots."""
    ax.set_ylabel("Approximation ratio")
    ax.set_ylim(y_min, 1.02)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--",
               alpha=0.6, label="Optimal (AR=1.0)")


def error_bar_plot(
    ax,
    labels:  list[str],
    means:   np.ndarray,
    stds:    np.ndarray,
    color_key: str = None,
    color_map: dict = None,
    width:   float = 0.6,
    **kwargs,
) -> None:
    """
    Horizontal grouped bar chart with error bars — standard for Exp 1, 2, 7.

    Parameters
    ----------
    ax       : matplotlib Axes
    labels   : category labels (e.g. optimizer names)
    means    : mean AR per category
    stds     : std AR per category
    color_key: key into COLORS dict (same color for all bars)
    color_map: {label: color} dict (different color per bar)
    width    : bar width
    """
    x      = np.arange(len(labels))
    colors = []
    for lbl in labels:
        if color_map is not None:
            colors.append(color_map.get(lbl, "#888888"))
        elif color_key is not None:
            colors.append(COLORS.get(color_key, "#888888"))
        else:
            colors.append(COLORS.get(lbl, "#888888"))

    bars = ax.bar(x, means, width, color=colors,
                  yerr=stds, capsize=3, ecolor="black",
                  error_kw={"linewidth": 0.8},
                  **kwargs)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    return bars


def line_with_band(
    ax,
    x:     np.ndarray,
    means: np.ndarray,
    stds:  np.ndarray,
    label: str,
    color: str,
    **kwargs,
) -> None:
    """Line plot with ±1 std shaded band — standard for Exp 3, 5."""
    ax.plot(x, means, color=color, label=label, **kwargs)
    ax.fill_between(x, means - stds, means + stds,
                    color=color, alpha=0.15)


def box_plot(
    ax,
    data:   dict[str, list[float]],
    colors: dict[str, str] = None,
    **kwargs,
) -> None:
    """
    Box plot from dict of {label: [values]}.
    Used for Exp 1 detailed distribution view.
    """
    labels = list(data.keys())
    values = [data[k] for k in labels]
    bp     = ax.boxplot(values, patch_artist=True,
                        widths=0.5, **kwargs)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=30, ha="right")

    if colors:
        for patch, lbl in zip(bp["boxes"], labels):
            patch.set_facecolor(colors.get(lbl, "#cccccc"))
            patch.set_alpha(0.7)
    for element in ["whiskers", "caps", "medians"]:
        for line in bp[element]:
            line.set_color("black")
            line.set_linewidth(0.8)
    ax.set_xticklabels(labels, rotation=30, ha="right")
