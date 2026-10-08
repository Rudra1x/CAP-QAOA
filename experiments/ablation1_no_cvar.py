"""
ablation1_no_cvar.py
====================
Ablation 1: Remove CVaR — compare α=1.0 (standard QAOA) vs α=0.1 (CVaR).

Research question:
    Does CVaR actually help? If we use standard QAOA expectation value
    (α=1.0) instead of CVaR, does AR degrade under hardware noise?

Configuration (fixed):
    instance:   n=5, m=4, contention=0.7, seed=1
    optimizer:  SPSA
    warm_start: none
    p:          1
    n_shots:    256
    max_iter:   150

Variable:
    cvar_alpha ∈ {0.1 (CVaR), 1.0 (standard QAOA)}

Backends: statevector + iqm_noise

Expected findings:
    statevector: both achieve AR=1.0 (no noise to filter)
    iqm_noise:   α=1.0 degrades (noisy shots corrupt gradient signal)
                 α=0.1 maintains AR=1.0 (CVaR filters corrupted shots)

This is the direct evidence that CVaR earns its place in the stack.

Runs: 2 × 2 × 20 = 80 total (~1 hour)

Usage
-----
    python experiments/ablation1_no_cvar.py --backend statevector
    python experiments/ablation1_no_cvar.py --backend iqm_noise
    python experiments/ablation1_no_cvar.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.experiment_runner      import run_experiment_grid

# ── Configuration ─────────────────────────────────────────────────────────────

EXP_NAME      = "ablation1_no_cvar"
INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
ALPHA_VALUES  = [0.1, 1.0]    # 0.1=CVaR, 1.0=standard QAOA
N_RUNS        = 20

CONFIGS = {
    "statevector": {
        "optimizer":      "SPSA",
        "warm_start":     "none",
        "p":              1,
        "n_shots":        256,
        "max_iterations": 150,
    },
    "iqm_noise": {
        "optimizer":      "SPSA",
        "warm_start":     "none",
        "p":              1,
        "n_shots":        256,
        "max_iterations": 150,
    },
}


def run_backend(backend: str, verbose: bool = True) -> None:
    instance = load_instance(INSTANCE_PATH)
    config   = {**CONFIGS[backend], "backend": backend}

    print(f"\n{'='*60}")
    print(f"Ablation 1 — CVaR removed")
    print(f"Backend:   {backend}")
    print(f"Comparing: α=0.1 (CVaR) vs α=1.0 (standard QAOA)")
    print(f"Runs:      {N_RUNS} per alpha value")
    print(f"{'='*60}")

    df = run_experiment_grid(
        experiment_name = EXP_NAME,
        base_config     = config,
        vary_key        = "cvar_alpha",
        vary_values     = ALPHA_VALUES,
        instance        = instance,
        n_runs          = N_RUNS,
        verbose         = verbose,
    )

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Ablation 1 — {backend} — Summary")
    print(f"{'='*60}")
    print(f"{'Alpha':<10} {'Label':<20} {'Mean AR':>8} "
          f"{'Std AR':>8} {'Best AR':>8}")
    print("-" * 58)

    labels = {0.1: "CVaR (α=0.1)", 1.0: "Standard QAOA (α=1.0)"}
    for alpha in ALPHA_VALUES:
        sub = df[df["cvar_alpha"] == alpha]
        if sub.empty:
            continue
        print(
            f"{alpha:<10} "
            f"{labels[alpha]:<20} "
            f"{sub['approximation_ratio'].mean():>8.4f} "
            f"{sub['approximation_ratio'].std():>8.4f} "
            f"{sub['approximation_ratio'].max():>8.4f}"
        )

    print(f"\nResults: results/{EXP_NAME}/{backend}/")
    print(f"Next: python results/figures/plot_ablation1.py --backend {backend}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backend", choices=["statevector", "iqm_noise"])
    group.add_argument("--all", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.all:
        run_backend("statevector", verbose=not args.quiet)
        run_backend("iqm_noise",   verbose=not args.quiet)
    else:
        run_backend(args.backend, verbose=not args.quiet)