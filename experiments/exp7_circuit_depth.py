"""
exp7_circuit_depth.py
=====================
Experiment 7: Circuit depth — p=1 vs p=2.

Two comparisons:

PRIMARY — p=1 vs p=2 (depth effect):
    Does deeper QAOA improve AR under noise or does extra circuit depth
    accumulate too much noise to benefit?

    Expected: statevector p=2 ≥ p=1 (more expressive)
              iqm_noise  p=2 < p=1 (double depth = double noise)

SECONDARY — CVaR ablation at p=2 (α=0.1 vs α=1.0):
    At p=2 with 4 parameters, does CVaR finally show AR differentiation?
    p=1 was too easy for CVaR to matter. p=2 has a harder landscape.

    Expected: iqm_noise α=1.0 at p=2 degrades below 1.0 — noisy gradients
              get trapped in local minima of the 4D landscape.

Configuration (fixed):
    instance:   n=5, m=4, contention=0.7, seed=1
    optimizer:  SPSA
    warm_start: none
    n_shots:    256

Variable (primary):
    p ∈ {1, 2}
    backend ∈ {statevector, iqm_noise}

Variable (secondary, iqm_noise only, p=2 only):
    cvar_alpha ∈ {0.1, 1.0}

max_iterations: 150 for both (same budget — p=2 harder with 4 params)
Runs: 20 per configuration

Timing estimate:
    statevector: ~30 min total
    iqm_noise p=1: ~40 min
    iqm_noise p=2: ~90 min (deeper circuit, slower MPS)
    Total: ~3 hours

Usage
-----
    python experiments/exp7_circuit_depth.py --backend statevector
    python experiments/exp7_circuit_depth.py --backend iqm_noise
    python experiments/exp7_circuit_depth.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.experiment_runner      import run_experiment_grid, run_experiment

# ── Configuration ─────────────────────────────────────────────────────────────

EXP_NAME      = "exp7_circuit_depth"
INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
P_VALUES      = [1, 2]
N_RUNS        = 20

CONFIGS = {
    "statevector": {
        "optimizer":      "SPSA",
        "warm_start":     "none",
        "cvar_alpha":     0.1,
        "n_shots":        256,
        "max_iterations": 150,
    },
    "iqm_noise": {
        "optimizer":      "SPSA",
        "warm_start":     "none",
        "cvar_alpha":     0.1,
        "n_shots":        256,
        "max_iterations": 150,
    },
}


def run_backend(backend: str, verbose: bool = True) -> pd.DataFrame:
    instance = load_instance(INSTANCE_PATH)
    config   = {**CONFIGS[backend], "backend": backend}

    print(f"\n{'='*60}")
    print(f"Exp 7 — Circuit depth comparison")
    print(f"Backend:  {backend}")
    print(f"p values: {P_VALUES}")
    print(f"Runs:     {N_RUNS} per p value")
    print(f"max_iter: {config['max_iterations']}")
    print(f"{'='*60}")

    # ── Primary: p=1 vs p=2 ──────────────────────────────────────────
    print(f"\n--- Primary: p=1 vs p=2 ---")
    df_primary = run_experiment_grid(
        experiment_name = EXP_NAME,
        base_config     = config,
        vary_key        = "p",
        vary_values     = P_VALUES,
        instance        = instance,
        n_runs          = N_RUNS,
        verbose         = verbose,
    )

    # ── Secondary: CVaR ablation at p=2, iqm_noise only ──────────────
    df_secondary = pd.DataFrame()
    if backend == "iqm_noise":
        print(f"\n--- Secondary: CVaR ablation at p=2 ---")
        config_p2 = {**config, "p": 2}
        df_secondary = run_experiment_grid(
            experiment_name = f"{EXP_NAME}_cvar_ablation_p2",
            base_config     = config_p2,
            vary_key        = "cvar_alpha",
            vary_values     = [0.1, 1.0],
            instance        = instance,
            n_runs          = N_RUNS,
            verbose         = verbose,
        )

    # ── Summary: primary ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Exp 7 — {backend} — Primary (p comparison)")
    print(f"{'='*60}")
    print(f"{'p':<6} {'Mean AR':>8} {'Std AR':>8} "
          f"{'Best AR':>8} {'n_repaired':>12}")
    print("-" * 46)

    for p in P_VALUES:
        sub = df_primary[df_primary["p"] == p]
        if sub.empty:
            continue
        print(
            f"{p:<6} "
            f"{sub['approximation_ratio'].mean():>8.4f} "
            f"{sub['approximation_ratio'].std():>8.4f} "
            f"{sub['approximation_ratio'].max():>8.4f} "
            f"{sub['n_repaired'].mean():>12.1f}"
        )

    # ── Summary: secondary ────────────────────────────────────────────
    if not df_secondary.empty:
        print(f"\n{'='*60}")
        print(f"Exp 7 — {backend} — CVaR ablation at p=2")
        print(f"{'='*60}")
        print(f"{'Alpha':<8} {'Label':<24} {'Mean AR':>8} "
              f"{'Std AR':>8} {'Best AR':>8}")
        print("-" * 58)

        labels = {0.1: "CVaR (α=0.1)", 1.0: "Standard QAOA (α=1.0)"}
        for alpha in [0.1, 1.0]:
            sub = df_secondary[df_secondary["cvar_alpha"] == alpha]
            if sub.empty:
                continue
            print(
                f"{alpha:<8} "
                f"{labels[alpha]:<24} "
                f"{sub['approximation_ratio'].mean():>8.4f} "
                f"{sub['approximation_ratio'].std():>8.4f} "
                f"{sub['approximation_ratio'].max():>8.4f}"
            )

    print(f"\nResults: results/{EXP_NAME}/{backend}/")
    print(f"Next: python results/figures/plot_exp7.py --backend {backend}")

    return pd.concat([df_primary, df_secondary], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exp 7: Circuit depth — CAP-QAOA study."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backend", choices=["statevector", "iqm_noise"])
    group.add_argument("--all", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.all:
        run_backend("statevector", verbose=not args.quiet)
        run_backend("iqm_noise",   verbose=not args.quiet)
    else:
        run_backend(args.backend, verbose=not args.quiet)