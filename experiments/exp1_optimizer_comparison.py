"""
exp1_optimizer_comparison.py
============================
Experiment 1: Classical optimizer comparison on XY-mixer constrained QUBO.

Research question:
    Which classical optimizer produces the best approximation ratio on a
    constrained XY-mixer QUBO under IQM Garnet hardware-realistic noise?

Configuration (fixed):
    instance:    n=5, m=4, contention=0.7, seed=1 (S label, 20 qubits)
    warm_start:  milp
    cvar_alpha:  0.1
    p:           1

Variable:
    optimizer — per backend (see OPTIMIZERS dict below)

Backends and per-backend settings:
    statevector — noiseless baseline: 5 optimizers, 10 runs, 100 max_iter
    iqm_noise   — primary result:     7 optimizers, 20 runs, 300 max_iter

Note: ADAM and AMSGrad are only run on iqm_noise — their parameter-shift
gradient estimation is most relevant under hardware noise.

Usage
-----
Noiseless baseline (~10 min):
    python experiments/exp1_optimizer_comparison.py --backend statevector

Noise model (start overnight, ~4-5 hours):
    python experiments/exp1_optimizer_comparison.py --backend iqm_noise

Both sequentially:
    python experiments/exp1_optimizer_comparison.py --all

Output
------
results/exp1_optimizer_comparison/{backend}/
    exp1_{backend}_{optimizer}_{timestamp}.csv
    exp1_{backend}_{optimizer}_{timestamp}_meta.json
    exp1_{backend}_{optimizer}_{timestamp}_iters.csv
results/index.json  <- updated automatically after each optimizer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.experiment_runner      import run_experiment_grid

# ── Study configuration ───────────────────────────────────────────────────────

EXP_NAME = "exp1_optimizer_comparison"

# Primary study instance: n=5, m=4, contention=0.7, seed=1
INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"

# Optimizers per backend
# ADAM/AMSGrad excluded from statevector — they are slowest and most
# interesting under noise, not in the noiseless case.
OPTIMIZERS = {
    "statevector": ["SPSA", "COBYLA", "Powell", "LBFGS", "NelderMead"],
    "iqm_noise":   ["SPSA", "COBYLA", "ADAM", "AMSGrad", "Powell", "LBFGS", "NelderMead"],
}

# Independent runs per optimizer per backend
N_RUNS = {
    "statevector": 10,    # reference baseline — 10 sufficient
    "iqm_noise":   20,    # primary result — full 20 for paper
}

# Solver config per backend
CONFIGS = {
    "statevector": {
        "warm_start":    "milp",
        "cvar_alpha":    0.1,
        "p":             1,
        "n_shots":       512,
        "max_iterations": 100,    # converges fast without noise
    },
    "iqm_noise": {
        "warm_start":    "milp",
        "cvar_alpha":    0.1,
        "p":             1,
        "n_shots":       256,
        "max_iterations": 150,    # full budget — noise slows convergence
    },
}


# ── Runner ────────────────────────────────────────────────────────────────────

def run_backend(backend: str, verbose: bool = True) -> None:
    """Run Exp 1 for one backend across all its optimizers."""
    instance  = load_instance(INSTANCE_PATH)
    optimizers = OPTIMIZERS[backend]
    n_runs    = N_RUNS[backend]
    config    = {**CONFIGS[backend], "backend": backend}

    print(f"\n{'='*60}")
    print(f"Exp 1 — Optimizer comparison")
    print(f"Backend:    {backend}")
    print(f"Instance:   {INSTANCE_PATH}")
    print(f"Optimizers: {optimizers}")
    print(f"Runs:       {n_runs} per optimizer")
    print(f"max_iter:   {config['max_iterations']}")
    print(f"{'='*60}")

    df = run_experiment_grid(
        experiment_name = EXP_NAME,
        base_config     = config,
        vary_key        = "optimizer",
        vary_values     = optimizers,
        instance        = instance,
        n_runs          = n_runs,
        verbose         = verbose,
    )

    # ── Summary table ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Exp 1 — {backend} — Summary")
    print(f"{'='*60}")
    print(f"{'Optimizer':<14} {'Mean AR':>8} {'Std AR':>8} "
          f"{'Best AR':>8} {'Mean iters':>12}")
    print("-" * 54)

    for opt in optimizers:
        sub = df[df["optimizer"] == opt]
        if sub.empty:
            continue
        print(
            f"{opt:<14} "
            f"{sub['approximation_ratio'].mean():>8.4f} "
            f"{sub['approximation_ratio'].std():>8.4f} "
            f"{sub['approximation_ratio'].max():>8.4f} "
            f"{sub['n_iterations'].mean():>12.0f}"
        )

    print(f"\nResults saved to: results/{EXP_NAME}/{backend}/")
    print(f"Next: python results/figures/plot_exp1.py --backend {backend}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exp 1: Optimizer comparison — CAP-QAOA study."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--backend", choices=["statevector", "iqm_noise"],
        help="Backend to run on."
    )
    group.add_argument(
        "--all", action="store_true",
        help="Run statevector then iqm_noise sequentially."
    )
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-run progress output.")
    args = parser.parse_args()

    if args.all:
        run_backend("statevector", verbose=not args.quiet)
        run_backend("iqm_noise",   verbose=not args.quiet)
    else:
        run_backend(args.backend, verbose=not args.quiet)