"""
exp3_cvar_alpha_sweep.py
========================
Experiment 3: CVaR quantile (alpha) sweep.

Research question:
    What is the optimal CVaR quantile α for this problem class under
    IQM Garnet hardware-realistic noise? Is α=0.1 optimal, or is there
    a better value?

Configuration (fixed):
    instance:   n=5, m=4, contention=0.7, seed=1 (primary instance)
    optimizer:  SPSA
    warm_start: milp
    p:          1
    n_shots:    256
    max_iter:   50

Variable:
    cvar_alpha ∈ {0.05, 0.10, 0.20, 0.30, 0.50, 1.0}

    α=0.05 → best 13 of 256 shots  (very strict — high variance)
    α=0.10 → best 26 of 256 shots  (our default — expected sweet spot)
    α=0.20 → best 52 of 256 shots
    α=0.30 → best 77 of 256 shots
    α=0.50 → best 128 of 256 shots
    α=1.00 → all 256 shots         (standard QAOA — no CVaR filtering)

Backend: iqm_noise only (alpha sweep meaningful only under noise)

Expected findings:
    Very low α (0.05): high variance — too few shots to estimate gradient
    α=0.10:            sweet spot — filters noise without losing gradient signal
    α=0.50, 1.0:       degrades — too many noise-corrupted shots included

Runs: 6 × 20 = 120 total (~1.5 hours)

Usage
-----
    python experiments/exp3_cvar_alpha_sweep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.experiment_runner      import run_experiment_grid

# ── Study configuration ───────────────────────────────────────────────────────

EXP_NAME = "exp3_cvar_alpha_sweep"

INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"

ALPHA_VALUES = [0.05, 0.10, 0.20, 0.30, 0.50, 1.0]

N_RUNS  = 20
BACKEND = "iqm_noise"

CONFIG = {
    "backend":       BACKEND,
    "optimizer":     "SPSA",
    "warm_start":    "milp",
    "p":             1,
    "n_shots":       256,
    "max_iterations": 50,
}


# ── Runner ────────────────────────────────────────────────────────────────────

def run() -> None:
    instance = load_instance(INSTANCE_PATH)

    print(f"\n{'='*60}")
    print(f"Exp 3 — CVaR alpha sweep")
    print(f"Backend:    {BACKEND}")
    print(f"Instance:   {INSTANCE_PATH}")
    print(f"Alpha values: {ALPHA_VALUES}")
    print(f"Optimizer:  SPSA  |  warm_start: milp  |  p=1")
    print(f"Shots:      {CONFIG['n_shots']}  |  max_iter: {CONFIG['max_iterations']}")
    print(f"Runs:       {N_RUNS} per alpha value")
    print(f"Total runs: {N_RUNS * len(ALPHA_VALUES)}")
    print(f"{'='*60}")

    df = run_experiment_grid(
        experiment_name = EXP_NAME,
        base_config     = CONFIG,
        vary_key        = "cvar_alpha",
        vary_values     = ALPHA_VALUES,
        instance        = instance,
        n_runs          = N_RUNS,
        verbose         = True,
    )

    # ── Summary table ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Exp 3 — Alpha sweep — Summary")
    print(f"{'='*60}")
    print(f"{'Alpha':>8} {'Shots used':>12} {'Mean AR':>9} "
          f"{'Std AR':>8} {'Best AR':>8}")
    print("-" * 50)

    for alpha in ALPHA_VALUES:
        sub       = df[df["cvar_alpha"] == alpha]
        if sub.empty:
            continue
        n_used    = int(max(1, alpha * CONFIG["n_shots"]))
        mean_ar   = sub["approximation_ratio"].mean()
        std_ar    = sub["approximation_ratio"].std()
        best_ar   = sub["approximation_ratio"].max()
        print(
            f"{alpha:>8.2f} "
            f"{n_used:>12} "
            f"{mean_ar:>9.4f} "
            f"{std_ar:>8.4f} "
            f"{best_ar:>8.4f}"
        )

    print(f"\nResults saved to: results/{EXP_NAME}/{BACKEND}/")
    print(f"Next: python results/figures/plot_exp3.py")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run()