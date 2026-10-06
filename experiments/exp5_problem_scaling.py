"""
exp5_problem_scaling.py
=======================
Experiment 5: Problem scaling — how does AR degrade as qubit count grows?

Research question:
    At what qubit count does IQM Garnet noise overwhelm the QAOA stack?
    How does the gap between noiseless and noisy simulation grow with scale?

Configuration (fixed):
    optimizer:  SPSA
    warm_start: none
    cvar_alpha: 0.1
    p:          1
    n_shots:    256

Variable:
    n_items ∈ {3, 5, 7, 13}  →  qubits ∈ {12, 20, 28, 52}
    contention ∈ {0.7, 0.9}
    backend ∈ {statevector, iqm_noise}

Statevector memory limits:
    n=3  (12q): fine
    n=5  (20q): fine
    n=7  (28q): 2^28 ≈ 4 GB state vector — skipped on statevector
    n=13 (52q): impossible on statevector — skipped

Max iterations scale down for larger iqm_noise instances to control runtime:
    n=3,5  → 150 iter
    n=7    →  75 iter
    n=13   →  30 iter

Runs: 10 per configuration

Estimated total iqm_noise runtime: ~2.5-3 hours

Usage
-----
    python experiments/exp5_problem_scaling.py --backend statevector
    python experiments/exp5_problem_scaling.py --backend iqm_noise
    python experiments/exp5_problem_scaling.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.experiment_runner      import run_experiment
from src.milp_solver            import solve_milp

# ── Study configuration ───────────────────────────────────────────────────────

EXP_NAME = "exp5_problem_scaling"

SIZES = [
    {"n_items": 3,  "n_bins": 4, "qubits": 12, "label": "XS"},
    {"n_items": 5,  "n_bins": 4, "qubits": 20, "label": "S"},
    {"n_items": 7,  "n_bins": 4, "qubits": 28, "label": "M"},
    {"n_items": 13, "n_bins": 4, "qubits": 52, "label": "L"},
]

# Statevector is only feasible for small instances
STATEVECTOR_MAX_QUBITS = 20

CONTENTIONS = [0.7, 0.9]
SEED        = 1
N_RUNS      = 10


def instance_path(n_items: int, contention: float) -> str:
    c_str = str(contention).replace(".", "")
    return f"data/instances/cap_n{n_items}_m4_c{c_str}_s{SEED}.json"


def get_config(backend: str, qubits: int) -> dict:
    """
    Size-aware config. Reduces max_iterations for large iqm_noise instances
    to keep total runtime under 3 hours.

    n<=20: 150 iterations
    n=28:   75 iterations
    n=52:   30 iterations
    """
    if qubits <= 20:
        max_iter = 150
    elif qubits <= 28:
        max_iter = 75
    else:
        max_iter = 30

    return {
        "backend":       backend,
        "optimizer":     "SPSA",
        "warm_start":    "none",
        "cvar_alpha":    0.1,
        "p":             1,
        "n_shots":       256,
        "max_iterations": max_iter,
    }


# ── Runner ────────────────────────────────────────────────────────────────────

def run_backend(backend: str, verbose: bool = True) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print(f"Exp 5 — Problem scaling")
    print(f"Backend:    {backend}")
    print(f"Sizes:      {[s['label'] for s in SIZES]}  "
          f"({[s['qubits'] for s in SIZES]} qubits)")
    print(f"Contention: {CONTENTIONS}")
    print(f"Runs:       {N_RUNS} per configuration")
    if backend == "statevector":
        print(f"Note:       n=7 and n=13 skipped on statevector (memory limit)")
    print(f"{'='*60}")

    all_dfs = []

    for size in SIZES:
        n_items = size["n_items"]
        label   = size["label"]
        qubits  = size["qubits"]

        # Skip large instances on statevector — memory wall
        if backend == "statevector" and qubits > STATEVECTOR_MAX_QUBITS:
            print(f"\n  [{label}] n={n_items}, {qubits}q — "
                  f"SKIPPED on statevector (2^{qubits} exceeds memory)")
            continue

        for contention in CONTENTIONS:
            ipath = instance_path(n_items, contention)

            try:
                instance = load_instance(ipath)
            except FileNotFoundError:
                print(f"  WARNING: {ipath} not found — skipping.")
                continue

            config = get_config(backend, qubits)

            print(f"\n  [{label}] n={n_items}, {qubits}q, "
                  f"contention={contention}, max_iter={config['max_iterations']}")

            milp_result = solve_milp(instance)
            if milp_result["status"] != "Optimal":
                print(f"  WARNING: MILP failed for {ipath} — skipping.")
                continue

            milp_opt = milp_result["objective"]
            print(f"  MILP optimal: {milp_opt:.4f}")

            exp_name_inst = (
                f"{EXP_NAME}_n{n_items}_c"
                f"{str(contention).replace('.', '')}"
            )

            df = run_experiment(
                experiment_name = exp_name_inst,
                config          = config,
                instance        = instance,
                n_runs          = N_RUNS,
                verbose         = verbose,
                milp_result     = milp_result,
                key_variable    = "n_qubits",
                key_value       = str(qubits),
            )

            df["n_items"]          = n_items
            df["n_qubits"]         = qubits
            df["label"]            = label
            df["contention_ratio"] = contention
            all_dfs.append(df)

    if not all_dfs:
        print("No results collected.")
        return pd.DataFrame()

    full_df = pd.concat(all_dfs, ignore_index=True)

    # ── Summary table ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Exp 5 — {backend} — Summary")
    print(f"{'='*60}")
    print(f"{'Label':<6} {'Qubits':<8} {'Contention':<12} "
          f"{'Mean AR':>8} {'Std AR':>8} {'Best AR':>8}")
    print("-" * 54)

    for size in SIZES:
        for contention in CONTENTIONS:
            sub = full_df[
                (full_df["n_qubits"]         == size["qubits"]) &
                (full_df["contention_ratio"]  == contention)
            ]
            if sub.empty:
                continue
            print(
                f"{size['label']:<6} "
                f"{size['qubits']:<8} "
                f"{contention:<12} "
                f"{sub['approximation_ratio'].mean():>8.4f} "
                f"{sub['approximation_ratio'].std():>8.4f} "
                f"{sub['approximation_ratio'].max():>8.4f}"
            )

    print(f"\nResults saved to: results/{EXP_NAME}*/")
    print(f"Next: python results/figures/plot_exp5.py --backend {backend}")
    return full_df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exp 5: Problem scaling — CAP-QAOA study."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backend", choices=["statevector", "iqm_noise"])
    group.add_argument("--all", action="store_true",
                       help="Run statevector then iqm_noise.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.all:
        run_backend("statevector", verbose=not args.quiet)
        run_backend("iqm_noise",   verbose=not args.quiet)
    else:
        run_backend(args.backend, verbose=not args.quiet)