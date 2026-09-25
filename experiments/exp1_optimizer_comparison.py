"""
exp1_optimizer_comparison.py
============================
Experiment 1: Classical optimizer comparison on XY-mixer constrained QUBO.

Research question:
    Which classical optimizer produces the best approximation ratio on a
    constrained XY-mixer QUBO under IonQ Forte-1 hardware-realistic noise?

Configuration (fixed):
    instance:    n=5, m=4, contention=0.7, seed=1
    warm_start:  milp
    cvar_alpha:  0.1
    p:           1
    n_shots:     1024

Variable:
    optimizer  ∈ {SPSA, COBYLA, ADAM, AMSGrad, Powell, LBFGS, NelderMead}
    backend    ∈ {statevector, forte1_sim, forte_e_sim}
    n_runs:    20 per optimizer per backend

Total runs: 7 × 3 × 20 = 420

Output:
    results/raw/exp1_optimizer_comparison_{backend}_{optimizer}.csv
    results/summary/exp1_summary.csv
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from data.generate_cap_instance import generate_cap_instance
from src.milp_solver import solve_milp
from src.qaoa_solver import solve_qaoa
from src.metrics import approximation_ratio, aggregate_runs, results_to_dataframe


OPTIMIZERS = ["SPSA", "COBYLA", "ADAM", "AMSGrad", "Powell", "LBFGS", "NelderMead"]
BACKENDS   = ["statevector", "forte1_sim", "forte_e_sim"]

# Fixed configuration
INSTANCE_CONFIG = dict(n_items=5, n_bins=4, contention_ratio=0.7, seed=1)
FIXED = dict(warm_start="milp", cvar_alpha=0.1, p=1, n_shots=1024)


def run(
    backend: str = "forte1_sim",
    optimizers: list[str] = None,
    n_runs: int = 20,
    output_dir: str = "results/raw",
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run the optimizer comparison experiment.

    Parameters
    ----------
    backend : str
    optimizers : list[str], optional. Defaults to all 7.
    n_runs : int
    output_dir : str
    verbose : bool

    Returns
    -------
    pd.DataFrame — tidy results table.
    """
    if optimizers is None:
        optimizers = OPTIMIZERS

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Generate instance + MILP certification
    instance    = generate_cap_instance(**INSTANCE_CONFIG)
    milp_result = solve_milp(instance)
    milp_opt    = milp_result["objective"]
    assert milp_result["status"] == "Optimal", "MILP failed on study instance"

    if verbose:
        print(f"Instance: n={instance.n_items}, m={instance.n_bins}, "
              f"contention={instance.contention_ratio}")
        print(f"MILP optimal: {milp_opt:.4f} ({milp_result['runtime_s']:.3f}s)")
        print(f"Backend: {backend}")
        print(f"Running {len(optimizers)} optimizers × {n_runs} runs each...")

    all_results = []

    for optimizer in optimizers:
        run_results = []
        for run_id in tqdm(range(n_runs), desc=optimizer, disable=not verbose):
            result = solve_qaoa(
                instance=instance,
                backend=backend,
                optimizer=optimizer,
                milp_result=milp_result,
                seed=run_id,
                **FIXED,
            )
            result["approximation_ratio"] = approximation_ratio(
                result["objective"], milp_opt
            )
            result["optimizer"]     = optimizer
            result["backend"]       = backend
            result["run_id"]        = run_id
            result["milp_optimal"]  = milp_opt
            result.update(INSTANCE_CONFIG)
            run_results.append(result)

        # Save per-optimizer CSV
        df_opt = pd.DataFrame(run_results)
        fname  = f"exp1_{backend}_{optimizer.lower()}.csv"
        df_opt.to_csv(os.path.join(output_dir, fname), index=False)

        agg = aggregate_runs(run_results)
        if verbose:
            print(f"  {optimizer:12s}  AR={agg['mean_ar']:.4f}±{agg['std_ar']:.4f}  "
                  f"n_rep={agg['mean_n_repaired']:.1f}  iters={agg['mean_iterations']:.0f}")

        all_results.extend(run_results)

    # Save full results
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(output_dir, f"exp1_{backend}_all.csv"), index=False)

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend",    default="forte1_sim", choices=BACKENDS)
    parser.add_argument("--optimizers", nargs="+", default=OPTIMIZERS)
    parser.add_argument("--n_runs",     type=int, default=20)
    parser.add_argument("--config",     default=None,
                        help="JSON config file to override defaults")
    parser.add_argument("--output_dir", default="results/raw")
    args = parser.parse_args()

    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        args.backend    = cfg.get("backend", args.backend)
        args.optimizers = cfg.get("optimizers", args.optimizers)
        args.n_runs     = cfg.get("n_runs", args.n_runs)

    run(
        backend=args.backend,
        optimizers=args.optimizers,
        n_runs=args.n_runs,
        output_dir=args.output_dir,
    )
