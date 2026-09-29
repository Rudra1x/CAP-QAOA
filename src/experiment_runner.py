"""
experiment_runner.py
====================
Orchestrates QAOA experiments: runs solve_qaoa() N times for a given
configuration, logs every run and iteration to CSV, returns aggregated metrics.

Design decisions (Phase 3 proposal)
-------------------------------------
- Config format: plain Python dict (JSON-serializable).
- CSV logging: one CSV per config to results/raw/, iterations to
  results/raw/iterations/. Saved incrementally after each run.
- Sequential only: no parallelism. Run multiple configs in separate
  terminal windows if needed.

Usage
-----
From experiment scripts:

    from src.experiment_runner import run_experiment
    from data.generate_cap_instance import load_instance

    instance = load_instance("data/instances/cap_n5_m4_c07_s1.json")

    config = {
        "backend":     "iqm_noise",
        "optimizer":   "SPSA",
        "warm_start":  "milp",
        "cvar_alpha":  0.1,
        "p":           1,
        "n_shots":     1024,
        "max_iterations": 300,
    }

    df = run_experiment(
        experiment_name = "exp1_optimizer_comparison",
        config          = config,
        instance        = instance,
        n_runs          = 20,
    )
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.qaoa_solver import solve_qaoa
from src.milp_solver  import solve_milp
from src.metrics      import approximation_ratio, aggregate_runs


# ── Main runner ───────────────────────────────────────────────────────────────

def run_experiment(
    experiment_name: str,
    config:          dict,
    instance,
    n_runs:          int   = 20,
    output_dir:      str   = "results/raw",
    verbose:         bool  = True,
    milp_result:     Optional[dict] = None,
) -> pd.DataFrame:
    """
    Run n_runs independent QAOA trials for one experiment configuration.

    Parameters
    ----------
    experiment_name : str
        Used as filename prefix. E.g. 'exp1_optimizer_comparison'.
    config : dict
        Solver configuration. Required keys:
            backend, optimizer, warm_start, cvar_alpha, p, n_shots,
            max_iterations.
        Optional: zne_scale_factors, apply_rem.
    instance : CAPInstance or dict
        The CAP instance to solve.
    n_runs : int
        Number of independent runs. Use 20 for paper results.
    output_dir : str
        Directory for CSV outputs.
    verbose : bool
        Show tqdm progress bar.
    milp_result : dict, optional
        Pre-computed MILP result. Auto-computed if None.

    Returns
    -------
    pd.DataFrame
        One row per run with all metrics + config fields.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir, "iterations").mkdir(parents=True, exist_ok=True)

    # ── MILP (computed once, shared across all runs) ──────────────────
    if milp_result is None:
        if verbose:
            print("Computing MILP optimal...")
        milp_result = solve_milp(instance)
        if milp_result["status"] != "Optimal":
            raise RuntimeError(
                f"MILP returned status '{milp_result['status']}'. "
                "Cannot compute approximation ratios without certified optimal."
            )

    milp_optimal = milp_result["objective"]

    if verbose:
        n_items = getattr(instance, 'n_items', instance['n_items'])
        n_bins  = getattr(instance, 'n_bins',  instance['n_bins'])
        n_q     = n_items * n_bins
        c       = getattr(instance, 'contention_ratio', instance['contention_ratio'])
        print(f"\n{experiment_name}")
        print(f"  Instance:    n={n_items}, m={n_bins}, {n_q}q, "
              f"contention={c}")
        print(f"  MILP optimal:{milp_optimal:.4f}")
        print(f"  Config:      {_config_summary(config)}")
        print(f"  Runs:        {n_runs}")

    # ── Output filenames ──────────────────────────────────────────────
    config_hash = _config_hash(config)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name   = f"{experiment_name}_{config_hash}_{timestamp}"
    runs_csv    = Path(output_dir) / f"{base_name}.csv"
    iters_csv   = Path(output_dir) / "iterations" / f"{base_name}_iterations.csv"

    # ── Run loop ──────────────────────────────────────────────────────
    all_results  = []
    all_iter_rows = []

    for run_id in tqdm(range(n_runs), desc=config["optimizer"], disable=not verbose):
        result = solve_qaoa(
            instance         = instance,
            backend          = config["backend"],
            optimizer        = config["optimizer"],
            warm_start       = config.get("warm_start",       "milp"),
            cvar_alpha       = config.get("cvar_alpha",       0.1),
            p                = config.get("p",                1),
            n_shots          = config.get("n_shots",          1024),
            seed             = run_id,
            milp_result      = milp_result,
            max_iterations   = config.get("max_iterations",   300),
            save_params      = config.get("save_params",      False),
        )

        # Ensure AR is set
        if result["approximation_ratio"] is None and milp_optimal > 0:
            result["approximation_ratio"] = approximation_ratio(
                result["objective"], milp_optimal
            )

        # Flatten config into result
        result_row = _flatten_result(result, config, run_id, experiment_name)
        all_results.append(result_row)

        # Iteration log rows
        for entry in result.get("iteration_log", []):
            all_iter_rows.append({
                "run_id":          run_id,
                "experiment_name": experiment_name,
                "config_hash":     config_hash,
                **{k: v for k, v in entry.items()},
                **{k: config.get(k) for k in
                   ["backend", "optimizer", "warm_start", "cvar_alpha", "p"]},
            })

        # ── Incremental CSV save ──────────────────────────────────────
        pd.DataFrame(all_results).to_csv(runs_csv,  index=False)
        if all_iter_rows:
            pd.DataFrame(all_iter_rows).to_csv(iters_csv, index=False)

    df = pd.DataFrame(all_results)

    if verbose:
        agg = aggregate_runs(
            [{"approximation_ratio": r["approximation_ratio"],
              "n_repaired": r["n_repaired"],
              "n_iterations": r["n_iterations"],
              "runtime_s": r["runtime_s"],
              "objective": r["objective"]}
             for r in all_results]
        )
        print(f"\n  Results:")
        print(f"    mean AR:      {agg['mean_ar']:.4f} ± {agg['std_ar']:.4f}")
        print(f"    best AR:      {agg['best_ar']:.4f}")
        print(f"    n_repaired:   {agg['mean_n_repaired']:.1f}")
        print(f"    mean iters:   {agg['mean_iterations']:.0f}")
        print(f"  Saved to: {runs_csv}")

    return df


# ── Multi-config runner ───────────────────────────────────────────────────────

def run_experiment_grid(
    experiment_name:    str,
    base_config:        dict,
    vary_key:           str,
    vary_values:        list,
    instance,
    n_runs:             int  = 20,
    output_dir:         str  = "results/raw",
    verbose:            bool = True,
) -> pd.DataFrame:
    """
    Run an experiment across multiple values of one config key.

    Useful for sweeps: optimizer comparison, CVaR alpha sweep, etc.

    Parameters
    ----------
    base_config : dict
        Base configuration. vary_key will be overridden.
    vary_key : str
        Config key to sweep. E.g. 'optimizer', 'cvar_alpha'.
    vary_values : list
        Values to sweep over.

    Returns
    -------
    pd.DataFrame — all runs concatenated.
    """
    all_dfs = []
    milp_result = None   # compute once, reuse

    for val in vary_values:
        config          = {**base_config, vary_key: val}
        exp_name_val    = f"{experiment_name}_{vary_key}_{str(val).replace('.', '')}"

        df = run_experiment(
            experiment_name = exp_name_val,
            config          = config,
            instance        = instance,
            n_runs          = n_runs,
            output_dir      = output_dir,
            verbose         = verbose,
            milp_result     = milp_result,
        )

        # Reuse the MILP result from the first run
        if milp_result is None and not df.empty:
            milp_result = {
                "objective": float(df["milp_optimal"].iloc[0]),
                "status":    "Optimal",
            }

        all_dfs.append(df)

    return pd.concat(all_dfs, ignore_index=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _flatten_result(
    result:          dict,
    config:          dict,
    run_id:          int,
    experiment_name: str,
) -> dict:
    """Flatten result dict + config into one row for CSV storage."""
    row = {
        "experiment_name":   experiment_name,
        "run_id":            run_id,
        # metrics
        "approximation_ratio": result.get("approximation_ratio"),
        "objective":           result.get("objective"),
        "milp_optimal":        result.get("milp_optimal"),
        "n_repaired":          result.get("n_repaired"),
        "n_iterations":        result.get("n_iterations"),
        "runtime_s":           result.get("runtime_s"),
        # instance
        "n_items":             result.get("n_items"),
        "n_bins":              result.get("n_bins"),
        "contention_ratio":    result.get("contention_ratio"),
        "seed":                result.get("seed"),
        # config (from result echo + config override)
        "backend":             result.get("backend",    config.get("backend")),
        "optimizer":           result.get("optimizer",  config.get("optimizer")),
        "warm_start":          result.get("warm_start", config.get("warm_start")),
        "cvar_alpha":          result.get("cvar_alpha", config.get("cvar_alpha")),
        "p":                   result.get("p",          config.get("p")),
        "n_shots":             result.get("n_shots",    config.get("n_shots")),
    }
    return row


def _config_hash(config: dict) -> str:
    """Short deterministic hash of a config dict for filename uniqueness."""
    serialized = json.dumps(config, sort_keys=True)
    return hashlib.md5(serialized.encode()).hexdigest()[:8]


def _config_summary(config: dict) -> str:
    """One-line summary of key config fields."""
    keys = ["backend", "optimizer", "warm_start", "cvar_alpha", "p"]
    return "  ".join(f"{k}={config.get(k, '?')}" for k in keys)
