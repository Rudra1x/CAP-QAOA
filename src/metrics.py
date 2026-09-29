"""
metrics.py
==========
All metrics used in the CAP-QAOA study.

Every approximation ratio reported in the paper is computed through
approximation_ratio() in this file. Do not compute ARs anywhere else.

Design decisions (from Phase 3 proposal)
-----------------------------------------
- approximation_ratio: clipped to [0,1], raises ValueError if milp_optimal <= 0
- cvar_decode: accepts list of (bitstring, energy) tuples — energy pre-computed
  in qaoa_solver.py, this function only does the CVaR math
- aggregate_runs: optimal_threshold configurable, default 0.99

References
----------
- Formulation.md Section 10 (metric definitions)
- Barkoutsos et al. 2020 (CVaR definition)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ── Approximation ratio ───────────────────────────────────────────────────────

def approximation_ratio(
    solver_objective: float,
    milp_optimal:     float,
) -> float:
    """
    Compute the approximation ratio for a CAP solver result.

    AR = solver_objective / milp_optimal

    AR = 1.0  → solver found the globally optimal solution
    AR = 0.95 → solver found 95% of the optimal objective value

    Parameters
    ----------
    solver_objective : float
        Best CAP objective value (profit) found by the solver.
    milp_optimal : float
        MILP-certified globally optimal objective value.
        Must be strictly positive — CAP profit is always > 0 in this study.

    Returns
    -------
    float
        Approximation ratio clipped to [0.0, 1.0].

    Raises
    ------
    ValueError
        If milp_optimal <= 0 (invalid — MILP must certify a positive profit).
    """
    if milp_optimal <= 0:
        raise ValueError(
            f"milp_optimal must be strictly positive, got {milp_optimal}. "
            "Run MILP on the instance and verify status == 'Optimal'."
        )
    ar = solver_objective / milp_optimal
    return float(np.clip(ar, 0.0, 1.0))


# ── CVaR decode ───────────────────────────────────────────────────────────────

def cvar_decode(
    shot_distribution: list[tuple[str, float]],
    alpha:             float,
) -> float:
    """
    Compute CVaR (Conditional Value at Risk) from a QAOA shot distribution.

    CVaR_alpha = mean energy of the best alpha-fraction of shots.

    For minimization: "best" means lowest energy.
    With 1024 shots and alpha=0.1: average over the 103 lowest-energy shots.

    Reference: Barkoutsos et al. (2020), formulation.md Section 5.5.

    Parameters
    ----------
    shot_distribution : list[tuple[str, float]]
        List of (bitstring, energy) pairs from one circuit execution.
        Each entry is one measurement outcome and its QUBO energy.
        Energy is pre-computed in qaoa_solver.py — not computed here.
    alpha : float
        CVaR quantile in (0, 1].
        alpha=0.1 → average best 10% of shots.
        alpha=1.0 → standard expectation value (no CVaR).

    Returns
    -------
    float
        CVaR energy (lower = better, minimization convention).

    Raises
    ------
    ValueError
        If shot_distribution is empty or alpha not in (0, 1].
    """
    if not shot_distribution:
        raise ValueError("shot_distribution is empty.")
    if not (0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}.")

    energies = sorted(e for _, e in shot_distribution)   # ascending
    k        = max(1, int(np.ceil(alpha * len(energies))))
    return float(np.mean(energies[:k]))


# ── Aggregate across runs ─────────────────────────────────────────────────────

def aggregate_runs(
    results:           list[dict],
    optimal_threshold: float = 0.99,
) -> dict:
    """
    Aggregate metrics across multiple independent QAOA runs.

    Inputs: list of per-run result dicts, each must contain:
        approximation_ratio : float
        n_repaired          : int
        n_iterations        : int
        runtime_s           : float
        objective           : float

    Parameters
    ----------
    results : list[dict]
        Minimum 1 run. Typically 20 runs per experiment configuration.
    optimal_threshold : float
        A run is counted as "optimal" if AR >= this value. Default 0.99.

    Returns
    -------
    dict with keys (formulation.md Section 10):
        mean_ar, std_ar, best_ar, worst_ar
        mean_n_repaired, std_n_repaired
        mean_iterations, std_iterations
        mean_runtime_s
        n_runs, n_optimal, optimal_probability
    """
    if not results:
        raise ValueError("results list is empty.")

    ars        = np.array([r["approximation_ratio"] for r in results])
    n_repaired = np.array([r["n_repaired"]          for r in results])
    iters      = np.array([r["n_iterations"]        for r in results])
    runtimes   = np.array([r["runtime_s"]           for r in results])

    n_optimal = int(np.sum(ars >= optimal_threshold))

    return {
        "mean_ar":             float(np.mean(ars)),
        "std_ar":              float(np.std(ars)),
        "best_ar":             float(np.max(ars)),
        "worst_ar":            float(np.min(ars)),
        "mean_n_repaired":     float(np.mean(n_repaired)),
        "std_n_repaired":      float(np.std(n_repaired)),
        "mean_iterations":     float(np.mean(iters)),
        "std_iterations":      float(np.std(iters)),
        "mean_runtime_s":      float(np.mean(runtimes)),
        "n_runs":              len(results),
        "n_optimal":           n_optimal,
        "optimal_probability": n_optimal / len(results),
    }


# ── Convergence stats ─────────────────────────────────────────────────────────

def convergence_stats(
    iteration_log: list[dict],
    milp_optimal:  float,
    target_ar:     float = 0.90,
) -> dict:
    """
    Analyse convergence behaviour across optimizer iterations.

    Parameters
    ----------
    iteration_log : list[dict]
        One entry per optimizer function evaluation.
        Each dict must contain: {'iteration': int, 'objective': float}
    milp_optimal : float
        MILP-certified optimal for AR computation.
    target_ar : float
        Convergence speed target. Default 0.90 (90% of optimal).

    Returns
    -------
    dict with:
        iterations_to_target : int or None
            First iteration where AR >= target_ar. None if never reached.
        final_ar    : float   AR at the final iteration
        best_ar     : float   highest AR seen at any iteration
        ar_curve    : list[float]  AR at each iteration (for plotting)
    """
    if not iteration_log:
        raise ValueError("iteration_log is empty.")

    ar_curve = [
        approximation_ratio(entry["objective"], milp_optimal)
        for entry in iteration_log
    ]

    iterations_to_target = None
    for i, ar in enumerate(ar_curve):
        if ar >= target_ar:
            iterations_to_target = i + 1   # 1-indexed
            break

    return {
        "iterations_to_target": iterations_to_target,
        "final_ar":             ar_curve[-1],
        "best_ar":              float(max(ar_curve)),
        "ar_curve":             ar_curve,
    }


# ── Results → DataFrame ───────────────────────────────────────────────────────

def results_to_dataframe(
    results:       list[dict],
    extra_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Convert a list of per-run result dicts to a tidy DataFrame.

    Standard columns extracted automatically. Pass extra_columns for
    any experiment-specific fields (e.g. 'cvar_alpha', 'warm_start').

    Parameters
    ----------
    results : list[dict]
    extra_columns : list[str], optional

    Returns
    -------
    pd.DataFrame — one row per run
    """
    base_columns = [
        "optimizer", "backend", "warm_start", "cvar_alpha", "p",
        "n_items", "n_bins", "contention_ratio", "seed",
        "approximation_ratio", "n_repaired", "n_iterations",
        "runtime_s", "objective", "milp_optimal",
    ]
    if extra_columns:
        base_columns = base_columns + [
            c for c in extra_columns if c not in base_columns
        ]

    rows = [{col: r.get(col) for col in base_columns} for r in results]
    return pd.DataFrame(rows)


# ── Summary table ─────────────────────────────────────────────────────────────

def summary_table(
    df:       pd.DataFrame,
    group_by: list[str],
) -> pd.DataFrame:
    """
    Produce a grouped summary table from a results DataFrame.

    Aggregates mean_ar, std_ar, best_ar, mean_n_repaired,
    mean_iterations, and n_runs for each group.

    Parameters
    ----------
    df : pd.DataFrame
        Output of results_to_dataframe.
    group_by : list[str]
        Columns to group by, e.g. ['optimizer', 'backend'].

    Returns
    -------
    pd.DataFrame — one row per group, sorted by mean_ar descending.

    Example
    -------
    summary_table(df, group_by=["optimizer", "backend"])
    """
    agg = (
        df.groupby(group_by)
        .agg(
            mean_ar          = ("approximation_ratio", "mean"),
            std_ar           = ("approximation_ratio", "std"),
            best_ar          = ("approximation_ratio", "max"),
            mean_n_repaired  = ("n_repaired",          "mean"),
            mean_iterations  = ("n_iterations",        "mean"),
            n_runs           = ("approximation_ratio", "count"),
        )
        .round(4)
        .sort_values("mean_ar", ascending=False)
    )
    return agg
