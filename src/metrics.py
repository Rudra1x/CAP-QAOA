"""
metrics.py
==========
All metrics used in the paper.

Every result in the paper is computed through these functions.
Do not compute approximation ratios anywhere else.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd


def approximation_ratio(
    solver_objective: float,
    milp_optimal: float,
) -> float:
    """
    Compute the approximation ratio.

    approximation_ratio = solver_objective / milp_optimal

    For maximization: ratio ∈ (0, 1], where 1.0 = optimal.
    A ratio of 0.95 means the solver found 95% of the optimal value.

    Parameters
    ----------
    solver_objective : float
        Objective value achieved by the solver being evaluated.
    milp_optimal : float
        MILP-certified globally optimal objective value.

    Returns
    -------
    float
        Approximation ratio. Clipped to [0, 1].
    """
    if milp_optimal <= 0:
        raise ValueError(
            f"milp_optimal must be positive, got {milp_optimal}. "
            "Check that the CAP instance has positive profit."
        )
    ratio = solver_objective / milp_optimal
    return float(np.clip(ratio, 0.0, 1.0))


def aggregate_runs(results: list[dict]) -> dict:
    """
    Aggregate metrics across multiple independent runs.

    Parameters
    ----------
    results : list[dict]
        Each dict must have keys: approximation_ratio, n_repaired,
        n_iterations, runtime_s, objective.

    Returns
    -------
    dict with:
        mean_ar, std_ar, best_ar, worst_ar       (approximation ratio)
        mean_n_repaired, std_n_repaired           (constraint violations)
        mean_iterations, std_iterations           (optimizer iterations)
        mean_runtime_s                            (wall-clock time)
        n_runs                                    (number of runs)
        n_optimal                                 (runs achieving AR >= 0.99)
        optimal_probability                       (fraction of optimal runs)
    """
    ars         = [r["approximation_ratio"] for r in results]
    n_repaireds = [r["n_repaired"]          for r in results]
    iters       = [r["n_iterations"]        for r in results]
    runtimes    = [r["runtime_s"]           for r in results]

    n_optimal = sum(1 for ar in ars if ar >= 0.99)

    return {
        "mean_ar":            float(np.mean(ars)),
        "std_ar":             float(np.std(ars)),
        "best_ar":            float(np.max(ars)),
        "worst_ar":           float(np.min(ars)),
        "mean_n_repaired":    float(np.mean(n_repaireds)),
        "std_n_repaired":     float(np.std(n_repaireds)),
        "mean_iterations":    float(np.mean(iters)),
        "std_iterations":     float(np.std(iters)),
        "mean_runtime_s":     float(np.mean(runtimes)),
        "n_runs":             len(results),
        "n_optimal":          n_optimal,
        "optimal_probability": n_optimal / len(results),
    }


def convergence_stats(
    iteration_log: list[dict],
    milp_optimal: float,
    target_ar: float = 0.90,
) -> dict:
    """
    Analyze convergence behavior over optimization iterations.

    Parameters
    ----------
    iteration_log : list[dict]
        Each entry: {'iteration': int, 'objective': float}
        One entry per optimizer function evaluation.
    milp_optimal : float
        MILP-certified optimal for AR computation.
    target_ar : float
        Target approximation ratio (default 0.90) for convergence speed.

    Returns
    -------
    dict with:
        iterations_to_target : int or None
            Number of iterations to first reach target_ar. None if not reached.
        final_ar : float
            AR of the final iteration.
        ar_curve : list[float]
            AR at each iteration (for plotting convergence curves).
    """
    ar_curve = [
        approximation_ratio(entry["objective"], milp_optimal)
        for entry in iteration_log
    ]

    iterations_to_target = None
    for i, ar in enumerate(ar_curve):
        if ar >= target_ar:
            iterations_to_target = i + 1
            break

    return {
        "iterations_to_target": iterations_to_target,
        "final_ar":             ar_curve[-1] if ar_curve else 0.0,
        "ar_curve":             ar_curve,
    }


def cvar_decode(
    shot_distribution: list[tuple[str, float]],
    alpha: float,
) -> float:
    """
    Compute CVaR (Conditional Value at Risk) from a shot distribution.

    CVaR_alpha = mean energy of the best alpha-fraction of shots.

    Parameters
    ----------
    shot_distribution : list[tuple[str, float]]
        List of (bitstring, energy) pairs from QAOA measurement.
    alpha : float
        CVaR quantile. 0.1 means take the best 10% of shots.
        alpha = 1.0 is standard QAOA expectation value.

    Returns
    -------
    float
        CVaR energy estimate. Lower is better (minimization convention).
    """
    if not shot_distribution:
        raise ValueError("Empty shot distribution")

    energies = sorted([e for _, e in shot_distribution])
    k = max(1, int(np.ceil(alpha * len(energies))))
    return float(np.mean(energies[:k]))


def results_to_dataframe(
    all_results: list[dict],
    extra_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Convert a list of run results to a tidy DataFrame for analysis.

    Parameters
    ----------
    all_results : list[dict]
        Raw result dicts from experiment_runner.
    extra_columns : list[str], optional
        Additional columns to extract from each result dict.

    Returns
    -------
    pd.DataFrame
    """
    base_columns = [
        "optimizer", "backend", "warm_start", "cvar_alpha", "p",
        "n_items", "n_bins", "contention_ratio", "seed",
        "approximation_ratio", "n_repaired", "n_iterations",
        "runtime_s", "objective", "milp_optimal",
    ]
    if extra_columns:
        base_columns.extend(extra_columns)

    rows = []
    for r in all_results:
        row = {col: r.get(col, None) for col in base_columns}
        rows.append(row)

    return pd.DataFrame(rows)


def summary_table(df: pd.DataFrame, group_by: list[str]) -> pd.DataFrame:
    """
    Produce a summary table grouped by the given columns.

    Example
    -------
    summary_table(df, group_by=['optimizer', 'backend'])

    Returns mean_ar, std_ar, mean_n_repaired, mean_iterations per group.
    """
    return df.groupby(group_by).agg(
        mean_ar=("approximation_ratio", "mean"),
        std_ar=("approximation_ratio", "std"),
        best_ar=("approximation_ratio", "max"),
        mean_n_repaired=("n_repaired", "mean"),
        mean_iterations=("n_iterations", "mean"),
        n_runs=("approximation_ratio", "count"),
    ).round(4)
