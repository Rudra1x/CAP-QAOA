"""
milp_solver.py
==============
Exact solver for the Capacitated Assignment Problem using PuLP + CBC.

Roles in the pipeline
---------------------
1. Certified optimal — denominator for all approximation ratio computations
2. Ising energy — initializes γ_0 for MILP warm-start (formulation.md Section 7.2)
3. Feasibility reference — ground truth for heuristic output validation

Design decisions (from Phase 3 proposal)
-----------------------------------------
- No objective shift: profit = revenue × (1 - cost_ratio) > 0 always,
  so CBC infeasibility misreport cannot occur in this formulation.
- Ising energy computed exactly via qubo_builder (not proxy).
- Time limit configurable, default 300s.

References
----------
- Formulation.md Sections 1.1, 2.4, 4.1, 11.5
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from pulp import (
    LpProblem, LpVariable, LpMaximize,
    lpSum, LpStatus, value,
    PULP_CBC_CMD,
)

# Import from sibling module — qubo_builder must exist before this runs
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.qubo_builder import (
    build_qubo,
    qubo_to_ising,
    evaluate_ising,
    x_to_sigma,
    x_to_assignment,
)


def solve_milp(
    instance,
    time_limit: float = 300.0,
    verbose:    bool  = False,
) -> dict:
    """
    Solve a CAP instance exactly using MILP (PuLP + CBC).

    Parameters
    ----------
    instance : CAPInstance or dict
        Must expose: profit, demand, capacity, n_items, n_bins.
    time_limit : float
        Maximum CBC solver time in seconds. Default 300s.
    verbose : bool
        If True, print CBC solver output.

    Returns
    -------
    dict with keys (formulation.md Section 11.5):
        status       : str    "Optimal" | "Infeasible" | "Time Limit" | "Not Solved"
        objective    : float  MILP-certified optimal objective value (or None)
        assignment   : dict   {item_i: bin_j}  bin_j=-1 means unassigned
        x_vector     : ndarray  binary assignment vector length n_vars (or None)
        runtime_s    : float  wall-clock time
        ising_energy : float  H(σ) at MILP solution — for QAOA warm-start (or None)
        lambda_c1    : float  C1 penalty weight used in QUBO build
        lambda_c2    : float  C2 penalty weight used in QUBO build
    """
    # ── Unpack instance ───────────────────────────────────────────────────────
    if hasattr(instance, "profit"):
        profit   = np.asarray(instance.profit,   dtype=np.float64)
        demand   = np.asarray(instance.demand,   dtype=np.float64)
        capacity = np.asarray(instance.capacity, dtype=np.float64)
        n_items  = int(instance.n_items)
        n_bins   = int(instance.n_bins)
    else:
        profit   = np.asarray(instance["profit"],   dtype=np.float64)
        demand   = np.asarray(instance["demand"],   dtype=np.float64)
        capacity = np.asarray(instance["capacity"], dtype=np.float64)
        n_items  = int(instance["n_items"])
        n_bins   = int(instance["n_bins"])

    t0 = time.perf_counter()

    # ── Build LP model ────────────────────────────────────────────────────────
    model = LpProblem("CAP", LpMaximize)

    # Binary decision variables: x[i][j] = 1 if item i → bin j
    x = {
        (i, j): LpVariable(f"x_{i}_{j}", cat="Binary")
        for i in range(n_items)
        for j in range(n_bins)
    }

    # ── Objective: maximize total profit ─────────────────────────────────────
    model += lpSum(
        profit[i, j] * x[i, j]
        for i in range(n_items)
        for j in range(n_bins)
    )

    # ── C1: each item assigned to at most one bin ─────────────────────────────
    # Formulation.md Section 1.1: Σ_j x[i][j] ≤ 1
    for i in range(n_items):
        model += lpSum(x[i, j] for j in range(n_bins)) <= 1

    # ── C2: bin capacity not exceeded ────────────────────────────────────────
    # Formulation.md Section 1.1: Σ_i demand[i]·x[i][j] ≤ capacity[j]
    for j in range(n_bins):
        model += lpSum(demand[i] * x[i, j] for i in range(n_items)) <= capacity[j]

    # ── Solve ─────────────────────────────────────────────────────────────────
    solver = PULP_CBC_CMD(
        timeLimit = time_limit,
        msg       = 1 if verbose else 0,
    )
    model.solve(solver)

    runtime  = time.perf_counter() - t0
    lp_status = LpStatus[model.status]

    # ── Map PuLP status to our convention ─────────────────────────────────────
    if lp_status == "Optimal":
        status = "Optimal"
    elif lp_status == "Infeasible":
        status = "Infeasible"
    elif lp_status in ("Not Solved", "Undefined"):
        status = "Time Limit"
    else:
        status = lp_status

    # ── Non-optimal early return ───────────────────────────────────────────────
    if status != "Optimal":
        return {
            "status":       status,
            "objective":    None,
            "assignment":   {},
            "x_vector":     None,
            "runtime_s":    round(runtime, 4),
            "ising_energy": None,
            "lambda_c1":    None,
            "lambda_c2":    None,
        }

    # ── Extract solution ───────────────────────────────────────────────────────
    objective = float(value(model.objective))
    n_vars    = n_items * n_bins

    x_vec = np.zeros(n_vars, dtype=np.float64)
    for i in range(n_items):
        for j in range(n_bins):
            val = value(x[i, j])
            if val is not None and val > 0.5:
                x_vec[i * n_bins + j] = 1.0

    # assignment dict: {item_i: bin_j} or {item_i: -1} if unassigned
    # Build a temporary meta dict for x_to_assignment
    meta_tmp = {
        "n_items": n_items,
        "n_bins":  n_bins,
        "variable_map": {
            (i, j): i * n_bins + j
            for i in range(n_items)
            for j in range(n_bins)
        },
    }
    assignment = x_to_assignment(x_vec, meta_tmp)

    # ── Compute exact Ising energy for QAOA warm-start ────────────────────────
    # Build QUBO (same instance, same penalty weights), convert to Ising,
    # evaluate H(σ) at the MILP optimal solution.
    # This is the value used to initialize γ_0 in warm_start.py.
    Q, qubo_meta = build_qubo(instance)
    J, h, ising_offset = qubo_to_ising(Q)
    sigma        = x_to_sigma(x_vec)
    ising_energy = evaluate_ising(J, h, ising_offset, sigma)

    return {
        "status":       "Optimal",
        "objective":    objective,
        "assignment":   assignment,
        "x_vector":     x_vec,
        "runtime_s":    round(runtime, 4),
        "ising_energy": float(ising_energy),
        "lambda_c1":    qubo_meta["lambda_c1"],
        "lambda_c2":    qubo_meta["lambda_c2"],
    }


def certify_optimal(
    instance,
    verbose: bool = False,
) -> Optional[float]:
    """
    Run MILP and return the certified optimal value, or None if infeasible.

    Convenience wrapper used by verify_instances.py.

    Parameters
    ----------
    instance : CAPInstance or dict
    verbose  : bool

    Returns
    -------
    float or None
    """
    result = solve_milp(instance, verbose=verbose)
    if result["status"] == "Optimal":
        return result["objective"]
    return None
