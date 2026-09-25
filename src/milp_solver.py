"""
milp_solver.py
==============
Exact solver for the Capacitated Assignment Problem using PuLP + CBC.

Provides globally optimal solutions used as:
  - Ground truth for approximation ratio computation
  - Ising energy source for MILP warm-start initialization
  - Feasibility reference for heuristic output verification
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
from pulp import (
    LpProblem, LpVariable, LpMaximize,
    lpSum, LpStatus, value,
    PULP_CBC_CMD,
)


def solve_milp(
    instance: dict | object,
    time_limit: float = 300.0,
    verbose: bool = False,
) -> dict:
    """
    Solve the CAP exactly using MILP (PuLP + CBC solver).

    Parameters
    ----------
    instance : dict or CAPInstance
        Must have: profit, demand, capacity, n_items, n_bins.
    time_limit : float
        Maximum solver time in seconds.
    verbose : bool
        Print CBC output if True.

    Returns
    -------
    dict with keys:
        status          : str  ('Optimal', 'Infeasible', 'Time Limit')
        objective       : float  (maximized net profit)
        assignment      : dict  {item_i: bin_j}  (-1 = not assigned)
        runtime_s       : float
        ising_energy    : float  (energy of solution in Ising space, for warm-start)
        x_vector        : np.ndarray  binary assignment vector
    """
    # Unpack instance
    if hasattr(instance, "profit"):
        profit   = np.array(instance.profit)
        demand   = np.array(instance.demand)
        capacity = np.array(instance.capacity)
        n_items  = int(instance.n_items)
        n_bins   = int(instance.n_bins)
    else:
        profit   = np.array(instance["profit"])
        demand   = np.array(instance["demand"])
        capacity = np.array(instance["capacity"])
        n_items  = int(instance["n_items"])
        n_bins   = int(instance["n_bins"])

    t0 = time.perf_counter()

    # ── Build LP model ──────────────────────────────────────────────────────
    model = LpProblem("CAP", LpMaximize)

    # Decision variables: x[i][j] = 1 if item i → bin j
    x = {
        (i, j): LpVariable(f"x_{i}_{j}", cat="Binary")
        for i in range(n_items)
        for j in range(n_bins)
    }

    # Slack variables: s[i] = 1 if item i is not assigned to any bin
    s = {
        i: LpVariable(f"s_{i}", cat="Binary")
        for i in range(n_items)
    }

    # Objective: maximize net profit
    model += lpSum(profit[i, j] * x[i, j]
                   for i in range(n_items)
                   for j in range(n_bins))

    # C1: each item assigned to exactly one bin OR unassigned (slack)
    for i in range(n_items):
        model += lpSum(x[i, j] for j in range(n_bins)) + s[i] == 1

    # C2: capacity constraint per bin
    for j in range(n_bins):
        model += lpSum(demand[i] * x[i, j] for i in range(n_items)) <= capacity[j]

    # ── Solve ───────────────────────────────────────────────────────────────
    solver = PULP_CBC_CMD(timeLimit=time_limit, msg=1 if verbose else 0)
    model.solve(solver)

    runtime = time.perf_counter() - t0
    status  = LpStatus[model.status]

    if status not in ("Optimal", "Not Solved"):
        return {
            "status": status,
            "objective": None,
            "assignment": {},
            "runtime_s": runtime,
            "ising_energy": None,
            "x_vector": None,
        }

    # ── Extract solution ─────────────────────────────────────────────────────
    objective  = float(value(model.objective))
    assignment = {}
    x_vector   = np.zeros(n_items * n_bins)

    for i in range(n_items):
        assignment[i] = -1  # default: not assigned
        for j in range(n_bins):
            if value(x[i, j]) is not None and value(x[i, j]) > 0.5:
                assignment[i] = j
                x_vector[i * n_bins + j] = 1.0

    # Ising energy: E = Σ_i h_i (1 - 2 x_i) + Σ_{i<j} J_ij (1-2x_i)(1-2x_j)
    # Computed from x_vector for use as warm-start angle initialization
    ising_energy = _compute_ising_energy(x_vector)

    return {
        "status": "Optimal" if status == "Optimal" else "Time Limit",
        "objective": objective,
        "assignment": assignment,
        "runtime_s": runtime,
        "ising_energy": ising_energy,
        "x_vector": x_vector,
    }


def _compute_ising_energy(x_vector: np.ndarray) -> float:
    """
    Compute the Ising energy of a binary vector for warm-start initialization.

    Uses the simple mapping: E = -Σ_i (1 - 2 x_i) as a proxy for
    the Ising ground-state energy, scaled for angle initialization.

    In the full pipeline, this is replaced by computing x^T Q x
    and converting to Ising coordinates.
    """
    spins = 1 - 2 * x_vector   # {-1, +1}
    return float(np.sum(spins))


def certify_optimal(instance: dict | object, verbose: bool = False) -> float | None:
    """
    Run MILP and return the certified optimal value.
    Returns None if infeasible or time-limited.
    """
    result = solve_milp(instance, verbose=verbose)
    if result["status"] == "Optimal":
        return result["objective"]
    return None
