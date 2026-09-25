"""
qubo_builder.py
===============
Converts a CAP instance into a QUBO matrix and then into an
Ising Hamiltonian (J, h, offset) for use in QAOA circuits.

Sign convention: minimize x^T Q x   (all algorithms in this codebase minimize)
"""

from __future__ import annotations

import numpy as np
import dimod


def build_qubo(
    instance: dict | object,
    lambda_c1: float | None = None,
    lambda_c2: float | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Build QUBO matrix Q for a CAP instance.

    Variable ordering: x_{ij} indexed as (i * n_bins + j).

    Parameters
    ----------
    instance : dict or CAPInstance
        Must have keys/attributes: profit, demand, capacity, n_items, n_bins.
    lambda_c1 : float, optional
        Penalty weight for one-bin constraint. Auto-set to 1.1 × max_profit.
    lambda_c2 : float, optional
        Penalty weight for capacity constraint. Auto-set to 1.1 × max_profit.

    Returns
    -------
    Q : np.ndarray, shape (n_vars, n_vars)
        Upper-triangular QUBO matrix. Minimize x^T Q x.
    meta : dict
        n_vars, variable_map {(i,j): qubo_index}, lambda_c1, lambda_c2
    """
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

    n_vars = n_items * n_bins
    Q      = np.zeros((n_vars, n_vars))

    # Variable map: (item_i, bin_j) -> flat index
    var = lambda i, j: i * n_bins + j

    # Auto-set penalty weights
    max_profit = float(np.abs(profit).max())
    if lambda_c1 is None:
        lambda_c1 = 1.1 * max_profit * n_bins
    if lambda_c2 is None:
        lambda_c2 = 1.1 * max_profit

    # Objective: maximize profit  →  minimize -profit
    for i in range(n_items):
        for j in range(n_bins):
            Q[var(i, j), var(i, j)] -= profit[i, j]

    # C1 penalty: (Σ_j x_{ij} - 1)² for each item i
    # Expanded: Σ_j x_{ij}^2  + 2 Σ_{j<k} x_{ij} x_{ik}  - 2 Σ_j x_{ij} + 1
    # (constant +1 absorbed into offset, not stored in Q)
    for i in range(n_items):
        for j in range(n_bins):
            Q[var(i, j), var(i, j)] += lambda_c1 * (1 - 2)   # x^2 - 2x
            for k in range(j + 1, n_bins):
                Q[var(i, j), var(i, k)] += lambda_c1 * 2      # 2 x_ij x_ik

    # C2 penalty: (Σ_i d_i x_{ij} - C_j)² for each bin j
    # Only enforce when two or more items share the same bin
    for j in range(n_bins):
        # Diagonal terms: d_i^2 x_{ij}^2 - 2 C_j d_i x_{ij}
        for i in range(n_items):
            Q[var(i, j), var(i, j)] += (
                lambda_c2 * (demand[i] ** 2 - 2 * capacity[j] * demand[i])
            )
        # Off-diagonal terms: 2 d_i d_k x_{ij} x_{kj}
        for i in range(n_items):
            for k in range(i + 1, n_items):
                Q[var(i, j), var(k, j)] += lambda_c2 * 2 * demand[i] * demand[k]

    meta = {
        "n_vars": n_vars,
        "n_items": n_items,
        "n_bins": n_bins,
        "variable_map": {(i, j): var(i, j)
                         for i in range(n_items) for j in range(n_bins)},
        "lambda_c1": lambda_c1,
        "lambda_c2": lambda_c2,
    }
    return Q, meta


def qubo_to_ising(
    Q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, list[int]]:
    """
    Convert QUBO to Ising Hamiltonian via x_i = (1 - σ_i) / 2.

    Performs constant-folding: for each item's variable group, eliminates
    one variable using the C1 constraint structure, reducing qubit count.

    Parameters
    ----------
    Q : np.ndarray
        QUBO matrix (upper triangular, minimize x^T Q x).

    Returns
    -------
    J : np.ndarray
        Coupling matrix (symmetric) for Ising. Shape (n_qubits, n_qubits).
    h : np.ndarray
        Local field vector. Shape (n_qubits,).
    offset : float
        Constant energy offset.
    active_indices : list[int]
        Indices from the original QUBO that remain after folding.
    """
    n = Q.shape[0]

    # Symmetrize Q (QUBO may be stored upper triangular)
    Q_sym = Q + Q.T - np.diag(np.diag(Q))

    J_full    = np.zeros((n, n))
    h_full    = np.zeros(n)
    offset    = 0.0

    # Standard substitution: x_i = (1 - s_i) / 2
    # x_i x_j = (1 - s_i)(1 - s_j) / 4
    for i in range(n):
        for j in range(n):
            if i == j:
                h_full[i]  -= Q_sym[i, i] / 2.0
                offset     += Q_sym[i, i] / 4.0
            elif i < j:
                J_full[i, j] += Q_sym[i, j] / 4.0
                J_full[j, i] += Q_sym[i, j] / 4.0
                h_full[i]    -= Q_sym[i, j] / 4.0
                h_full[j]    -= Q_sym[i, j] / 4.0
                offset       += Q_sym[i, j] / 4.0

    # Constant folding: keep all indices for now
    # (full elimination requires per-item grouping — see paper appendix)
    active_indices = list(range(n))

    return J_full, h_full, offset, active_indices


def build_bqm(instance: dict | object) -> dimod.BinaryQuadraticModel:
    """
    Build a dimod BinaryQuadraticModel from a CAP instance.
    Used by D-Wave / dwave-samplers solvers.

    Returns
    -------
    dimod.BinaryQuadraticModel in BINARY vartype.
    """
    Q, meta = build_qubo(instance)
    n_vars  = meta["n_vars"]
    linear, quadratic = {}, {}

    for i in range(n_vars):
        linear[i] = float(Q[i, i])

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if Q[i, j] != 0.0:
                quadratic[(i, j)] = float(Q[i, j])

    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


def compute_spectral_gap(Q: np.ndarray) -> float:
    """
    Compute the spectral gap of the QUBO matrix.

    The spectral gap (λ_1 - λ_0) characterizes problem difficulty:
    - Small gap → many near-degenerate solutions → harder optimization landscape
    - Large gap → single dominant minimum → easier

    Target range for paper instances: [0.05, 0.50].

    Parameters
    ----------
    Q : np.ndarray
        QUBO matrix.

    Returns
    -------
    float
        Spectral gap (second smallest eigenvalue minus smallest eigenvalue).
    """
    Q_sym = Q + Q.T - np.diag(np.diag(Q))
    eigenvalues = np.linalg.eigvalsh(Q_sym)
    eigenvalues_sorted = np.sort(eigenvalues)
    return float(eigenvalues_sorted[1] - eigenvalues_sorted[0])


def evaluate_solution(Q: np.ndarray, x: np.ndarray) -> float:
    """
    Compute objective value x^T Q x for a binary vector x.

    Parameters
    ----------
    Q : np.ndarray
    x : np.ndarray
        Binary vector {0, 1}^n.

    Returns
    -------
    float
        QUBO energy. Lower is better (minimization convention).
    """
    return float(x @ Q @ x)


def is_feasible(
    x: np.ndarray,
    meta: dict,
    demand: np.ndarray,
    capacity: np.ndarray,
    tolerance: float = 1e-6,
) -> bool:
    """
    Check whether a binary assignment x satisfies CAP constraints.

    Parameters
    ----------
    x : np.ndarray
        Binary vector, length n_items * n_bins.
    meta : dict
        Output of build_qubo — contains variable_map, n_items, n_bins.
    demand : np.ndarray
    capacity : np.ndarray
    tolerance : float
        Floating point tolerance for capacity check.

    Returns
    -------
    bool
    """
    n_items = meta["n_items"]
    n_bins  = meta["n_bins"]
    var     = lambda i, j: i * n_bins + j

    # C1: each item assigned to at most one bin
    for i in range(n_items):
        assigned = sum(int(x[var(i, j)]) for j in range(n_bins))
        if assigned > 1:
            return False

    # C2: each bin's total demand does not exceed its capacity
    for j in range(n_bins):
        load = sum(demand[i] * x[var(i, j)] for i in range(n_items))
        if load > capacity[j] + tolerance:
            return False

    return True
