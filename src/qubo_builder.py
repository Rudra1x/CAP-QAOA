"""
qubo_builder.py
===============
Converts a CAP instance into a QUBO matrix and Ising Hamiltonian.

All formulas are derived in docs/formulation.md.
This file is the canonical implementation of those formulas.
Do not change any formula here without updating formulation.md first.

Convention
----------
- QUBO matrix Q is upper triangular (Q[a][b] set only for a <= b)
- Energy: E(x) = x^T Q x = Σ_a Q[a][a]·x[a] + Σ_{a<b} Q[a][b]·x[a]·x[b]
- Sign: minimization throughout (profit negated in objective term)
- Variable index: v(i, j) = i * n_bins + j  (formulation.md Section 11.6)

References
----------
- Formulation.md Sections 2.2, 2.3, 2.4, 2.5, 2.6, 3.1, 3.2
"""

from __future__ import annotations

from typing import Optional

import dimod
import numpy as np


# ── Variable index ────────────────────────────────────────────────────────────

def v(i: int, j: int, n_bins: int) -> int:
    """
    Flat QUBO variable index for item i assigned to bin j.
    Follows formulation.md Section 11.6.

    Parameters
    ----------
    i      : item index (0 to n_items-1)
    j      : bin index  (0 to n_bins-1)
    n_bins : number of bins (fixed at 4 in this study)

    Returns
    -------
    int — flat index in [0, n_items * n_bins)
    """
    return i * n_bins + j


# ── QUBO builder ──────────────────────────────────────────────────────────────

def build_qubo(
    instance,
    lambda_c1: Optional[float] = None,
    lambda_c2: Optional[float] = None,
) -> tuple[np.ndarray, dict]:
    """
    Build the QUBO matrix Q for a CAP instance.

    Formulation (formulation.md Section 2.3):
      - Term 1 (objective): Q[v(i,j)][v(i,j)] -= profit[i][j]
      - Term 2 (C1 one-hot): λ_C1 penalty on each item's bin variables
      - Term 3 (C2 capacity): λ_C2 penalty on each bin's load

    Parameters
    ----------
    instance : CAPInstance or dict
        Must expose: profit, demand, capacity, n_items, n_bins.
    lambda_c1 : float, optional
        C1 penalty weight. If None, auto-set from formulation.md Section 2.4.
    lambda_c2 : float, optional
        C2 penalty weight. If None, auto-set from formulation.md Section 2.4.

    Returns
    -------
    Q : np.ndarray, shape (n_vars, n_vars)
        Upper triangular QUBO matrix.
    meta : dict
        n_vars, n_items, n_bins, variable_map, lambda_c1, lambda_c2, qubo_offset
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

    n_vars = n_items * n_bins
    Q      = np.zeros((n_vars, n_vars), dtype=np.float64)

    # ── Penalty weights (formulation.md Section 2.4) ──────────────────────────
    max_profit = float(np.abs(profit).max())
    if lambda_c1 is None:
        lambda_c1 = 1.1 * max_profit * n_bins
    if lambda_c2 is None:
        lambda_c2 = 1.1 * max_profit

    # ── Term 1: Objective — negate profit (minimization convention) ───────────
    # Q[v(i,j)][v(i,j)] -= profit[i][j]
    for i in range(n_items):
        for j in range(n_bins):
            Q[v(i, j, n_bins), v(i, j, n_bins)] -= profit[i, j]

    # ── Term 2: C1 penalty — one-hot per item ─────────────────────────────────
    # Penalty: λ_C1 · (Σ_j x[i][j] - 1)²
    # Expanded (using x² = x for binary):
    #   diagonal: λ_C1 · (1 - 2) per variable  →  -λ_C1
    #   off-diagonal (j < k): λ_C1 · 2 per pair
    # Constant λ_C1 · 1 absorbed into qubo_offset below.
    for i in range(n_items):
        for j in range(n_bins):
            Q[v(i, j, n_bins), v(i, j, n_bins)] += lambda_c1 * (1 - 2)  # = -λ_C1
            for k in range(j + 1, n_bins):
                Q[v(i, j, n_bins), v(i, k, n_bins)] += lambda_c1 * 2

    # ── Term 3: C2 penalty — capacity per bin ─────────────────────────────────
    # Penalty: λ_C2 · (Σ_i demand[i]·x[i][j] - capacity[j])²
    # Expanded:
    #   diagonal: λ_C2 · (demand[i]² - 2·capacity[j]·demand[i]) per variable
    #   off-diagonal (i < k, same bin j): λ_C2 · 2·demand[i]·demand[k]
    # Constant λ_C2 · capacity[j]² absorbed into qubo_offset below.
    for j in range(n_bins):
        for i in range(n_items):
            Q[v(i, j, n_bins), v(i, j, n_bins)] += (
                lambda_c2 * (demand[i] ** 2 - 2.0 * capacity[j] * demand[i])
            )
            for k in range(i + 1, n_items):
                Q[v(i, j, n_bins), v(k, j, n_bins)] += (
                    lambda_c2 * 2.0 * demand[i] * demand[k]
                )

    # ── QUBO offset (penalty constants not stored in Q) ───────────────────────
    # From C1: Σ_i λ_C1 · 1  (one constant per item)
    # From C2: Σ_j λ_C2 · capacity[j]²
    qubo_offset = (
        n_items * lambda_c1
        + lambda_c2 * float(np.sum(capacity ** 2))
    )

    meta = {
        "n_vars":       n_vars,
        "n_items":      n_items,
        "n_bins":       n_bins,
        "variable_map": {(i, j): v(i, j, n_bins)
                         for i in range(n_items)
                         for j in range(n_bins)},
        "lambda_c1":    lambda_c1,
        "lambda_c2":    lambda_c2,
        "qubo_offset":  qubo_offset,
    }
    return Q, meta


# ── Ising transformation ──────────────────────────────────────────────────────

def qubo_to_ising(
    Q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Convert upper triangular QUBO to Ising Hamiltonian (J, h, offset).

    Substitution: x_a = (1 - σ^z_a) / 2
    See derivation in formulation.md Section 3.1 and corrected formulas
    in Section 3.2.

    Formulas (verified against test cases in formulation.md):
        J[a][b]  =  Q[a][b] / 4                        (a < b)
        h[a]     =  -Q[a][a]/2
                    - Σ_{b>a} Q[a][b]/4
                    - Σ_{b<a} Q[b][a]/4
        offset   =  Σ_a Q[a][a]/2  +  Σ_{a<b} Q[a][b]/4

    Parameters
    ----------
    Q : np.ndarray, shape (n_vars, n_vars)
        Upper triangular QUBO matrix.

    Returns
    -------
    J      : np.ndarray, shape (n_vars, n_vars)  — symmetric coupling matrix
    h      : np.ndarray, shape (n_vars,)         — local fields
    offset : float                               — constant energy offset
    """
    n = Q.shape[0]
    J      = np.zeros((n, n), dtype=np.float64)
    h      = np.zeros(n,      dtype=np.float64)
    offset = 0.0

    for a in range(n):
        # Diagonal term Q[a][a]
        h[a]     -= Q[a, a] / 2.0
        offset   += Q[a, a] / 2.0

        # Off-diagonal terms Q[a][b] where a < b (upper triangular)
        for b in range(a + 1, n):
            if Q[a, b] == 0.0:
                continue
            J[a, b] += Q[a, b] / 4.0
            J[b, a] += Q[a, b] / 4.0   # symmetric
            h[a]    -= Q[a, b] / 4.0
            h[b]    -= Q[a, b] / 4.0
            offset  += Q[a, b] / 4.0

    return J, h, float(offset)


# ── Spectral gap ──────────────────────────────────────────────────────────────

def compute_spectral_gap(Q: np.ndarray) -> float:
    """
    Compute the spectral gap of the QUBO matrix.

    Defined as λ_1 - λ_0 where λ_0 ≤ λ_1 ≤ ... are eigenvalues of the
    symmetrized matrix Q_sym = Q + Q^T - diag(Q).

    A larger gap means the ground state is more distinguishable from
    excited states. Accepted range for this study: [0.05, 0.50]
    (formulation.md Section 9.2).

    Note: Symmetrization is used ONLY for spectral analysis.
    Energy computation always uses the upper triangular Q directly.

    Parameters
    ----------
    Q : np.ndarray
        Upper triangular QUBO matrix.

    Returns
    -------
    float — spectral gap (λ_1 - λ_0)
    """
    Q_sym = Q + Q.T - np.diag(np.diag(Q))
    eigenvalues = np.linalg.eigvalsh(Q_sym)   # returns sorted ascending
    return float(eigenvalues[1] - eigenvalues[0])


# ── Energy evaluation ─────────────────────────────────────────────────────────

def evaluate_qubo(Q: np.ndarray, x: np.ndarray) -> float:
    """
    Evaluate QUBO energy for a binary vector x.

    E(x) = x^T Q x = Σ_a Q[a][a]·x[a] + Σ_{a<b} Q[a][b]·x[a]·x[b]

    Parameters
    ----------
    Q : np.ndarray
        Upper triangular QUBO matrix.
    x : np.ndarray
        Binary vector {0, 1}^n_vars.

    Returns
    -------
    float
    """
    # Vectorized: x^T Q x — works for both upper triangular and symmetric Q
    # because x·Q·x and x·Q^T·x differ only in off-diagonal double-counting,
    # and for upper triangular Q the upper half is what we want
    return float(x @ Q @ x)


def evaluate_ising(
    J: np.ndarray,
    h: np.ndarray,
    offset: float,
    sigma: np.ndarray,
) -> float:
    """
    Evaluate Ising energy for a spin vector sigma ∈ {-1, +1}^n.

    H(σ) = Σ_{a<b} J[a][b]·σ_a·σ_b  +  Σ_a h[a]·σ_a  +  offset

    Parameters
    ----------
    J      : np.ndarray, symmetric coupling matrix
    h      : np.ndarray, local fields
    offset : float
    sigma  : np.ndarray, spin vector {-1, +1}^n

    Returns
    -------
    float
    """
    return float(0.5 * sigma @ J @ sigma + h @ sigma + offset)
    # Note: 0.5 factor because J is symmetric — σ@J@σ counts each pair twice


# ── Feasibility check ─────────────────────────────────────────────────────────

def is_feasible(
    x:        np.ndarray,
    meta:     dict,
    demand:   np.ndarray,
    capacity: np.ndarray,
    tolerance: float = 1e-6,
) -> bool:
    """
    Check whether a binary assignment x satisfies CAP constraints.

    C1: Σ_j x[i][j] ≤ 1   for each item i     (one bin per item)
    C2: Σ_i d_i·x[i][j] ≤ capacity[j]+ε  for each bin j  (capacity)

    Tolerance ε = 1e-6 (fixed per formulation.md Section 2.6, Decision 3).

    Parameters
    ----------
    x        : np.ndarray, binary vector length n_vars
    meta     : dict from build_qubo — contains n_items, n_bins, variable_map
    demand   : np.ndarray, shape (n_items,)
    capacity : np.ndarray, shape (n_bins,)
    tolerance: float, capacity slack for floating point (fixed at 1e-6)

    Returns
    -------
    bool
    """
    n_items = meta["n_items"]
    n_bins  = meta["n_bins"]

    # C1: one-hot check
    for i in range(n_items):
        assigned = sum(int(round(x[v(i, j, n_bins)])) for j in range(n_bins))
        if assigned > 1:
            return False

    # C2: capacity check
    for j in range(n_bins):
        load = sum(demand[i] * x[v(i, j, n_bins)] for i in range(n_items))
        if load > capacity[j] + tolerance:
            return False

    return True


# ── dimod BQM for quantum-inspired samplers ───────────────────────────────────

def build_bqm(
    instance,
    lambda_c1: Optional[float] = None,
    lambda_c2: Optional[float] = None,
) -> dimod.BinaryQuadraticModel:
    """
    Build a dimod BinaryQuadraticModel from a CAP instance.

    Used by quantum-inspired solvers (SA-QUBO, SQA-QUBO, Population Annealing)
    that accept a dimod BQM as input.

    Parameters
    ----------
    instance  : CAPInstance or dict
    lambda_c1 : float, optional — C1 penalty weight (auto if None)
    lambda_c2 : float, optional — C2 penalty weight (auto if None)

    Returns
    -------
    dimod.BinaryQuadraticModel (BINARY vartype)
    """
    Q, _ = build_qubo(instance, lambda_c1=lambda_c1, lambda_c2=lambda_c2)
    n    = Q.shape[0]

    linear    = {a: float(Q[a, a]) for a in range(n)}
    quadratic = {
        (a, b): float(Q[a, b])
        for a in range(n)
        for b in range(a + 1, n)
        if Q[a, b] != 0.0
    }

    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


# ── Conversion utilities ──────────────────────────────────────────────────────

def x_to_assignment(x: np.ndarray, meta: dict) -> dict[int, int]:
    """
    Convert a binary vector x to a {item: bin} assignment dict.

    Parameters
    ----------
    x    : np.ndarray, binary vector length n_vars
    meta : dict from build_qubo

    Returns
    -------
    dict {item_i: bin_j} — bin_j = -1 if item_i is unassigned
    """
    n_items = meta["n_items"]
    n_bins  = meta["n_bins"]
    assignment = {}
    for i in range(n_items):
        assignment[i] = -1
        for j in range(n_bins):
            if x[v(i, j, n_bins)] > 0.5:
                assignment[i] = j
                break
    return assignment


def assignment_to_x(assignment: dict, meta: dict) -> np.ndarray:
    """
    Convert a {item: bin} assignment dict to a binary vector x.

    Parameters
    ----------
    assignment : dict {item_i: bin_j} — bin_j = -1 means unassigned
    meta       : dict from build_qubo

    Returns
    -------
    np.ndarray, shape (n_vars,), dtype float64
    """
    n_items = meta["n_items"]
    n_bins  = meta["n_bins"]
    x = np.zeros(n_items * n_bins, dtype=np.float64)
    for i, j in assignment.items():
        if j >= 0:
            x[v(i, j, n_bins)] = 1.0
    return x


def sigma_to_x(sigma: np.ndarray) -> np.ndarray:
    """Convert Ising spin vector σ ∈ {-1,+1}^n to binary x ∈ {0,1}^n."""
    return (1.0 - sigma) / 2.0


def x_to_sigma(x: np.ndarray) -> np.ndarray:
    """Convert binary vector x ∈ {0,1}^n to Ising spins σ ∈ {-1,+1}^n."""
    return 1.0 - 2.0 * x
