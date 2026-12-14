"""
qubo_unbalanced.py
==================
CAP QUBO with unbalanced penalization of the capacity constraints
(Montanez-Barrera et al., Quantum Sci. Technol. 9(2), 2024).

For each bin j, define the slack
    h_j(x) = C_j - sum_i d_i x_ij        (feasible  <=>  h_j >= 0)
and replace the squared-equality penalty lambda*(sum d x - C)^2 with
    -lam1 * h_j  +  lam2 * h_j^2
a quadratic approximation of exp(-h_j): large for overloads (h_j < 0),
mild for slack (h_j > 0). No slack qubits are needed.

Energy (to minimize):
    E(x) = -sum_ij p_ij x_ij
           + sum_j ( -lam1 h_j + lam2 h_j^2 )
           + lam_onehot * sum_i ( sum_j x_ij - 1 )^2        (optional)

With the XY-mixer ansatz the one-hot term is constant on the reachable
subspace, so it is left out by default (lam_onehot = 0): it would only add
RZZ gates without changing the phases that matter.

Returns an upper-triangular Q and a constant, so E(x) = x^T Q x + const,
compatible with src.qubo_builder.qubo_to_ising.
"""

from __future__ import annotations

import numpy as np


def build_qubo_unbalanced(instance, lam1: float, lam2: float,
                          lam_onehot: float = 0.0):
    n  = int(instance.n_items)
    m  = int(instance.n_bins)
    P  = np.asarray(instance.profit,   dtype=float)
    d  = np.asarray(instance.demand,   dtype=float)
    C  = np.asarray(instance.capacity, dtype=float)
    nv = n * m

    def v(i, j):
        return i * m + j

    Q     = np.zeros((nv, nv))
    const = 0.0

    # Objective: maximize profit -> minimize negative profit
    for i in range(n):
        for j in range(m):
            Q[v(i, j), v(i, j)] -= P[i, j]

    # Capacity: -lam1*h + lam2*h^2,  h = C_j - sum_i d_i x_ij
    for j in range(m):
        for i in range(n):
            a = v(i, j)
            Q[a, a] += lam2 * (d[i] ** 2 - 2.0 * C[j] * d[i]) + lam1 * d[i]
        for i in range(n):
            for k in range(i + 1, n):
                Q[v(i, j), v(k, j)] += 2.0 * lam2 * d[i] * d[k]
        const += lam2 * C[j] ** 2 - lam1 * C[j]

    # Optional one-hot penalty (constant on the XY-reachable subspace)
    if lam_onehot:
        for i in range(n):
            for j in range(m):
                Q[v(i, j), v(i, j)] -= lam_onehot
                for l in range(j + 1, m):
                    Q[v(i, j), v(i, l)] += 2.0 * lam_onehot
            const += lam_onehot

    meta = {"n_items": n, "n_bins": m, "n_vars": nv,
            "formulation": "unbalanced", "lam1": lam1, "lam2": lam2,
            "lam_onehot": lam_onehot}
    return Q, const, meta


def energy_direct(x, instance, lam1: float, lam2: float,
                  lam_onehot: float = 0.0) -> float:
    """Reference energy computed straight from the definition (for tests)."""
    n, m = int(instance.n_items), int(instance.n_bins)
    X = np.asarray(x, dtype=float).reshape(n, m)
    P = np.asarray(instance.profit,   dtype=float)
    d = np.asarray(instance.demand,   dtype=float)
    C = np.asarray(instance.capacity, dtype=float)
    h = C - d @ X
    e = -float((P * X).sum()) + float((-lam1 * h + lam2 * h ** 2).sum())
    if lam_onehot:
        e += lam_onehot * float(((X.sum(axis=1) - 1) ** 2).sum())
    return e
