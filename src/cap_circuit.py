"""
cap_circuit.py
==============
Shared circuit and decoding helpers for the CAP QAOA pipeline.

W-state initialization
----------------------
Each item's qubit group starts in the W state: an equal superposition
over its m one-hot states, (|10..0> + |01..0> + ... + |00..1>) / sqrt(m).

Why: starting from a single basis state makes the p=1 cost layer a global
phase (gamma has no effect) and, if that basis state is the MILP optimum,
places the answer in the input. The W state avoids both problems while
staying inside the one-hot subspace preserved by the XY mixer.

Construction (linear chain, exact):
    X on q0, then for k = 0..m-2:
        CRY(theta_k) control q_k, target q_{k+1},  theta_k = 2*arccos(sqrt(1/(m-k)))
        CX control q_{k+1}, target q_k

Feasibility
-----------
A bitstring is feasible for CAP when every item is in at most one bin
AND no bin exceeds capacity. Profit/AR must only be computed on feasible
bitstrings.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit


# ── W state ───────────────────────────────────────────────────────────────────

def spread_w(qc: QuantumCircuit, qubits: list[int]) -> None:
    """Turn |1>|0>...|0> on `qubits` into the W state.

    Precondition: qubits[0] is already |1> and the rest are |0>.
    """
    m = len(qubits)
    for k in range(m - 1):
        theta = 2.0 * np.arccos(np.sqrt(1.0 / (m - k)))
        qc.cry(theta, qubits[k], qubits[k + 1])
        qc.cx(qubits[k + 1], qubits[k])


def prepare_w_state(qc: QuantumCircuit, qubits: list[int]) -> None:
    """Prepare the W state on `qubits`, which must all start in |0>."""
    qc.x(qubits[0])
    spread_w(qc, qubits)


def group_qubits(i: int, n_bins: int, layout: dict | None = None) -> list[int]:
    """Qubit indices for item i (flat index a = i*n_bins + j)."""
    if layout is not None:
        return list(layout[i])
    return [i * n_bins + j for j in range(n_bins)]


# ── Decoding and feasibility ─────────────────────────────────────────────────

def bitstring_to_x(bitstring: str) -> np.ndarray:
    """Qiskit bitstrings are little-endian: rightmost char = qubit 0."""
    return np.array([int(b) for b in reversed(bitstring)], dtype=float)


def _as_matrix(x: np.ndarray, n_items: int, n_bins: int) -> np.ndarray:
    return np.asarray(x, dtype=float)[: n_items * n_bins].reshape(n_items, n_bins)


def one_hot_ok(x, n_items: int, n_bins: int) -> bool:
    """Each item in at most one bin."""
    return bool(np.all(_as_matrix(x, n_items, n_bins).sum(axis=1) <= 1))


def capacity_ok(x, instance, n_items: int, n_bins: int, tol: float = 1e-6) -> bool:
    """No bin load exceeds its capacity."""
    X      = _as_matrix(x, n_items, n_bins)
    demand = np.asarray(instance.demand, dtype=float)
    cap    = np.asarray(instance.capacity, dtype=float)
    return bool(np.all(demand @ X <= cap + tol))


def is_cap_feasible(x, instance, n_items: int, n_bins: int) -> bool:
    """Feasible under both CAP constraints."""
    return one_hot_ok(x, n_items, n_bins) and capacity_ok(x, instance, n_items, n_bins)


def profit_of(x, instance, n_items: int, n_bins: int) -> float:
    return float(np.sum(np.asarray(instance.profit) * _as_matrix(x, n_items, n_bins)))


def decode_counts_full(counts: dict, instance, n_items: int, n_bins: int,
                       optimal_profit: float | None = None) -> dict:
    """Decode measurement counts with both constraints checked.

    Returns
    -------
    best_profit          best profit among fully feasible shots (None if none)
    mean_feasible_profit mean profit over fully feasible shots (None if none)
    n_onehot_violations  shots violating the one-hot constraint
    n_capacity_only      shots that are one-hot but overload a bin
    n_feasible           fully feasible shots
    n_optimal            shots equal to the optimal profit (needs optimal_profit)
    n_shots              total shots
    """
    best, psum = None, 0.0
    n_oh = n_cap = n_feas = n_opt = total = 0
    for bitstring, count in counts.items():
        total += count
        x = bitstring_to_x(bitstring.replace(" ", ""))
        if not one_hot_ok(x, n_items, n_bins):
            n_oh += count
            continue
        if not capacity_ok(x, instance, n_items, n_bins):
            n_cap += count
            continue
        n_feas += count
        p = profit_of(x, instance, n_items, n_bins)
        psum += p * count
        if best is None or p > best:
            best = p
        if optimal_profit is not None and p >= optimal_profit - 1e-6:
            n_opt += count
    return {
        "best_profit":          best,
        "mean_feasible_profit": (psum / n_feas) if n_feas else None,
        "n_onehot_violations":  n_oh,
        "n_capacity_only":      n_cap,
        "n_feasible":           n_feas,
        "n_optimal":            n_opt,
        "n_shots":              total,
    }


def shot_metrics(counts: dict, instance, n_items: int, n_bins: int,
                 optimal_profit: float) -> dict:
    """Metrics that do not saturate with shot count.

    p_optimal        fraction of ALL shots that hit the optimal assignment
    feasible_frac    fraction of shots satisfying both constraints
    mean_feasible_ar mean (profit / optimum) over feasible shots
    best_ar          best feasible profit / optimum (saturates at large shots)
    """
    d = decode_counts_full(counts, instance, n_items, n_bins, optimal_profit)
    n = max(d["n_shots"], 1)
    return {
        "p_optimal":        d["n_optimal"] / n,
        "feasible_frac":    d["n_feasible"] / n,
        "mean_feasible_ar": (d["mean_feasible_profit"] / optimal_profit)
                            if d["mean_feasible_profit"] is not None else 0.0,
        "best_ar":          (d["best_profit"] / optimal_profit)
                            if d["best_profit"] is not None else 0.0,
        "n_onehot_violations": d["n_onehot_violations"],
        "n_capacity_only":     d["n_capacity_only"],
    }


# ── Fixed-angle circuit (validation and scripts) ─────────────────────────────

def build_fixed_qaoa_circuit(J, h, gamma: float, beta: float,
                             n_items: int, n_bins: int, n_vars: int) -> QuantumCircuit:
    """p=1 QAOA with W-state start, cost layer, XY mixer, measurement."""
    from itertools import combinations
    qc = QuantumCircuit(n_vars)
    for i in range(n_items):
        prepare_w_state(qc, group_qubits(i, n_bins))
    for a in range(n_vars):
        for b in range(a + 1, n_vars):
            if abs(J[a, b]) > 1e-10:
                qc.rzz(2.0 * float(J[a, b]) * gamma, a, b)
    for a in range(n_vars):
        if abs(h[a]) > 1e-10:
            qc.rz(2.0 * float(h[a]) * gamma, a)
    for i in range(n_items):
        for q_a, q_b in combinations(group_qubits(i, n_bins), 2):
            qc.rxx(2.0 * beta, q_a, q_b)
            qc.ryy(2.0 * beta, q_a, q_b)
    qc.measure_all()
    return qc
