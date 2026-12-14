"""
tests/test_cap_circuit.py
=========================
Verifies the initial-state fix before any rerun.

  1. W state has equal probability 1/m on each one-hot state, zero elsewhere.
  2. Capacity check rejects overloaded bins.
  3. After the patch, the p=1 QAOA output distribution depends on gamma
     (it did not before, when the circuit started in a basis state).
  4. The patched circuit no longer starts in the MILP solution.

Run: python -m pytest tests/test_cap_circuit.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from src.cap_circuit import prepare_w_state, capacity_ok, one_hot_ok, decode_counts_full
from data.generate_cap_instance import CAPInstance, load_instance


# ── 1. W state ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_w_state_probabilities(m):
    qc = QuantumCircuit(m)
    prepare_w_state(qc, list(range(m)))
    probs = Statevector(qc).probabilities_dict()
    one_hot = {format(1 << k, f"0{m}b") for k in range(m)}
    for bs, p in probs.items():
        if bs in one_hot:
            assert abs(p - 1 / m) < 1e-9, f"{bs}: {p} != 1/{m}"
        else:
            assert p < 1e-12, f"non-one-hot state {bs} has p={p}"


def test_w_state_two_groups_independent():
    qc = QuantumCircuit(8)
    prepare_w_state(qc, [0, 1, 2, 3])
    prepare_w_state(qc, [4, 5, 6, 7])
    probs = Statevector(qc).probabilities_dict()
    assert len([p for p in probs.values() if p > 1e-12]) == 16
    assert all(abs(p - 1 / 16) < 1e-9 for p in probs.values() if p > 1e-12)


# ── 2. Feasibility ────────────────────────────────────────────────────────────

@pytest.fixture
def tiny():
    return CAPInstance(
        n_items=2, n_bins=2,
        profit=np.array([[10., 2.], [3., 8.]]),
        demand=np.array([3., 3.]),
        capacity=np.array([5., 5.]),
        contention_ratio=0.6, seed=0,
    )


def test_capacity_rejects_overload(tiny):
    x = np.array([1., 0., 1., 0.])          # both items in bin 0: load 6 > 5
    assert one_hot_ok(x, 2, 2)
    assert not capacity_ok(x, tiny, 2, 2)


def test_capacity_accepts_valid(tiny):
    x = np.array([1., 0., 0., 1.])          # one item per bin
    assert capacity_ok(x, tiny, 2, 2)


def test_decode_counts_full_excludes_overload(tiny):
    # Qiskit bitstrings are reversed: x=[1,0,1,0] -> "0101", x=[1,0,0,1] -> "1001"
    counts = {"0101": 10, "1001": 5}
    out = decode_counts_full(counts, tiny, 2, 2)
    assert out["n_capacity_only"] == 10
    assert out["n_feasible"] == 5
    assert out["best_profit"] == 18.0     # 10 + 8, not the overloaded 13


# ── 3 & 4. Patched QAOA circuit ──────────────────────────────────────────────

def _final_probs(gamma, beta, instance, milp_assignment):
    from src.qaoa_solver import _build_qaoa_circuit_parameterized
    from src.qubo_builder import build_qubo, qubo_to_ising
    Q, meta = build_qubo(instance)
    J, h, _ = qubo_to_ising(Q)
    qc, params = _build_qaoa_circuit_parameterized(
        J, h, meta["n_items"], meta["n_bins"], None, meta["n_vars"], 1, milp_assignment,
    )
    qc = qc.assign_parameters(dict(zip(params, [gamma, beta])))
    qc.remove_final_measurements()
    return Statevector(qc).probabilities()


@pytest.fixture
def xs_instance():
    return load_instance("data/instances/cap_n3_m4_c07_s1.json")


def test_gamma_changes_distribution(xs_instance):
    from src.milp_solver import solve_milp
    milp = solve_milp(xs_instance)["assignment"]
    p_a = _final_probs(0.0, 0.4, xs_instance, milp)
    p_b = _final_probs(0.8, 0.4, xs_instance, milp)
    assert np.abs(p_a - p_b).sum() > 1e-3, (
        "Distribution does not depend on gamma — patch not applied?"
    )


def test_initial_state_is_not_milp_solution(xs_instance):
    from src.milp_solver import solve_milp
    res  = solve_milp(xs_instance)
    p0   = _final_probs(0.0, 0.0, xs_instance, res["assignment"])
    x    = np.asarray(res["x_vector"], dtype=int)
    idx  = int("".join(str(b) for b in reversed(x)), 2)
    assert p0[idx] < 0.5, (
        f"MILP solution has probability {p0[idx]:.3f} at gamma=beta=0 — "
        "circuit still starts in the answer"
    )
