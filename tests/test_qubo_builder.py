"""
tests/test_qubo_builder.py
==========================
Tests for src/qubo_builder.py.

The energy identity test (TestQuboToIsing::test_energy_identity) is the
most important: it verifies the corrected Ising formulas from formulation.md
Section 3.2 are implemented correctly. Any sign error in h or factor error
in offset will fail this test immediately.

Run: pytest tests/test_qubo_builder.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from data.generate_cap_instance import CAPInstance, generate_cap_instance
from src.qubo_builder import (
    build_qubo, qubo_to_ising, compute_spectral_gap,
    evaluate_qubo, evaluate_ising, is_feasible,
    build_bqm, x_to_assignment, assignment_to_x,
    x_to_sigma, sigma_to_x, v,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def tiny():
    """2-item, 2-bin instance. Small enough for hand verification."""
    return CAPInstance(
        n_items=2, n_bins=2,
        profit=np.array([[10., 2.], [3., 8.]]),
        demand=np.array([1., 1.]),
        capacity=np.array([5., 5.]),
        contention_ratio=0.5,
        seed=0,
    )


@pytest.fixture
def study():
    """Primary study instance: n=5, m=4, contention=0.7, seed=1."""
    return generate_cap_instance(5, 4, 0.7, 1)


# ── Variable index ────────────────────────────────────────────────────────────

class TestVIndex:
    def test_formula(self):
        assert v(0, 0, 4) == 0
        assert v(0, 3, 4) == 3
        assert v(1, 0, 4) == 4
        assert v(4, 3, 4) == 19

    def test_row_major(self):
        n_bins = 4
        for i in range(5):
            for j in range(n_bins):
                assert v(i, j, n_bins) == i * n_bins + j


# ── build_qubo ────────────────────────────────────────────────────────────────

class TestBuildQUBO:

    def test_shape_study(self, study):
        Q, meta = build_qubo(study)
        assert Q.shape == (20, 20)
        assert meta["n_vars"] == 20
        assert meta["n_items"] == 5
        assert meta["n_bins"] == 4

    def test_shape_tiny(self, tiny):
        Q, meta = build_qubo(tiny)
        assert Q.shape == (4, 4)

    def test_upper_triangular(self, study):
        """Q[a][b] must be 0 for a > b (upper triangular storage)."""
        Q, _ = build_qubo(study)
        n = Q.shape[0]
        for a in range(n):
            for b in range(a):  # lower triangle
                assert Q[a, b] == 0.0, f"Q[{a},{b}]={Q[a,b]} — lower triangle must be 0"

    def test_penalty_weights_auto(self, tiny):
        _, meta = build_qubo(tiny)
        max_profit  = 10.0
        assert abs(meta["lambda_c1"] - 1.1 * max_profit * 2) < 1e-9
        assert abs(meta["lambda_c2"] - 1.1 * max_profit)     < 1e-9

    def test_penalty_weights_manual_override(self, tiny):
        _, meta = build_qubo(tiny, lambda_c1=100.0, lambda_c2=50.0)
        assert meta["lambda_c1"] == 100.0
        assert meta["lambda_c2"] == 50.0

    def test_feasible_lower_energy_than_c1_violation(self, tiny):
        """A feasible solution must have lower energy than a C1-violating one."""
        Q, _ = build_qubo(tiny)
        x_ok  = np.array([1., 0., 0., 1.])   # item 0→bin 0, item 1→bin 1
        x_bad = np.array([1., 1., 0., 0.])   # item 0→both bins (C1 violation)
        assert evaluate_qubo(Q, x_ok) < evaluate_qubo(Q, x_bad)

    def test_variable_map(self, tiny):
        _, meta = build_qubo(tiny)
        vmap = meta["variable_map"]
        assert vmap[(0, 0)] == 0
        assert vmap[(0, 1)] == 1
        assert vmap[(1, 0)] == 2
        assert vmap[(1, 1)] == 3

    def test_accepts_dict_input(self, tiny):
        Q1, _ = build_qubo(tiny)
        Q2, _ = build_qubo(tiny.to_dict())
        np.testing.assert_array_almost_equal(Q1, Q2)

    def test_qubo_offset_positive(self, tiny):
        """Offset = penalty constants — must be large and positive."""
        _, meta = build_qubo(tiny)
        assert meta["qubo_offset"] > 0


# ── qubo_to_ising ─────────────────────────────────────────────────────────────

class TestQuboToIsing:

    def test_output_shapes_study(self, study):
        Q, _ = build_qubo(study)
        J, h, offset = qubo_to_ising(Q)
        assert J.shape == (20, 20)
        assert h.shape == (20,)
        assert isinstance(offset, float)

    def test_j_symmetric(self, study):
        Q, _ = build_qubo(study)
        J, _, _ = qubo_to_ising(Q)
        np.testing.assert_array_almost_equal(J, J.T, decimal=10)

    def test_energy_identity_tiny(self, tiny):
        """
        Critical correctness test (formulation.md Section 3.2 corrected formulas):
        For every binary vector x: x^T Q x == H(σ) + offset

        where σ = 1 - 2x  and  H(σ) = Σ J[a,b]σ_aσ_b + Σ h[a]σ_a.

        Fails immediately if sign of h or factor of offset is wrong.
        """
        Q, _  = build_qubo(tiny)
        J, h, offset = qubo_to_ising(Q)

        test_vectors = [
            np.zeros(4),                       # nothing assigned
            np.array([1., 0., 0., 1.]),        # item 0→bin 0, item 1→bin 1
            np.array([0., 1., 1., 0.]),        # item 0→bin 1, item 1→bin 0
            np.array([1., 0., 1., 0.]),        # both to bin 0
            np.array([0., 0., 1., 0.]),        # only item 1→bin 0
            np.array([1., 1., 0., 0.]),        # C1 violation
            np.ones(4),                        # all assigned (C1+C2 violation)
        ]
        for x in test_vectors:
            sigma   = x_to_sigma(x)
            qubo_e  = evaluate_qubo(Q, x)
            ising_e = evaluate_ising(J, h, offset, sigma)
            assert abs(qubo_e - ising_e) < 1e-6, (
                f"x={x}: QUBO={qubo_e:.6f}  Ising={ising_e:.6f}  "
                f"diff={abs(qubo_e - ising_e):.2e}"
            )

    def test_energy_identity_study(self, study):
        """Same identity test on the primary study instance (20 qubits)."""
        Q, _  = build_qubo(study)
        J, h, offset = qubo_to_ising(Q)

        rng = np.random.default_rng(42)
        for _ in range(10):
            x = rng.integers(0, 2, size=20).astype(np.float64)
            sigma   = x_to_sigma(x)
            qubo_e  = evaluate_qubo(Q, x)
            ising_e = evaluate_ising(J, h, offset, sigma)
            assert abs(qubo_e - ising_e) < 1e-4, (
                f"QUBO={qubo_e:.6f}  Ising={ising_e:.6f}  "
                f"diff={abs(qubo_e - ising_e):.2e}"
            )

    def test_h_includes_negative_entries(self, tiny):
        """
        h[a] = -Q[a][a]/2 - (off-diagonal terms)/4 → should be negative
        when Q has positive diagonal (which it does after penalty terms).
        """
        Q, _ = build_qubo(tiny)
        _, h, _ = qubo_to_ising(Q)
        assert np.any(h < 0), "h should contain negative values"

    def test_j_diagonal_zero(self, study):
        """J[a][a] must be 0 — no self-coupling in Ising."""
        Q, _ = build_qubo(study)
        J, _, _ = qubo_to_ising(Q)
        np.testing.assert_array_almost_equal(np.diag(J), np.zeros(20))


# ── compute_spectral_gap ──────────────────────────────────────────────────────

class TestSpectralGap:
    def test_positive(self, study):
        Q, _ = build_qubo(study)
        assert compute_spectral_gap(Q) > 0

    def test_returns_float(self, tiny):
        Q, _ = build_qubo(tiny)
        assert isinstance(compute_spectral_gap(Q), float)

    def test_second_minus_first(self, tiny):
        """Gap = λ_1 - λ_0, so it should be ≥ 0."""
        Q, _ = build_qubo(tiny)
        Q_sym = Q + Q.T - np.diag(np.diag(Q))
        eigs = np.sort(np.linalg.eigvalsh(Q_sym))
        expected = float(eigs[1] - eigs[0])
        assert abs(compute_spectral_gap(Q) - expected) < 1e-9


# ── evaluate_qubo ─────────────────────────────────────────────────────────────

class TestEvaluateQubo:
    def test_zero_vector(self, tiny):
        Q, _ = build_qubo(tiny)
        assert evaluate_qubo(Q, np.zeros(4)) == 0.0

    def test_single_assignment_uses_diagonal(self, tiny):
        """With one item assigned to one bin, only diagonal term contributes."""
        Q, _ = build_qubo(tiny)
        x = np.zeros(4)
        x[0] = 1.0                              # item 0 → bin 0
        assert abs(evaluate_qubo(Q, x) - Q[0, 0]) < 1e-9

    def test_symmetric_result(self, study):
        """evaluate_qubo should give same result whether Q is upper or full."""
        Q, _ = build_qubo(study)
        x = np.array([1., 0., 0., 0., 0., 0., 0., 0.,
                       0., 0., 0., 0., 0., 0., 0., 0.,
                       0., 0., 0., 0.])
        assert evaluate_qubo(Q, x) == Q[0, 0]


# ── is_feasible ───────────────────────────────────────────────────────────────

class TestIsFeasible:
    def test_empty_assignment_feasible(self, tiny):
        Q, meta = build_qubo(tiny)
        assert is_feasible(np.zeros(4), meta, tiny.demand, tiny.capacity)

    def test_valid_c1_and_c2_feasible(self, tiny):
        Q, meta = build_qubo(tiny)
        x = np.array([1., 0., 0., 1.])       # item 0→bin 0, item 1→bin 1
        assert is_feasible(x, meta, tiny.demand, tiny.capacity)

    def test_c1_double_assignment_infeasible(self, tiny):
        Q, meta = build_qubo(tiny)
        x = np.array([1., 1., 0., 0.])       # item 0→both bins
        assert not is_feasible(x, meta, tiny.demand, tiny.capacity)

    def test_c2_exceeded_infeasible(self):
        inst = CAPInstance(
            n_items=2, n_bins=2,
            profit=np.array([[5., 3.], [4., 2.]]),
            demand=np.array([8., 8.]),         # combined demand = 16
            capacity=np.array([1., 100.]),     # bin 0 capacity = 1 (violated)
            contention_ratio=0.9, seed=0,
        )
        Q, meta = build_qubo(inst)
        x = np.array([1., 0., 1., 0.])        # both items → bin 0 (demand=16 > cap=1)
        assert not is_feasible(x, meta, inst.demand, inst.capacity)


# ── build_bqm ─────────────────────────────────────────────────────────────────

class TestBuildBQM:
    def test_returns_binary_bqm(self, tiny):
        import dimod
        bqm = build_bqm(tiny)
        assert isinstance(bqm, dimod.BinaryQuadraticModel)
        assert bqm.vartype == dimod.BINARY

    def test_variable_count(self, tiny):
        bqm = build_bqm(tiny)
        assert len(bqm.variables) == 4  # n_items × n_bins = 2 × 2

    def test_variable_count_study(self, study):
        bqm = build_bqm(study)
        assert len(bqm.variables) == 20


# ── Conversion utilities ──────────────────────────────────────────────────────

class TestConversions:
    def test_assignment_round_trip(self, tiny):
        Q, meta = build_qubo(tiny)
        x = np.array([1., 0., 0., 1.])
        assignment = x_to_assignment(x, meta)
        x_back     = assignment_to_x(assignment, meta)
        np.testing.assert_array_equal(x, x_back)

    def test_unassigned_returns_minus_one(self, tiny):
        Q, meta = build_qubo(tiny)
        x          = np.zeros(4)
        assignment = x_to_assignment(x, meta)
        assert assignment[0] == -1
        assert assignment[1] == -1

    def test_sigma_x_round_trip(self):
        x      = np.array([0., 1., 0., 1.])
        x_back = sigma_to_x(x_to_sigma(x))
        np.testing.assert_array_almost_equal(x, x_back)

    def test_spin_values(self):
        x     = np.array([0., 1.])
        sigma = x_to_sigma(x)
        assert sigma[0] == +1.0    # x=0 (unassigned) → spin +1
        assert sigma[1] == -1.0   # x=1 (assigned)   → spin -1
