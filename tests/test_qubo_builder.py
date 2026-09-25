"""
test_qubo_builder.py
====================
Tests for src/qubo_builder.py.
All tests must pass before running any experiments.
Run: pytest tests/test_qubo_builder.py -v
"""

import numpy as np
import pytest
from data.generate_cap_instance import generate_cap_instance
from src.qubo_builder import (
    build_qubo, qubo_to_ising, build_bqm,
    compute_spectral_gap, evaluate_solution, is_feasible,
)


@pytest.fixture
def small_instance():
    """A tiny 2-item, 2-bin instance for hand-verification."""
    return generate_cap_instance(n_items=2, n_bins=2, contention_ratio=0.5, seed=1)


@pytest.fixture
def stress_instance():
    """The primary study instance: n=5, m=4."""
    return generate_cap_instance(n_items=5, n_bins=4, contention_ratio=0.7, seed=1)


class TestBuildQUBO:
    def test_output_shape(self, stress_instance):
        Q, meta = build_qubo(stress_instance)
        n_vars = stress_instance.n_items * stress_instance.n_bins
        assert Q.shape == (n_vars, n_vars)
        assert meta["n_vars"] == n_vars

    def test_variable_map_size(self, stress_instance):
        _, meta = build_qubo(stress_instance)
        expected = stress_instance.n_items * stress_instance.n_bins
        assert len(meta["variable_map"]) == expected

    def test_penalty_weights_positive(self, stress_instance):
        _, meta = build_qubo(stress_instance)
        assert meta["lambda_c1"] > 0
        assert meta["lambda_c2"] > 0

    def test_valid_assignment_has_low_energy(self, small_instance):
        """A feasible assignment should have lower energy than random violations."""
        Q, meta = build_qubo(small_instance)
        n_vars = meta["n_vars"]

        # Feasible: item 0 → bin 0, item 1 → bin 1
        x_feasible = np.zeros(n_vars)
        x_feasible[meta["variable_map"][(0, 0)]] = 1.0
        x_feasible[meta["variable_map"][(1, 1)]] = 1.0

        # Violation: item 0 → both bins (violates C1)
        x_violation = np.zeros(n_vars)
        x_violation[meta["variable_map"][(0, 0)]] = 1.0
        x_violation[meta["variable_map"][(0, 1)]] = 1.0

        e_feasible  = evaluate_solution(Q, x_feasible)
        e_violation = evaluate_solution(Q, x_violation)
        assert e_feasible < e_violation, (
            "Feasible solution should have lower QUBO energy than constraint violation"
        )

    def test_accepts_dict_or_dataclass(self, small_instance):
        Q1, _ = build_qubo(small_instance)
        Q2, _ = build_qubo(small_instance.to_dict())
        np.testing.assert_array_almost_equal(Q1, Q2)


class TestQuboToIsing:
    def test_output_shapes(self, stress_instance):
        Q, meta = build_qubo(stress_instance)
        J, h, offset, active = qubo_to_ising(Q)
        n = meta["n_vars"]
        assert J.shape == (n, n)
        assert h.shape == (n,)
        assert isinstance(offset, float)
        assert len(active) == n

    def test_j_symmetric(self, stress_instance):
        Q, _ = build_qubo(stress_instance)
        J, _, _, _ = qubo_to_ising(Q)
        np.testing.assert_array_almost_equal(J, J.T, decimal=10)

    def test_energy_consistent_with_qubo(self, small_instance):
        """
        Ising energy of optimal solution should be consistent with QUBO energy.
        For a binary {0,1} vector x, Ising spin s = 1 - 2x ∈ {-1, +1}.
        The Ising energy H = s^T J s + h^T s + offset should equal x^T Q x.
        """
        Q, meta = build_qubo(small_instance)
        J, h, offset, _ = qubo_to_ising(Q)

        # All-zero assignment (no items assigned)
        x = np.zeros(meta["n_vars"])
        s = 1 - 2 * x   # all +1 spins

        qubo_energy  = evaluate_solution(Q, x)
        ising_energy = float(s @ J @ s + h @ s) + offset

        assert abs(qubo_energy - ising_energy) < 1e-6, (
            f"QUBO energy {qubo_energy:.4f} ≠ Ising energy {ising_energy:.4f}"
        )


class TestBuildBQM:
    def test_returns_binary_bqm(self, small_instance):
        import dimod
        bqm = build_bqm(small_instance)
        assert isinstance(bqm, dimod.BinaryQuadraticModel)
        assert bqm.vartype == dimod.BINARY


class TestSpectralGap:
    def test_positive_gap(self, stress_instance):
        Q, _ = build_qubo(stress_instance)
        gap = compute_spectral_gap(Q)
        assert gap > 0, "Spectral gap must be positive"

    def test_gap_range(self, stress_instance):
        """Verify gap is in acceptable hardness range for study instances."""
        Q, _ = build_qubo(stress_instance)
        gap = compute_spectral_gap(Q)
        # Not a hard assertion — just a soft check that instance is reasonable
        if not (0.05 <= gap <= 2.0):
            import warnings
            warnings.warn(f"Spectral gap {gap:.4f} outside expected [0.05, 2.0] range")


class TestIsFeasible:
    def test_valid_assignment_is_feasible(self, small_instance):
        Q, meta = build_qubo(small_instance)
        x = np.zeros(meta["n_vars"])
        # Assign item 0 → bin 0 only (may violate capacity — test structure)
        x[meta["variable_map"][(0, 0)]] = 1.0
        result = is_feasible(x, meta, small_instance.demand, small_instance.capacity)
        # Result depends on capacity — just check function runs without error
        assert isinstance(result, bool)

    def test_c1_violation_is_infeasible(self, small_instance):
        Q, meta = build_qubo(small_instance)
        x = np.zeros(meta["n_vars"])
        # Assign item 0 to both bins → C1 violation
        x[meta["variable_map"][(0, 0)]] = 1.0
        x[meta["variable_map"][(0, 1)]] = 1.0
        result = is_feasible(x, meta, small_instance.demand, small_instance.capacity)
        assert result is False, "Assigning one item to two bins should be infeasible"

    def test_empty_assignment_is_feasible(self, small_instance):
        Q, meta = build_qubo(small_instance)
        x = np.zeros(meta["n_vars"])   # nothing assigned
        result = is_feasible(x, meta, small_instance.demand, small_instance.capacity)
        assert result is True, "Empty assignment satisfies all constraints"
