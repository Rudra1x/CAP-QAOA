"""
tests/test_milp_solver.py
=========================
Tests for src/milp_solver.py.

Uses a hand-crafted trivial instance with a clearly known optimal
to verify the solver returns the correct value and assignment.

Run: pytest tests/test_milp_solver.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from data.generate_cap_instance import CAPInstance, generate_cap_instance
from src.milp_solver   import solve_milp, certify_optimal
from src.qubo_builder  import build_qubo, is_feasible


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def trivial():
    """
    2-item, 2-bin instance with a known optimal assignment.

    profit = [[10, 1], [1, 8]]
    Item 0 → bin 0 (profit 10 >> 1)
    Item 1 → bin 1 (profit 8  >> 1)
    Optimal = 18.0, unconstrained by capacity.
    """
    return CAPInstance(
        n_items=2, n_bins=2,
        profit=np.array([[10., 1.], [1., 8.]]),
        demand=np.array([1., 1.]),
        capacity=np.array([10., 10.]),    # loose capacity — no binding constraint
        contention_ratio=0.2,
        seed=0,
    )


@pytest.fixture
def study():
    return generate_cap_instance(5, 4, 0.7, 1)


@pytest.fixture
def tight():
    """
    Instance where capacity forces non-trivial choices.
    item 0 wants bin 0 (profit 10), item 1 wants bin 0 (profit 9).
    Bin 0 capacity = 1: only one of them can go there.
    Bin 1: item 0 gets profit 2, item 1 gets profit 3.
    Optimal: item 0→bin 0 (10), item 1→bin 1 (3) = 13.
    """
    return CAPInstance(
        n_items=2, n_bins=2,
        profit=np.array([[10., 2.], [9., 3.]]),
        demand=np.array([1., 1.]),
        capacity=np.array([1., 10.]),    # bin 0 can hold only one item
        contention_ratio=0.5,
        seed=0,
    )


# ── Status and return structure ───────────────────────────────────────────────

class TestSolveMILPStatus:
    def test_trivial_returns_optimal(self, trivial):
        result = solve_milp(trivial)
        assert result["status"] == "Optimal"

    def test_study_returns_optimal(self, study):
        result = solve_milp(study)
        assert result["status"] == "Optimal"

    def test_result_has_required_keys(self, trivial):
        result = solve_milp(trivial)
        required = [
            "status", "objective", "assignment", "x_vector",
            "runtime_s", "ising_energy", "lambda_c1", "lambda_c2",
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_runtime_positive(self, trivial):
        result = solve_milp(trivial)
        assert result["runtime_s"] > 0


# ── Optimal value ─────────────────────────────────────────────────────────────

class TestSolveMILPObjective:
    def test_trivial_optimal_value(self, trivial):
        result = solve_milp(trivial)
        assert abs(result["objective"] - 18.0) < 1e-4, (
            f"Expected 18.0, got {result['objective']:.6f}"
        )

    def test_tight_optimal_value(self, tight):
        result = solve_milp(tight)
        assert result["status"] == "Optimal"
        assert abs(result["objective"] - 13.0) < 1e-4, (
            f"Expected 13.0, got {result['objective']:.6f}"
        )

    def test_study_objective_positive(self, study):
        result = solve_milp(study)
        assert result["objective"] > 0


# ── Assignment correctness ────────────────────────────────────────────────────

class TestSolveMILPAssignment:
    def test_trivial_assignment(self, trivial):
        result = solve_milp(trivial)
        # Item 0 should go to bin 0 (profit 10 vs 1)
        # Item 1 should go to bin 1 (profit 8 vs 1)
        assert result["assignment"][0] == 0, (
            f"Item 0 should go to bin 0, got {result['assignment'][0]}"
        )
        assert result["assignment"][1] == 1, (
            f"Item 1 should go to bin 1, got {result['assignment'][1]}"
        )

    def test_tight_assignment(self, tight):
        result = solve_milp(tight)
        # Item 0 → bin 0 (higher priority for limited bin 0)
        # Item 1 → bin 1 (only option since bin 0 is full)
        assert result["assignment"][0] == 0
        assert result["assignment"][1] == 1

    def test_assignment_values_valid(self, study):
        result = solve_milp(study)
        for item, bin_id in result["assignment"].items():
            assert bin_id in (-1, 0, 1, 2, 3), (
                f"Item {item}: bin_id {bin_id} out of range [-1, 3]"
            )

    def test_no_double_assignment(self, study):
        """Each item assigned to at most one bin."""
        result = solve_milp(study)
        x      = result["x_vector"]
        n_bins = study.n_bins
        for i in range(study.n_items):
            total = sum(x[i * n_bins + j] for j in range(n_bins))
            assert total <= 1.0 + 1e-6, (
                f"Item {i} assigned to {total:.2f} bins (should be ≤ 1)"
            )


# ── x_vector ─────────────────────────────────────────────────────────────────

class TestSolveMILPXVector:
    def test_x_vector_binary(self, study):
        result = solve_milp(study)
        x      = result["x_vector"]
        for val in x:
            assert (abs(val) < 1e-6 or abs(val - 1.0) < 1e-6), (
                f"x_vector contains non-binary value: {val}"
            )

    def test_x_vector_length(self, study):
        result = solve_milp(study)
        assert len(result["x_vector"]) == study.n_items * study.n_bins

    def test_x_vector_feasible(self, study):
        result = solve_milp(study)
        x      = result["x_vector"]
        Q, meta = build_qubo(study)
        assert is_feasible(x, meta, study.demand, study.capacity), (
            "MILP solution x_vector fails feasibility check"
        )

    def test_x_consistent_with_assignment(self, trivial):
        result  = solve_milp(trivial)
        x       = result["x_vector"]
        n_bins  = trivial.n_bins
        for item, bin_id in result["assignment"].items():
            if bin_id >= 0:
                idx = item * n_bins + bin_id
                assert x[idx] > 0.5, (
                    f"Assignment says item {item}→bin {bin_id} "
                    f"but x_vector[{idx}]={x[idx]:.2f}"
                )


# ── Ising energy ──────────────────────────────────────────────────────────────

class TestSolveMILPIsingEnergy:
    def test_ising_energy_is_float(self, study):
        result = solve_milp(study)
        assert isinstance(result["ising_energy"], float)

    def test_ising_energy_finite(self, study):
        result = solve_milp(study)
        assert np.isfinite(result["ising_energy"])

    def test_ising_energy_matches_qubo(self, trivial):
        """
        Ising energy at MILP solution should match QUBO energy.
        Verified via the identity from test_qubo_builder.py.
        """
        from src.qubo_builder import (
            build_qubo, qubo_to_ising, evaluate_ising, x_to_sigma
        )
        result = solve_milp(trivial)
        x      = result["x_vector"]

        Q, _       = build_qubo(trivial)
        J, h, off  = qubo_to_ising(Q)
        sigma      = x_to_sigma(x)
        ising_e    = evaluate_ising(J, h, off, sigma)

        assert abs(result["ising_energy"] - ising_e) < 1e-6, (
            f"Stored ising_energy {result['ising_energy']:.6f} "
            f"≠ computed {ising_e:.6f}"
        )


# ── certify_optimal ───────────────────────────────────────────────────────────

class TestCertifyOptimal:
    def test_trivial_certified(self, trivial):
        opt = certify_optimal(trivial)
        assert opt is not None
        assert abs(opt - 18.0) < 1e-4

    def test_study_certified_positive(self, study):
        opt = certify_optimal(study)
        assert opt is not None
        assert opt > 0

    def test_matches_solve_milp(self, study):
        opt    = certify_optimal(study)
        result = solve_milp(study)
        assert abs(opt - result["objective"]) < 1e-9
