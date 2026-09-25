"""
test_milp_solver.py
===================
Tests for src/milp_solver.py.
All tests must pass before running any experiments.
Run: pytest tests/test_milp_solver.py -v
"""

import numpy as np
import pytest
from data.generate_cap_instance import generate_cap_instance, CAPInstance
from src.milp_solver import solve_milp, certify_optimal
from src.qubo_builder import is_feasible, build_qubo


@pytest.fixture
def trivial_instance():
    """
    Hand-crafted instance with known optimal:
    2 items, 2 bins, item 0 should go to bin 0 (profit=10),
    item 1 should go to bin 1 (profit=8). Optimal = 18.
    """
    profit   = np.array([[10.0, 2.0], [1.0, 8.0]])
    demand   = np.array([1.0, 1.0])
    capacity = np.array([2.0, 2.0])   # plenty of capacity

    inst = CAPInstance(
        n_items=2, n_bins=2,
        profit=profit, demand=demand, capacity=capacity,
        contention_ratio=0.5, seed=0,
    )
    return inst


@pytest.fixture
def stress_instance():
    return generate_cap_instance(n_items=5, n_bins=4, contention_ratio=0.7, seed=1)


class TestSolveMILP:
    def test_trivial_optimal(self, trivial_instance):
        result = solve_milp(trivial_instance)
        assert result["status"] == "Optimal"
        assert abs(result["objective"] - 18.0) < 1e-4, (
            f"Expected optimal 18.0, got {result['objective']:.4f}"
        )

    def test_trivial_assignment(self, trivial_instance):
        result = solve_milp(trivial_instance)
        assignment = result["assignment"]
        # Item 0 should go to bin 0 (profit 10 > 2)
        assert assignment[0] == 0, f"Item 0 should go to bin 0, got {assignment[0]}"
        # Item 1 should go to bin 1 (profit 8 > 1)
        assert assignment[1] == 1, f"Item 1 should go to bin 1, got {assignment[1]}"

    def test_status_optimal(self, stress_instance):
        result = solve_milp(stress_instance)
        assert result["status"] == "Optimal"

    def test_objective_positive(self, stress_instance):
        result = solve_milp(stress_instance)
        assert result["objective"] > 0, "Optimal profit should be positive"

    def test_x_vector_binary(self, stress_instance):
        result = solve_milp(stress_instance)
        x = result["x_vector"]
        assert set(np.unique(np.round(x, 4))).issubset({0.0, 1.0}), (
            "x_vector should be binary"
        )

    def test_x_vector_feasible(self, stress_instance):
        result = solve_milp(stress_instance)
        x    = result["x_vector"]
        Q, meta = build_qubo(stress_instance)
        feasible = is_feasible(
            x, meta,
            stress_instance.demand,
            stress_instance.capacity,
        )
        assert feasible, "MILP solution must satisfy CAP constraints"

    def test_assignment_consistent_with_x_vector(self, stress_instance):
        result   = solve_milp(stress_instance)
        x        = result["x_vector"]
        n_bins   = stress_instance.n_bins
        for item, bin_id in result["assignment"].items():
            if bin_id == -1:
                continue
            idx = item * n_bins + bin_id
            assert x[idx] > 0.5, (
                f"Assignment says item {item}→bin {bin_id} "
                f"but x_vector[{idx}]={x[idx]:.2f}"
            )

    def test_runtime_recorded(self, stress_instance):
        result = solve_milp(stress_instance)
        assert result["runtime_s"] > 0

    def test_ising_energy_returned(self, stress_instance):
        result = solve_milp(stress_instance)
        assert result["ising_energy"] is not None
        assert isinstance(result["ising_energy"], float)

    def test_certify_optimal_matches_solve(self, stress_instance):
        certified = certify_optimal(stress_instance)
        full      = solve_milp(stress_instance)
        assert certified is not None
        assert abs(certified - full["objective"]) < 1e-6
