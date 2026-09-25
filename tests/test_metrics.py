"""
test_metrics.py
===============
Tests for src/metrics.py.
Run: pytest tests/test_metrics.py -v
"""

import numpy as np
import pytest
from src.metrics import (
    approximation_ratio, aggregate_runs, convergence_stats,
    cvar_decode, results_to_dataframe, summary_table,
)


class TestApproximationRatio:
    def test_perfect_solution(self):
        ar = approximation_ratio(solver_objective=100.0, milp_optimal=100.0)
        assert abs(ar - 1.0) < 1e-9

    def test_half_optimal(self):
        ar = approximation_ratio(solver_objective=50.0, milp_optimal=100.0)
        assert abs(ar - 0.5) < 1e-9

    def test_clipped_to_zero(self):
        ar = approximation_ratio(solver_objective=-10.0, milp_optimal=100.0)
        assert ar == 0.0

    def test_clipped_to_one(self):
        # Solver slightly above MILP (numerical noise) → clipped to 1.0
        ar = approximation_ratio(solver_objective=100.001, milp_optimal=100.0)
        assert ar == 1.0

    def test_invalid_milp_optimal(self):
        with pytest.raises(ValueError):
            approximation_ratio(solver_objective=50.0, milp_optimal=0.0)

    def test_invalid_negative_optimal(self):
        with pytest.raises(ValueError):
            approximation_ratio(solver_objective=50.0, milp_optimal=-100.0)


class TestAggregateRuns:
    @pytest.fixture
    def sample_results(self):
        return [
            {"approximation_ratio": 0.95, "n_repaired": 0, "n_iterations": 150, "runtime_s": 1.2, "objective": 95.0},
            {"approximation_ratio": 0.90, "n_repaired": 0, "n_iterations": 200, "runtime_s": 1.5, "objective": 90.0},
            {"approximation_ratio": 1.00, "n_repaired": 0, "n_iterations": 100, "runtime_s": 0.9, "objective": 100.0},
            {"approximation_ratio": 0.85, "n_repaired": 1, "n_iterations": 250, "runtime_s": 1.8, "objective": 85.0},
            {"approximation_ratio": 0.92, "n_repaired": 0, "n_iterations": 180, "runtime_s": 1.3, "objective": 92.0},
        ]

    def test_mean_ar(self, sample_results):
        agg = aggregate_runs(sample_results)
        expected_mean = np.mean([0.95, 0.90, 1.00, 0.85, 0.92])
        assert abs(agg["mean_ar"] - expected_mean) < 1e-9

    def test_best_ar(self, sample_results):
        agg = aggregate_runs(sample_results)
        assert abs(agg["best_ar"] - 1.0) < 1e-9

    def test_worst_ar(self, sample_results):
        agg = aggregate_runs(sample_results)
        assert abs(agg["worst_ar"] - 0.85) < 1e-9

    def test_n_runs(self, sample_results):
        agg = aggregate_runs(sample_results)
        assert agg["n_runs"] == 5

    def test_n_optimal(self, sample_results):
        agg = aggregate_runs(sample_results)
        # Only AR=1.00 qualifies as optimal (≥0.99)
        assert agg["n_optimal"] == 1

    def test_optimal_probability(self, sample_results):
        agg = aggregate_runs(sample_results)
        assert abs(agg["optimal_probability"] - 0.2) < 1e-9

    def test_mean_n_repaired(self, sample_results):
        agg = aggregate_runs(sample_results)
        expected = np.mean([0, 0, 0, 1, 0])
        assert abs(agg["mean_n_repaired"] - expected) < 1e-9


class TestCVaRDecode:
    @pytest.fixture
    def shots(self):
        # 10 shots with known energies
        return [(f"bit{i}", float(i)) for i in range(10)]

    def test_alpha_1_is_mean(self, shots):
        """alpha=1.0 should return mean of all shots."""
        cvar = cvar_decode(shots, alpha=1.0)
        expected = np.mean([float(i) for i in range(10)])
        assert abs(cvar - expected) < 1e-9

    def test_alpha_01_takes_best_10pct(self, shots):
        """alpha=0.1 with 10 shots: keep best 1 shot (energy=0.0)."""
        cvar = cvar_decode(shots, alpha=0.1)
        assert abs(cvar - 0.0) < 1e-9

    def test_alpha_05_takes_best_half(self, shots):
        """alpha=0.5 with 10 shots: keep best 5 shots (energies 0-4)."""
        cvar = cvar_decode(shots, alpha=0.5)
        expected = np.mean([0.0, 1.0, 2.0, 3.0, 4.0])
        assert abs(cvar - expected) < 1e-9

    def test_empty_shots_raises(self):
        with pytest.raises(ValueError):
            cvar_decode([], alpha=0.1)

    def test_lower_cvar_for_lower_alpha(self, shots):
        """Lower alpha → stricter filter → lower (better) CVaR."""
        cvar_01 = cvar_decode(shots, alpha=0.1)
        cvar_05 = cvar_decode(shots, alpha=0.5)
        cvar_10 = cvar_decode(shots, alpha=1.0)
        assert cvar_01 <= cvar_05 <= cvar_10


class TestConvergenceStats:
    @pytest.fixture
    def iteration_log(self):
        # Steadily improving objective from 50 to 95
        return [{"iteration": i, "objective": 50.0 + i * 0.5}
                for i in range(91)]

    def test_final_ar(self, iteration_log):
        stats = convergence_stats(iteration_log, milp_optimal=100.0)
        assert abs(stats["final_ar"] - 0.95) < 1e-9

    def test_iterations_to_target(self, iteration_log):
        # At alpha=0.90: need objective >= 90.0 → iteration 80 (50 + 80*0.5 = 90)
        stats = convergence_stats(iteration_log, milp_optimal=100.0, target_ar=0.90)
        assert stats["iterations_to_target"] == 81  # 0-indexed + 1

    def test_target_not_reached(self, iteration_log):
        # Target AR=0.99 is never reached (max is 0.95)
        stats = convergence_stats(iteration_log, milp_optimal=100.0, target_ar=0.99)
        assert stats["iterations_to_target"] is None

    def test_ar_curve_length(self, iteration_log):
        stats = convergence_stats(iteration_log, milp_optimal=100.0)
        assert len(stats["ar_curve"]) == len(iteration_log)
