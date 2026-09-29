"""
tests/test_metrics.py
=====================
Tests for src/metrics.py.

Every approximation ratio in the paper is computed through approximation_ratio().
These tests verify that function's correctness, clipping, and error handling.

Run: pytest tests/test_metrics.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from src.metrics import (
    approximation_ratio,
    cvar_decode,
    aggregate_runs,
    convergence_stats,
    results_to_dataframe,
    summary_table,
)


# ── approximation_ratio ───────────────────────────────────────────────────────

class TestApproximationRatio:
    def test_perfect_solution(self):
        assert approximation_ratio(100.0, 100.0) == 1.0

    def test_half_optimal(self):
        assert abs(approximation_ratio(50.0, 100.0) - 0.5) < 1e-9

    def test_zero_solver_clipped_to_zero(self):
        assert approximation_ratio(0.0, 100.0) == 0.0

    def test_negative_solver_clipped_to_zero(self):
        assert approximation_ratio(-10.0, 100.0) == 0.0

    def test_slightly_above_optimal_clipped_to_one(self):
        # Numerical noise can push solver above MILP — clip to 1.0
        assert approximation_ratio(100.001, 100.0) == 1.0

    def test_invalid_zero_optimal_raises(self):
        with pytest.raises(ValueError, match="strictly positive"):
            approximation_ratio(50.0, 0.0)

    def test_invalid_negative_optimal_raises(self):
        with pytest.raises(ValueError, match="strictly positive"):
            approximation_ratio(50.0, -100.0)

    def test_returns_float(self):
        assert isinstance(approximation_ratio(80.0, 100.0), float)

    def test_rounding_to_6_decimal_places(self):
        ar = approximation_ratio(1.0, 3.0)
        assert abs(ar - 1.0 / 3.0) < 1e-9


# ── cvar_decode ───────────────────────────────────────────────────────────────

class TestCVaRDecode:

    @pytest.fixture
    def shots_10(self):
        """10 shots with energies 0.0 through 9.0."""
        return [(f"bit{i}", float(i)) for i in range(10)]

    def test_alpha_one_is_mean(self, shots_10):
        """alpha=1.0 → standard expectation value (mean of all shots)."""
        result   = cvar_decode(shots_10, alpha=1.0)
        expected = float(np.mean(range(10)))
        assert abs(result - expected) < 1e-9

    def test_alpha_01_takes_best_one_shot(self, shots_10):
        """alpha=0.1, 10 shots → ceil(0.1×10)=1 best shot = energy 0.0."""
        result = cvar_decode(shots_10, alpha=0.1)
        assert abs(result - 0.0) < 1e-9

    def test_alpha_05_takes_best_half(self, shots_10):
        """alpha=0.5, 10 shots → 5 best shots = mean(0,1,2,3,4) = 2.0."""
        result   = cvar_decode(shots_10, alpha=0.5)
        expected = float(np.mean([0, 1, 2, 3, 4]))
        assert abs(result - expected) < 1e-9

    def test_lower_alpha_gives_lower_cvar(self, shots_10):
        """Lower alpha = stricter filter = lower (better) CVaR energy."""
        cvar_01 = cvar_decode(shots_10, alpha=0.1)
        cvar_05 = cvar_decode(shots_10, alpha=0.5)
        cvar_10 = cvar_decode(shots_10, alpha=1.0)
        assert cvar_01 <= cvar_05 <= cvar_10

    def test_empty_shots_raises(self):
        with pytest.raises(ValueError, match="empty"):
            cvar_decode([], alpha=0.1)

    def test_invalid_alpha_zero_raises(self):
        with pytest.raises(ValueError, match="alpha"):
            cvar_decode([("0", 1.0)], alpha=0.0)

    def test_invalid_alpha_above_one_raises(self):
        with pytest.raises(ValueError, match="alpha"):
            cvar_decode([("0", 1.0)], alpha=1.1)

    def test_returns_float(self, shots_10):
        assert isinstance(cvar_decode(shots_10, alpha=0.1), float)

    def test_single_shot(self):
        result = cvar_decode([("0000", -5.0)], alpha=0.1)
        assert abs(result - (-5.0)) < 1e-9

    def test_unsorted_input(self):
        """Shot distribution need not be pre-sorted — cvar_decode sorts internally."""
        shots    = [("a", 5.0), ("b", 1.0), ("c", 3.0), ("d", 2.0)]
        result   = cvar_decode(shots, alpha=0.5)
        expected = (1.0 + 2.0) / 2.0   # best 2 of 4
        assert abs(result - expected) < 1e-9


# ── aggregate_runs ────────────────────────────────────────────────────────────

class TestAggregateRuns:

    @pytest.fixture
    def five_runs(self):
        return [
            {"approximation_ratio": 0.95, "n_repaired": 0, "n_iterations": 150, "runtime_s": 1.2, "objective": 95.0},
            {"approximation_ratio": 0.90, "n_repaired": 0, "n_iterations": 200, "runtime_s": 1.5, "objective": 90.0},
            {"approximation_ratio": 1.00, "n_repaired": 0, "n_iterations": 100, "runtime_s": 0.9, "objective": 100.0},
            {"approximation_ratio": 0.85, "n_repaired": 1, "n_iterations": 250, "runtime_s": 1.8, "objective": 85.0},
            {"approximation_ratio": 0.92, "n_repaired": 0, "n_iterations": 180, "runtime_s": 1.3, "objective": 92.0},
        ]

    def test_mean_ar(self, five_runs):
        agg      = aggregate_runs(five_runs)
        expected = np.mean([0.95, 0.90, 1.00, 0.85, 0.92])
        assert abs(agg["mean_ar"] - expected) < 1e-9

    def test_std_ar(self, five_runs):
        agg      = aggregate_runs(five_runs)
        expected = np.std([0.95, 0.90, 1.00, 0.85, 0.92])
        assert abs(agg["std_ar"] - expected) < 1e-9

    def test_best_ar(self, five_runs):
        agg = aggregate_runs(five_runs)
        assert abs(agg["best_ar"] - 1.0) < 1e-9

    def test_worst_ar(self, five_runs):
        agg = aggregate_runs(five_runs)
        assert abs(agg["worst_ar"] - 0.85) < 1e-9

    def test_n_runs(self, five_runs):
        agg = aggregate_runs(five_runs)
        assert agg["n_runs"] == 5

    def test_n_optimal_default_threshold(self, five_runs):
        """With default threshold 0.99, only AR=1.0 qualifies."""
        agg = aggregate_runs(five_runs)
        assert agg["n_optimal"] == 1

    def test_optimal_probability(self, five_runs):
        agg = aggregate_runs(five_runs)
        assert abs(agg["optimal_probability"] - 0.2) < 1e-9

    def test_custom_threshold(self, five_runs):
        """With threshold=0.90, runs with AR >= 0.90 count: 0.95, 0.90, 1.00, 0.92 = 4."""
        agg = aggregate_runs(five_runs, optimal_threshold=0.90)
        assert agg["n_optimal"] == 4

    def test_mean_n_repaired(self, five_runs):
        agg      = aggregate_runs(five_runs)
        expected = np.mean([0, 0, 0, 1, 0])
        assert abs(agg["mean_n_repaired"] - expected) < 1e-9

    def test_required_output_keys(self, five_runs):
        agg  = aggregate_runs(five_runs)
        keys = [
            "mean_ar", "std_ar", "best_ar", "worst_ar",
            "mean_n_repaired", "std_n_repaired",
            "mean_iterations", "std_iterations",
            "mean_runtime_s", "n_runs", "n_optimal", "optimal_probability",
        ]
        for k in keys:
            assert k in agg, f"Missing key: {k}"

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            aggregate_runs([])

    def test_single_run(self):
        result = [{"approximation_ratio": 0.8, "n_repaired": 0,
                   "n_iterations": 100, "runtime_s": 1.0, "objective": 80.0}]
        agg    = aggregate_runs(result)
        assert agg["n_runs"] == 1
        assert abs(agg["mean_ar"] - 0.8) < 1e-9


# ── convergence_stats ─────────────────────────────────────────────────────────

class TestConvergenceStats:

    @pytest.fixture
    def log_improving(self):
        """Objective rising from 50 to 95 over 90 iterations."""
        return [{"iteration": i, "objective": 50.0 + i * 0.5}
                for i in range(91)]

    def test_final_ar(self, log_improving):
        stats = convergence_stats(log_improving, milp_optimal=100.0)
        assert abs(stats["final_ar"] - 0.95) < 1e-9

    def test_best_ar(self, log_improving):
        stats = convergence_stats(log_improving, milp_optimal=100.0)
        assert abs(stats["best_ar"] - 0.95) < 1e-9

    def test_iterations_to_target_90pct(self, log_improving):
        """objective=90 at iteration 80 (50 + 80×0.5=90) → 1-indexed = 81."""
        stats = convergence_stats(log_improving, milp_optimal=100.0, target_ar=0.90)
        assert stats["iterations_to_target"] == 81

    def test_target_not_reached_returns_none(self, log_improving):
        """Target 0.99 is never reached (max is 0.95)."""
        stats = convergence_stats(log_improving, milp_optimal=100.0, target_ar=0.99)
        assert stats["iterations_to_target"] is None

    def test_ar_curve_length(self, log_improving):
        stats = convergence_stats(log_improving, milp_optimal=100.0)
        assert len(stats["ar_curve"]) == 91

    def test_ar_curve_values_in_range(self, log_improving):
        stats = convergence_stats(log_improving, milp_optimal=100.0)
        for ar in stats["ar_curve"]:
            assert 0.0 <= ar <= 1.0

    def test_empty_log_raises(self):
        with pytest.raises(ValueError):
            convergence_stats([], milp_optimal=100.0)

    def test_required_keys(self, log_improving):
        stats = convergence_stats(log_improving, milp_optimal=100.0)
        for k in ["iterations_to_target", "final_ar", "best_ar", "ar_curve"]:
            assert k in stats


# ── results_to_dataframe ──────────────────────────────────────────────────────

class TestResultsToDataframe:

    @pytest.fixture
    def sample_results(self):
        return [
            {"optimizer": "SPSA", "backend": "iqm_noise",
             "warm_start": "milp", "cvar_alpha": 0.1, "p": 1,
             "n_items": 5, "n_bins": 4, "contention_ratio": 0.7,
             "seed": 0, "approximation_ratio": 0.92, "n_repaired": 0,
             "n_iterations": 150, "runtime_s": 1.2,
             "objective": 92.0, "milp_optimal": 100.0},
            {"optimizer": "SPSA", "backend": "iqm_noise",
             "warm_start": "milp", "cvar_alpha": 0.1, "p": 1,
             "n_items": 5, "n_bins": 4, "contention_ratio": 0.7,
             "seed": 1, "approximation_ratio": 0.88, "n_repaired": 0,
             "n_iterations": 200, "runtime_s": 1.5,
             "objective": 88.0, "milp_optimal": 100.0},
        ]

    def test_returns_dataframe(self, sample_results):
        import pandas as pd
        df = results_to_dataframe(sample_results)
        assert isinstance(df, pd.DataFrame)

    def test_row_count(self, sample_results):
        df = results_to_dataframe(sample_results)
        assert len(df) == 2

    def test_standard_columns_present(self, sample_results):
        df = results_to_dataframe(sample_results)
        assert "approximation_ratio" in df.columns
        assert "optimizer" in df.columns
        assert "backend" in df.columns

    def test_extra_columns(self, sample_results):
        for r in sample_results:
            r["zne_applied"] = True
        df = results_to_dataframe(sample_results, extra_columns=["zne_applied"])
        assert "zne_applied" in df.columns


# ── summary_table ─────────────────────────────────────────────────────────────

class TestSummaryTable:

    @pytest.fixture
    def df(self):
        import pandas as pd
        return pd.DataFrame([
            {"optimizer": "SPSA",   "backend": "iqm_noise", "approximation_ratio": 0.90,
             "n_repaired": 0, "n_iterations": 150},
            {"optimizer": "SPSA",   "backend": "iqm_noise", "approximation_ratio": 0.88,
             "n_repaired": 0, "n_iterations": 160},
            {"optimizer": "COBYLA", "backend": "iqm_noise", "approximation_ratio": 0.70,
             "n_repaired": 2, "n_iterations": 100},
            {"optimizer": "COBYLA", "backend": "iqm_noise", "approximation_ratio": 0.72,
             "n_repaired": 1, "n_iterations": 110},
        ])

    def test_returns_dataframe(self, df):
        import pandas as pd
        result = summary_table(df, group_by=["optimizer"])
        assert isinstance(result, pd.DataFrame)

    def test_two_groups(self, df):
        result = summary_table(df, group_by=["optimizer"])
        assert len(result) == 2

    def test_sorted_by_mean_ar_descending(self, df):
        result = summary_table(df, group_by=["optimizer"])
        ars = result["mean_ar"].values
        assert ars[0] >= ars[1], "Should be sorted descending by mean_ar"

    def test_spsa_higher_than_cobyla(self, df):
        result = summary_table(df, group_by=["optimizer"])
        assert result.loc["SPSA", "mean_ar"] > result.loc["COBYLA", "mean_ar"]

    def test_n_runs_column(self, df):
        result = summary_table(df, group_by=["optimizer"])
        assert result.loc["SPSA", "n_runs"] == 2
        assert result.loc["COBYLA", "n_runs"] == 2
