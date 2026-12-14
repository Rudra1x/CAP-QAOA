"""
tests/test_solver_v3.py
Checks the v3 solver changes on a 12-qubit instance (fast).

Run: python -m pytest tests/test_solver_v3.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qaoa_solver            import (solve_qaoa, _instance_name,
                                        _onehot_energy_range)
from src.qubo_unbalanced        import build_qubo_unbalanced

INST = "data/instances/cap_n3_m4_c07_s1.json"


@pytest.fixture(scope="module")
def inst():
    return load_instance(INST)


@pytest.fixture(scope="module")
def milp(inst):
    return solve_milp(inst)


def _run(inst, milp, **kw):
    args = dict(instance=inst, backend="statevector", optimizer="COBYLA",
                warm_start="none", cvar_alpha=0.1, p=1, n_shots=256, seed=0,
                milp_result=milp, max_iterations=15)
    args.update(kw)
    return solve_qaoa(**args)


def test_instance_name_matches_file(inst):
    name = _instance_name(inst.n_items, inst.n_bins, inst.contention_ratio, inst.seed)
    assert name == Path(INST).stem


def test_default_formulation_is_squared_rule(inst, milp):
    r = _run(inst, milp)
    assert r["formulation"] == "squared_rule"
    assert r["lam1"] == 0.0 and r["lam2"] > 0


def test_gamma_normalized(inst, milp):
    r = _run(inst, milp)
    Q, _, _ = build_qubo_unbalanced(inst, r["lam1"], r["lam2"])
    assert abs(r["E_scale"] - _onehot_energy_range(Q, inst.n_items, inst.n_bins, 0)) < 1e-6
    assert r["E_scale"] > 1.0


def test_fewer_rzz_than_legacy(inst, milp):
    new = _run(inst, milp)
    old = _run(inst, milp, formulation="legacy")
    assert new["n_rzz_per_layer"] < old["n_rzz_per_layer"]


def test_legacy_still_runs(inst, milp):
    r = _run(inst, milp, formulation="legacy", warm_start="milp")
    assert r["E_scale"] == 1.0


def test_milp_warm_start_in_normalized_units(inst, milp):
    r = _run(inst, milp, warm_start="milp", max_iterations=1)
    assert np.all(np.isfinite(r["params_final"]))


def test_finite_difference_optimizer_runs(inst, milp):
    r = _run(inst, milp, optimizer="ADAM", max_iterations=2)
    assert r["n_iterations"] >= 2 * 2 * 2      # 2 steps x 2 params x 2 evals


def test_unsupported_warm_start_raises(inst, milp):
    with pytest.raises(ValueError):
        _run(inst, milp, warm_start="gw")


def test_energy_range_sampled_for_large_instances():
    # 13 items x 4 bins -> 4^13 states, must use sampling and stay finite
    rng = np.random.default_rng(0)
    Q = np.triu(rng.normal(size=(52, 52)))
    assert np.isfinite(_onehot_energy_range(Q, 13, 4, seed=0, n_samples=2000))
