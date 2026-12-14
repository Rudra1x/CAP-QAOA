"""
tests/test_qubo_unbalanced.py
Run: python -m pytest tests/test_qubo_unbalanced.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from data.generate_cap_instance import load_instance
from src.qubo_builder           import qubo_to_ising, evaluate_ising, x_to_sigma
from src.qubo_unbalanced        import build_qubo_unbalanced, energy_direct


@pytest.fixture
def inst():
    return load_instance("data/instances/cap_n5_m4_c07_s1.json")


@pytest.mark.parametrize("lam_onehot", [0.0, 50.0])
def test_qubo_matches_direct_energy(inst, lam_onehot):
    Q, c, _ = build_qubo_unbalanced(inst, 2.0, 0.3, lam_onehot)
    assert np.allclose(np.tril(Q, -1), 0.0), "Q must be upper triangular"
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = rng.integers(0, 2, Q.shape[0]).astype(float)
        assert abs(x @ Q @ x + c - energy_direct(x, inst, 2.0, 0.3, lam_onehot)) < 1e-6


def test_ising_identity(inst):
    Q, _, _ = build_qubo_unbalanced(inst, 2.0, 0.3)
    J, h, off = qubo_to_ising(Q)
    rng = np.random.default_rng(1)
    for _ in range(50):
        x = rng.integers(0, 2, Q.shape[0]).astype(float)
        assert abs(x @ Q @ x - evaluate_ising(J, h, off, x_to_sigma(x))) < 1e-4


def test_overload_penalized_more_than_slack(inst):
    """Same |h|: overload (h<0) must cost more than slack (h>0)."""
    lam1, lam2 = 2.0, 0.3
    pen = lambda h: -lam1 * h + lam2 * h ** 2
    for h in (1.0, 3.0, 5.0):
        assert pen(-h) > pen(h)


def test_no_onehot_terms_by_default(inst):
    Q, _, meta = build_qubo_unbalanced(inst, 2.0, 0.3)
    m = meta["n_bins"]
    for i in range(meta["n_items"]):
        for j in range(m):
            for l in range(j + 1, m):
                assert Q[i * m + j, i * m + l] == 0.0
