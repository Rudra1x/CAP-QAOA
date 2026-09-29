"""
warm_start.py
=============
QAOA parameter initialization strategies.

Strategies
----------
'none'      : Random uniform — standard QAOA baseline
'milp'      : Initialize γ_0 from MILP solution's Ising energy
'gw'        : Goemans-Williamson SDP relaxation → continuous solution → angles
'qsim'      : Transfer parameters from a prior statevector run
'milp_qsim' : MILP warm-start first, then refine on statevector

References
----------
Egger et al. (2021) — Warm-starting quantum optimization.
Tate et al. (2023)  — Warm-started QAOA with Custom Mixers.
Montanez-Barrera et al. (2024) — Parameter transfer across instances.
formulation.md Section 7.2
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.qubo_builder import build_qubo, qubo_to_ising


def get_initial_params(
    warm_start:       str,
    p:                int,
    instance,
    milp_result:      Optional[dict] = None,
    qsim_params_path: Optional[str]  = None,
    seed:             int             = 42,
) -> np.ndarray:
    """
    Return initial QAOA parameters [γ_1, ..., γ_p, β_1, ..., β_p].

    Parameters
    ----------
    warm_start : str
        One of: 'none', 'milp', 'gw', 'qsim', 'milp_qsim'.
    p : int
        Number of QAOA layers. n_params = 2p.
    instance : CAPInstance or dict
    milp_result : dict, optional
        Output of milp_solver.solve_milp().
        Required for 'milp' and 'milp_qsim'.
    qsim_params_path : str, optional
        Path to .npy file with params from a prior statevector run.
        Required for 'qsim' and 'milp_qsim'.
    seed : int
        Random seed for 'none' and perturbation in 'milp'.

    Returns
    -------
    np.ndarray, shape (2p,)
        Concatenated [γ_1, ..., γ_p, β_1, ..., β_p].
    """
    strategy = warm_start.lower()

    if strategy == "none":
        return _random_init(p, seed)

    elif strategy == "milp":
        _require(milp_result, "milp_result", "milp")
        Q, _ = build_qubo(instance)
        J, h, _ = qubo_to_ising(Q)
        return _milp_warm_start(p, milp_result, J, seed)

    elif strategy == "gw":
        return _gw_warm_start(p, instance, seed)

    elif strategy == "qsim":
        _require(qsim_params_path, "qsim_params_path", "qsim")
        return _qsim_warm_start(p, qsim_params_path)

    elif strategy == "milp_qsim":
        _require(milp_result,      "milp_result",      "milp_qsim")
        _require(qsim_params_path, "qsim_params_path", "milp_qsim")
        Q, _ = build_qubo(instance)
        J, h, _ = qubo_to_ising(Q)
        milp_params = _milp_warm_start(p, milp_result, J, seed)
        qsim_params = _qsim_warm_start(p, qsim_params_path)
        # Blend: MILP sets γ, QSim sets β
        params = milp_params.copy()
        params[p:] = qsim_params[p:]    # take β from statevector run
        return params

    else:
        raise ValueError(
            f"Unknown warm_start '{warm_start}'. "
            "Choose from: none, milp, gw, qsim, milp_qsim"
        )


# ── Random initialization (QAOA baseline) ────────────────────────────────────

def _random_init(p: int, seed: int) -> np.ndarray:
    """Standard QAOA: random γ ∈ [0,π], β ∈ [0,π/2]."""
    rng   = np.random.default_rng(seed)
    gamma = rng.uniform(0,      np.pi,     p)
    beta  = rng.uniform(0, np.pi / 2.0,   p)
    return np.concatenate([gamma, beta])


# ── MILP warm-start ───────────────────────────────────────────────────────────

def _milp_warm_start(
    p:           int,
    milp_result: dict,
    J:           np.ndarray,
    seed:        int,
) -> np.ndarray:
    """
    Initialize γ_0 from the MILP solution's Ising energy.

    Mapping (Egger et al. 2021):
        γ_0 = arctan(ising_energy / ||J||_F) × (π/4)

    Frobenius norm of J (||J||_F) provides the energy scale.
    Remaining γ values: small perturbations around γ_0.
    All β values: π/8 (standard starting point).
    """
    ising_energy = milp_result.get("ising_energy")
    if ising_energy is None:
        warnings.warn(
            "milp_result does not contain 'ising_energy'. "
            "Falling back to random initialization.",
            stacklevel=3,
        )
        return _random_init(p, seed)

    norm_J = float(np.linalg.norm(J, "fro"))
    gamma_0 = np.arctan(ising_energy / (norm_J + 1e-8)) * (np.pi / 4.0)

    rng   = np.random.default_rng(seed)
    gamma = np.full(p, gamma_0)
    if p > 1:
        gamma[1:] += rng.uniform(-0.05, 0.05, p - 1)

    beta = np.full(p, np.pi / 8.0)
    return np.concatenate([gamma, beta])


# ── Goemans-Williamson warm-start ─────────────────────────────────────────────

def _gw_warm_start(p: int, instance, seed: int) -> np.ndarray:
    """
    Solve the SDP relaxation of the QUBO and map to initial angles.

    Requires cvxpy. Falls back to random init with a warning if not installed,
    so the rest of the pipeline still runs without cvxpy.

    Steps:
      1. Symmetrize Q to get the Ising matrix.
      2. Solve: min tr(Q_sym · X)  s.t. X ≽ 0, diag(X) = 1
      3. Extract vectors via Cholesky decomposition.
      4. Random hyperplane rounding (10 trials, take best).
      5. Map continuous solution to γ via arccos.
    """
    try:
        import cvxpy as cp
    except ImportError:
        warnings.warn(
            "cvxpy not installed — GW warm-start unavailable. "
            "Falling back to random initialization. "
            "Install with: pip install cvxpy",
            stacklevel=3,
        )
        return _random_init(p, seed)

    Q, _ = build_qubo(instance)
    Q_sym = Q + Q.T - np.diag(np.diag(Q))
    n = Q_sym.shape[0]

    # SDP relaxation
    X = cp.Variable((n, n), symmetric=True)
    constraints = [X >> 0, cp.diag(X) == 1]
    prob = cp.Problem(cp.Minimize(cp.trace(Q_sym @ X)), constraints)
    try:
        prob.solve(solver=cp.SCS, verbose=False)
    except cp.SolverError:
        warnings.warn("SDP solve failed. Falling back to random init.", stacklevel=3)
        return _random_init(p, seed)

    if X.value is None:
        warnings.warn("SDP returned None. Falling back to random init.", stacklevel=3)
        return _random_init(p, seed)

    # Cholesky to get vector representation V (n × n)
    X_val = np.array(X.value)
    X_val = (X_val + X_val.T) / 2.0              # enforce symmetry
    X_val += 1e-8 * np.eye(n)                      # numerical stability
    try:
        V = np.linalg.cholesky(X_val).T            # shape (n, n)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(X_val)
        eigvals = np.maximum(eigvals, 0)
        V = (eigvecs * np.sqrt(eigvals)).T

    # Random hyperplane rounding — 10 trials
    rng     = np.random.default_rng(seed)
    best_v  = None
    best_e  = float("inf")
    for _ in range(10):
        r    = rng.standard_normal(n)
        r   /= np.linalg.norm(r) + 1e-8
        v    = V @ r                                # continuous solution in [-1, 1]
        e    = float(v @ Q_sym @ v)
        if e < best_e:
            best_e, best_v = e, v

    # Map continuous solution to γ: γ = arccos(v) × (π/2)
    best_v  = np.clip(best_v, -1.0, 1.0)
    gamma_0 = float(np.mean(np.arccos(best_v) * (np.pi / 2.0)))
    gamma   = np.full(p, gamma_0)
    beta    = np.full(p, np.pi / 8.0)
    return np.concatenate([gamma, beta])


# ── Simulator parameter transfer ──────────────────────────────────────────────

def _qsim_warm_start(p: int, qsim_params_path: str) -> np.ndarray:
    """
    Load parameters from a prior statevector run (parameter transfer).

    File must be a .npy array of shape (2p,) saved by qaoa_solver.py
    after a statevector optimisation run.
    """
    path = Path(qsim_params_path)
    if not path.exists():
        raise FileNotFoundError(
            f"QSim parameters not found: {qsim_params_path}\n"
            "Run solve_qaoa(..., backend='statevector', ...) first and ensure\n"
            "save_params=True (params saved to results/warm_start_params/)."
        )
    params = np.load(str(path))
    if len(params) != 2 * p:
        raise ValueError(
            f"Loaded params length {len(params)} does not match 2p={2*p}. "
            "Check that p matches the saved run."
        )
    return params.astype(np.float64)


# ── Helper ────────────────────────────────────────────────────────────────────

def _require(value, name: str, strategy: str) -> None:
    if value is None:
        raise ValueError(
            f"warm_start='{strategy}' requires {name} to be provided. "
            "Pass it to solve_qaoa() or get_initial_params()."
        )
