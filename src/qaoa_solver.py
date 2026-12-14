"""
qaoa_solver.py
==============
Full QAOA solver for the CAP-QAOA study.

Circuit architecture (formulation.md Section 5):
    1. Initial state: equal superposition (modified by warm-start)
    2. Problem unitary U_C(γ): ZZ + Z rotations from Ising Hamiltonian
    3. Mixer unitary U_B(β):   XY mixer — one-hot constraint-preserving
    4. Measurement: n_shots repetitions
    5. CVaR decode: best α-fraction → mean energy

Backends
--------
'statevector' : AerSimulator noiseless (COBYLA by default)
'iqm_noise'   : AerSimulator + IQM Garnet calibrated noise model
'iqm_garnet'  : IQM Garnet physical device (20 qubits)
'iqm_emerald' : IQM Emerald physical device (54 qubits)
'ibm_noise'   : AerSimulator + IBM FakeBackend noise model
'ibm_hw'      : IBM physical device via qiskit-ibm-runtime

Optimizers
----------
'SPSA'      : Custom SPSA (Spall 1992) — used for all noisy backends
'COBYLA'    : scipy — used for statevector (noiseless) only
'ADAM'      : Custom Adam with parameter-shift gradients
'AMSGrad'   : Custom AMSGrad variant
'Powell'    : scipy
'LBFGS'     : scipy (L-BFGS-B)
'NelderMead': scipy

Formulations (v3)
-----------------
'legacy'            original QUBO (capacity weight 1.1*max profit, one-hot terms
                    in the circuit, raw gamma). Kept only to reproduce v1/v2.
'squared_rule'      DEFAULT. lam*(sum d x - C)^2 with lam from a scale rule fitted
                    on training instances (results/penalty_weights.json).
'squared_oracle'    same form, per-instance weight tuned against the optimum
                    (ceiling only).
'unbalanced_*'      -lam1*h + lam2*h^2. Under the XY mixer the linear term is
                    constant, so this is equivalent to the squared form.
For all non-legacy formulations:
  - one-hot penalty terms are left out of the circuit (constant under XY),
    but kept in the classical energy used by CVaR so leaked shots are penalized;
  - gamma is in normalized units: H_C is divided by the one-hot energy range.

Gradient-based optimizers (ADAM, AMSGrad) use central finite differences.
The v1/v2 code used a pi/2 parameter-shift rule, which is not valid for these
cost layers (gamma multiplies many terms with different coefficients).

Notes
-----
- Qiskit bit ordering: rightmost bit = q[0]. Bitstrings are reversed when
  converting to binary vectors (see _bitstring_to_x).
- Physical qubit layout for IQM Garnet uses 2×2 block assignment from
  formulation.md Section 6.4 (n_items=5, n_bins=4 only).
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path
from typing import Optional
from qiskit.circuit import ParameterVector
import numpy as np
from src.cap_circuit import spread_w
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.qubo_builder import (
    build_qubo, qubo_to_ising, is_feasible,
    x_to_assignment, evaluate_qubo,
)
from src.qubo_unbalanced import build_qubo_unbalanced
from src.penalty_rules   import resolve_weights
from src.metrics  import approximation_ratio, cvar_decode
from src.warm_start import get_initial_params
from src.error_mitigation import build_iqm_noise_model

# ── Physical qubit layout (formulation.md Section 6.4) ────────────────────────
# IQM Garnet 4×5 square lattice: 2×2 block per item group.
# Key: n_items → {item_i: [physical qubit indices for bins 0..3]}
_GARNET_LAYOUT = {
    5: {
        0: [0,  1,  4,  5],
        1: [2,  3,  6,  7],
        2: [8,  9,  12, 13],
        3: [10, 11, 14, 15],
        4: [16, 17, 18, 19],
    }
}


# ══════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════

def solve_qaoa(
    instance,
    backend:          str   = "statevector",
    optimizer:        str   = "SPSA",
    warm_start:       str   = "milp",
    cvar_alpha:       float = 0.1,
    p:                int   = 1,
    n_shots:          int   = 1024,
    seed:             int   = 42,
    milp_result:      Optional[dict] = None,
    qsim_params_path: Optional[str]  = None,
    max_iterations:   int   = 300,
    save_params:      bool  = False,
    params_save_dir:  str   = "results/warm_start_params",
    formulation:      str   = "squared_rule",
    weights_path:     Optional[str]  = None,
    normalize_gamma:  Optional[bool] = None,
) -> dict:
    """
    Solve a CAP instance using QAOA.

    Parameters
    ----------
    instance : CAPInstance or dict
    backend : str
        Backend identifier (see module docstring).
    optimizer : str
        Classical optimizer (see module docstring).
    warm_start : str
        Initialization strategy: none | milp | gw | qsim | milp_qsim.
    cvar_alpha : float
        CVaR quantile. 1.0 = standard QAOA expectation value.
    p : int
        Number of QAOA layers.
    n_shots : int
        Measurement shots per circuit evaluation.
    seed : int
        Random seed for reproducibility.
    milp_result : dict, optional
        Pre-computed MILP result. Auto-computed if None and warm_start
        requires it.
    qsim_params_path : str, optional
        Path to .npy file with prior statevector parameters.
    max_iterations : int
        Maximum optimizer iterations.
    save_params : bool
        If True, save final parameters to params_save_dir for later transfer.
    params_save_dir : str
        Directory for saved parameters.

    Returns
    -------
    dict (formulation.md Section 11.5)
    """
    # ── Unpack instance ───────────────────────────────────────────────
    if hasattr(instance, "profit"):
        profit   = np.asarray(instance.profit,   dtype=np.float64)
        demand   = np.asarray(instance.demand,   dtype=np.float64)
        capacity = np.asarray(instance.capacity, dtype=np.float64)
        n_items  = int(instance.n_items)
        n_bins   = int(instance.n_bins)
        c_ratio  = float(instance.contention_ratio)
        inst_seed = int(instance.seed)
    else:
        profit   = np.asarray(instance["profit"],   dtype=np.float64)
        demand   = np.asarray(instance["demand"],   dtype=np.float64)
        capacity = np.asarray(instance["capacity"], dtype=np.float64)
        n_items  = int(instance["n_items"])
        n_bins   = int(instance["n_bins"])
        c_ratio  = float(instance["contention_ratio"])
        inst_seed = int(instance["seed"])

    n_vars = n_items * n_bins

    # ── QUBO + Ising ──────────────────────────────────────────────────
    # meta (variable map, sizes) always comes from the original builder.
    Q_legacy, meta = build_qubo(instance)
    lam1 = lam2 = None
    if formulation == "legacy":
        Q_circ = Q_eval = Q_legacy
    else:
        wpath = weights_path or str(_ROOT / "results" / "penalty_weights.json")
        lam1, lam2 = resolve_weights(
            instance, formulation, _instance_name(n_items, n_bins, c_ratio, inst_seed), wpath)
        # Circuit Hamiltonian: no one-hot terms (constant under the XY mixer)
        Q_circ, _, _ = build_qubo_unbalanced(instance, lam1, lam2)
        # Classical energy for CVaR: one-hot terms kept so leaked shots score badly
        lam_onehot = 1.1 * n_bins * float(np.max(np.abs(profit)))
        Q_eval, _, _ = build_qubo_unbalanced(instance, lam1, lam2, lam_onehot=lam_onehot)

    if normalize_gamma is None:
        normalize_gamma = formulation != "legacy"
    E_scale = (_onehot_energy_range(Q_circ, n_items, n_bins, seed)
               if normalize_gamma else 1.0)

    J, h, ising_offset = qubo_to_ising(Q_circ)
    J_c, h_c = J / E_scale, h / E_scale          # coefficients used in the circuit
    n_rzz = int(np.count_nonzero(np.triu(np.abs(J) > 1e-10, k=1)))

    # ── MILP result (needed for warm-start and AR denominator) ────────
    if milp_result is None:
      from src.milp_solver import solve_milp
      milp_result = solve_milp(instance)

    milp_optimal = (
        milp_result["objective"]
        if milp_result and milp_result["status"] == "Optimal"
        else None
    )

    # ── Backend ───────────────────────────────────────────────────────
    qk_backend = _get_backend(backend, n_vars)

    # ── Initial parameters ────────────────────────────────────────────
    if formulation == "legacy":
        initial_params = get_initial_params(
            warm_start       = warm_start,
            p                = p,
            instance         = instance,
            milp_result      = milp_result,
            qsim_params_path = qsim_params_path,
            seed             = seed,
        )
    else:
        initial_params = _initial_params_normalized(
            warm_start, p, Q_circ, J_c, E_scale, milp_result, seed)

    # ── Physical layout ───────────────────────────────────────────────
        # ── Initial assignment for one-hot state ──────────────────────────
    initial_assignment = (
        milp_result.get("assignment")
        if milp_result and milp_result.get("status") == "Optimal"
        else None
    )

    # ── Build parameterized circuit ONCE and transpile ONCE ───────────
        # ── Physical layout (IQM hardware backends only) ──────────────────
    layout = _get_layout(backend, n_items, n_bins)

    # ── Build parameterized circuit ONCE and transpile ONCE ───────────
    param_circuit, params_vec = _build_qaoa_circuit_parameterized(
        J_c, h_c, n_items, n_bins, layout, n_vars, p, initial_assignment
    )
    transpiled_circuit = transpile(param_circuit, qk_backend, optimization_level=1)

    # ── Tracking state shared with objective closure ───────────────────
    best_profit   = [float("-inf")]
    best_x        = [None]
    shot_dist_ref = [None]
    iteration_log = []
    call_count    = [0]

    # ── Objective function ────────────────────────────────────────────
    def objective_fn(params: np.ndarray) -> float:
        """Bind parameters, execute pre-transpiled circuit, CVaR decode."""
        bound  = transpiled_circuit.assign_parameters(
            dict(zip(params_vec, params.tolist()))
        )
        counts = qk_backend.run(bound, shots=n_shots).result().get_counts()
        shot_dist = _compute_shot_energies(counts, Q_eval, meta, n_vars)
        shot_dist_ref[0] = shot_dist

        cvar_e = cvar_decode(shot_dist, cvar_alpha)

        # Track best feasible solution across all calls
        for bitstring, _ in shot_dist:
            x = _bitstring_to_x(bitstring, n_vars)
            if is_feasible(x, meta, demand, capacity):
                obj = float(sum(
                    profit[i, j] * x[i * n_bins + j]
                    for i in range(n_items)
                    for j in range(n_bins)
                ))
                if obj > best_profit[0]:
                    best_profit[0] = obj
                    best_x[0]      = x.copy()

        call_count[0] += 1
        iteration_log.append({
            "iteration": call_count[0],
            "cvar_energy": float(cvar_e),
            "objective":   float(best_profit[0]),
        })
        return cvar_e

    # ── Gradient function (central finite differences, for ADAM/AMSGrad) ─
    # The pi/2 parameter-shift rule is not valid here: gamma scales many
    # cost terms with different coefficients.
    fd_eps = 0.05 if normalize_gamma else 1e-3
    def gradient_fn(params: np.ndarray) -> np.ndarray:
        grad = np.zeros(len(params))
        for k in range(len(params)):
            step = np.zeros(len(params)); step[k] = fd_eps
            grad[k] = (objective_fn(params + step) - objective_fn(params - step)) / (2 * fd_eps)
        return grad

    # ── Run optimizer ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    final_params, _ = _run_optimizer(
        optimizer_str  = optimizer,
        objective_fn   = objective_fn,
        gradient_fn    = gradient_fn,
        initial_params = initial_params,
        max_iterations = max_iterations,
        seed           = seed,
    )
    runtime = time.perf_counter() - t0

    # ── Final circuit evaluation with best params ─────────────────────
    objective_fn(final_params)
    final_shot_dist = shot_dist_ref[0]

    # ── Decode best solution ──────────────────────────────────────────
    if best_x[0] is None:
        # No feasible solution found in any shot — use first bitstring
        if final_shot_dist:
            best_x[0] = _bitstring_to_x(final_shot_dist[0][0], n_vars)
        else:
            best_x[0] = np.zeros(n_vars)
        best_profit[0] = float(sum(
            profit[i, j] * best_x[0][i * n_bins + j]
            for i in range(n_items)
            for j in range(n_bins)
        ))

    assignment = x_to_assignment(best_x[0], meta)

    # Count XY mixer constraint violations (should be 0 with correct mixer)
    n_repaired = _count_repaired(final_shot_dist, n_items, n_bins)

    # Approximation ratio
    ar = (
        approximation_ratio(best_profit[0], milp_optimal)
        if milp_optimal is not None and milp_optimal > 0
        else None
    )

    # ── Save parameters for transfer ─────────────────────────────────
    if save_params:
        _save_params(
            final_params, n_items, n_bins, c_ratio, inst_seed, p,
            params_save_dir,
        )

    return {
        "objective":           best_profit[0],
        "approximation_ratio": ar,
        "assignment":          assignment,
        "n_repaired":          n_repaired,
        "n_iterations":        call_count[0],
        "runtime_s":           round(runtime, 4),
        "shot_distribution":   final_shot_dist,
        "iteration_log":       iteration_log,
        "params_final":        final_params,
        "backend":             backend,
        "optimizer":           optimizer,
        "warm_start":          warm_start,
        "cvar_alpha":          cvar_alpha,
        "p":                   p,
        "n_shots":             n_shots,
        "seed":                seed,
        "n_items":             n_items,
        "n_bins":              n_bins,
        "contention_ratio":    c_ratio,
        "milp_optimal":        milp_optimal,
        "formulation":         formulation,
        "lam1":                lam1,
        "lam2":                lam2,
        "E_scale":             E_scale,
        "n_rzz_per_layer":     n_rzz,
    }


# ══════════════════════════════════════════════════════════════════════
# Formulation helpers (v3)
# ══════════════════════════════════════════════════════════════════════

def _instance_name(n_items: int, n_bins: int, contention: float, seed: int) -> str:
    """Matches data/instances/ file stems, e.g. cap_n5_m4_c07_s1."""
    c = f"{contention:.1f}".replace(".", "")
    return f"cap_n{n_items}_m{n_bins}_c{c}_s{seed}"


def _onehot_energy_range(Q: np.ndarray, n_items: int, n_bins: int,
                         seed: int, n_samples: int = 20000) -> float:
    """max(E) - min(E) of x^T Q x over one-hot assignments.
    Exact when m^n <= 65536, otherwise estimated from random assignments."""
    total = n_bins ** n_items
    if total <= 65536:
        from itertools import product
        A = np.array(list(product(range(n_bins), repeat=n_items)))
    else:
        A = np.random.default_rng(seed).integers(0, n_bins, size=(n_samples, n_items))
    X = np.zeros((len(A), n_items * n_bins))
    X[np.arange(len(A))[:, None], np.arange(n_items)[None, :] * n_bins + A] = 1.0
    E = np.einsum("ka,ab,kb->k", X, Q, X)
    span = float(E.max() - E.min())
    return span if span > 0 else 1.0


def _initial_params_normalized(warm_start: str, p: int, Q_circ: np.ndarray,
                               J_c: np.ndarray, E_scale: float,
                               milp_result: Optional[dict], seed: int) -> np.ndarray:
    """Initial [gamma_1..gamma_p, beta_1..beta_p] in normalized gamma units.

    none : gamma ~ U(-5pi, 5pi), beta ~ U(0, pi)  (exact scans put the
           best p=1 gamma near -13 to -14 on the 20-qubit instances)
    milp : gamma_0 = arctan(E_milp / ||J||_F) * pi/4 with normalized quantities,
           beta_0 = pi/8; p>1 uses a linear ramp. A heuristic, not a derivation.
    """
    rng = np.random.default_rng(seed)
    if warm_start == "none":
        return np.concatenate([rng.uniform(-5 * np.pi, 5 * np.pi, p),
                               rng.uniform(0.0, np.pi, p)])
    if warm_start == "milp":
        if not milp_result or milp_result.get("x_vector") is None:
            raise ValueError("warm_start='milp' needs milp_result with 'x_vector'.")
        x = np.asarray(milp_result["x_vector"], dtype=float)
        e_norm = float(x @ Q_circ @ x) / E_scale
        g0 = np.arctan(e_norm / max(np.linalg.norm(J_c), 1e-12)) * np.pi / 4
        g0 += rng.normal(0.0, 0.05)
        gam = np.array([g0 * (k + 1) / p for k in range(p)])
        bet = np.array([(np.pi / 8) * (1 - k / p) for k in range(p)])
        return np.concatenate([gam, bet])
    raise ValueError(f"warm_start='{warm_start}' is only supported with "
                     "formulation='legacy'. Use 'none' or 'milp'.")


# ══════════════════════════════════════════════════════════════════════
# Circuit construction
# ══════════════════════════════════════════════════════════════════════

def _build_qaoa_circuit(
    J:       np.ndarray,
    h:       np.ndarray,
    gamma:   np.ndarray,
    beta:    np.ndarray,
    n_items: int,
    n_bins:  int,
    layout:  Optional[dict],
    n_vars:  int,
    initial_assignment: Optional[dict] = None,
) -> QuantumCircuit:
    """
    Build a p-layer QAOA circuit.

    Step 1: One-hot initial state — item i → its initial bin (default bin 0).
            XY mixer preserves Hamming weight-1 per item group throughout,
            guaranteeing n_repaired = 0 in all measurements.
    Step 2: for each layer k: U_C(γ_k) then U_B(β_k)
    """
    qc = QuantumCircuit(n_vars)

    # One-hot initialisation per item group.
    # If initial_assignment provided (e.g. from MILP), use that bin.
    # Otherwise default to bin 0 for every item.
    for i in range(n_items):
        bin_j = (
            initial_assignment[i]
            if initial_assignment is not None and initial_assignment.get(i, -1) >= 0
            else 0
        )
        first_q = layout[i][bin_j] if layout is not None else i * n_bins + bin_j
        qc.x(first_q)          # equal superposition

    p = len(gamma)
    for k in range(p):
        _add_problem_unitary(qc, J, h, gamma[k], n_vars)
        _add_xy_mixer(qc, beta[k], n_items, n_bins, layout)

    qc.measure_all()
    return qc

def _build_qaoa_circuit_parameterized(
    J:                  np.ndarray,
    h:                  np.ndarray,
    n_items:            int,
    n_bins:             int,
    layout:             Optional[dict],
    n_vars:             int,
    p:                  int,
    initial_assignment: Optional[dict] = None,
) -> tuple[QuantumCircuit, ParameterVector]:
    """
    Build QAOA circuit with symbolic ParameterVector angles.
    Transpile this once, then bind new values per optimizer call.
    
    Returns circuit and the ParameterVector [gamma_0,...,gamma_{p-1},
    beta_0,...,beta_{p-1}] for use with assign_parameters().
    """
    params_vec = ParameterVector("theta", 2 * p)
    qc         = QuantumCircuit(n_vars)

    # One-hot initial state
    for i in range(n_items):
        bin_j  = (
            initial_assignment[i]
            if initial_assignment is not None
            and initial_assignment.get(i, -1) >= 0
            else 0
        )
        first_q = layout[i][bin_j] if layout is not None else i * n_bins + bin_j
        qc.x(first_q)
        # W state per item group (equal superposition over one-hot states)
        _grp = layout[i] if layout is not None else [i * n_bins + j for j in range(n_bins)]
        spread_w(qc, [first_q] + [q for q in _grp if q != first_q])

    for k in range(p):
        gamma_k = params_vec[k]
        beta_k  = params_vec[p + k]

        # Problem unitary: ZZ and Z rotations
        for a in range(n_vars):
            for b in range(a + 1, n_vars):
                if abs(J[a, b]) > 1e-10:
                    qc.rzz(2.0 * float(J[a, b]) * gamma_k, a, b)
        for a in range(n_vars):
            if abs(h[a]) > 1e-10:
                qc.rz(2.0 * float(h[a]) * gamma_k, a)

        # XY mixer
        for i in range(n_items):
            qubits = layout[i] if layout is not None else [i * n_bins + j for j in range(n_bins)]
            for q_a, q_b in combinations(qubits, 2):
                qc.rxx(2.0 * beta_k, q_a, q_b)
                qc.ryy(2.0 * beta_k, q_a, q_b)

    qc.measure_all()
    return qc, params_vec

def _add_problem_unitary(
    qc:     QuantumCircuit,
    J:      np.ndarray,
    h:      np.ndarray,
    gamma:  float,
    n_vars: int,
) -> None:
    """
    U_C(γ) = exp(-iγ H_C)

    ZZ terms: Rzz(2γ J[a][b], a, b)  for a < b, J[a][b] != 0
    Z  terms: Rz (2γ h[a],    a)     for all a, h[a] != 0
    """
    for a in range(n_vars):
        for b in range(a + 1, n_vars):
            if abs(J[a, b]) > 1e-10:
                qc.rzz(2.0 * gamma * J[a, b], a, b)
    for a in range(n_vars):
        if abs(h[a]) > 1e-10:
            qc.rz(2.0 * gamma * h[a], a)


def _add_xy_mixer(
    qc:      QuantumCircuit,
    beta:    float,
    n_items: int,
    n_bins:  int,
    layout:  Optional[dict],
) -> None:
    """
    U_B(β): XY mixer — applies XX+YY coupling between qubit pairs
    within each item's bin group.

    H_XY(a,b) = -(β/2)(X_a X_b + Y_a Y_b)
    → swaps |01⟩ ↔ |10⟩, fixes |00⟩ and |11⟩
    → confines evolution to feasible one-hot subspace

    Implemented as: Rxx(2β, a, b) + Ryy(2β, a, b) per pair.
    """
    for i in range(n_items):
        if layout is not None:
            qubits = layout[i]                  # physical qubits for item i
        else:
            qubits = [i * n_bins + j for j in range(n_bins)]

        for q_a, q_b in combinations(qubits, 2):
            qc.rxx(2.0 * beta, q_a, q_b)
            qc.ryy(2.0 * beta, q_a, q_b)


# ══════════════════════════════════════════════════════════════════════
# Circuit execution
# ══════════════════════════════════════════════════════════════════════

def _get_backend(backend_str: str, n_vars: int):
    """Return the Qiskit backend object for the given identifier."""
    backend_str = backend_str.lower()

    if backend_str == "statevector":
        return AerSimulator(method="statevector")

    elif backend_str == "iqm_noise":
        noise_model = build_iqm_noise_model()
        return AerSimulator(
            method="matrix_product_state",
            noise_model=noise_model,
        )

    elif backend_str in ("iqm_garnet", "iqm_emerald"):
        try:
            from iqm.qiskit_iqm import IQMProvider
        except ImportError as e:
            raise ImportError(
                "qiskit-iqm required for IQM hardware. "
                "Install with: pip install qiskit-iqm"
            ) from e
        server_url = os.environ.get("IQM_SERVER_URL")
        if not server_url:
            raise EnvironmentError(
                "IQM_SERVER_URL environment variable not set. "
                "Set it to your IQM Resonance server URL, e.g.:\n"
                "  $env:IQM_SERVER_URL = 'https://resonance.meetiqm.com/garnet'"
            )
        provider = IQMProvider(server_url)
        return provider.get_backend()

    elif backend_str == "ibm_noise":
        try:
            from qiskit_ibm_runtime.fake_provider import FakeNairobiV2
            return AerSimulator.from_backend(FakeNairobiV2())
        except ImportError as e:
            raise ImportError(
                "qiskit-ibm-runtime required for IBM noise model. "
                "Install with: pip install qiskit-ibm-runtime"
            ) from e

    elif backend_str == "ibm_hw":
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService
        except ImportError as e:
            raise ImportError(
                "qiskit-ibm-runtime required for IBM hardware. "
                "Install with: pip install qiskit-ibm-runtime"
            ) from e
        service = QiskitRuntimeService()
        return service.least_busy(operational=True, min_num_qubits=n_vars)

    else:
        raise ValueError(
            f"Unknown backend '{backend_str}'. Choose from: "
            "statevector | iqm_noise | iqm_garnet | iqm_emerald | "
            "ibm_noise | ibm_hw"
        )


def _get_layout(backend_str: str, n_items: int, n_bins: int) -> Optional[dict]:
    """Return physical qubit layout for IQM hardware backends, else None."""
    if backend_str not in ("iqm_garnet", "iqm_emerald"):
        return None
    if n_items not in _GARNET_LAYOUT:
        warnings.warn(
            f"No pre-defined IQM layout for n_items={n_items}. "
            "Using logical qubit ordering. Circuit transpiler will handle mapping.",
            stacklevel=3,
        )
        return None
    return _GARNET_LAYOUT[n_items]


def _execute_circuit(
    circuit: QuantumCircuit,
    backend,
    n_shots: int,
) -> dict[str, int]:
    """Transpile and execute the circuit. Return measurement counts."""
    transpiled = transpile(circuit, backend, optimization_level=1)
    job    = backend.run(transpiled, shots=n_shots)
    result = job.result()
    return result.get_counts()


def _compute_shot_energies(
    counts: dict[str, int],
    Q:      np.ndarray,
    meta:   dict,
    n_vars: int,
) -> list[tuple[str, float]]:
    """
    Convert Qiskit measurement counts to (bitstring, energy) pairs.

    Qiskit returns counts like {"1010": 423, "0101": 211, ...}
    Each key is a bitstring with rightmost character = q[0].
    We expand counts so each shot is a separate entry.

    Returns list sorted by energy ascending (best shots first).
    """
    shot_dist = []
    for bitstring, count in counts.items():
        x = _bitstring_to_x(bitstring, n_vars)
        e = float(evaluate_qubo(Q, x))
        for _ in range(count):
            shot_dist.append((bitstring, e))
    shot_dist.sort(key=lambda t: t[1])
    return shot_dist


def _bitstring_to_x(bitstring: str, n_vars: int) -> np.ndarray:
    """
    Convert Qiskit bitstring to binary vector x.

    Qiskit convention: rightmost character = q[0].
    We reverse the string so index k → x[k].
    """
    return np.array([int(b) for b in reversed(bitstring)], dtype=np.float64)


def _count_repaired(
    shot_dist: list[tuple[str, float]],
    n_items:   int,
    n_bins:    int,
) -> int:
    """
    Count unique bitstrings that violate the C1 one-hot constraint.

    With a correct XY mixer, this should always be 0.
    A non-zero value indicates a mixer implementation bug.
    """
    seen     = set()
    n_repair = 0
    for bitstring, _ in shot_dist:
        if bitstring in seen:
            continue
        seen.add(bitstring)
        x = np.array([int(b) for b in reversed(bitstring)], dtype=np.float64)
        for i in range(n_items):
            assigned = int(x[i * n_bins:(i + 1) * n_bins].sum())
            if assigned > 1:
                n_repair += 1
                break
    return n_repair


# ══════════════════════════════════════════════════════════════════════
# Classical optimizers
# ══════════════════════════════════════════════════════════════════════

def _run_optimizer(
    optimizer_str:  str,
    objective_fn,
    gradient_fn,
    initial_params: np.ndarray,
    max_iterations: int,
    seed:           int,
) -> tuple[np.ndarray, list]:
    """Dispatch to the appropriate classical optimizer."""
    opt = optimizer_str.upper()

    if opt == "SPSA":
        return _spsa(objective_fn, initial_params, max_iterations, seed)

    elif opt in ("COBYLA", "POWELL", "LBFGS", "NELDER-MEAD", "NELDERMEAD"):
        method = {
            "COBYLA":     "COBYLA",
            "POWELL":     "Powell",
            "LBFGS":      "L-BFGS-B",
            "NELDER-MEAD":"Nelder-Mead",
            "NELDERMEAD": "Nelder-Mead",
        }[opt]
        return _scipy_minimize(objective_fn, initial_params, method, max_iterations)

    elif opt == "ADAM":
        return _adam(objective_fn, gradient_fn, initial_params, max_iterations, seed)

    elif opt == "AMSGRAD":
        return _amsgrad(objective_fn, gradient_fn, initial_params, max_iterations, seed)

    else:
        raise ValueError(
            f"Unknown optimizer '{optimizer_str}'. Choose from: "
            "SPSA | COBYLA | ADAM | AMSGrad | Powell | LBFGS | NelderMead"
        )


def _spsa(
    objective_fn,
    theta_0:        np.ndarray,
    max_iter:       int,
    seed:           int,
    a:              float = 0.1,
    c:              float = 0.1,
    alpha:          float = 0.602,
    gamma_spsa:     float = 0.101,
) -> tuple[np.ndarray, list]:
    """
    SPSA: Simultaneous Perturbation Stochastic Approximation.

    Gradient estimate uses only 2 circuit evaluations regardless of
    parameter count. Convergence proven under stochastic noise (Spall 1992).

    Decaying schedules:
        a_k = a / (k + 1 + A)^alpha    A = 10% of max_iter
        c_k = c / (k + 1)^gamma
    """
    rng   = np.random.default_rng(seed)
    theta = theta_0.copy().astype(np.float64)
    A     = int(0.1 * max_iter)
    log   = []

    for k in range(max_iter):
        a_k   = a / (k + 1 + A) ** alpha
        c_k   = c / (k + 1) ** gamma_spsa

        delta = rng.choice([-1.0, 1.0], size=len(theta))
        f_pos = objective_fn(theta + c_k * delta)
        f_neg = objective_fn(theta - c_k * delta)

        g_hat = (f_pos - f_neg) / (2.0 * c_k) * delta
        theta = theta - a_k * g_hat

        log.append({"iteration": k + 1, "a_k": a_k, "c_k": c_k})

    return theta, log


def _scipy_minimize(
    objective_fn,
    theta_0:    np.ndarray,
    method:     str,
    max_iter:   int,
) -> tuple[np.ndarray, list]:
    """Wrapper around scipy.optimize.minimize for gradient-free methods."""
    from scipy.optimize import minimize

    result = minimize(
        objective_fn,
        theta_0,
        method  = method,
        options = {"maxiter": max_iter, "disp": False},
    )
    return result.x, []


def _adam(
    objective_fn,
    gradient_fn,
    theta_0:    np.ndarray,
    max_iter:   int,
    seed:       int,
    lr:         float = 0.01,
    beta1:      float = 0.9,
    beta2:      float = 0.999,
    eps:        float = 1e-8,
) -> tuple[np.ndarray, list]:
    """
    ADAM optimizer with parameter-shift gradients.

    Each gradient step costs 2×n_params circuit evaluations.
    For p=1 (2 params): 4 evaluations/step.
    Use on statevector only unless QPU time budget allows.
    """
    theta = theta_0.copy().astype(np.float64)
    m     = np.zeros_like(theta)
    v     = np.zeros_like(theta)
    log   = []

    for t in range(1, max_iter + 1):
        g     = gradient_fn(theta)
        m     = beta1 * m + (1 - beta1) * g
        v     = beta2 * v + (1 - beta2) * g ** 2
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)
        log.append({"iteration": t})

    return theta, log


def _amsgrad(
    objective_fn,
    gradient_fn,
    theta_0:    np.ndarray,
    max_iter:   int,
    seed:       int,
    lr:         float = 0.01,
    beta1:      float = 0.9,
    beta2:      float = 0.999,
    eps:        float = 1e-8,
) -> tuple[np.ndarray, list]:
    """
    AMSGrad: ADAM variant with non-decreasing second moment (Reddi 2018).
    More stable than ADAM in some noisy settings.
    """
    theta  = theta_0.copy().astype(np.float64)
    m      = np.zeros_like(theta)
    v      = np.zeros_like(theta)
    v_hat  = np.zeros_like(theta)
    log    = []

    for t in range(1, max_iter + 1):
        g        = gradient_fn(theta)
        m        = beta1 * m + (1 - beta1) * g
        v        = beta2 * v + (1 - beta2) * g ** 2
        v_hat    = np.maximum(v_hat, v)
        theta    = theta - lr * m / (np.sqrt(v_hat) + eps)
        log.append({"iteration": t})

    return theta, log


# ══════════════════════════════════════════════════════════════════════
# Parameter persistence
# ══════════════════════════════════════════════════════════════════════

def _save_params(
    params:       np.ndarray,
    n_items:      int,
    n_bins:       int,
    contention:   float,
    inst_seed:    int,
    p:            int,
    save_dir:     str,
) -> str:
    """Save final QAOA parameters to a .npy file for later transfer."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    c_str = str(contention).replace(".", "")
    fname = f"n{n_items}_m{n_bins}_c{c_str}_s{inst_seed}_p{p}.npy"
    fpath = Path(save_dir) / fname
    np.save(str(fpath), params)
    return str(fpath)
