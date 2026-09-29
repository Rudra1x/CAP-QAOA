"""
error_mitigation.py
===================
Error mitigation for IQM hardware and noise model runs.

Techniques
----------
build_iqm_noise_model()  — Qiskit Aer noise model from IQM Garnet specs
apply_zne()              — Zero-Noise Extrapolation via mitiq
build_rem_calibration()  — Readout Error Mitigation calibration
apply_rem()              — Apply REM filter to raw measurement counts

Reference
---------
formulation.md Section 8 (noise model parameters from IQM Garnet whitepaper 2024)
"""

from __future__ import annotations

import warnings
from typing import Optional


# ── IQM Garnet noise model ────────────────────────────────────────────────────

def build_iqm_noise_model():
    """
    Build a Qiskit Aer noise model calibrated to IQM Garnet specs.

    Parameters from formulation.md Section 8.1 (IQM Garnet whitepaper 2024):
        CZ gate fidelity:    99.51%  → depolarizing p = 0.0049
        PRx gate fidelity:   99.9%   → depolarizing p = 0.001
        T1:                  75 µs
        T2:                  55 µs
        CZ gate duration:    40 ns
        PRx gate duration:   20 ns
        Readout error:       1%

    Returns
    -------
    qiskit_aer.noise.NoiseModel
    """
    try:
        from qiskit_aer.noise import (
            NoiseModel,
            depolarizing_error,
            thermal_relaxation_error,
            ReadoutError,
        )
    except ImportError as e:
        raise ImportError(
            "qiskit-aer required for noise model. "
            "Install with: pip install qiskit-aer"
        ) from e

    noise_model = NoiseModel()

    # CZ gate: depolarizing + thermal relaxation
    p_cz  = 1.0 - 0.9951
    t1    = 75e-6
    t2    = 55e-6
    t_cz  = 40e-9
    t_1q  = 20e-9

    error_cz_dep   = depolarizing_error(p_cz, num_qubits=2)
    error_cz_therm = thermal_relaxation_error(t1, t2, t_cz).expand(
        thermal_relaxation_error(t1, t2, t_cz)
    )
    error_cz = error_cz_dep.compose(error_cz_therm)
    noise_model.add_all_qubit_quantum_error(
        error_cz, ["cx", "cz", "rzz", "rxx", "ryy"]
    )

    # Single-qubit PRx gates: depolarizing + thermal relaxation
    p_1q       = 1.0 - 0.999
    error_1q_dep   = depolarizing_error(p_1q, num_qubits=1)
    error_1q_therm = thermal_relaxation_error(t1, t2, t_1q)
    error_1q   = error_1q_dep.compose(error_1q_therm)
    noise_model.add_all_qubit_quantum_error(
        error_1q, ["rx", "ry", "rz", "h", "x", "y", "z", "u1", "u2", "u3", "u"]
    )

    # Readout error: symmetric 1% bit-flip
    p_ro     = 0.01
    error_ro = ReadoutError([[1 - p_ro, p_ro], [p_ro, 1 - p_ro]])
    noise_model.add_all_qubit_readout_error(error_ro)

    return noise_model


# ── Zero-Noise Extrapolation ──────────────────────────────────────────────────

def apply_zne(
    circuit,
    executor,
    scale_factors:  list[float] = None,
    extrapolation:  str         = "richardson",
) -> float:
    """
    Apply Zero-Noise Extrapolation to a circuit evaluation.

    Runs the circuit at multiple noise scale levels and extrapolates to
    the zero-noise limit.

    Requires: mitiq (pip install mitiq)

    Parameters
    ----------
    circuit : QuantumCircuit
        The QAOA circuit to execute.
    executor : callable
        Function that takes a QuantumCircuit and returns a float
        (the CVaR energy or expectation value).
    scale_factors : list[float], optional
        Noise scale levels. Default [1, 2, 3].
        Scale 1 = standard noise, 2 = doubled noise, etc.
    extrapolation : str
        'richardson' (default) or 'linear'.

    Returns
    -------
    float
        Zero-noise extrapolated energy value.
    """
    if scale_factors is None:
        scale_factors = [1, 2, 3]

    try:
        from mitiq import zne
        from mitiq.zne.scaling import fold_gates_at_random
    except ImportError as e:
        raise ImportError(
            "mitiq required for ZNE. Install with: pip install mitiq"
        ) from e

    if extrapolation == "richardson":
        factory = zne.RichardsonFactory(scale_factors)
    elif extrapolation == "linear":
        factory = zne.LinearFactory(scale_factors)
    else:
        raise ValueError(
            f"extrapolation must be 'richardson' or 'linear', got '{extrapolation}'"
        )

    zne_value = zne.execute_with_zne(
        circuit      = circuit,
        executor     = executor,
        scale_noise  = fold_gates_at_random,
        factory      = factory,
    )
    return float(zne_value)


# ── Readout Error Mitigation ──────────────────────────────────────────────────

def build_rem_calibration(
    backend,
    n_qubits: int,
    n_shots:  int = 8192,
) -> object:
    """
    Build a readout error mitigation filter from calibration circuits.

    REQUIRED for all physical hardware runs.
    Optional (but recommended) for noise model runs.

    Parameters
    ----------
    backend : Qiskit backend
        The hardware or noise-model backend to calibrate on.
    n_qubits : int
        Number of qubits to calibrate (should match the QAOA circuit).
    n_shots : int
        Shots for calibration circuits. Default 8192 (higher = better).

    Returns
    -------
    CompleteMeasFitter object
        Call build_rem_calibration(...).filter.apply(raw_counts) to correct.

    Notes
    -----
    For n_qubits=20 (S instance), complete calibration requires 2^20 = 1M
    circuits which is infeasible. Use tensored calibration instead for n > 10.
    """
    try:
        from qiskit.utils.mitigation import (
            complete_meas_cal,
            CompleteMeasFitter,
            tensored_meas_cal,
            TensoredMeasFitter,
        )
    except ImportError as e:
        raise ImportError(
            "qiskit measurement mitigation utilities required. "
            "Install with: pip install qiskit"
        ) from e

    qubit_list = list(range(n_qubits))

    if n_qubits <= 10:
        # Full calibration: 2^n_qubits circuits
        cal_circuits, state_labels = complete_meas_cal(qubit_list=qubit_list)
        job = backend.run(cal_circuits, shots=n_shots)
        cal_results = job.result()
        fitter = CompleteMeasFitter(cal_results, state_labels)
    else:
        # Tensored calibration: 2 × n_qubits circuits (scalable)
        mit_pattern = [[q] for q in qubit_list]
        cal_circuits, mit_pattern_out = tensored_meas_cal(
            mit_pattern=mit_pattern
        )
        job = backend.run(cal_circuits, shots=n_shots)
        cal_results = job.result()
        fitter = TensoredMeasFitter(cal_results, mit_pattern=mit_pattern_out)

    return fitter


def apply_rem(
    raw_counts: dict[str, int],
    rem_fitter,
) -> dict[str, int]:
    """
    Apply readout error mitigation to raw measurement counts.

    Parameters
    ----------
    raw_counts : dict[str, int]
        Raw counts from Qiskit circuit execution.
    rem_fitter : CompleteMeasFitter or TensoredMeasFitter
        Built by build_rem_calibration().

    Returns
    -------
    dict[str, int]
        Corrected counts with readout errors suppressed.
    """
    corrected = rem_fitter.filter.apply(raw_counts)
    # Round to non-negative integers (mitigation can produce small negatives)
    return {k: max(0, int(round(v))) for k, v in corrected.items()}
