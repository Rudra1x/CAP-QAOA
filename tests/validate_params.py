"""
Validate saved QAOA parameters before hardware execution.
Runs fixed-parameter circuit (no optimization) on both simulators.
Costs zero hardware credits. Takes ~5 minutes.
"""

import sys
import numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import build_qubo, qubo_to_ising
from src.metrics                import approximation_ratio, cvar_decode
from src.qubo_builder           import x_to_assignment, is_feasible

from qiskit import transpile
from qiskit.circuit import QuantumCircuit, ParameterVector
from qiskit_aer import AerSimulator
from src.error_mitigation import build_iqm_noise_model

INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
PARAMS_PATH   = "results/best_params_n5_c07.npy"
N_SHOTS       = 2048    # more shots for confident validation
N_REPEATS     = 5       # repeat to check variance

instance    = load_instance(INSTANCE_PATH)
milp_result = solve_milp(instance)
milp_opt    = milp_result["objective"]
params      = np.load(PARAMS_PATH)
gamma, beta = params[0], params[1]

print(f"Params:       gamma={gamma:.6f}  beta={beta:.6f}")
print(f"MILP optimal: {milp_opt:.4f}")
print(f"Shots:        {N_SHOTS} per repeat  |  Repeats: {N_REPEATS}")

# Build QUBO and Ising
Q, meta   = build_qubo(instance)
J, h, off = qubo_to_ising(Q)
n_vars    = meta["n_vars"]
n_items   = meta["n_items"]
n_bins    = meta["n_bins"]

# Build fixed-parameter circuit
def build_fixed_circuit(gamma, beta):
    from itertools import combinations
    qc = QuantumCircuit(n_vars)
    for i in range(n_items):
        qc.x(i * n_bins)
    for a in range(n_vars):
        for b in range(a + 1, n_vars):
            if abs(J[a, b]) > 1e-10:
                qc.rzz(2.0 * float(J[a, b]) * gamma, a, b)
    for a in range(n_vars):
        if abs(h[a]) > 1e-10:
            qc.rz(2.0 * float(h[a]) * gamma, a)
    for i in range(n_items):
        qubits = [i * n_bins + j for j in range(n_bins)]
        for q_a, q_b in combinations(qubits, 2):
            qc.rxx(2.0 * beta, q_a, q_b)
            qc.ryy(2.0 * beta, q_a, q_b)
    qc.measure_all()
    return qc

circuit = build_fixed_circuit(gamma, beta)

def evaluate(backend, label):
    ars, reps = [], []
    for rep in range(N_REPEATS):
        tc     = transpile(circuit, backend, optimization_level=1)
        counts = backend.run(tc, shots=N_SHOTS).result().get_counts()

        best_profit = float("-inf")
        n_repaired  = 0
        shot_dist   = []

        for bitstring, count in counts.items():
            x = np.array([int(b) for b in reversed(bitstring)], dtype=float)
            profit = sum(
                instance.profit[i, j] * x[i * n_bins + j]
                for i in range(n_items)
                for j in range(n_bins)
            )
            # Check one-hot per item
            feasible = all(
                x[i*n_bins:(i+1)*n_bins].sum() <= 1
                for i in range(n_items)
            )
            if not feasible:
                n_repaired += count
            if profit > best_profit:
                best_profit = profit
            e = float(x @ Q @ x)
            for _ in range(count):
                shot_dist.append((bitstring, e))

        ar = approximation_ratio(best_profit, milp_opt)
        ars.append(ar)
        reps.append(n_repaired)

    print(f"\n{label}")
    print(f"  AR:         {np.mean(ars):.4f} ± {np.std(ars):.4f}  "
          f"(min={np.min(ars):.4f})")
    print(f"  n_repaired: {np.mean(reps):.1f} ± {np.std(reps):.1f}  "
          f"(of {N_SHOTS} shots)")
    print(f"  Feasible %: {100*(1 - np.mean(reps)/N_SHOTS):.1f}%")
    return np.mean(ars), np.mean(reps)

# Statevector
sv_backend = AerSimulator(method="statevector")
ar_sv, rep_sv = evaluate(sv_backend, "Statevector (noiseless)")

# IQM noise model
nm_backend = AerSimulator(method="matrix_product_state",
                          noise_model=build_iqm_noise_model())
ar_nm, rep_nm = evaluate(nm_backend, "IQM noise model")

# Summary
print(f"\n{'='*50}")
print(f"Validation Summary")
print(f"{'='*50}")
print(f"Statevector:    AR={ar_sv:.4f}  n_repaired={rep_sv:.1f}")
print(f"IQM noise model: AR={ar_nm:.4f}  n_repaired={rep_nm:.1f}")

if ar_sv >= 0.99 and ar_nm >= 0.90:
    print(f"\nPARAMS VALIDATED — safe to use on hardware.")
    print(f"Expected hardware AR: {ar_nm:.4f} ± noise model accuracy")
else:
    print(f"\nWARNING — params may not be optimal. Do not use on hardware.")
    print(f"Re-run extract_best_params.py with more seeds.")