"""
Validate the saved W-state parameters on statevector and the noise model
before spending hardware credits. Full feasibility (one-hot + capacity).
"""

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import build_qubo, qubo_to_ising
from src.metrics                import approximation_ratio
from src.cap_circuit            import build_fixed_qaoa_circuit, decode_counts_full
from src.error_mitigation       import build_iqm_noise_model

from qiskit     import transpile
from qiskit_aer import AerSimulator

INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
PARAMS_PATH   = _ROOT / "results" / "best_params_n5_c07_wstate.npy"
N_SHOTS       = 2048
N_REPEATS     = 5

instance = load_instance(INSTANCE_PATH)
milp_opt = solve_milp(instance)["objective"]
gamma, beta = np.load(PARAMS_PATH)[:2]
Q, meta  = build_qubo(instance)
J, h, _  = qubo_to_ising(Q)
n_items, n_bins, n_vars = meta["n_items"], meta["n_bins"], meta["n_vars"]
circuit  = build_fixed_qaoa_circuit(J, h, gamma, beta, n_items, n_bins, n_vars)

print(f"gamma={gamma:.6f} beta={beta:.6f}  MILP optimal={milp_opt:.4f}")


def evaluate(backend, label):
    ars, feas, cap = [], [], []
    tc = transpile(circuit, backend, optimization_level=1)
    for _ in range(N_REPEATS):
        counts = backend.run(tc, shots=N_SHOTS).result().get_counts()
        d = decode_counts_full(counts, instance, n_items, n_bins)
        ars.append(0.0 if d["best_profit"] is None
                   else approximation_ratio(d["best_profit"], milp_opt))
        feas.append(100 * d["n_feasible"] / d["n_shots"])
        cap.append(d["n_capacity_only"])
    print(f"\n{label}")
    print(f"  AR:            {np.mean(ars):.4f} ± {np.std(ars):.4f} (min {np.min(ars):.4f})")
    print(f"  Feasible %:    {np.mean(feas):.1f}")
    print(f"  Capacity-only violations: {np.mean(cap):.1f} of {N_SHOTS}")
    return np.mean(ars)


ar_sv = evaluate(AerSimulator(method="statevector"), "Statevector")
ar_nm = evaluate(AerSimulator(method="matrix_product_state",
                              noise_model=build_iqm_noise_model()), "IQM noise model")

print("\nPARAMS VALIDATED" if ar_sv >= 0.95 and ar_nm >= 0.85
      else "\nWARNING: weaker than expected — share this output before using hardware")
