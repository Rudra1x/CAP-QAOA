"""
n=20 (80 qubits): MILP + noise-model simulation with the W-state circuit.
Fixed parameters from the MILP warm-start formula. Saves a JSON summary.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import build_qubo, qubo_to_ising
from src.warm_start             import get_initial_params
from src.cap_circuit            import build_fixed_qaoa_circuit, shot_metrics
from src.error_mitigation       import build_iqm_noise_model

from qiskit     import transpile
from qiskit_aer import AerSimulator

INSTANCE_PATH = _ROOT / "data" / "instances" / "cap_n20_m4_c07_s1.json"
OUT_PATH      = _ROOT / "results" / "n20_noise_model_summary_v2.json"
N_SHOTS, N_REPEATS = 256, 5

inst = load_instance(str(INSTANCE_PATH))
t0   = time.time(); milp = solve_milp(inst); milp_time = time.time() - t0
opt  = milp["objective"]
print(f"MILP optimal {opt:.4f} in {milp_time:.2f}s")

gamma, beta = get_initial_params(warm_start="milp", p=1, instance=inst, milp_result=milp)[:2]
Q, meta = build_qubo(inst); J, h, _ = qubo_to_ising(Q)
qc = build_fixed_qaoa_circuit(J, h, gamma, beta, meta["n_items"], meta["n_bins"], meta["n_vars"])

backend = AerSimulator(method="matrix_product_state", noise_model=build_iqm_noise_model())
tc = transpile(qc, optimization_level=1)          # no coupling map for MPS

runs = []
for r in range(N_REPEATS):
    t = time.time()
    counts = backend.run(tc, shots=N_SHOTS).result().get_counts()
    m = shot_metrics(counts, inst, meta["n_items"], meta["n_bins"], opt)
    runs.append(m)
    print(f"  Repeat {r+1}: best AR={m['best_ar']:.4f}  P(opt)={m['p_optimal']:.4f}  "
          f"feasible={100*m['feasible_frac']:.1f}%  ({time.time()-t:.0f}s)")

summary = {
    "instance": "cap_n20_m4_c07_s1", "n_qubits": meta["n_vars"],
    "init_state": "W", "feasibility": "one-hot + capacity",
    "gamma": float(gamma), "beta": float(beta), "n_shots": N_SHOTS,
    "milp_optimal": opt, "milp_runtime_s": milp_time, "runs": runs,
    "mean_best_ar":      float(np.mean([m["best_ar"] for m in runs])),
    "std_best_ar":       float(np.std([m["best_ar"] for m in runs])),
    "mean_p_optimal":    float(np.mean([m["p_optimal"] for m in runs])),
    "mean_feasible_frac": float(np.mean([m["feasible_frac"] for m in runs])),
}
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
json.dump(summary, open(OUT_PATH, "w"), indent=2)
print(f"\nMean best AR {summary['mean_best_ar']:.4f} ± {summary['std_best_ar']:.4f}  "
      f"-> {OUT_PATH}")
