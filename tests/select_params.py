"""
select_params.py
================
Choose fixed p=1 parameters for hardware by EXACT probability of the
optimal assignment, not by best-of-samples AR (which saturates at 1.0
when shots exceed the number of one-hot states).

Steps
  1. Run COBYLA from N_SEEDS starting points (statevector, W-state circuit).
  2. For each result, compute exact metrics from the statevector:
       p_optimal      probability of the MILP-optimal assignment
       p_feasible     probability mass on assignments meeting both constraints
       exp_feas_ar    expected profit/optimum, conditional on feasibility
  3. Compare with the random baseline (gamma = beta = 0: uniform over
     one-hot states, so p_optimal = 1 / m^n).
  4. Save the best-by-p_optimal parameters and validate them on the
     IQM noise model with shot-based metrics.

Output: results/best_params_n5_c07_wstate.npy
        results/param_selection_n5.json

Usage:  python tests/select_params.py
"""

import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from qiskit                 import transpile
from qiskit.quantum_info    import Statevector
from qiskit_aer             import AerSimulator

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qaoa_solver            import solve_qaoa
from src.qubo_builder           import build_qubo, qubo_to_ising
from src.error_mitigation       import build_iqm_noise_model
from src.cap_circuit            import (build_fixed_qaoa_circuit, bitstring_to_x,
                                        is_cap_feasible, profit_of, shot_metrics)

INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
SAVE_PARAMS   = _ROOT / "results" / "best_params_n5_c07_wstate.npy"
SAVE_REPORT   = _ROOT / "results" / "param_selection_n5.json"
N_SEEDS       = 10
VAL_SHOTS     = 2048
VAL_REPEATS   = 5

inst  = load_instance(INSTANCE_PATH)
milp  = solve_milp(inst)
opt   = milp["objective"]
Q, meta = build_qubo(inst)
J, h, _ = qubo_to_ising(Q)
n_items, n_bins, n_vars = meta["n_items"], meta["n_bins"], meta["n_vars"]


def exact_metrics(gamma: float, beta: float) -> dict:
    qc = build_fixed_qaoa_circuit(J, h, gamma, beta, n_items, n_bins, n_vars)
    qc.remove_final_measurements()
    probs = Statevector(qc).probabilities_dict()
    p_opt = p_feas = e_profit = 0.0
    for bs, p in probs.items():
        if p < 1e-14:
            continue
        x = bitstring_to_x(bs)
        if not is_cap_feasible(x, inst, n_items, n_bins):
            continue
        pr = profit_of(x, inst, n_items, n_bins)
        p_feas   += p
        e_profit += p * pr
        if pr >= opt - 1e-6:
            p_opt += p
    return {"p_optimal": p_opt, "p_feasible": p_feas,
            "exp_feas_ar": (e_profit / p_feas / opt) if p_feas > 0 else 0.0}


print(f"MILP optimal: {opt:.4f}")
baseline = exact_metrics(0.0, 0.0)
print(f"\nRandom baseline (gamma=beta=0):  P(opt)={baseline['p_optimal']:.5f}  "
      f"P(feasible)={baseline['p_feasible']:.4f}  E[AR|feas]={baseline['exp_feas_ar']:.4f}")

# ── 1-2. Optimize, then score exactly ────────────────────────────────────────
candidates = []
print(f"\n{'seed':>4} {'gamma':>9} {'beta':>8} {'P(opt)':>9} {'P(feas)':>8} "
      f"{'E[AR|feas]':>11} {'x baseline':>11}")
for seed in range(N_SEEDS):
    r = solve_qaoa(instance=inst, backend="statevector", optimizer="COBYLA",
                   warm_start="milp", cvar_alpha=0.1, p=1, n_shots=1024,
                   seed=seed, milp_result=milp, max_iterations=100)
    g, b = (float(v) for v in r["params_final"][:2])
    m = exact_metrics(g, b)
    m.update({"seed": seed, "gamma": g, "beta": b})
    candidates.append(m)
    print(f"{seed:>4} {g:>9.4f} {b:>8.4f} {m['p_optimal']:>9.5f} {m['p_feasible']:>8.4f} "
          f"{m['exp_feas_ar']:>11.4f} {m['p_optimal'] / baseline['p_optimal']:>10.1f}x")

best = max(candidates, key=lambda c: c["p_optimal"])
SAVE_PARAMS.parent.mkdir(parents=True, exist_ok=True)
np.save(SAVE_PARAMS, np.array([best["gamma"], best["beta"]]))
print(f"\nSelected seed {best['seed']}: gamma={best['gamma']:.6f} beta={best['beta']:.6f}  "
      f"P(opt)={best['p_optimal']:.5f} "
      f"({best['p_optimal'] / baseline['p_optimal']:.1f}x random)")

# ── 4. Noise-model validation with shot metrics ──────────────────────────────
backend = AerSimulator(method="matrix_product_state", noise_model=build_iqm_noise_model())
qc = build_fixed_qaoa_circuit(J, h, best["gamma"], best["beta"], n_items, n_bins, n_vars)
tc = transpile(qc, backend, optimization_level=1)
val = [shot_metrics(backend.run(tc, shots=VAL_SHOTS).result().get_counts(),
                    inst, n_items, n_bins, opt) for _ in range(VAL_REPEATS)]
agg = {k: (float(np.mean([v[k] for v in val])), float(np.std([v[k] for v in val])))
       for k in ("p_optimal", "feasible_frac", "mean_feasible_ar", "best_ar")}

print(f"\nIQM noise model ({VAL_REPEATS} x {VAL_SHOTS} shots):")
for k, (mu, sd) in agg.items():
    print(f"  {k:<17} {mu:.5f} ± {sd:.5f}")

json.dump({"milp_optimal": opt, "baseline": baseline, "candidates": candidates,
           "selected": best, "noise_validation": agg},
          open(SAVE_REPORT, "w"), indent=2)
print(f"\nSaved: {SAVE_PARAMS}\n       {SAVE_REPORT}")