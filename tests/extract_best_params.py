"""
Extract optimal p=1 QAOA parameters (W-state circuit) from a short
statevector run. Used as fixed parameters for hardware validation.
Costs no hardware credits.

Run AFTER tools/apply_w_state_fix.py has patched src/qaoa_solver.py.
"""

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.qaoa_solver            import solve_qaoa
from src.milp_solver            import solve_milp

INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
SAVE_PATH     = _ROOT / "results" / "best_params_n5_c07_wstate.npy"
N_SEEDS       = 10

instance    = load_instance(INSTANCE_PATH)
milp_result = solve_milp(instance)
print(f"MILP optimal: {milp_result['objective']:.4f}")

best_ar, best_params = -1.0, None
for seed in range(N_SEEDS):
    r = solve_qaoa(
        instance=instance, backend="statevector", optimizer="COBYLA",
        warm_start="milp", cvar_alpha=0.1, p=1, n_shots=1024, seed=seed,
        milp_result=milp_result, max_iterations=100,
    )
    ar = r["approximation_ratio"] or 0.0
    print(f"  Seed {seed}: AR={ar:.4f}  params={np.round(r['params_final'], 4)}")
    if ar > best_ar:
        best_ar, best_params = ar, np.asarray(r["params_final"])

SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
np.save(SAVE_PATH, best_params)
print(f"\nBest AR: {best_ar:.4f}  gamma={best_params[0]:.6f}  beta={best_params[1]:.6f}")
print(f"Saved:   {SAVE_PATH}")
