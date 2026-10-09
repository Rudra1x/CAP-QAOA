"""
Extract optimal QAOA parameters from a short statevector run.
These fixed parameters are used for hardware validation (no optimization on hardware).
Costs zero hardware credits. Takes ~2 minutes.
"""

import sys
import numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.qaoa_solver            import solve_qaoa
from src.milp_solver            import solve_milp

INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
SAVE_PATH     = "results/best_params_n5_c07.npy"

instance    = load_instance(INSTANCE_PATH)
milp_result = solve_milp(instance)
print(f"MILP optimal: {milp_result['objective']:.4f}")

# Run short statevector optimization to get good parameters
# 5 seeds, take the best
best_ar     = 0
best_params = None

for seed in range(5):
    result = solve_qaoa(
        instance       = instance,
        backend        = "statevector",
        optimizer      = "COBYLA",
        warm_start     = "milp",
        cvar_alpha     = 0.1,
        p              = 1,
        n_shots        = 1024,
        seed           = seed,
        milp_result    = milp_result,
        max_iterations = 100,
        save_params    = True,
    )
    print(f"  Seed {seed}: AR={result['approximation_ratio']:.4f}")

    if result["approximation_ratio"] > best_ar:
        best_ar     = result["approximation_ratio"]
        best_params = result.get("params_final")

if best_params is not None:
    np.save(SAVE_PATH, best_params)
    print(f"\nBest AR:     {best_ar:.4f}")
    print(f"Best params: gamma={best_params[0]:.6f}  beta={best_params[1]:.6f}")
    print(f"Saved to:    {SAVE_PATH}")
else:
    print("\nERROR: final_params not returned by solve_qaoa.")
    print("Check that qaoa_solver.py returns 'final_params' in the result dict.")