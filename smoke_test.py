# Add to smoke_test_noise.py — replace the existing content
import time
from data.generate_cap_instance import generate_cap_instance
from src.qaoa_solver import solve_qaoa

instance = generate_cap_instance(5, 4, 0.7, 1)
t = time.time()
r = solve_qaoa(
    instance=instance, backend='iqm_noise', optimizer='SPSA',
    warm_start='milp', cvar_alpha=0.1, p=1,
    n_shots=1024, seed=0, max_iterations=75,
)
elapsed = time.time() - t
print(f"75 iterations: {elapsed:.0f}s = {elapsed/60:.1f} min per run")
print(f"Exp 1 estimate: {elapsed/60 * 20 * 7 / 60:.1f} hours total")
print(f"AR: {r['approximation_ratio']:.4f}  n_repaired: {r['n_repaired']}")