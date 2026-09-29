from data.generate_cap_instance import generate_cap_instance
from src.qaoa_solver import solve_qaoa

instance = generate_cap_instance(n_items=3, n_bins=4, contention_ratio=0.7, seed=1)

result = solve_qaoa(
    instance=instance,
    backend='statevector',
    optimizer='COBYLA',
    warm_start='none',
    cvar_alpha=1.0,
    p=1,
    n_shots=1024,
    seed=0,
)

print(f"AR:         {result['approximation_ratio']:.4f}")
print(f"n_repaired: {result['n_repaired']}")
print(f"Iterations: {result['n_iterations']}")
print(f"Objective:  {result['objective']:.4f}")
print(f"MILP opt:   {result['milp_optimal']:.4f}")