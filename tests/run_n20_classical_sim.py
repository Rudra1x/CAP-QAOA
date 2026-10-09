"""
Run MILP and noise model simulation for n=20 to complete three-tier comparison.
MILP: fast, exact.
Simulation: fixed parameters on IQM noise model MPS — 5 repeats only.
"""

import sys, time
import numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import build_qubo, qubo_to_ising
from src.warm_start             import get_initial_params
from src.metrics                import approximation_ratio

from qiskit           import QuantumCircuit, transpile
from qiskit_aer       import AerSimulator
from src.error_mitigation import build_iqm_noise_model
from itertools        import combinations

INSTANCE_PATH = str(_ROOT / "data" / "instances" / "cap_n20_m4_c07_s1.json")
N_SHOTS       = 256
N_REPEATS     = 5   # keep low — 80q MPS is slow

instance    = load_instance(INSTANCE_PATH)
n_items     = instance.n_items
n_bins      = instance.n_bins

# ── MILP ──────────────────────────────────────────────────────────────────────
print("Running MILP...")
t0          = time.time()
milp_result = solve_milp(instance)
milp_time   = time.time() - t0
milp_opt    = milp_result["objective"]

print(f"MILP optimal:  {milp_opt:.4f}")
print(f"MILP runtime:  {milp_time:.2f}s")
print(f"Assignment:    {milp_result['assignment']}")

# ── Get params ────────────────────────────────────────────────────────────────
params = get_initial_params(
    warm_start  = "milp",
    p           = 1,
    instance    = instance,
    milp_result = milp_result,
)
gamma, beta = params[0], params[1]
print(f"\nParams: gamma={gamma:.6f}  beta={beta:.6f}")

# ── Build circuit ─────────────────────────────────────────────────────────────
Q, meta   = build_qubo(instance)
J, h, off = qubo_to_ising(Q)
n_vars    = meta["n_vars"]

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

print(f"\nCircuit: {n_vars}q depth={qc.depth()} gates={sum(qc.count_ops().values())}")

# ── IQM noise model simulation ────────────────────────────────────────────────
print(f"\nRunning IQM noise model simulation ({N_REPEATS} repeats)...")
backend = AerSimulator(method="matrix_product_state",
                       noise_model=build_iqm_noise_model())
tc = transpile(qc, backend, optimization_level=1)

ars, reps = [], []
for rep in range(N_REPEATS):
    t0     = time.time()
    counts = backend.run(tc, shots=N_SHOTS).result().get_counts()
    elapsed = time.time() - t0

    best_profit = float("-inf")
    n_repaired  = 0

    for bitstring, count in counts.items():
        x = np.array([int(b) for b in reversed(bitstring)], dtype=float)
        feasible = all(
            x[i * n_bins:(i+1) * n_bins].sum() <= 1
            for i in range(n_items)
        )
        if not feasible:
            n_repaired += count
            continue
        profit = sum(
            instance.profit[i, j] * x[i * n_bins + j]
            for i in range(n_items)
            for j in range(n_bins)
        )
        if profit > best_profit:
            best_profit = profit

    ar = 0.0 if best_profit == float("-inf") \
         else approximation_ratio(best_profit, milp_opt)
    ars.append(ar)
    reps.append(n_repaired)
    print(f"  Repeat {rep+1}: AR={ar:.4f}  "
          f"n_repaired={n_repaired}  elapsed={elapsed:.0f}s")

print(f"\nIQM noise model — n20 Summary")
print(f"  Mean AR:         {np.mean(ars):.4f} ± {np.std(ars):.4f}")
print(f"  Mean n_repaired: {np.mean(reps):.1f}")

# ── Final three-tier table ────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"Three-Tier Comparison — n=20 (80 qubits)")
print(f"{'='*55}")
print(f"{'Method':<25} {'AR':>8} {'Feasible':>10}")
print(f"-"*45)
print(f"{'Classical MILP':<25} {'1.0000':>8} {'100%':>10}")
print(f"{'IQM noise model':<25} {np.mean(ars):>8.4f} "
      f"{100*(1-np.mean(reps)/N_SHOTS):>9.1f}%")
print(f"{'IBM hardware':<25} {'0.0000':>8} {'0.0%':>10}")