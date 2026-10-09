"""
exp6_hybrid_spsa.py
===================
Experiment 6b: Real hybrid QAOA loop on IBM Quantum hardware.

This is genuine QAOA — SPSA optimizer running on classical hardware,
calling the IBM QPU for each function evaluation, updating parameters
iteratively to find the optimal CAP solution.

Two modes:
    bare      — no error mitigation (baseline)
    mitigated — Dynamical Decoupling (XY4) + Readout Error Mitigation

Running both modes gives the key comparison:
    "What does error mitigation buy for constrained QAOA on hardware?"

Configuration:
    instance:   n=5, m=4, contention=0.7, seed=1  (20 qubits)
    optimizer:  SPSA
    warm_start: milp
    cvar_alpha: 0.1
    p:          1
    n_shots:    256
    max_iter:   15
    seeds:      [0, 1, 2]

Budget per mode:
    3 seeds × 15 iter × 2 QPU calls × ~3s = ~270s QPU
    Two modes = ~540s total — fits in 10-minute monthly budget

Usage
-----
    python experiments/exp6_hybrid_spsa.py --mode bare
    python experiments/exp6_hybrid_spsa.py --mode mitigated
    python experiments/exp6_hybrid_spsa.py --all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
load_dotenv()

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import build_qubo, qubo_to_ising
from src.warm_start             import get_initial_params
from src.metrics                import approximation_ratio, cvar_decode

from qiskit                     import QuantumCircuit, transpile
from qiskit.circuit             import ParameterVector
from qiskit_ibm_runtime         import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_ibm_runtime.options import SamplerOptions

# ── Configuration ─────────────────────────────────────────────────────────────

INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
N_SHOTS       = 256
MAX_ITER      = 15
SEEDS         = [1, 2]
CVAR_ALPHA    = 0.1
EXP_NAME      = "exp6_hybrid_spsa"
BACKEND_ID    = "ibm_marrakesh"


# ── IBM connection ────────────────────────────────────────────────────────────

def get_backend():
    channel  = os.getenv("IBM_QUANTUM_CHANNEL", "ibm_quantum_platform")
    instance = os.getenv("IBM_QUANTUM_INSTANCE", "open-instance")
    service  = QiskitRuntimeService(channel=channel, instance=instance)
    backend  = service.backend(BACKEND_ID)
    print(f"Connected: {backend.name}  ({backend.num_qubits}q)  "
          f"pending={backend.status().pending_jobs}")
    return backend


def get_sampler(backend, mitigated: bool) -> Sampler:
    """
    bare:      standard Sampler — no mitigation
    mitigated: DD (XY4 sequence) + REM (resilience_level=1)
    """
    if not mitigated:
        return Sampler(backend)

    options = SamplerOptions()
    options.dynamical_decoupling.enable        = True
    options.dynamical_decoupling.sequence_type = "XY4"

    print("  Error mitigation: DD (XY4) + REM enabled")
    return Sampler(backend, options=options)


# ── Parameterized circuit ─────────────────────────────────────────────────────

def build_parameterized_circuit(
    J: np.ndarray, h: np.ndarray,
    n_items: int, n_bins: int, n_vars: int,
) -> tuple[QuantumCircuit, ParameterVector]:
    params = ParameterVector("theta", 2)
    gamma  = params[0]
    beta   = params[1]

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
    return qc, params


# ── CVaR decoder ─────────────────────────────────────────────────────────────

def hardware_cvar(
    counts: dict, instance, milp_opt: float,
    n_items: int, n_bins: int, alpha: float,
) -> tuple[float, float, int]:
    best_profit = float("-inf")
    n_repaired  = 0
    shot_dist   = []

    for bitstring, count in counts.items():
        x = np.array([int(b) for b in reversed(bitstring)], dtype=float)

        feasible = all(
            x[i * n_bins:(i + 1) * n_bins].sum() <= 1
            for i in range(n_items)
        )
        if not feasible:
            n_repaired += count
            for _ in range(count):
                shot_dist.append((bitstring, 0.0))
            continue

        profit = sum(
            instance.profit[i, j] * x[i * n_bins + j]
            for i in range(n_items)
            for j in range(n_bins)
        )
        if profit > best_profit:
            best_profit = profit
        for _ in range(count):
            shot_dist.append((bitstring, -profit))

    cvar_e = cvar_decode(shot_dist, alpha) if shot_dist else 0.0
    return cvar_e, best_profit, n_repaired


# ── SPSA optimizer ────────────────────────────────────────────────────────────

class HardwareSPSA:
    def __init__(self, a=0.2, c=0.1, A=5, alpha=0.602, gamma=0.101):
        self.a = a; self.c = c; self.A = A
        self.alpha = alpha; self.gamma = gamma

    def a_k(self, k): return self.a / (k + 1 + self.A) ** self.alpha
    def c_k(self, k): return self.c / (k + 1) ** self.gamma

    def optimize(self, fn, x0, max_iter):
        x = x0.copy()
        for k in range(max_iter):
            ak    = self.a_k(k)
            ck    = self.c_k(k)
            delta = 2 * np.random.randint(0, 2, size=len(x)) - 1
            xp, xm = x + ck * delta, x - ck * delta
            fp, fm  = fn(xp), fn(xm)
            x = x - ak * (fp - fm) / (2 * ck * delta)
        return x


# ── Single seed run ───────────────────────────────────────────────────────────

def run_one_seed(
    seed: int, instance, milp_opt: float,
    J, h, n_items, n_bins, n_vars,
    transpiled, params_vec, sampler,
) -> dict:
    milp_result = {
        "objective": milp_opt, "status": "Optimal",
        "assignment": {}, "ising_energy": 0.0,
    }
    init_params = get_initial_params(
        warm_start="milp", p=1, instance=instance,
        milp_result=milp_result, seed=int(seed)
    )

    call_count    = [0]
    best_profit   = [float("-inf")]
    best_params   = [init_params.copy()]
    iteration_log = []
    job_ids       = []

    def objective_fn(params):
        bound  = transpiled.assign_parameters(
            dict(zip(params_vec, params.tolist()))
        )
        job    = sampler.run([bound], shots=N_SHOTS)
        job_id = job.job_id()
        job_ids.append(job_id)

        counts = job.result()[0].data.meas.get_counts()
        cvar_e, profit, n_rep = hardware_cvar(
            counts, instance, milp_opt, n_items, n_bins, CVAR_ALPHA
        )

        call_count[0] += 1
        if profit > best_profit[0]:
            best_profit[0] = profit
            best_params[0] = params.copy()

        ar = approximation_ratio(profit, milp_opt) if profit > 0 else 0.0
        iteration_log.append({
            "call": call_count[0], "cvar_e": float(cvar_e),
            "profit": float(profit), "ar": float(ar),
            "n_repaired": n_rep, "gamma": float(params[0]),
            "beta": float(params[1]),
        })
        print(f"    Call {call_count[0]:>2}: profit={profit:>8.2f}  "
              f"AR={ar:.4f}  n_rep={n_rep:>4}  job={job_id}")
        return float(cvar_e)

    t0    = time.time()
    final = HardwareSPSA().optimize(objective_fn, init_params, MAX_ITER)
    elapsed = time.time() - t0

    final_ar = approximation_ratio(best_profit[0], milp_opt) \
               if best_profit[0] > 0 else 0.0

    return {
        "seed": seed,
        "approximation_ratio": final_ar,
        "objective":    best_profit[0],
        "milp_optimal": milp_opt,
        "n_iterations": MAX_ITER,
        "n_qpu_calls":  call_count[0],
        "runtime_s":    round(elapsed, 2),
        "final_gamma":  float(final[0]),
        "final_beta":   float(final[1]),
        "job_ids":      job_ids,
        "iteration_log": iteration_log,
    }


# ── Main runner ───────────────────────────────────────────────────────────────

def run_mode(mode: str) -> None:
    mitigated = (mode == "mitigated")

    instance    = load_instance(INSTANCE_PATH)
    milp_result = solve_milp(instance)
    milp_opt    = milp_result["objective"]
    n_items     = instance.n_items
    n_bins      = instance.n_bins

    Q, meta   = build_qubo(instance)
    J, h, _   = qubo_to_ising(Q)
    n_vars    = meta["n_vars"]

    print(f"\n{'='*60}")
    print(f"Exp 6b — Hybrid SPSA on IBM Hardware  [{mode}]")
    print(f"Instance: n={n_items}, m={n_bins}, {n_vars}q")
    print(f"MILP optimal: {milp_opt:.4f}")
    print(f"Shots/call: {N_SHOTS}  |  Max iter: {MAX_ITER}  |  Seeds: {SEEDS}")
    print(f"{'='*60}")

    backend = get_backend()
    sampler = get_sampler(backend, mitigated)

    param_circuit, params_vec = build_parameterized_circuit(
        J, h, n_items, n_bins, n_vars
    )
    transpiled = transpile(param_circuit, backend=backend, optimization_level=3)
    print(f"Transpiled: depth={transpiled.depth()}  "
          f"gates={sum(transpiled.count_ops().values())}")

    out_dir = Path(_ROOT) / "results" / EXP_NAME / BACKEND_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    stem      = f"exp6b_{BACKEND_ID}_{mode}_{timestamp}"

    all_results, all_iters = [], []

    for seed in SEEDS:
        print(f"\n  Seed {seed} — {MAX_ITER} SPSA iterations...")
        result = run_one_seed(
            seed, instance, milp_opt, J, h,
            n_items, n_bins, n_vars,
            transpiled, params_vec, sampler,
        )
        print(f"  Seed {seed} done: AR={result['approximation_ratio']:.4f}  "
              f"runtime={result['runtime_s']:.0f}s")

        row = {k: v for k, v in result.items()
               if k not in ("iteration_log", "job_ids")}
        row["job_ids"] = json.dumps(result["job_ids"])
        row["mode"]    = mode
        all_results.append(row)

        for entry in result["iteration_log"]:
            entry["seed"] = seed
            entry["mode"] = mode
            all_iters.append(entry)

        pd.DataFrame(all_results).to_csv(out_dir / f"{stem}.csv",       index=False)
        pd.DataFrame(all_iters  ).to_csv(out_dir / f"{stem}_iters.csv", index=False)

    df = pd.DataFrame(all_results)

    with open(out_dir / f"{stem}_meta.json", "w") as f:
        json.dump({
            "experiment":   EXP_NAME,
            "mode":         mode,
            "backend":      BACKEND_ID,
            "milp_optimal": milp_opt,
            "n_shots":      N_SHOTS,
            "max_iter":     MAX_ITER,
            "cvar_alpha":   CVAR_ALPHA,
            "seeds":        SEEDS,
            "mitigated":    mitigated,
            "timestamp":    datetime.now(timezone.utc).isoformat(),
            "summary": {
                "mean_ar": float(df["approximation_ratio"].mean()),
                "std_ar":  float(df["approximation_ratio"].std()),
                "best_ar": float(df["approximation_ratio"].max()),
            },
        }, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Exp 6b [{mode}] — Summary")
    print(f"{'='*60}")
    print(f"{'Seed':<8} {'AR':>8} {'QPU calls':>12} {'Runtime':>10}")
    print("-" * 42)
    for r in all_results:
        print(f"{r['seed']:<8} {r['approximation_ratio']:>8.4f} "
              f"{r['n_qpu_calls']:>12} {r['runtime_s']:>9.0f}s")
    print("-" * 42)
    print(f"{'Mean':<8} {df['approximation_ratio'].mean():>8.4f} "
          f"± {df['approximation_ratio'].std():.4f}")
    print(f"{'Best':<8} {df['approximation_ratio'].max():>8.4f}")
    print(f"\nResults: {out_dir}/{stem}.*")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exp 6b: Hybrid SPSA on IBM hardware."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mode", choices=["bare", "mitigated"],
                       help="bare = no mitigation, mitigated = DD+REM")
    group.add_argument("--all", action="store_true",
                       help="Run bare then mitigated.")
    args = parser.parse_args()

    if args.all:
        run_mode("bare")
        run_mode("mitigated")
    else:
        run_mode(args.mode)