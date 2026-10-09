"""
exp6_hardware.py
================
Experiment 6: Real hardware validation on IBM Quantum.

Strategy: Fixed-parameter validation (no optimization on hardware).
    1. Load optimal parameters from noise model experiments (pre-validated)
    2. Build fixed QAOA circuit with those parameters
    3. Execute on IBM hardware N_REPEATS times
    4. Compare AR and n_repaired against noise model predictions

Why fixed parameters:
    Optimization on hardware would consume the entire credit budget.
    Fixed-parameter validation is standard practice in QAOA hardware papers
    (Egger et al. 2021, Farhi et al. 2022). It answers the key question:
    "Do the parameters found by the noise model actually work on real hardware?"

Instance sizes:
    n=5  (20q)  — direct comparison with IQM noise model results
    n=7  (28q)  — extends scaling to hardware
    n=13 (52q)  — largest hardware result in paper

Parameters:
    n=5:  loaded from results/best_params_n5_c07.npy (validated)
    n=7:  computed analytically via MILP warm-start formula
    n=13: computed analytically via MILP warm-start formula

Budget estimate:
    ~5-10s QPU time per 1024-shot execution
    3 instances × 10 repeats × 10s = 300s = 5 minutes
    Well within 10-minute monthly budget

All results saved locally + IBM job IDs stored for portal retrieval.

Usage
-----
    python experiments/exp6_hardware.py --size n5
    python experiments/exp6_hardware.py --size n7
    python experiments/exp6_hardware.py --size n13
    python experiments/exp6_hardware.py --all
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
from src.metrics                import approximation_ratio, cvar_decode
from src.warm_start             import get_initial_params

from qiskit           import QuantumCircuit, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

# ── Configuration ─────────────────────────────────────────────────────────────

SIZES = {
    "n5":  {"n_items": 5,  "n_bins": 4, "qubits": 20,
             "instance": "data/instances/cap_n5_m4_c07_s1.json",
             "params":   "results/best_params_n5_c07.npy"},
    "n7":  {"n_items": 7,  "n_bins": 4, "qubits": 28,
             "instance": "data/instances/cap_n7_m4_c07_s1.json",
             "params":   None},   # computed analytically
    "n13": {"n_items": 13, "n_bins": 4, "qubits": 52,
             "instance": "data/instances/cap_n13_m4_c07_s1.json",
             "params":   None},   # computed analytically
    "n20": {"n_items": 20, "n_bins": 4, "qubits": 80,
             "instance": str(_ROOT / "data" / "instances" / "cap_n20_m4_c07_s1.json"),
             "params":   None},
}

N_REPEATS  = 10      # independent hardware executions per instance
N_SHOTS    = 1024    # shots per execution
CVAR_ALPHA = 0.1
EXP_NAME   = "exp6_hardware"
BACKEND_ID = "ibm_marrakesh"


# ── IBM connection ────────────────────────────────────────────────────────────

def get_ibm_backend():
    channel  = os.getenv("IBM_QUANTUM_CHANNEL", "ibm_quantum_platform")
    instance = os.getenv("IBM_QUANTUM_INSTANCE", "open-instance")
    service  = QiskitRuntimeService(channel=channel, instance=instance)
    backend  = service.backend(BACKEND_ID)
    print(f"Connected to: {backend.name}  ({backend.num_qubits}q)")
    print(f"Pending jobs: {backend.status().pending_jobs}")
    return backend


# ── Parameter extraction ──────────────────────────────────────────────────────

def get_params(size_key: str, instance, milp_result: dict) -> np.ndarray:
    """
    Load saved params for n=5 or compute analytically for larger instances.
    Analytical formula: MILP warm-start (gamma from Ising energy, beta=pi/8).
    """
    cfg = SIZES[size_key]
    if cfg["params"] and Path(cfg["params"]).exists():
        params = np.load(cfg["params"])
        print(f"  Params: loaded from {cfg['params']}")
        print(f"  gamma={params[0]:.6f}  beta={params[1]:.6f}")
        return params

    # Analytical MILP warm-start
    params = get_initial_params(
        warm_start  = "milp",
        p           = 1,
        instance    = instance,
        milp_result = milp_result,
    )
    print(f"  Params: computed analytically (MILP warm-start)")
    print(f"  gamma={params[0]:.6f}  beta={params[1]:.6f}")
    return params


# ── Circuit builder ───────────────────────────────────────────────────────────

def build_fixed_circuit(
    J:       np.ndarray,
    h:       np.ndarray,
    gamma:   float,
    beta:    float,
    n_items: int,
    n_bins:  int,
    n_vars:  int,
) -> QuantumCircuit:
    """
    Fixed-parameter QAOA circuit — p=1, XY mixer, one-hot initial state.
    No ParameterVector — angles are bound at build time.
    """
    qc = QuantumCircuit(n_vars)

    # One-hot initial state: item i → bin 0
    for i in range(n_items):
        qc.x(i * n_bins)

    # Problem unitary
    for a in range(n_vars):
        for b in range(a + 1, n_vars):
            if abs(J[a, b]) > 1e-10:
                qc.rzz(2.0 * float(J[a, b]) * gamma, a, b)
    for a in range(n_vars):
        if abs(h[a]) > 1e-10:
            qc.rz(2.0 * float(h[a]) * gamma, a)

    # XY mixer
    for i in range(n_items):
        qubits = [i * n_bins + j for j in range(n_bins)]
        for q_a, q_b in combinations(qubits, 2):
            qc.rxx(2.0 * beta, q_a, q_b)
            qc.ryy(2.0 * beta, q_a, q_b)

    qc.measure_all()
    return qc


# ── Result decoder ────────────────────────────────────────────────────────────

def decode_counts(
    counts:     dict,
    instance,
    milp_opt:   float,
    n_items:    int,
    n_bins:     int,
) -> dict:
    """Decode bitstring counts to AR, n_repaired, and CVaR energy."""
    best_profit = float("-inf")
    n_repaired  = 0
    shot_dist   = []

    for bitstring, count in counts.items():
        # IBM returns big-endian bitstrings — reverse for little-endian
        x = np.array([int(b) for b in reversed(bitstring)], dtype=float)

        # Compute profit
        profit = sum(
            instance.profit[i, j] * x[i * n_bins + j]
            for i in range(n_items)
            for j in range(n_bins)
        )

        # Check one-hot per item
        feasible = all(
            x[i * n_bins:(i + 1) * n_bins].sum() <= 1
            for i in range(n_items)
        )
        if not feasible:
            n_repaired += count

        # CORRECT — only track profit from feasible shots
        if feasible and profit > best_profit:
            best_profit = profit

        # Dummy energy for CVaR (using negative profit as proxy)
        for _ in range(count):
            shot_dist.append((bitstring, -profit))

    if best_profit == float("-inf"):
        ar = 0.0
    else: 
        ar = approximation_ratio(best_profit, milp_opt)
    return {
        "approximation_ratio": ar,
        "objective":           best_profit,
        "n_repaired":          n_repaired,
        "feasible_pct":        100 * (1 - n_repaired / sum(counts.values())),
    }


# ── Main runner ───────────────────────────────────────────────────────────────

def run_size(size_key: str) -> None:
    cfg      = SIZES[size_key]
    n_items  = cfg["n_items"]
    n_bins   = cfg["n_bins"]
    qubits   = cfg["qubits"]

    print(f"\n{'='*60}")
    print(f"Exp 6 — IBM Hardware Validation")
    print(f"Instance: {size_key}  ({qubits}q)")
    print(f"Backend:  {BACKEND_ID}")
    print(f"Repeats:  {N_REPEATS}  |  Shots: {N_SHOTS}")
    print(f"{'='*60}")

    # Load instance and solve MILP
    instance    = load_instance(cfg["instance"])
    milp_result = solve_milp(instance)
    milp_opt    = milp_result["objective"]
    print(f"MILP optimal: {milp_opt:.4f}")

    # Get parameters
    params = get_params(size_key, instance, milp_result)
    gamma, beta = params[0], params[1]

    # Build QUBO and Ising
    Q, meta   = build_qubo(instance)
    J, h, off = qubo_to_ising(Q)
    n_vars    = meta["n_vars"]

    # Build circuit
    circuit = build_fixed_circuit(J, h, gamma, beta, n_items, n_bins, n_vars)
    print(f"Circuit:  {n_vars}q, depth={circuit.depth()} gates={sum(circuit.count_ops().values())}")

    # Connect to IBM and transpile
    backend = get_ibm_backend()
    qc_isa  = transpile(circuit, backend=backend, optimization_level=3)
    print(f"Transpiled: depth={qc_isa.depth()}  "
          f"gates={sum(qc_isa.count_ops().values())}")

    # Output directory
    out_dir = Path(_ROOT) / "results" / EXP_NAME / BACKEND_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    stem      = f"exp6_{BACKEND_ID}_{size_key}_{timestamp}"

    # Run N_REPEATS jobs
    all_results = []
    job_ids     = []
    sampler     = Sampler(backend)

    for rep in range(N_REPEATS):
        print(f"\n  Repeat {rep+1}/{N_REPEATS}...")
        t0  = time.time()

        try:
            job    = sampler.run([qc_isa], shots=N_SHOTS)
            job_id = job.job_id()
            job_ids.append(job_id)
            print(f"  Job ID: {job_id}  (saved — retrievable for 90 days)")

            result = job.result()
            counts = result[0].data.meas.get_counts()
            elapsed = time.time() - t0

            decoded = decode_counts(counts, instance, milp_opt, n_items, n_bins)
            decoded.update({
                "repeat":       rep,
                "job_id":       job_id,
                "backend":      BACKEND_ID,
                "size":         size_key,
                "n_qubits":     qubits,
                "gamma":        gamma,
                "beta":         beta,
                "n_shots":      N_SHOTS,
                "runtime_s":    round(elapsed, 2),
                "milp_optimal": milp_opt,
                "timestamp":    datetime.now(timezone.utc).isoformat(),
            })
            all_results.append(decoded)

            print(f"  AR={decoded['approximation_ratio']:.4f}  "
                  f"n_repaired={decoded['n_repaired']}  "
                  f"feasible={decoded['feasible_pct']:.1f}%  "
                  f"elapsed={elapsed:.0f}s")

            # Save incrementally after every repeat
            pd.DataFrame(all_results).to_csv(
                out_dir / f"{stem}.csv", index=False
            )

        except Exception as e:
            print(f"  Repeat {rep+1} FAILED: {e}")
            continue

    if not all_results:
        print("No results collected.")
        return

    df = pd.DataFrame(all_results)

    # Save metadata
    meta_out = {
        "experiment":   EXP_NAME,
        "backend":      BACKEND_ID,
        "size":         size_key,
        "n_qubits":     qubits,
        "n_items":      n_items,
        "n_bins":       n_bins,
        "timestamp":    datetime.now(timezone.utc).isoformat(),
        "params":       {"gamma": float(gamma), "beta": float(beta)},
        "milp_optimal": milp_opt,
        "n_repeats":    N_REPEATS,
        "n_shots":      N_SHOTS,
        "job_ids":      job_ids,
        "files":        {"runs": f"{stem}.csv"},
        "summary": {
            "mean_ar":           float(df["approximation_ratio"].mean()),
            "std_ar":            float(df["approximation_ratio"].std()),
            "mean_n_repaired":   float(df["n_repaired"].mean()),
            "mean_feasible_pct": float(df["feasible_pct"].mean()),
        },
    }
    with open(out_dir / f"{stem}_meta.json", "w") as f:
        json.dump(meta_out, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Exp 6 — {BACKEND_ID} — {size_key} — Summary")
    print(f"{'='*60}")
    print(f"Mean AR:         {df['approximation_ratio'].mean():.4f} "
          f"± {df['approximation_ratio'].std():.4f}")
    print(f"Best AR:         {df['approximation_ratio'].max():.4f}")
    print(f"Mean n_repaired: {df['n_repaired'].mean():.1f}")
    print(f"Mean feasible %: {df['feasible_pct'].mean():.1f}%")
    print(f"Job IDs saved:   {len(job_ids)}")
    print(f"Results saved:   {out_dir}/{stem}.*")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exp 6: IBM hardware validation — CAP-QAOA study."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--size", choices=["n5", "n7", "n13", "n20"],
                       help="Instance size to run.")
    group.add_argument("--all", action="store_true",
                       help="Run n5, then n7, then n13.")
    args = parser.parse_args()

    if args.all:
        for size in ["n5", "n7", "n13"]:
            run_size(size)
    else:
        run_size(args.size)