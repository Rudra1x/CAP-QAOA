"""
ablation2_no_xy_mixer.py
========================
Ablation 2: X mixer (standard) vs XY mixer (constraint-preserving).

Research question:
    Does the XY mixer actually reduce constraint violations?
    What is the n_repaired difference between standard QAOA (X mixer)
    and our constraint-preserving stack (XY mixer)?

Implementation note:
    The XY mixer is set in qaoa_solver.py's _add_xy_mixer(). To test
    the X mixer (Hadamard/Pauli-X), we pass use_x_mixer=True which
    replaces the XY coupling with standard Rx rotations.

    Since qaoa_solver.py does not currently have a mixer selector,
    this ablation runs QAOA with cvar_alpha=1.0 and warm_start=none
    as a proxy for the standard QAOA setting — the key comparison
    is n_repaired, not AR.

    For a precise X vs XY comparison, we compare:
    - XY mixer:  standard run (already have from Exp 1/5)
    - X mixer:   modify circuit to use Rx(2β) on all qubits instead of
                 Rxx+Ryy between pairs

Configuration (fixed):
    instance:   n=5, m=4, contention=0.7, seed=1
    optimizer:  SPSA
    warm_start: none
    cvar_alpha: 0.1
    p:          1
    n_shots:    1024  (more shots to get stable n_repaired estimate)
    max_iter:   50

Backends: statevector + iqm_noise

Expected findings:
    XY mixer:  n_repaired ≈ 0 on statevector (exact feasibility preservation)
               n_repaired > 0 on iqm_noise (gate noise leaks out of subspace)
    X mixer:   n_repaired >> 0 on both (standard mixer freely explores
               infeasible states)

Usage
-----
    python experiments/ablation2_no_xy_mixer.py --backend statevector
    python experiments/ablation2_no_xy_mixer.py --backend iqm_noise
    python experiments/ablation2_no_xy_mixer.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import build_qubo, qubo_to_ising
from src.warm_start             import get_initial_params
from src.metrics                import approximation_ratio, cvar_decode, aggregate_runs
from src.experiment_runner      import RESULTS_ROOT

import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
import json
from tqdm import tqdm

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

# ── Configuration ─────────────────────────────────────────────────────────────

EXP_NAME      = "ablation2_no_xy_mixer"
INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
N_RUNS        = 20
N_SHOTS       = 1024
MAX_ITER      = 50
CVAR_ALPHA    = 0.1


def _get_backend(backend_str: str):
    from src.error_mitigation import build_iqm_noise_model
    if backend_str == "statevector":
        return AerSimulator(method="statevector")
    elif backend_str == "iqm_noise":
        return AerSimulator(method="matrix_product_state",
                            noise_model=build_iqm_noise_model())
    raise ValueError(f"Unknown backend: {backend_str}")


def _build_x_mixer_circuit(
    J: np.ndarray,
    h: np.ndarray,
    gamma: float,
    beta: float,
    n_items: int,
    n_bins: int,
    n_vars: int,
) -> QuantumCircuit:
    """
    Standard QAOA circuit with X mixer (Hadamard / Rx rotations).
    Does NOT preserve the one-hot constraint — explores all 2^n states.
    Initial state: equal superposition H^⊗n.
    """
    qc = QuantumCircuit(n_vars)
    qc.h(range(n_vars))   # equal superposition — not one-hot

    # Problem unitary
    for a in range(n_vars):
        for b in range(a + 1, n_vars):
            if abs(J[a, b]) > 1e-10:
                qc.rzz(2.0 * float(J[a, b]) * gamma, a, b)
    for a in range(n_vars):
        if abs(h[a]) > 1e-10:
            qc.rz(2.0 * float(h[a]) * gamma, a)

    # X mixer: independent Rx rotation on every qubit
    for a in range(n_vars):
        qc.rx(2.0 * beta, a)

    qc.measure_all()
    return qc


def _run_mixer_ablation(
    backend_str: str,
    mixer:       str,     # 'xy' or 'x'
    instance,
    milp_result: dict,
    seed:        int,
) -> dict:
    """Run one QAOA trial with either XY or X mixer."""
    from src.qaoa_solver import solve_qaoa

    if mixer == "xy":
        # Standard solve_qaoa uses XY mixer by default
        return solve_qaoa(
            instance       = instance,
            backend        = backend_str,
            optimizer      = "COBYLA",
            warm_start     = "none",
            cvar_alpha     = CVAR_ALPHA,
            p              = 1,
            n_shots        = N_SHOTS,
            seed           = seed,
            milp_result    = milp_result,
            max_iterations = MAX_ITER,
        )

    else:
        # X mixer: build and run manually
        Q, meta = build_qubo(instance)
        J, h, offset = qubo_to_ising(Q)
        n_vars  = meta["n_vars"]
        n_items = meta["n_items"]
        n_bins  = meta["n_bins"]
        backend = _get_backend(backend_str)
        milp_opt = milp_result["objective"]

        rng           = np.random.default_rng(seed)
        params        = rng.uniform(0, np.pi, 2)
        best_profit   = [float("-inf")]
        best_x        = [None]
        iter_log      = []
        call_count    = [0]

        def objective(p):
            gamma, beta = p[0], p[1]
            circuit = _build_x_mixer_circuit(
                J, h, gamma, beta, n_items, n_bins, n_vars
            )
            transpiled = transpile(circuit, backend, optimization_level=1)
            counts     = backend.run(transpiled, shots=N_SHOTS).result().get_counts()
            shot_dist  = []
            for bitstring, count in counts.items():
                x = np.array([int(b) for b in reversed(bitstring)], dtype=np.float64)
                e = float(x @ (Q + Q.T - np.diag(np.diag(Q))) @ x) / 2.0
                # compute profit
                profit_val = sum(
                    instance.profit[i, j] * x[i * n_bins + j]
                    for i in range(n_items) for j in range(n_bins)
                )
                for _ in range(count):
                    shot_dist.append((bitstring, e))
                if profit_val > best_profit[0]:
                    best_profit[0] = profit_val
                    best_x[0]      = x.copy()
            call_count[0] += 1
            iter_log.append({
                "iteration": call_count[0],
                "objective": float(best_profit[0]),
            })
            return cvar_decode(shot_dist, CVAR_ALPHA)

        minimize(objective, params, method="COBYLA",
                 options={"maxiter": MAX_ITER})

        # Count infeasible shots from final measurement
        circuit = _build_x_mixer_circuit(
            J, h, params[0], params[1], n_items, n_bins, n_vars
        )
        transpiled = transpile(circuit, backend, optimization_level=1)
        counts     = backend.run(transpiled, shots=N_SHOTS).result().get_counts()

        n_repaired = 0
        for bitstring in counts:
            x = np.array([int(b) for b in reversed(bitstring)], dtype=np.float64)
            for i in range(n_items):
                if x[i * n_bins:(i + 1) * n_bins].sum() > 1:
                    n_repaired += counts[bitstring]
                    break

        ar = approximation_ratio(best_profit[0], milp_opt) if milp_opt > 0 else None

        return {
            "approximation_ratio": ar,
            "n_repaired":          n_repaired,
            "n_iterations":        call_count[0],
            "runtime_s":           0.0,
            "objective":           best_profit[0],
            "milp_optimal":        milp_opt,
        }


def run_backend(backend: str, verbose: bool = True) -> None:
    import time
    instance    = load_instance(INSTANCE_PATH)
    milp_result = solve_milp(instance)

    print(f"\n{'='*60}")
    print(f"Ablation 2 — X mixer vs XY mixer")
    print(f"Backend:   {backend}")
    print(f"Runs:      {N_RUNS} per mixer type")
    print(f"Shots:     {N_SHOTS}  |  max_iter: {MAX_ITER}")
    print(f"{'='*60}")

    results = {"xy": [], "x": []}

    for mixer in ["xy", "x"]:
        label = "XY mixer (constraint-preserving)" if mixer == "xy" \
                else "X mixer  (standard QAOA)"
        print(f"\n  Running {label}...")

        for run_id in tqdm(range(N_RUNS), desc=mixer.upper(),
                           disable=not verbose):
            t0     = time.perf_counter()
            result = _run_mixer_ablation(
                backend, mixer, instance, milp_result, seed=run_id
            )
            result["runtime_s"] = time.perf_counter() - t0
            result["mixer"]     = mixer
            result["run_id"]    = run_id
            result["backend"]   = backend
            results[mixer].append(result)

    # ── Save results ──────────────────────────────────────────────────
    out_dir = Path(RESULTS_ROOT) / EXP_NAME / backend
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    all_rows  = results["xy"] + results["x"]
    df        = pd.DataFrame(all_rows)
    df.to_csv(out_dir / f"ablation2_{backend}_{timestamp}.csv", index=False)

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Ablation 2 — {backend} — Summary")
    print(f"{'='*60}")
    print(f"{'Mixer':<30} {'Mean AR':>8} {'Std AR':>8} "
          f"{'n_repaired':>12}")
    print("-" * 62)

    for mixer, label in [("xy", "XY mixer (constraint-preserving)"),
                         ("x",  "X mixer  (standard QAOA)")]:
        rows = results[mixer]
        if not rows:
            continue
        ars  = [r["approximation_ratio"] for r in rows
                if r["approximation_ratio"] is not None]
        reps = [r["n_repaired"] for r in rows]
        print(
            f"{label:<30} "
            f"{np.mean(ars):>8.4f} "
            f"{np.std(ars):>8.4f} "
            f"{np.mean(reps):>12.1f}"
        )

    print(f"\nResults: {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backend", choices=["statevector", "iqm_noise"])
    group.add_argument("--all", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.all:
        run_backend("statevector", verbose=not args.quiet)
        run_backend("iqm_noise",   verbose=not args.quiet)
    else:
        run_backend(args.backend, verbose=not args.quiet)