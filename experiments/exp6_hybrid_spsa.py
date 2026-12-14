"""
exp6_hybrid_spsa.py  (v2)
=========================
Real hybrid QAOA loop on IBM Quantum hardware: SPSA on the classical side,
one QPU job per cost evaluation.

v2 changes
----------
- W-state initial state per item group (gamma now affects the output).
- Warm-start uses the real MILP result (v1 passed ising_energy=0.0).
- Shots count as feasible only if one-hot AND capacity constraints hold.
- Results go to results/exp6_hybrid_spsa_v2/ so they never mix with v1.

Modes
-----
    bare       no error mitigation
    mitigated  dynamical decoupling (XY4)

Budget: 3 seeds x 15 iterations x 2 QPU calls x ~3s QPU ~ 270s per mode.

Usage
-----
    python experiments/exp6_hybrid_spsa.py --mode bare
    python experiments/exp6_hybrid_spsa.py --mode mitigated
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
from src.cap_circuit            import (prepare_w_state, group_qubits,
                                        bitstring_to_x, one_hot_ok,
                                        capacity_ok, profit_of)

from qiskit                     import QuantumCircuit, transpile
from qiskit.circuit             import ParameterVector
from qiskit_ibm_runtime         import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_ibm_runtime.options import SamplerOptions

# ── Configuration ─────────────────────────────────────────────────────────────

INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s1.json"
N_SHOTS       = 256
MAX_ITER      = 15
SEEDS         = [0, 1, 2]
CVAR_ALPHA    = 0.1
EXP_NAME      = "exp6_hybrid_spsa_v2"
BACKEND_ID    = "ibm_marrakesh"


# ── IBM connection ────────────────────────────────────────────────────────────

def get_backend():
    channel  = os.getenv("IBM_QUANTUM_CHANNEL", "ibm_quantum_platform")
    instance = os.getenv("IBM_QUANTUM_INSTANCE", "open-instance")
    service  = QiskitRuntimeService(channel=channel, instance=instance)
    backend  = service.backend(BACKEND_ID)
    print(f"Connected: {backend.name} ({backend.num_qubits}q)  "
          f"pending={backend.status().pending_jobs}")
    return backend


def get_sampler(backend, mitigated: bool) -> Sampler:
    if not mitigated:
        return Sampler(backend)
    options = SamplerOptions()
    options.dynamical_decoupling.enable        = True
    options.dynamical_decoupling.sequence_type = "XY4"
    print("  Error mitigation: dynamical decoupling (XY4)")
    return Sampler(backend, options=options)


# ── Circuit ───────────────────────────────────────────────────────────────────

def build_parameterized_circuit(J, h, n_items, n_bins, n_vars):
    params = ParameterVector("theta", 2)
    gamma, beta = params[0], params[1]

    qc = QuantumCircuit(n_vars)
    for i in range(n_items):
        prepare_w_state(qc, group_qubits(i, n_bins))

    for a in range(n_vars):
        for b in range(a + 1, n_vars):
            if abs(J[a, b]) > 1e-10:
                qc.rzz(2.0 * float(J[a, b]) * gamma, a, b)
    for a in range(n_vars):
        if abs(h[a]) > 1e-10:
            qc.rz(2.0 * float(h[a]) * gamma, a)

    for i in range(n_items):
        for q_a, q_b in combinations(group_qubits(i, n_bins), 2):
            qc.rxx(2.0 * beta, q_a, q_b)
            qc.ryy(2.0 * beta, q_a, q_b)

    qc.measure_all()
    return qc, params


# ── CVaR on hardware counts (full feasibility) ───────────────────────────────

def hardware_cvar(counts, instance, n_items, n_bins, alpha):
    """Feasible shots get energy -profit; infeasible shots get energy 0,
    which is worse than any feasible assignment with positive profit."""
    best      = None
    n_onehot  = 0
    n_cap     = 0
    shot_dist = []
    for bitstring, count in counts.items():
        x = bitstring_to_x(bitstring)
        if not one_hot_ok(x, n_items, n_bins):
            n_onehot += count
            shot_dist.extend([(bitstring, 0.0)] * count)
            continue
        if not capacity_ok(x, instance, n_items, n_bins):
            n_cap += count
            shot_dist.extend([(bitstring, 0.0)] * count)
            continue
        p = profit_of(x, instance, n_items, n_bins)
        if best is None or p > best:
            best = p
        shot_dist.extend([(bitstring, -p)] * count)
    return cvar_decode(shot_dist, alpha), best, n_onehot, n_cap


# ── SPSA ──────────────────────────────────────────────────────────────────────

class HardwareSPSA:
    def __init__(self, a=0.2, c=0.1, A=5, alpha=0.602, gamma=0.101, seed=0):
        self.a, self.c, self.A = a, c, A
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)

    def optimize(self, fn, x0, max_iter):
        x = x0.copy()
        for k in range(max_iter):
            ak    = self.a / (k + 1 + self.A) ** self.alpha
            ck    = self.c / (k + 1) ** self.gamma
            delta = 2 * self.rng.integers(0, 2, size=len(x)) - 1
            fp, fm = fn(x + ck * delta), fn(x - ck * delta)
            x = x - ak * (fp - fm) / (2 * ck * delta)
        return x


# ── One seed ──────────────────────────────────────────────────────────────────

def run_one_seed(seed, instance, milp_result, n_items, n_bins,
                 transpiled, params_vec, sampler):
    milp_opt    = milp_result["objective"]
    init_params = get_initial_params(
        warm_start="milp", p=1, instance=instance,
        milp_result=milp_result, seed=int(seed),
    )

    calls, best, log, job_ids = [0], [None], [], []

    def objective_fn(params):
        bound = transpiled.assign_parameters(dict(zip(params_vec, params.tolist())))
        job   = sampler.run([bound], shots=N_SHOTS)
        job_ids.append(job.job_id())
        counts = job.result()[0].data.meas.get_counts()

        cvar_e, profit, n_oh, n_cap = hardware_cvar(
            counts, instance, n_items, n_bins, CVAR_ALPHA)
        calls[0] += 1
        if profit is not None and (best[0] is None or profit > best[0]):
            best[0] = profit

        ar = approximation_ratio(profit, milp_opt) if profit is not None else 0.0
        log.append({"call": calls[0], "cvar_e": float(cvar_e),
                    "profit": float(profit or 0.0), "ar": float(ar),
                    "n_repaired": n_oh, "n_capacity_only": n_cap,
                    "gamma": float(params[0]), "beta": float(params[1]),
                    "job_id": job_ids[-1]})
        print(f"    Call {calls[0]:>2}: AR={ar:.4f}  one-hot viol={n_oh:>4}  "
              f"cap viol={n_cap:>4}  job={job_ids[-1]}")
        return float(cvar_e)

    t0    = time.time()
    final = HardwareSPSA(seed=seed).optimize(objective_fn, init_params, MAX_ITER)
    final_ar = approximation_ratio(best[0], milp_opt) if best[0] is not None else 0.0

    return {"seed": seed, "approximation_ratio": final_ar,
            "objective": best[0] or 0.0, "milp_optimal": milp_opt,
            "n_qpu_calls": calls[0], "total_shots": calls[0] * N_SHOTS,
            "runtime_s": round(time.time() - t0, 2),
            "final_gamma": float(final[0]), "final_beta": float(final[1]),
            "job_ids": job_ids, "iteration_log": log}


# ── Runner ────────────────────────────────────────────────────────────────────

def run_mode(mode: str) -> None:
    instance    = load_instance(INSTANCE_PATH)
    milp_result = solve_milp(instance)
    n_items, n_bins = instance.n_items, instance.n_bins

    Q, meta = build_qubo(instance)
    J, h, _ = qubo_to_ising(Q)
    n_vars  = meta["n_vars"]

    print(f"\n{'='*60}\nExp 6b v2 — Hybrid SPSA on hardware [{mode}]")
    print(f"n={n_items}, m={n_bins}, {n_vars}q | MILP optimal {milp_result['objective']:.4f}")
    print(f"shots/call={N_SHOTS}  max_iter={MAX_ITER}  seeds={SEEDS}\n{'='*60}")

    backend    = get_backend()
    sampler    = get_sampler(backend, mode == "mitigated")
    circuit, params_vec = build_parameterized_circuit(J, h, n_items, n_bins, n_vars)
    transpiled = transpile(circuit, backend=backend, optimization_level=3)
    print(f"Transpiled: depth={transpiled.depth()}  "
          f"gates={sum(transpiled.count_ops().values())}")

    out_dir = _ROOT / "results" / EXP_NAME / BACKEND_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp6b_v2_{BACKEND_ID}_{mode}_{datetime.now().strftime('%Y%m%d_%H%M')}"

    rows, iters = [], []
    for seed in SEEDS:
        print(f"\n  Seed {seed}")
        r = run_one_seed(seed, instance, milp_result, n_items, n_bins,
                         transpiled, params_vec, sampler)
        print(f"  Seed {seed}: AR={r['approximation_ratio']:.4f}")
        row = {k: v for k, v in r.items() if k not in ("iteration_log", "job_ids")}
        row["job_ids"] = json.dumps(r["job_ids"])
        row["mode"]    = mode
        rows.append(row)
        for e in r["iteration_log"]:
            iters.append({**e, "seed": seed, "mode": mode})
        pd.DataFrame(rows ).to_csv(out_dir / f"{stem}.csv",       index=False)
        pd.DataFrame(iters).to_csv(out_dir / f"{stem}_iters.csv", index=False)

    df = pd.DataFrame(rows)
    with open(out_dir / f"{stem}_meta.json", "w") as f:
        json.dump({"experiment": EXP_NAME, "mode": mode, "backend": BACKEND_ID,
                   "milp_optimal": milp_result["objective"], "n_shots": N_SHOTS,
                   "max_iter": MAX_ITER, "cvar_alpha": CVAR_ALPHA, "seeds": SEEDS,
                   "init_state": "W", "feasibility": "one-hot + capacity",
                   "timestamp": datetime.now(timezone.utc).isoformat(),
                   "summary": {"mean_ar": float(df["approximation_ratio"].mean()),
                               "std_ar":  float(df["approximation_ratio"].std()),
                               "best_ar": float(df["approximation_ratio"].max())}},
                  f, indent=2)

    print(f"\nMean AR {df['approximation_ratio'].mean():.4f} "
          f"± {df['approximation_ratio'].std():.4f}   -> {out_dir / stem}.*")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g  = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--mode", choices=["bare", "mitigated"])
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()
    for m in (["bare", "mitigated"] if args.all else [args.mode]):
        run_mode(m)
