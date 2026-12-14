"""
exp7_depth_v3.py — circuit depth p=1 vs p=2 (v3 pipeline).

Instance s4, squared_rule, SPSA, random init, CVaR alpha=0.1, 512 shots, 10 runs.
The noise-model p=2 run can be slow (MPS on a deeper entangled circuit).
If it stalls beyond ~2 hours, stop it and keep the statevector p=2 result.

Usage:
    python experiments/exp7_depth_v3.py --backend statevector
    python experiments/exp7_depth_v3.py --backend iqm_noise
"""
import argparse

import pandas as pd

from _v3_common import INSTANCE_PATH, FORMULATION, N_RUNS, N_SHOTS, report
from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.experiment_runner      import run_experiment

EXP_NAME = "exp7_depth_v3"


def run_backend(backend: str) -> None:
    inst = load_instance(INSTANCE_PATH)
    milp = solve_milp(inst)
    for p in (1, 2):
        cfg = {"backend": backend, "optimizer": "SPSA", "warm_start": "none",
               "cvar_alpha": 0.1, "p": p, "n_shots": N_SHOTS,
               "max_iterations": 100, "formulation": FORMULATION}
        df = run_experiment(EXP_NAME, cfg, inst, n_runs=N_RUNS, milp_result=milp,
                            key_variable="p", key_value=str(p))
        report(df, ["p"], f"Exp7 v3 — depth p={p} — {backend}", p=p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--backend", choices=["statevector", "iqm_noise"])
    g.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for b in (["statevector", "iqm_noise"] if a.all else [a.backend]):
        run_backend(b)
