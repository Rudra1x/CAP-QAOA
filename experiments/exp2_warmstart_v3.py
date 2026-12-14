"""
exp2_warmstart_v3.py — random vs MILP warm-start (v3 pipeline).

Instance s4, squared_rule, SPSA, CVaR alpha=0.1, p=1, 512 shots, 10 runs.
Short budget (60 iterations) so initialization has room to matter.

Usage:
    python experiments/exp2_warmstart_v3.py --all
"""
import argparse

import pandas as pd

from _v3_common import INSTANCE_PATH, FORMULATION, N_RUNS, N_SHOTS, report
from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.experiment_runner      import run_experiment

EXP_NAME = "exp2_warmstart_v3"


def run_backend(backend: str) -> None:
    inst = load_instance(INSTANCE_PATH)
    milp = solve_milp(inst)
    dfs = []
    for ws in ("none", "milp"):
        cfg = {"backend": backend, "optimizer": "SPSA", "warm_start": ws,
               "cvar_alpha": 0.1, "p": 1, "n_shots": N_SHOTS,
               "max_iterations": 60, "formulation": FORMULATION}
        dfs.append(run_experiment(EXP_NAME, cfg, inst, n_runs=N_RUNS,
                                  milp_result=milp, key_variable="warm_start",
                                  key_value=ws))
    report(pd.concat(dfs), ["warm_start"], f"Exp2 v3 — warm-start — {backend}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--backend", choices=["statevector", "iqm_noise"])
    g.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for b in (["statevector", "iqm_noise"] if a.all else [a.backend]):
        run_backend(b)
