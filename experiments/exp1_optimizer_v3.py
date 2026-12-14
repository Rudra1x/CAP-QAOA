"""
exp1_optimizer_v3.py — classical optimizer comparison (v3 pipeline).

Instance s4 (held-out, rule valid), squared_rule encoding, normalized gamma,
W-state start, random init, CVaR alpha=0.1, p=1, 512 shots, 10 runs.
Iteration caps differ by optimizer because they spend different numbers of
circuit evaluations per iteration; the table reports evaluations used.

Usage:
    python experiments/exp1_optimizer_v3.py --backend statevector
    python experiments/exp1_optimizer_v3.py --backend iqm_noise
    python experiments/exp1_optimizer_v3.py --all
"""
import argparse

import pandas as pd

from _v3_common import INSTANCE_PATH, FORMULATION, N_RUNS, N_SHOTS, report
from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.experiment_runner      import run_experiment

EXP_NAME = "exp1_optimizer_v3"
MAX_ITER = {"SPSA": 100, "COBYLA": 100, "NelderMead": 100, "Powell": 8,
            "LBFGS": 30, "ADAM": 40, "AMSGrad": 40}


def run_backend(backend: str) -> None:
    inst = load_instance(INSTANCE_PATH)
    milp = solve_milp(inst)
    dfs = []
    for opt, it in MAX_ITER.items():
        cfg = {"backend": backend, "optimizer": opt, "warm_start": "none",
               "cvar_alpha": 0.1, "p": 1, "n_shots": N_SHOTS,
               "max_iterations": it, "formulation": FORMULATION}
        dfs.append(run_experiment(EXP_NAME, cfg, inst, n_runs=N_RUNS,
                                  milp_result=milp, key_variable="optimizer",
                                  key_value=opt))
    report(pd.concat(dfs), ["optimizer"], f"Exp1 v3 — optimizers — {backend}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--backend", choices=["statevector", "iqm_noise"])
    g.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for b in (["statevector", "iqm_noise"] if a.all else [a.backend]):
        run_backend(b)
