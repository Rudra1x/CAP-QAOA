"""
exp3_cvar_v3.py — CVaR alpha sweep on the noise model (v3 pipeline).
alpha = 1.0 is standard QAOA (no CVaR), so this also serves as the CVaR ablation.

Instance s4, squared_rule, SPSA, random init, p=1, 512 shots, 10 runs.

Usage:
    python experiments/exp3_cvar_v3.py
"""
import pandas as pd

from _v3_common import INSTANCE_PATH, FORMULATION, N_RUNS, N_SHOTS, report
from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.experiment_runner      import run_experiment

EXP_NAME = "exp3_cvar_v3"
ALPHAS   = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]

inst = load_instance(INSTANCE_PATH)
milp = solve_milp(inst)
dfs = []
for alpha in ALPHAS:
    cfg = {"backend": "iqm_noise", "optimizer": "SPSA", "warm_start": "none",
           "cvar_alpha": alpha, "p": 1, "n_shots": N_SHOTS,
           "max_iterations": 100, "formulation": FORMULATION}
    dfs.append(run_experiment(EXP_NAME, cfg, inst, n_runs=N_RUNS,
                              milp_result=milp, key_variable="cvar_alpha",
                              key_value=str(alpha)))
report(pd.concat(dfs), ["cvar_alpha"], "Exp3 v3 — CVaR alpha — iqm_noise")
