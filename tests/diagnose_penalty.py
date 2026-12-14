"""
diagnose_penalty.py
===================
Per-instance diagnosis of the capacity penalty, by exact enumeration of the
one-hot subspace.

For the SQUARED penalty, on each instance:
  - what the QUBO ground state is (feasible? profit / optimum?)
  - rank of the true optimum (0 = it is the ground state)
  - how many lower-energy states are infeasible vs feasible-suboptimal

For the UNBALANCED penalty, over a wide (lam1, lam2) grid:
  - number of valid pairs per instance (ground state = optimum, unique)
  - best achievable rank of the optimum per instance
  - the single pair that is valid on the MOST instances

Usage:  python tests/diagnose_penalty.py
Output: results/penalty_diagnosis.json
"""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import build_qubo
from src.qubo_unbalanced        import build_qubo_unbalanced

INSTANCES = [f"cap_n5_m4_c07_s{s}" for s in range(1, 6)] + \
            [f"cap_n5_m4_c09_s{s}" for s in range(1, 4)] + \
            ["cap_n3_m4_c07_s1", "cap_n3_m4_c09_s1"]
LAM1 = np.logspace(-2, 4, 41)
LAM2 = np.logspace(-4, 2, 41)
OUT  = _ROOT / "results" / "penalty_diagnosis.json"


def setup(inst, opt):
    n, m = inst.n_items, inst.n_bins
    A = np.array(list(product(range(m), repeat=n)))
    X = np.zeros((len(A), n * m))
    X[np.arange(len(A))[:, None], np.arange(n)[None, :] * m + A] = 1.0
    P = np.asarray(inst.profit, dtype=float)
    profit = P[np.arange(n)[None, :], A].sum(axis=1)
    loads = np.zeros((len(A), m))
    for i in range(n):
        loads[np.arange(len(A)), A[:, i]] += float(inst.demand[i])
    feas = np.all(loads <= np.asarray(inst.capacity, dtype=float) + 1e-6, axis=1)
    return X, profit, feas, feas & (profit >= opt - 1e-6)


def analyse(Q, X, profit, feas, opt_mask, opt):
    E = np.einsum("ka,ab,kb->k", X, Q, X)
    g = int(np.argmin(E))
    e_opt = E[opt_mask].min()
    below = E < e_opt - 1e-9
    return {
        "valid": bool(opt_mask[g]) and int((E <= e_opt + 1e-9).sum()) == 1,
        "rank_of_optimum": int(below.sum()),
        "below_infeasible": int((below & ~feas).sum()),
        "below_feasible": int((below & feas).sum()),
        "ground_feasible": bool(feas[g]),
        "ground_profit_ratio": float(profit[g] / opt),
    }


rows, valid_maps, names = {}, [], []
for name in INSTANCES:
    path = _ROOT / "data" / "instances" / f"{name}.json"
    if not path.exists():
        continue
    inst = load_instance(str(path))
    opt  = solve_milp(inst)["objective"]
    X, profit, feas, opt_mask = setup(inst, opt)

    sq = analyse(build_qubo(inst)[0], X, profit, feas, opt_mask, opt)

    vmap = np.zeros((len(LAM1), len(LAM2)), dtype=bool)
    best_rank, best_pair = None, None
    for a, l1 in enumerate(LAM1):
        for b, l2 in enumerate(LAM2):
            r = analyse(build_qubo_unbalanced(inst, l1, l2)[0], X, profit, feas, opt_mask, opt)
            vmap[a, b] = r["valid"]
            if best_rank is None or r["rank_of_optimum"] < best_rank:
                best_rank, best_pair = r["rank_of_optimum"], (float(l1), float(l2))
    valid_maps.append(vmap)
    names.append(name)
    rows[name] = {"squared": sq, "unbalanced_valid_pairs": int(vmap.sum()),
                  "unbalanced_best_rank": best_rank, "unbalanced_best_pair": best_pair,
                  "feasible_states": int(feas.sum()), "total_states": len(X)}

print(f"{'instance':<20} {'feas/total':>11} | {'SQUARED: rank':>13} {'below inf/feas':>15} "
      f"{'ground feas':>11} {'ground p/opt':>12} | {'UNBAL: valid':>12} {'best rank':>9}")
for name, r in rows.items():
    s = r["squared"]
    print(f"{name:<20} {r['feasible_states']:>5}/{r['total_states']:<5} | "
          f"{s['rank_of_optimum']:>13} {s['below_infeasible']:>7}/{s['below_feasible']:<7} "
          f"{str(s['ground_feasible']):>11} {s['ground_profit_ratio']:>12.3f} | "
          f"{r['unbalanced_valid_pairs']:>12} {r['unbalanced_best_rank']:>9}")

coverage = np.sum(valid_maps, axis=0)
a, b = np.unravel_index(np.argmax(coverage), coverage.shape)
best_cover = int(coverage[a, b])
covered = [names[k] for k in range(len(names)) if valid_maps[k][a, b]]
print(f"\nBest single (lam1, lam2) = ({LAM1[a]:.4g}, {LAM2[b]:.4g}) "
      f"is valid on {best_cover}/{len(names)} instances: {covered}")

OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump({"per_instance": rows,
           "best_cover_pair": {"lam1": float(LAM1[a]), "lam2": float(LAM2[b]),
                               "n_valid": best_cover, "instances": covered}},
          open(OUT, "w"), indent=2)
print(f"Saved: {OUT}")