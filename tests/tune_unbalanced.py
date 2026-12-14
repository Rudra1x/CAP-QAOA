"""
tune_unbalanced.py
==================
Pick (lam1, lam2) for the unbalanced capacity penalty by exact enumeration
of the one-hot subspace (m^n states), then compare with the squared penalty.

Validity on an instance:
    the lowest-energy one-hot state is the MILP optimum, and it is unique
    (no false minimum).
Quality on an instance:
    normalized gap = (E_second - E_optimum) / (E_max - E_min)
    — how distinct the optimum is relative to the full energy range. A larger
    value means the cost phase carries more information about the optimum.

Selection: among (lam1, lam2) valid on ALL instances, maximize the smallest
normalized gap across instances.

Output: results/unbalanced_lambdas.json

Usage:  python tests/tune_unbalanced.py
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
LAM1 = np.logspace(-1.0, 2.5, 22)
LAM2 = np.logspace(-2.5, 1.0, 22)
OUT  = _ROOT / "results" / "unbalanced_lambdas.json"


def enumerate_onehot(inst, opt):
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
    return X, feas & (profit >= opt - 1e-6)


def quality(Q, X, opt_mask):
    E = np.einsum("ka,ab,kb->k", X, Q, X)
    order = np.argsort(E)
    best, second = order[0], order[1]
    valid = bool(opt_mask[best]) and E[second] - E[best] > 1e-9
    span = float(E.max() - E.min())
    return valid, float((E[second] - E[best]) / span) if span > 0 else 0.0, span


data = []
for name in INSTANCES:
    path = _ROOT / "data" / "instances" / f"{name}.json"
    if not path.exists():
        print(f"skip {name} (not found)")
        continue
    inst = load_instance(str(path))
    opt  = solve_milp(inst)["objective"]
    X, opt_mask = enumerate_onehot(inst, opt)
    data.append((name, inst, X, opt_mask))
print(f"Instances used: {len(data)}")

# ── Squared-equality penalty (current formulation) ───────────────────────────
squared = {}
for name, inst, X, opt_mask in data:
    Q, _ = build_qubo(inst)
    v, g, s = quality(Q, X, opt_mask)
    squared[name] = {"valid": v, "norm_gap": g, "E_span": s}
    print(f"squared   {name}: valid={v}  norm_gap={g:.2e}  E_span={s:.0f}")

# ── Grid search over (lam1, lam2) ───────────────────────────────────────────
best = None
n_valid_all = 0
for l1 in LAM1:
    for l2 in LAM2:
        per = {}
        for name, inst, X, opt_mask in data:
            Q, _, _ = build_qubo_unbalanced(inst, l1, l2)
            v, g, s = quality(Q, X, opt_mask)
            per[name] = {"valid": v, "norm_gap": g, "E_span": s}
        if all(p["valid"] for p in per.values()):
            n_valid_all += 1
            score = min(p["norm_gap"] for p in per.values())
            if best is None or score > best["score"]:
                best = {"lam1": float(l1), "lam2": float(l2), "score": score, "per": per}

print(f"\n(lam1, lam2) pairs valid on all instances: {n_valid_all} / {len(LAM1) * len(LAM2)}")
if best is None:
    print("No pair is valid on every instance — share this output before continuing.")
    sys.exit(1)

print(f"Selected lam1={best['lam1']:.4f}  lam2={best['lam2']:.4f}  "
      f"(min normalized gap {best['score']:.2e})")
print(f"\n{'instance':<20} {'squared gap':>12} {'unbal. gap':>12} {'ratio':>8} "
      f"{'squared span':>13} {'unbal. span':>12}")
for name in best["per"]:
    s, u = squared[name], best["per"][name]
    ratio = u["norm_gap"] / s["norm_gap"] if s["norm_gap"] > 0 else float("inf")
    print(f"{name:<20} {s['norm_gap']:>12.2e} {u['norm_gap']:>12.2e} {ratio:>7.1f}x "
          f"{s['E_span']:>13.0f} {u['E_span']:>12.0f}")

OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump({"selected": {"lam1": best["lam1"], "lam2": best["lam2"]},
           "score_min_norm_gap": best["score"], "n_valid_pairs": n_valid_all,
           "unbalanced": best["per"], "squared": squared}, open(OUT, "w"), indent=2)
print(f"\nSaved: {OUT}")
