"""
tune_penalties.py
=================
Sets capacity-penalty weights and measures whether each encoding puts the
MILP optimum at the QUBO ground state (exact enumeration of the one-hot
subspace).

Outputs
  - Oracle weights per instance (ceiling): squared and unbalanced forms.
  - Scale rules fitted on TRAIN instances only, evaluated on held-out TEST
    instances (the headline instance cap_n5_m4_c07_s1 is in TEST).
  - Comparison with the current squared penalty (1.1 x max profit).

Validity: ground state is the optimum and is unique.
Quality:  normalized gap = (E_next - E_opt) / (E_max - E_min).

Usage:  python tests/tune_penalties.py
Output: results/penalty_weights.json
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
from src.penalty_rules          import rule_weights

TRAIN = ["cap_n5_m4_c07_s2", "cap_n5_m4_c07_s3", "cap_n5_m4_c09_s1",
         "cap_n5_m4_c09_s2", "cap_n3_m4_c07_s1"]
TEST  = ["cap_n5_m4_c07_s1", "cap_n5_m4_c07_s4", "cap_n5_m4_c07_s5",
         "cap_n5_m4_c09_s3", "cap_n3_m4_c09_s1"]

OR_L1  = np.concatenate([[0.0], np.logspace(-3, 4, 36)])
OR_L2  = np.logspace(-5, 2, 36)
SQ_L2  = np.logspace(-5, 3, 81)
K1     = np.concatenate([[0.0], np.logspace(-4, 2, 25)])
K2     = np.logspace(-4, 2, 37)
OUT    = _ROOT / "results" / "penalty_weights.json"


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


def analyse(Q, ctx):
    X, profit, feas, opt_mask, opt = ctx
    E = np.einsum("ka,ab,kb->k", X, Q, X)
    g = int(np.argmin(E))
    e_opt = E[opt_mask].min()
    valid = bool(opt_mask[g]) and int((E <= e_opt + 1e-9).sum()) == 1
    span = float(E.max() - E.min())
    if valid:
        e_next = np.partition(E, 1)[1]
        gap = float((e_next - e_opt) / span) if span > 0 else 0.0
    else:
        gap = 0.0
    return {"valid": valid, "rank_of_optimum": int((E < e_opt - 1e-9).sum()),
            "norm_gap": gap, "ground_feasible": bool(feas[g]),
            "ground_profit_ratio": float(profit[g] / opt)}


def unb(inst, l1, l2, ctx):
    return analyse(build_qubo_unbalanced(inst, l1, l2)[0], ctx)


# ── Load instances ───────────────────────────────────────────────────────────
ctx, inst_of = {}, {}
for name in TRAIN + TEST:
    inst = load_instance(str(_ROOT / "data" / "instances" / f"{name}.json"))
    opt  = solve_milp(inst)["objective"]
    ctx[name], inst_of[name] = (*setup(inst, opt), opt), inst
print(f"Train: {TRAIN}\nTest:  {TEST}\n")

# ── Oracle weights per instance (ceiling) ───────────────────────────────────
oracle = {"squared": {}, "unbalanced": {}}
for name in TRAIN + TEST:
    inst, c = inst_of[name], ctx[name]
    for form, grid in (("squared", [(0.0, l2) for l2 in SQ_L2]),
                       ("unbalanced", [(l1, l2) for l1 in OR_L1 for l2 in OR_L2])):
        best = None
        for l1, l2 in grid:
            r = unb(inst, l1, l2, c)
            key = (r["valid"], r["norm_gap"], -r["rank_of_optimum"])
            if best is None or key > best[0]:
                best = (key, {"lam1": float(l1), "lam2": float(l2), **r})
        oracle[form][name] = best[1]

# ── Fit scale rules on TRAIN ─────────────────────────────────────────────────
def fit(pairs):
    best = None
    for k1, k2 in pairs:
        res = [unb(inst_of[n], *rule_weights(inst_of[n], k1, k2), ctx[n]) for n in TRAIN]
        n_valid = sum(r["valid"] for r in res)
        mean_gap = float(np.mean([r["norm_gap"] for r in res]))
        key = (n_valid, mean_gap)
        if best is None or key > best[0]:
            best = (key, {"kappa1": float(k1), "kappa2": float(k2),
                          "train_valid": n_valid, "train_mean_gap": mean_gap})
    return best[1]

rule = {"squared":    fit([(0.0, k2) for k2 in K2]),
        "unbalanced": fit([(k1, k2) for k1 in K1 for k2 in K2])}

# ── Evaluate every formulation on every instance ────────────────────────────
evaluation = {f: {} for f in ("squared_current", "squared_rule", "unbalanced_rule",
                              "squared_oracle", "unbalanced_oracle")}
for name in TRAIN + TEST:
    inst, c = inst_of[name], ctx[name]
    evaluation["squared_current"][name] = analyse(build_qubo(inst)[0], c)
    for base in ("squared", "unbalanced"):
        r = rule[base]
        l1, l2 = rule_weights(inst, r["kappa1"], r["kappa2"])
        evaluation[f"{base}_rule"][name] = {"lam1": l1, "lam2": l2, **unb(inst, l1, l2, c)}
        evaluation[f"{base}_oracle"][name] = oracle[base][name]

# ── Report ───────────────────────────────────────────────────────────────────
print(f"Rules fitted on TRAIN:")
print(f"  squared_rule:    kappa2={rule['squared']['kappa2']:.4g}  "
      f"(valid on {rule['squared']['train_valid']}/{len(TRAIN)} train)")
print(f"  unbalanced_rule: kappa1={rule['unbalanced']['kappa1']:.4g}  "
      f"kappa2={rule['unbalanced']['kappa2']:.4g}  "
      f"(valid on {rule['unbalanced']['train_valid']}/{len(TRAIN)} train)\n")

forms = list(evaluation)
print(f"{'instance':<20} {'set':<5} " + " ".join(f"{f:>18}" for f in forms))
for name in TRAIN + TEST:
    cells = []
    for f in forms:
        r = evaluation[f][name]
        cells.append(f"{'OK' if r['valid'] else 'rank ' + str(r['rank_of_optimum']):>7} "
                     f"g={r['norm_gap']:.1e}")
    print(f"{name:<20} {'train' if name in TRAIN else 'TEST':<5} " +
          " ".join(f"{c:>18}" for c in cells))

print("\nValid on held-out TEST instances:")
for f in forms:
    print(f"  {f:<18} {sum(evaluation[f][n]['valid'] for n in TEST)}/{len(TEST)}")

OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump({"split": {"train": TRAIN, "test": TEST}, "rule": rule,
           "oracle": oracle, "evaluation": evaluation}, open(OUT, "w"), indent=2)
print(f"\nSaved: {OUT}")
