"""
landscape_scan.py
=================
Exact (statevector) study of what QAOA can reach on the n=5 CAP instance,
independent of any shot-based optimizer.

Energy normalization
--------------------
Raw QUBO energies in the one-hot subspace span thousands of units (capacity
penalty), so the cost phase gamma*E changes drastically for tiny changes in
gamma. Here gamma is scanned in normalized units:
    actual_gamma = gamma_tilde / E_scale,  E_scale = max(E) - min(E) over
    all one-hot states,
so gamma_tilde ~ O(1) gives O(1) phase differences across the subspace.

Two objectives (both exact)
---------------------------
  ceiling    P(optimal assignment). Uses knowledge of the optimum, so it is
             an upper bound on what the ansatz can do, not a usable method.
  practical  expected profit, infeasible outcomes counted as 0. Needs no
             knowledge of the optimum.

Outputs
-------
  results/landscape_n5_p1.npz          full p=1 grid (for a paper figure)
  results/landscape_summary_n5.json    baseline, best points, p=1 vs p=2

Usage
-----
  python tests/landscape_scan.py                 # p=1 grid + p=2
  python tests/landscape_scan.py --pmax 1        # p=1 only
  python tests/landscape_scan.py --ng 121 --nb 46   # grid size
  python tests/landscape_scan.py --formulation squared_rule
  python tests/landscape_scan.py --formulation unbalanced_rule
  python tests/landscape_scan.py --formulation unbalanced_oracle
      (weights from results/penalty_weights.json, see tests/tune_penalties.py)
"""

import argparse
import json
import sys
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from qiskit          import QuantumCircuit, transpile
from qiskit.circuit  import ParameterVector
from qiskit_aer      import AerSimulator

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import build_qubo, qubo_to_ising
from src.qubo_unbalanced        import build_qubo_unbalanced
from src.penalty_rules          import resolve_weights, FORMULATIONS
from src.cap_circuit            import prepare_w_state, group_qubits

ap = argparse.ArgumentParser()
ap.add_argument("--instance", default="data/instances/cap_n5_m4_c07_s1.json")
ap.add_argument("--pmax",  type=int, default=2)
ap.add_argument("--ng",    type=int, default=121, help="gamma grid points")
ap.add_argument("--nb",    type=int, default=46,  help="beta grid points")
ap.add_argument("--p2-starts", type=int, default=8)
ap.add_argument("--formulation", choices=["squared"] + FORMULATIONS, default="squared")
args = ap.parse_args()

INST_NAME = Path(args.instance).stem
TAG      = args.formulation
OUT_NPZ  = _ROOT / "results" / f"landscape_{INST_NAME}_p1_{TAG}.npz"
OUT_JSON = _ROOT / "results" / f"landscape_summary_{INST_NAME}_{TAG}.json"
OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)

# ── Problem data ─────────────────────────────────────────────────────────────
inst = load_instance(args.instance)
opt  = solve_milp(inst)["objective"]
if args.formulation != "squared":
    lam1, lam2 = resolve_weights(inst, args.formulation, INST_NAME,
                                 _ROOT / "results" / "penalty_weights.json")
    Q, _, meta = build_qubo_unbalanced(inst, lam1, lam2)
    print(f"Formulation: {args.formulation}  lam1={lam1:.4g}  lam2={lam2:.4g}  "
          f"(no one-hot penalty terms)")
else:
    Q, meta = build_qubo(inst)
    print("Formulation: squared-equality capacity penalty")
J, h, _ = qubo_to_ising(Q)
n, m, nv = meta["n_items"], meta["n_bins"], meta["n_vars"]

# ── Enumerate the one-hot subspace (m^n states) ──────────────────────────────
assign = np.array(list(product(range(m), repeat=n)))          # (S, n)
S      = len(assign)
X      = np.zeros((S, nv))
X[np.arange(S)[:, None], np.arange(n)[None, :] * m + assign] = 1.0
index  = (X @ (2 ** np.arange(nv))).astype(np.int64)          # statevector index

P      = np.asarray(inst.profit, dtype=float)
profit = P[np.arange(n)[None, :], assign].sum(axis=1)
loads  = np.zeros((S, m))
for i in range(n):
    loads[np.arange(S), assign[:, i]] += float(inst.demand[i])
feas     = np.all(loads <= np.asarray(inst.capacity, dtype=float) + 1e-6, axis=1)
opt_mask = feas & (profit >= opt - 1e-6)
energy   = np.einsum("ka,ab,kb->k", X, Q, X)
E_scale  = float(energy.max() - energy.min())

print(f"MILP optimal {opt:.4f} | one-hot states {S} | feasible {feas.sum()} "
      f"| optimal {opt_mask.sum()} | E_scale {E_scale:.1f}")

# ── Parameterized circuit, gamma in normalized units ─────────────────────────
def build(p: int):
    g = ParameterVector("g", p)
    b = ParameterVector("b", p)
    qc = QuantumCircuit(nv)
    for i in range(n):
        prepare_w_state(qc, group_qubits(i, m))
    for k in range(p):
        for a in range(nv):
            for c in range(a + 1, nv):
                if abs(J[a, c]) > 1e-10:
                    qc.rzz(2.0 * float(J[a, c]) / E_scale * g[k], a, c)
        for a in range(nv):
            if abs(h[a]) > 1e-10:
                qc.rz(2.0 * float(h[a]) / E_scale * g[k], a)
        for i in range(n):
            for qa, qb in combinations(group_qubits(i, m), 2):
                qc.rxx(2.0 * b[k], qa, qb)
                qc.ryy(2.0 * b[k], qa, qb)
    qc.save_statevector()
    return qc, list(g) + list(b)

SIM = AerSimulator(method="statevector")
_compiled = {}

def evaluate(theta, p):
    if p not in _compiled:
        qc, params = build(p)
        _compiled[p] = (transpile(qc, SIM), params)
    tc, params = _compiled[p]
    sv = np.asarray(SIM.run(tc.assign_parameters(dict(zip(params, theta))))
                    .result().get_statevector())
    prob = np.abs(sv[index]) ** 2
    pf   = float(prob[feas].sum())
    ep   = float((prob[feas] * profit[feas]).sum())
    return {
        "p_optimal":    float(prob[opt_mask].sum()),
        "p_feasible":   pf,
        "exp_feas_ar":  ep / pf / opt if pf > 0 else 0.0,
        "exp_profit_ar": ep / opt,            # practical objective (infeasible = 0)
        "one_hot_mass": float(prob.sum()),    # should be ~1 (XY preserves one-hot)
    }

base = evaluate([0.0, 0.0], 1)
print(f"Baseline (random one-hot): P(opt)={base['p_optimal']:.5f} "
      f"P(feas)={base['p_feasible']:.4f} E[AR|feas]={base['exp_feas_ar']:.4f}")

# ── p=1 grid ─────────────────────────────────────────────────────────────────
gs = np.linspace(-2 * np.pi, 2 * np.pi, args.ng)
bs = np.linspace(0.0, np.pi, args.nb, endpoint=False)
grid = {k: np.zeros((args.ng, args.nb)) for k in
        ("p_optimal", "p_feasible", "exp_feas_ar", "exp_profit_ar")}
t0 = time.time()
for ig, g in enumerate(gs):
    for ib, b in enumerate(bs):
        r = evaluate([g, b], 1)
        for k in grid:
            grid[k][ig, ib] = r[k]
    if ig == 0:
        eta = (time.time() - t0) * args.ng / 60
        print(f"p=1 grid: {args.ng}x{args.nb} points, ~{eta:.0f} min for the grid")
    elif ig % 20 == 0:
        print(f"  row {ig}/{args.ng}  elapsed {(time.time()-t0)/60:.1f} min")
np.savez(OUT_NPZ, gamma_tilde=gs, beta=bs, E_scale=E_scale, **grid)


def refine(objective, starts, p, maxiter):
    best = None
    for x0 in starts:
        res = minimize(lambda th: -evaluate(th, p)[objective], x0,
                       method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3,
                                                      "fatol": 1e-6})
        r = evaluate(res.x, p)
        if best is None or r[objective] > best[1][objective]:
            best = (res.x.tolist(), r)
    return best


n_rzz = int(np.count_nonzero(np.triu(np.abs(J) > 1e-10, k=1)))
print(f"RZZ gates per cost layer: {n_rzz}")
summary = {"formulation": TAG, "E_scale": E_scale, "n_rzz_per_layer": n_rzz,
           "milp_optimal": opt, "baseline": base,
           "n_one_hot": S, "n_feasible": int(feas.sum()), "results": {}}

for obj in ("p_optimal", "exp_profit_ar"):
    flat  = np.argsort(grid[obj].ravel())[::-1][:5]
    starts = [[gs[i // args.nb], bs[i % args.nb]] for i in flat]
    theta, r = refine(obj, starts, 1, 200)
    summary["results"][f"p1_{obj}"] = {"theta": theta, **r}
    print(f"\np=1 best by {obj}: theta={np.round(theta, 4)}")
    print(f"   P(opt)={r['p_optimal']:.5f} ({r['p_optimal']/base['p_optimal']:.1f}x)  "
          f"P(feas)={r['p_feasible']:.4f}  E[AR|feas]={r['exp_feas_ar']:.4f}  "
          f"one-hot mass={r['one_hot_mass']:.6f}")

# ── p=2 ──────────────────────────────────────────────────────────────────────
if args.pmax >= 2:
    rng = np.random.default_rng(0)
    for obj in ("p_optimal", "exp_profit_ar"):
        g1, b1 = summary["results"][f"p1_{obj}"]["theta"]
        starts = [[g1 / 2, g1, b1, b1 / 2]]          # layer extension of p=1 best
        starts += [list(rng.uniform([-2*np.pi]*2 + [0]*2, [2*np.pi]*2 + [np.pi]*2))
                   for _ in range(args.p2_starts)]
        t0 = time.time()
        theta, r = refine(obj, starts, 2, 300)
        summary["results"][f"p2_{obj}"] = {"theta": theta, **r}
        print(f"\np=2 best by {obj} ({(time.time()-t0)/60:.0f} min): "
              f"theta={np.round(theta, 4)}")
        print(f"   P(opt)={r['p_optimal']:.5f} ({r['p_optimal']/base['p_optimal']:.1f}x)  "
              f"P(feas)={r['p_feasible']:.4f}  E[AR|feas]={r['exp_feas_ar']:.4f}")

json.dump(summary, open(OUT_JSON, "w"), indent=2)
print(f"\nSaved: {OUT_NPZ}\n       {OUT_JSON}")
