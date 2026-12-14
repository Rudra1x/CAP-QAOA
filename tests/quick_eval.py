"""
quick_eval.py
=============
Fast replacement for the full rerun matrix.

Takes the best parameters found by the exact landscape scans (practical
objective = expected profit; no knowledge of the optimum) and evaluates them
with real shots, noiseless and on the IQM noise model, against a random
baseline under the SAME noise (gamma = beta = 0 circuit).

Instances: s4 (held-out, encoding valid) and s1 (hard case).
Depths:    p = 1 and p = 2.
Encoding:  squared_rule, one-hot terms dropped, normalized gamma.

Noise model: 3 x 1024 shots, p=1 only (p=2 is impractically slow on the
noise simulator). Noiseless: 5 x 2048 shots, p=1 and p=2.
Results are saved after every row, and finished rows are skipped on rerun.

Runtime: ~25 min for both instances.  Output: results/quick_eval.json
Usage:   python tests/quick_eval.py
"""

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qiskit     import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import qubo_to_ising
from src.qubo_unbalanced        import build_qubo_unbalanced
from src.penalty_rules          import resolve_weights
from src.cap_circuit            import prepare_w_state, group_qubits, shot_metrics
from src.error_mitigation       import build_iqm_noise_model

INSTANCES = ["cap_n5_m4_c07_s4", "cap_n5_m4_c07_s1"]
FORM      = "squared_rule"
SHOTS     = {"noiseless": 2048, "noise": 1024}
REPEATS   = {"noiseless": 5,    "noise": 3}
NOISE_MAX_P = 1
OUT       = ROOT / "results" / "quick_eval.json"


def circuit(J, h, E_scale, gammas, betas, n, m):
    nv = n * m
    qc = QuantumCircuit(nv)
    for i in range(n):
        prepare_w_state(qc, group_qubits(i, m))
    for g, b in zip(gammas, betas):
        for a in range(nv):
            for c in range(a + 1, nv):
                if abs(J[a, c]) > 1e-10:
                    qc.rzz(2.0 * J[a, c] / E_scale * g, a, c)
        for a in range(nv):
            if abs(h[a]) > 1e-10:
                qc.rz(2.0 * h[a] / E_scale * g, a)
        for i in range(n):
            for qa, qb in combinations(group_qubits(i, m), 2):
                qc.rxx(2.0 * b, qa, qb)
                qc.ryy(2.0 * b, qa, qb)
    qc.measure_all()
    return qc


def evaluate(backend, bname, qc, inst, n, m, opt):
    tc = transpile(qc, backend, optimization_level=1)
    runs = [shot_metrics(backend.run(tc, shots=SHOTS[bname]).result().get_counts(),
                         inst, n, m, opt) for _ in range(REPEATS[bname])]
    return {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs])))
            for k in ("p_optimal", "feasible_frac", "mean_feasible_ar")}


backends = {
    "noiseless": AerSimulator(method="statevector"),
    "noise":     AerSimulator(method="matrix_product_state",
                              noise_model=build_iqm_noise_model()),
}

report = json.load(open(OUT)) if OUT.exists() else {}
t_all = time.time()
for name in INSTANCES:
    inst = load_instance(str(ROOT / "data" / "instances" / f"{name}.json"))
    n, m = inst.n_items, inst.n_bins
    opt  = solve_milp(inst)["objective"]
    lam1, lam2 = resolve_weights(inst, FORM, name, ROOT / "results" / "penalty_weights.json")
    Q, _, _ = build_qubo_unbalanced(inst, lam1, lam2)
    J, h, _ = qubo_to_ising(Q)
    scan = json.load(open(ROOT / "results" / f"landscape_summary_{name}_{FORM}.json"))
    E_scale = scan["E_scale"]
    report.setdefault(name, {})

    configs = {"random (gamma=beta=0)": ([0.0], [0.0])}
    for p in (1, 2):
        th = scan["results"][f"p{p}_exp_profit_ar"]["theta"]
        configs[f"QAOA p={p}"] = (th[:p], th[p:])

    print(f"\n{name}  (MILP optimum {opt:.2f}, random P(opt) = {1 / m ** n:.5f})")
    print(f"{'config':<24} {'backend':<10} {'P(opt)':>16} {'feasible':>16} {'E[AR|feas]':>16}")
    for cname, (gs, bs) in configs.items():
        qc = circuit(J, h, E_scale, gs, bs, n, m)
        report[name].setdefault(cname, {})
        for bname, backend in backends.items():
            if bname == "noise" and len(gs) > NOISE_MAX_P:
                continue
            if bname in report[name][cname]:
                r = report[name][cname][bname]
                print(f"{cname:<24} {bname:<10} (saved) P(opt)={r['p_optimal'][0]:.4f}")
                continue
            t0 = time.time()
            r = evaluate(backend, bname, qc, inst, n, m, opt)
            report[name][cname][bname] = r
            json.dump(report, open(OUT, "w"), indent=2)
            print(f"{cname:<24} {bname:<10} "
                  f"{r['p_optimal'][0]:>8.4f}±{r['p_optimal'][1]:<7.4f}"
                  f"{r['feasible_frac'][0]:>8.4f}±{r['feasible_frac'][1]:<7.4f}"
                  f"{r['mean_feasible_ar'][0]:>8.4f}±{r['mean_feasible_ar'][1]:<7.4f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)

json.dump(report, open(OUT, "w"), indent=2)
print(f"\nDone in {(time.time() - t_all) / 60:.1f} min. Saved: {OUT}")