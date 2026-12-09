"""
check_results.py
================
Audit: confirms every result file the paper depends on exists locally.
Read-only — touches no data, spends no QPU time.

Usage
-----
    python tests/check_results.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R    = ROOT / "results"

def count(path: Path, pattern: str) -> int:
    return len(list(path.glob(pattern))) if path.exists() else 0

# (label, directory, glob pattern, minimum files expected)
CHECKS = [
    # Foundations
    ("Formulation doc",            ROOT / "docs",                                  "formulation.md",        1),
    ("Instances (240 + n20)",      ROOT / "data" / "instances",                    "cap_*.json",          241),
    ("MILP certificates",          ROOT / "data" / "verified",                     "cap_*.json",          240),
    ("Master index",               R,                                              "index.json",            1),
    ("Validated n5 params",        R,                                              "best_params_n5_c07.npy",1),

    # Simulation experiments
    ("Exp1 statevector",           R / "exp1_optimizer_comparison" / "statevector", "*.csv",                7),
    ("Exp1 iqm_noise",             R / "exp1_optimizer_comparison" / "iqm_noise",   "*.csv",                7),
    ("Exp2 statevector",           R / "exp2_warmstart_comparison" / "statevector", "*.csv",                3),
    ("Exp2 iqm_noise",             R / "exp2_warmstart_comparison" / "iqm_noise",   "*.csv",                3),
    ("Exp3 iqm_noise",             R / "exp3_cvar_alpha_sweep" / "iqm_noise",       "*.csv",                6),
    ("Ablation1 statevector",      R / "ablation1_no_cvar" / "statevector",         "*.csv",                2),
    ("Ablation1 iqm_noise",        R / "ablation1_no_cvar" / "iqm_noise",           "*.csv",                2),
    ("Ablation2 statevector",      R / "ablation2_no_xy_mixer" / "statevector",     "*.csv",                1),
    ("Exp7 statevector",           R / "exp7_circuit_depth" / "statevector",        "*.csv",                2),

    # Hardware
    ("Exp6 hardware meta (4 sizes)", R / "exp6_hardware" / "ibm_marrakesh",         "*_meta.json",          4),
    ("Exp6 CORRECTED results",     R / "exp6_hardware" / "ibm_marrakesh",           "CORRECTED_*.csv",      4),
    ("Hybrid SPSA bare",           R / "exp6_hybrid_spsa" / "ibm_marrakesh",        "*bare*_iters.csv",     1),
    ("Hybrid SPSA mitigated",      R / "exp6_hybrid_spsa" / "ibm_marrakesh",        "*mitigated*_iters.csv",2),

    # Figures
    ("Hardware paper figures",     R / "figures",                                   "fig*.pdf",             5),
]

# Exp5 is split across one directory per size/contention
for n, q in [(3, 12), (5, 20), (7, 28), (13, 52)]:
    for c in ["07", "09"]:
        d = R / f"exp5_problem_scaling_n{n}_c{c}"
        CHECKS.append((f"Exp5 n{n} c{c} iqm_noise", d / "iqm_noise", "*.csv", 1))
        if q <= 20:
            CHECKS.append((f"Exp5 n{n} c{c} statevector", d / "statevector", "*.csv", 1))

missing = 0
print(f"\nResult audit — {ROOT}\n")
print(f"{'Item':<32} {'Found':>6} {'Need':>6}  Status")
print("-" * 56)
for label, path, pattern, need in CHECKS:
    found  = count(path, pattern)
    ok     = found >= need
    missing += 0 if ok else 1
    print(f"{label:<32} {found:>6} {need:>6}  {'OK' if ok else 'MISSING'}")

print("-" * 56)
print("All results present — ready to write." if missing == 0
      else f"{missing} item(s) missing — check before writing.")

# Not saved to disk by any script — must be recorded manually
print("\nNot on disk (terminal output only — record these by hand):")
print("  n20 noise-model run: AR=0.7008 ± 0.0456, n_repaired 247.4/256")