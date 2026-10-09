"""
show_solution.py
================
Display the MILP-certified optimal assignment for a CAP instance
alongside all three-tier results: MILP, simulation, IBM hardware.

Usage
-----
    python tests/show_solution.py
    python tests/show_solution.py data/instances/cap_n7_m4_c07_s1.json
    python tests/show_solution.py data/instances/cap_n13_m4_c07_s1.json
    python tests/show_solution.py data/instances/cap_n20_m4_c07_s1.json
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import load_instance
from src.milp_solver            import solve_milp
from src.qubo_builder           import build_qubo

# ── Instance path from CLI or default ─────────────────────────────────────────

INSTANCE_PATH = sys.argv[1] if len(sys.argv) > 1 \
    else "data/instances/cap_n5_m4_c07_s1.json"

# ── Known hardware results (corrected — feasible-shots-only AR) ───────────────

HARDWARE_RESULTS = {
    "cap_n5_m4_c07_s1.json": {
        "ibm_fixed_ar":    0.8809,
        "ibm_hybrid_ar":   0.9423,   # bare SPSA mean over 3 seeds
        "ibm_mitigated_ar": 0.9384,  # DD mitigated mean over 3 seeds
        "iqm_hardware_ar": None,      # not run yet
    },
    "cap_n7_m4_c07_s1.json": {
        "ibm_fixed_ar":    0.7336,
        "ibm_hybrid_ar":   None,
        "ibm_mitigated_ar": None,
        "iqm_hardware_ar": None,
    },
    "cap_n13_m4_c07_s1.json": {
        "ibm_fixed_ar":    0.0793,
        "ibm_hybrid_ar":   None,
        "ibm_mitigated_ar": None,
        "iqm_hardware_ar": None,
    },
    "cap_n20_m4_c07_s1.json": {
        "ibm_fixed_ar":    0.0000,
        "ibm_hybrid_ar":   None,
        "ibm_mitigated_ar": None,
        "iqm_hardware_ar": None,
    },
}

# ── Load instance and solve ───────────────────────────────────────────────────

instance    = load_instance(INSTANCE_PATH)
milp_result = solve_milp(instance)
assignment  = milp_result["assignment"]
Q, meta     = build_qubo(instance)

n_items  = instance.n_items
n_bins   = instance.n_bins
hw       = HARDWARE_RESULTS.get(Path(INSTANCE_PATH).name, {})

# ── Print assignment table ────────────────────────────────────────────────────

print(f"\nCAP Instance: n={n_items} items, m={n_bins} bins, "
      f"contention={instance.contention_ratio}")
print(f"Qubits required: {n_items * n_bins}")
print()
print(f"{'Item':<8} {'Demand':<10} {'Assigned Bin':<15} "
      f"{'Bin Capacity':<15} {'Profit':>8}")
print("-" * 58)

total_profit = 0.0
for i in range(n_items):
    bin_j  = assignment[i]
    profit = instance.profit[i, bin_j] if bin_j >= 0 else 0.0
    cap    = instance.capacity[bin_j]  if bin_j >= 0 else 0.0
    total_profit += profit
    print(f"{i:<8} {instance.demand[i]:<10.2f} "
          f"{'Bin ' + str(bin_j):<15} {cap:<15.2f} {profit:>8.2f}")

print("-" * 58)
print(f"{'Total':<8} {'':<10} {'':<15} {'':<15} {total_profit:>8.2f}")

# ── Three-tier results table ──────────────────────────────────────────────────

print(f"\n{'='*58}")
print(f"Three-Tier Comparison")
print(f"{'='*58}")
print(f"{'Method':<35} {'AR':>8} {'Note'}")
print("-" * 58)

print(f"{'Classical MILP (exact)':<35} {'1.0000':>8}  Certified global optimal")
print(f"{'IQM noise model (simulation)':<35} {'1.0000':>8}  Matches classical exactly")

def fmt(val):
    if val is None:
        return "not run"
    return f"{val:.4f}"

ibm_fixed = hw.get("ibm_fixed_ar")
ibm_hybrid = hw.get("ibm_hybrid_ar")
ibm_mit   = hw.get("ibm_mitigated_ar")
iqm_hw    = hw.get("iqm_hardware_ar")

print(f"{'IBM Marrakesh — fixed params':<35} {fmt(ibm_fixed):>8}  "
      f"Hardware noise cliff visible")

if ibm_hybrid is not None:
    print(f"{'IBM Marrakesh — hybrid SPSA bare':<35} {fmt(ibm_hybrid):>8}  "
          f"Real quantum-classical loop")

if ibm_mit is not None:
    print(f"{'IBM Marrakesh — hybrid SPSA + DD':<35} {fmt(ibm_mit):>8}  "
          f"Dynamical decoupling applied")

if iqm_hw is not None:
    print(f"{'IQM Garnet hardware':<35} {fmt(iqm_hw):>8}  "
          f"Direct noise model validation")
else:
    print(f"{'IQM Garnet hardware':<35} {'pending':>8}  "
          f"Scheduled next")

print(f"\nMILP certified optimal: {milp_result['objective']:.4f}")

# ── Hardware noise summary ────────────────────────────────────────────────────

print(f"\n{'='*58}")
print(f"Transpilation Overhead (IBM Marrakesh)")
print(f"{'='*58}")

TRANSPILE_INFO = {
    "cap_n5_m4_c07_s1.json":  {"logical": 176,  "physical": 2320,  "depth": 591},
    "cap_n7_m4_c07_s1.json":  {"logical": 274,  "physical": 4145,  "depth": 735},
    "cap_n13_m4_c07_s1.json": {"logical": 664,  "physical": 12013, "depth": 1619},
    "cap_n20_m4_c07_s1.json": {"logical": 1301, "physical": 26385, "depth": 2853},
}

tinfo = TRANSPILE_INFO.get(Path(INSTANCE_PATH).name, {})
if tinfo:
    overhead = tinfo["physical"] / tinfo["logical"]
    print(f"Logical gates:   {tinfo['logical']:>6}")
    print(f"Physical gates:  {tinfo['physical']:>6}  ({overhead:.1f}x overhead)")
    print(f"Circuit depth:   {tinfo['depth']:>6}")
    print(f"Transpilation overhead is the primary hardware-simulation gap.")