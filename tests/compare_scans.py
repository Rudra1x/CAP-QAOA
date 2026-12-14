"""
compare_scans.py
================
Prints one comparison table across all landscape scans for an instance.

Usage:  python tests/compare_scans.py
        python tests/compare_scans.py --instance cap_n5_m4_c07_s1
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--instance", default="cap_n5_m4_c07_s1")
args = ap.parse_args()

files = sorted(ROOT.glob(f"landscape_summary_{args.instance}_*.json"))
legacy = ROOT / "landscape_summary_n5.json"          # first squared run (untagged)
if legacy.exists() and not any(f.stem.endswith("_squared") for f in files):
    files.insert(0, legacy)
if not files:
    raise SystemExit("No scan summaries found.")

print(f"{'formulation':<18} {'E_scale':>9} {'RZZ/layer':>9} | "
      f"{'objective':<13} {'p':>2} {'P(opt)':>8} {'x rand':>7} {'P(feas)':>8} "
      f"{'E[AR|feas]':>10} {'E[profit]/opt':>13}")
for f in files:
    s = json.load(open(f))
    form = s.get("formulation", "squared")
    base = s["baseline"]["p_optimal"]
    for key, r in s["results"].items():
        p, obj = key.split("_", 1)
        print(f"{form:<18} {s['E_scale']:>9.0f} {s.get('n_rzz_per_layer', '-'):>9} | "
              f"{obj:<13} {p[1]:>2} {r['p_optimal']:>8.5f} {r['p_optimal'] / base:>6.1f}x "
              f"{r['p_feasible']:>8.4f} {r['exp_feas_ar']:>10.4f} {r['exp_profit_ar']:>13.4f}")
    print("-" * 110)
print(f"Random baseline: P(opt)={base:.5f}")
