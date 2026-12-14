"""
hardware_characterization.py
============================
Pulls the hardware numbers that remain valid from the saved v1 summaries
(no IBM access needed). These describe the earlier circuit variant on
ibm_marrakesh; they are NOT optimization results.

  1. One-hot leakage vs problem size (fixed-parameter runs, 10 x 1024 shots)
  2. Leakage with and without dynamical decoupling (hybrid runs, n=5)
  3. Transpilation overhead (recorded at run time)

Output: results/hardware_characterization.json
Usage:  python tests/hardware_characterization.py
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
A    = ROOT / "results" / "_archive_v1"
HW   = A / "exp6_hardware" / "ibm_marrakesh"
HY   = A / "exp6_hybrid_spsa" / "ibm_marrakesh"

QUBITS    = {"n5": 20, "n7": 28, "n13": 52, "n20": 80}
TRANSPILE = {"n5": (176, 2320, 591), "n7": (274, 4145, 735),
             "n13": (664, 12013, 1619), "n20": (1301, 26385, 2853)}

out = {"leakage_vs_size": {}, "dd_vs_bare": {}, "transpilation": {}}

print("1. One-hot leakage on hardware (fixed parameters, 10 x 1024 shots)")
print(f"{'size':<5} {'qubits':>6} {'one-hot violated %':>20}")
for size, q in QUBITS.items():
    df = pd.read_csv(HW / f"CORRECTED_{size}.csv")
    leak = 100 * df["n_repaired"] / 1024
    out["leakage_vs_size"][size] = {"qubits": q, "mean_pct": float(leak.mean()),
                                    "std_pct": float(leak.std())}
    print(f"{size:<5} {q:>6} {leak.mean():>13.1f} ± {leak.std():.1f}")

print("\n2. Leakage per QPU call, n=5 hybrid runs (256 shots per call)")
for mode in ("bare", "mitigated"):
    frames = [pd.read_csv(f) for f in HY.glob(f"*{mode}*_iters.csv")]
    if not frames:
        continue
    leak = 100 * pd.concat(frames)["n_repaired"] / 256
    out["dd_vs_bare"][mode] = {"calls": int(len(leak)), "mean_pct": float(leak.mean()),
                               "std_pct": float(leak.std())}
    print(f"  {mode:<10} {len(leak):>4} calls   one-hot violated {leak.mean():.1f} ± {leak.std():.1f} %")

print("\n3. Transpilation overhead (logical -> physical gates)")
for size, (lg, pg, depth) in TRANSPILE.items():
    out["transpilation"][size] = {"logical": lg, "physical": pg, "depth": depth,
                                  "overhead": round(pg / lg, 1)}
    print(f"  {size:<5} {lg:>5} -> {pg:>6} gates  ({pg / lg:.1f}x), depth {depth}")

json.dump(out, open(ROOT / "results" / "hardware_characterization.json", "w"), indent=2)
print(f"\nSaved: {ROOT / 'results' / 'hardware_characterization.json'}")
