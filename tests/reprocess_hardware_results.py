"""
Reprocess all saved hardware results using corrected decode_counts.
Retrieves job results from IBM using saved job IDs — no new QPU cost.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
load_dotenv()

from qiskit_ibm_runtime    import QiskitRuntimeService
from data.generate_cap_instance import load_instance
from src.milp_solver       import solve_milp
from src.metrics           import approximation_ratio

channel  = os.getenv("IBM_QUANTUM_CHANNEL", "ibm_quantum_platform")
instance_crn = os.getenv("IBM_QUANTUM_INSTANCE", "open-instance")
service  = QiskitRuntimeService(channel=channel, instance=instance_crn)

HARDWARE_DIR = _ROOT / "results" / "exp6_hardware" / "ibm_marrakesh"

INSTANCE_PATHS = {
    "n5":  "data/instances/cap_n5_m4_c07_s1.json",
    "n7":  "data/instances/cap_n7_m4_c07_s1.json",
    "n13": "data/instances/cap_n13_m4_c07_s1.json",
    "n20": str(_ROOT / "data" / "instances" / "cap_n20_m4_c07_s1.json"),
}


def decode_counts_fixed(counts, inst, milp_opt, n_items, n_bins):
    """Corrected decoder — profit only from feasible shots."""
    best_profit = float("-inf")
    n_repaired  = 0

    for bitstring, count in counts.items():
        x = np.array([int(b) for b in reversed(bitstring)], dtype=float)

        feasible = all(
            x[i * n_bins:(i + 1) * n_bins].sum() <= 1
            for i in range(n_items)
        )
        if not feasible:
            n_repaired += count
            continue   # skip infeasible — do not compute profit

        profit = sum(
            inst.profit[i, j] * x[i * n_bins + j]
            for i in range(n_items)
            for j in range(n_bins)
        )
        if profit > best_profit:
            best_profit = profit

    total_shots = sum(counts.values())
    ar = 0.0 if best_profit == float("-inf") \
         else approximation_ratio(best_profit, milp_opt)

    return {
        "approximation_ratio": ar,
        "objective":           best_profit if best_profit != float("-inf") else 0.0,
        "n_repaired":          n_repaired,
        "feasible_pct":        100 * (1 - n_repaired / total_shots),
    }


print(f"\nReprocessing hardware results from {HARDWARE_DIR}")
print(f"{'='*60}")

# Find all meta JSON files
meta_files = sorted(HARDWARE_DIR.glob("*_meta.json"))
if not meta_files:
    print("No meta files found.")
    sys.exit(1)

for meta_path in meta_files:
    with open(meta_path) as f:
        meta = json.load(f)

    size_key  = meta["size"]
    job_ids   = meta["job_ids"]
    milp_opt  = meta["milp_optimal"]
    n_items   = meta["n_items"]
    n_bins    = meta["n_bins"]

    print(f"\nProcessing: {size_key}  ({len(job_ids)} jobs)")
    print(f"  MILP optimal: {milp_opt:.4f}")

    # Load instance
    ipath    = INSTANCE_PATHS.get(size_key)
    if not ipath or not Path(ipath).exists():
        print(f"  SKIPPING — instance file not found: {ipath}")
        continue

    inst = load_instance(ipath)

    # Retrieve and reprocess each job
    all_results = []
    for rep, job_id in enumerate(job_ids):
        try:
            job    = service.job(job_id)
            result = job.result()
            counts = result[0].data.meas.get_counts()

            decoded = decode_counts_fixed(counts, inst, milp_opt, n_items, n_bins)
            decoded["repeat"]   = rep
            decoded["job_id"]   = job_id
            decoded["size"]     = size_key
            decoded["n_qubits"] = meta["n_qubits"]
            all_results.append(decoded)

            print(f"  Repeat {rep+1:>2}: AR={decoded['approximation_ratio']:.4f}  "
                  f"feasible={decoded['feasible_pct']:.1f}%  "
                  f"n_repaired={decoded['n_repaired']}")
        except Exception as e:
            print(f"  Repeat {rep+1:>2}: FAILED — {e}")

    if not all_results:
        continue

    df = pd.DataFrame(all_results)

    # Save corrected CSV
    out_path = HARDWARE_DIR / f"CORRECTED_{size_key}.csv"
    df.to_csv(out_path, index=False)

    print(f"\n  CORRECTED Summary — {size_key}")
    print(f"  Mean AR:         {df['approximation_ratio'].mean():.4f} "
          f"± {df['approximation_ratio'].std():.4f}")
    print(f"  Mean feasible %: {df['feasible_pct'].mean():.1f}%")
    print(f"  Saved: {out_path.name}")

print(f"\n{'='*60}")
print("Reprocessing complete. Check CORRECTED_*.csv files.")