"""
recheck_capacity.py
===================
Re-decodes every saved v1 hardware job (fixed-parameter and hybrid SPSA)
with BOTH constraints checked. Downloads stored results from IBM by job
ID — no new QPU time is used.

Note: v1 hardware circuits started with every item in bin 0, so these
numbers are reported as a limitation, not as the paper's main result.

Looks in results/ and results/_archive_v1/ so it works before or after
archiving.

Usage:
    python tests/recheck_capacity.py
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
load_dotenv()

from qiskit_ibm_runtime          import QiskitRuntimeService
from data.generate_cap_instance  import load_instance
from src.milp_solver             import solve_milp
from src.cap_circuit             import decode_counts_full

INSTANCES = {
    "n5":  "data/instances/cap_n5_m4_c07_s1.json",
    "n7":  "data/instances/cap_n7_m4_c07_s1.json",
    "n13": "data/instances/cap_n13_m4_c07_s1.json",
    "n20": "data/instances/cap_n20_m4_c07_s1.json",
}
ROOTS = [_ROOT / "results", _ROOT / "results" / "_archive_v1"]

service = QiskitRuntimeService(channel=os.getenv("IBM_QUANTUM_CHANNEL"),
                               instance=os.getenv("IBM_QUANTUM_INSTANCE"))
_cache: dict = {}


def instance_and_opt(size):
    if size not in _cache:
        inst = load_instance(str(_ROOT / INSTANCES[size]))
        _cache[size] = (inst, solve_milp(inst)["objective"])
    return _cache[size]


def decode_job(job_id, size):
    inst, opt = instance_and_opt(size)
    counts = service.job(job_id).result()[0].data.meas.get_counts()
    d = decode_counts_full(counts, inst, inst.n_items, inst.n_bins, opt)
    best = d["best_profit"]
    return {
        "job_id": job_id, "size": size,
        "ar_full": 0.0 if best is None else best / opt,
        "feasible_pct": 100 * d["n_feasible"] / d["n_shots"],
        "onehot_viol": d["n_onehot_violations"],
        "capacity_only_viol": d["n_capacity_only"],
        "n_shots": d["n_shots"],
    }


def find(pattern):
    hits = []
    for r in ROOTS:
        hits += list(r.glob(pattern))
    return hits


# ── Fixed-parameter runs ─────────────────────────────────────────────────────

rows = []
for meta_path in find("exp6_hardware/ibm_marrakesh/*_meta.json"):
    meta = json.load(open(meta_path))
    size = meta["size"]
    print(f"\nFixed params {size}: {len(meta['job_ids'])} jobs")
    for jid in meta["job_ids"]:
        try:
            r = decode_job(jid, size)
            rows.append(r)
            print(f"  {jid}  AR={r['ar_full']:.4f}  feasible={r['feasible_pct']:.1f}%  "
                  f"cap-only={r['capacity_only_viol']}")
        except Exception as e:
            print(f"  {jid}  FAILED: {e}")

fixed = pd.DataFrame(rows)

# ── Hybrid SPSA runs ─────────────────────────────────────────────────────────

hyb_rows = []
for csv in find("exp6_hybrid_spsa/ibm_marrakesh/*.csv"):
    if csv.name.endswith("_iters.csv"):
        continue
    df = pd.read_csv(csv)
    for _, run in df.iterrows():
        jobs = json.loads(run["job_ids"])
        print(f"\nHybrid {run.get('mode', '?')} seed {run['seed']}: {len(jobs)} jobs")
        decoded = []
        for jid in jobs:
            try:
                decoded.append(decode_job(jid, "n5"))
            except Exception as e:
                print(f"  {jid}  FAILED: {e}")
        if decoded:
            hyb_rows.append({
                "mode": run.get("mode", "?"), "seed": run["seed"],
                "best_ar_full": max(d["ar_full"] for d in decoded),
                "mean_feasible_pct": sum(d["feasible_pct"] for d in decoded) / len(decoded),
                "total_shots": sum(d["n_shots"] for d in decoded),
            })

hybrid = pd.DataFrame(hyb_rows)

# ── Save + summary ───────────────────────────────────────────────────────────

out = _ROOT / "results" / "_archive_v1"
out.mkdir(parents=True, exist_ok=True)
fixed.to_csv(out / "RECHECK_fixed_params.csv", index=False)
hybrid.to_csv(out / "RECHECK_hybrid.csv", index=False)

print("\n" + "=" * 60 + "\nv1 hardware, re-decoded with capacity check\n" + "=" * 60)
if not fixed.empty:
    print(fixed.groupby("size")[["ar_full", "feasible_pct", "capacity_only_viol"]]
          .agg(["mean", "std"]).round(4))
if not hybrid.empty:
    print(hybrid.groupby("mode")[["best_ar_full", "mean_feasible_pct", "total_shots"]]
          .agg(["mean", "std"]).round(4))
print(f"\nSaved to {out}")
