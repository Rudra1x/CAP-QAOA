"""
sweep_gap.py
============
Runs tests/landscape_scan.py on every instance in the train/test split,
for the rule-based weight (method) and the per-instance tuned weight
(ceiling). Resumable: skips any scan whose summary JSON already exists.

Usage
-----
    python tests/sweep_gap.py               # all 20 scans
    python tests/sweep_gap.py --dry-run     # list what would run

Log: results/sweep_log.txt
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FORMS   = ["squared_rule", "squared_oracle"]
GRID    = ["--ng", "81", "--nb", "31", "--p2-starts", "4"]

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

split     = json.load(open(RESULTS / "penalty_weights.json"))["split"]
instances = split["test"] + split["train"]          # headline instances first
jobs = [(i, f) for i in instances for f in FORMS]
todo = [(i, f) for i, f in jobs
        if not (RESULTS / f"landscape_summary_{i}_{f}.json").exists()]

print(f"{len(jobs)} scans total, {len(jobs) - len(todo)} already done, {len(todo)} to run")
for i, f in todo:
    print(f"  {i:<20} {f}")
if args.dry_run or not todo:
    sys.exit(0)

log = open(RESULTS / "sweep_log.txt", "a", encoding="utf-8")
log.write(f"\n=== sweep started {datetime.now():%Y-%m-%d %H:%M} ===\n")
t_all = time.time()
for k, (inst, form) in enumerate(todo, 1):
    cmd = [sys.executable, "tests/landscape_scan.py",
           "--instance", f"data/instances/{inst}.json",
           "--formulation", form, *GRID]
    print(f"\n[{k}/{len(todo)}] {inst} {form}  ({datetime.now():%H:%M})", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    mins = (time.time() - t0) / 60
    status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
    print(f"    {status} in {mins:.1f} min", flush=True)
    log.write(f"[{datetime.now():%H:%M}] {inst} {form}: {status}, {mins:.1f} min\n")
    if proc.returncode != 0:
        log.write(proc.stderr[-2000:] + "\n")
    log.flush()

print(f"\nSweep finished in {(time.time() - t_all) / 3600:.1f} h. "
      f"Next: python results/figures/plot_gap_vs_qaoa.py")
log.close()
