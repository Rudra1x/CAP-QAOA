"""
verify_instances.py
===================
Two-step verification pipeline for generated CAP instances.

Changes from v1
---------------
- Spectral gap removed: full QUBO eigenspectrum dominated by penalty weights,
  not meaningful for QAOA. Replaced by feasible_energy_gap from enumeration.
- Fallback bug fixed: new instance overwrites original file path directly.
- c=0.3 removed from study. Contention values: {0.5, 0.7, 0.9}.

Steps
-----
Step 1 — Enumeration (XS n=3, S n=5 only): n_near_optimal, feasible_energy_gap
Step 2 — MILP certification (all instances)

Acceptance criteria
-------------------
All:      MILP status == "Optimal"
XS / S:   n_near_optimal in [3, 50]   AND   feasible_energy_gap > 0

If fails: regenerate with seed+100, overwrite original path. Up to 5 tries.

Usage
-----
python data/verify_instances.py --all
python data/verify_instances.py --instance data/instances/cap_n5_m4_c07_s1.json
python data/verify_instances.py --summary
python data/verify_instances.py --regenerate-failed
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import (
    CAPInstance,
    generate_cap_instance,
    load_instance,
)
from src.qubo_builder import build_qubo
from src.milp_solver   import solve_milp

N_NEAR_OPTIMAL_MIN  = 3
N_NEAR_OPTIMAL_MAX  = 50
NEAR_OPTIMAL_PCT    = 0.05
MAX_FALLBACK_TRIES  = 5
FALLBACK_SEED_STEP  = 100
ENUMERATE_SIZES     = {3, 5}

INSTANCES_DIR = _ROOT / "data" / "instances"
VERIFIED_DIR  = _ROOT / "data" / "verified"


def enumerate_feasible(instance: CAPInstance) -> dict:
    """
    Enumerate all 2^n_vars binary states. Only called for n_items in {3,5}.

    Returns n_near_optimal, feasible_energy_gap, n_feasible, pass flags.
    feasible_energy_gap = second_best_feasible_energy - best_feasible_energy.
    """
    Q, meta = build_qubo(instance)
    Q_sym   = Q + Q.T - np.diag(np.diag(Q))
    n_vars  = meta["n_vars"]
    n_states = 2 ** n_vars

    # All binary states as (n_states, n_vars) matrix
    indices = np.arange(n_states, dtype=np.uint64)
    bits_per_row = int(np.ceil(n_vars / 8)) * 8
    X = np.zeros((n_states, bits_per_row), dtype=np.uint8)
    for bit in range(n_vars):
        X[:, bits_per_row - 1 - bit] = (indices >> bit) & 1
    X = X[:, bits_per_row - n_vars:]

    # QUBO energies: E = x^T Q x.
    # Using Q_sym with /2 factor = same result as upper triangular Q.
    Xf = X.astype(np.float64)
    E  = np.einsum('ij,ij->i', Xf @ Q_sym, Xf) / 2.0

    # C1: each item assigned to at most one bin
    n_items, n_bins = instance.n_items, instance.n_bins
    c1_ok = np.ones(n_states, dtype=bool)
    for i in range(n_items):
        c1_ok &= (X[:, i * n_bins:(i + 1) * n_bins].sum(axis=1) <= 1)

    # C2: bin capacity not exceeded
    c2_ok = np.ones(n_states, dtype=bool)
    for j in range(n_bins):
        cols = np.array([i * n_bins + j for i in range(n_items)])
        load = X[:, cols].astype(np.float64) @ instance.demand
        c2_ok &= (load <= instance.capacity[j] + 1e-6)

    feasible   = c1_ok & c2_ok
    n_feasible = int(feasible.sum())

    if n_feasible == 0:
        return {
            "optimal_energy": None, "feasible_energy_gap": None,
            "n_feasible": 0, "n_near_optimal": 0,
            "n_near_optimal_pass": False, "feasible_energy_gap_pass": False,
        }

    E_sorted    = np.sort(E[feasible])
    best_energy = float(E_sorted[0])
    gap         = float(E_sorted[1] - E_sorted[0]) if len(E_sorted) >= 2 else 0.0
    threshold   = best_energy + NEAR_OPTIMAL_PCT * abs(best_energy)
    n_near      = int(np.sum(E[feasible] <= threshold))
    near_ok     = N_NEAR_OPTIMAL_MIN <= n_near <= N_NEAR_OPTIMAL_MAX
    gap_ok      = gap > 0.0

    return {
        "optimal_energy":           best_energy,
        "feasible_energy_gap":      round(gap, 6),
        "n_feasible":               n_feasible,
        "n_near_optimal":           n_near,
        "n_near_optimal_pass":      bool(near_ok),
        "feasible_energy_gap_pass": bool(gap_ok),
    }


def certify_milp(instance: CAPInstance):
    result = solve_milp(instance)
    return result["objective"], result["status"], result["runtime_s"]


def verify_instance(instance_path: str, verbose: bool = False) -> dict:
    fpath    = Path(instance_path)
    instance = load_instance(str(fpath))

    if verbose:
        print(f"\nVerifying: {fpath.name}  "
              f"[{instance.label}, {instance.n_qubits}q, "
              f"contention={instance.contention_ratio}, seed={instance.seed}]")

    do_enumerate = instance.n_items in ENUMERATE_SIZES

    # Step 1 — Enumeration
    if do_enumerate:
        enum      = enumerate_feasible(instance)
        n_near    = enum["n_near_optimal"]
        near_ok   = enum["n_near_optimal_pass"]
        gap       = enum["feasible_energy_gap"]
        gap_ok    = enum["feasible_energy_gap_pass"]
        n_feas    = enum["n_feasible"]
        if verbose:
            print(f"  Step 1 — enumeration: "
                  f"n_near_optimal={n_near} [{N_NEAR_OPTIMAL_MIN},{N_NEAR_OPTIMAL_MAX}] "
                  f"{'✓' if near_ok else '✗'}  "
                  f"energy_gap={gap:.4f} {'✓' if gap_ok else '✗'}")
    else:
        n_near = gap = n_feas = None
        near_ok = gap_ok = None
        if verbose:
            print(f"  Step 1 — enumeration: skipped "
                  f"(n_items={instance.n_items}, not tractable at this size)")

    # Step 2 — MILP
    milp_opt, milp_status, milp_rt = certify_milp(instance)
    milp_pass = milp_status == "Optimal"
    if verbose:
        print(f"  Step 2 — MILP: {milp_status}  "
              f"optimal={milp_opt:.4f}  {milp_rt:.3f}s  "
              f"{'✓' if milp_pass else '✗'}")

    # Overall
    enum_ok      = bool(near_ok and gap_ok) if do_enumerate else True
    overall_pass = enum_ok and milp_pass

    if verbose:
        print(f"  Overall: {'PASS ✓' if overall_pass else 'FAIL ✗'}")

    cert = {
        "instance_file":             fpath.name,
        "n_items":                   instance.n_items,
        "n_bins":                    instance.n_bins,
        "n_vars":                    instance.n_vars,
        "n_qubits":                  instance.n_qubits,
        "label":                     instance.label,
        "contention_ratio":          instance.contention_ratio,
        "seed":                      instance.seed,
        "enumeration_skipped":       not do_enumerate,
        "n_feasible":                n_feas,
        "n_near_optimal":            n_near,
        "n_near_optimal_range":      [N_NEAR_OPTIMAL_MIN, N_NEAR_OPTIMAL_MAX],
        "n_near_optimal_pass":       near_ok,
        "feasible_energy_gap":       gap,
        "feasible_energy_gap_pass":  gap_ok,
        "milp_optimal":              round(milp_opt, 6) if milp_opt is not None else None,
        "milp_status":               milp_status,
        "milp_runtime_s":            round(milp_rt, 4),
        "milp_pass":                 milp_pass,
        "overall_pass":              overall_pass,
        "fallback_seed_used":        None,
        "verified_at":               datetime.now(timezone.utc).isoformat(),
    }

    VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    with open(VERIFIED_DIR / fpath.name, "w") as f:
        json.dump(cert, f, indent=2)
    return cert


def verify_with_fallback(instance_path: str, verbose: bool = False) -> dict:
    """
    Verify instance. If fails, regenerate with seed+100 overwriting the
    original file path directly. (v1 bug: previously wrote to a new filename
    but kept verifying the unchanged original.)
    """
    cert = verify_instance(instance_path, verbose=verbose)
    if cert["overall_pass"]:
        return cert

    fpath         = Path(instance_path)
    original_seed = cert["seed"]
    n_items       = cert["n_items"]
    n_bins        = cert["n_bins"]
    contention    = cert["contention_ratio"]

    for attempt in range(1, MAX_FALLBACK_TRIES + 1):
        fallback_seed = original_seed + attempt * FALLBACK_SEED_STEP
        if verbose:
            print(f"  → Fallback attempt {attempt}/{MAX_FALLBACK_TRIES}  "
                  f"seed={fallback_seed}")

        new_inst = generate_cap_instance(n_items, n_bins, contention, fallback_seed)
        with open(fpath, "w") as f:         # overwrite original path
            json.dump(new_inst.to_dict(), f, indent=2)

        cert = verify_instance(str(fpath), verbose=verbose)

        if cert["overall_pass"]:
            cert["fallback_seed_used"] = fallback_seed
            with open(VERIFIED_DIR / fpath.name, "w") as f:
                json.dump(cert, f, indent=2)
            if verbose:
                print(f"  → Passed with fallback seed {fallback_seed}")
            return cert

    if verbose:
        print(f"  ✗ All {MAX_FALLBACK_TRIES} attempts failed. Logging failure.")
    return cert


def verify_all(
    instances_dir: str  = str(INSTANCES_DIR),
    verbose:       bool = True,
    use_fallback:  bool = True,
) -> list[dict]:
    files = sorted(Path(instances_dir).glob("cap_*.json"))
    if not files:
        print(f"No instances found in {instances_dir}")
        print("Run: python data/generate_cap_instance.py --all")
        return []

    print(f"Verifying {len(files)} instances...")
    certs  = []
    passed = failed = 0

    for fpath in files:
        cert = (verify_with_fallback(str(fpath), verbose=verbose)
                if use_fallback else
                verify_instance(str(fpath), verbose=verbose))
        certs.append(cert)
        if cert["overall_pass"]:
            passed += 1
        else:
            failed += 1

    print(f"\n{'='*55}")
    print(f"Complete: {passed} passed, {failed} failed")
    print(f"Certificates: {VERIFIED_DIR}/")
    if failed:
        print("\nFailed:")
        for c in certs:
            if not c["overall_pass"]:
                print(f"  {c['instance_file']}  "
                      f"milp={c['milp_pass']}  "
                      f"near={c['n_near_optimal_pass']}  "
                      f"gap={c['feasible_energy_gap_pass']}")
    return certs


def regenerate_failed(
    instances_dir: str  = str(INSTANCES_DIR),
    verbose:       bool = True,
) -> list[dict]:
    failed = [json.load(open(cf))
              for cf in sorted(VERIFIED_DIR.glob("cap_*.json"))
              if not json.load(open(cf))["overall_pass"]]
    if not failed:
        print("No failures found.")
        return []
    print(f"Regenerating {len(failed)} failed instances...")
    results = []
    for cert in failed:
        p = Path(instances_dir) / cert["instance_file"]
        if p.exists():
            results.append(verify_with_fallback(str(p), verbose=verbose))
    passed = sum(1 for c in results if c["overall_pass"])
    print(f"Done: {passed}/{len(results)} now passing.")
    return results


def print_summary() -> None:
    certs = [json.load(open(cf)) for cf in sorted(VERIFIED_DIR.glob("cap_*.json"))]
    if not certs:
        print("No certificates found.")
        return
    from collections import defaultdict
    by_label = defaultdict(list)
    for c in certs:
        by_label[c["label"]].append(c)
    print(f"\n{'Label':<6}{'Qubits':<8}{'Total':<7}{'Pass':<6}{'Fail':<6}"
          f"{'Avg gap':<12}{'Avg MILP':<12}")
    print("-" * 58)
    for label in ["XS", "S", "M", "L"]:
        g = by_label.get(label, [])
        if not g:
            continue
        passed = sum(1 for c in g if c["overall_pass"])
        gaps   = [c["feasible_energy_gap"] for c in g if c["feasible_energy_gap"] is not None]
        milps  = [c["milp_optimal"]        for c in g if c["milp_optimal"]        is not None]
        print(f"{label:<6}{g[0]['n_qubits']:<8}{len(g):<7}{passed:<6}{len(g)-passed:<6}"
              f"{np.mean(gaps):<12.4f}{np.mean(milps):<12.2f}")
    print(f"\nTotal: {len(certs)} certificates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all",               action="store_true")
    group.add_argument("--instance",          type=str)
    group.add_argument("--summary",           action="store_true")
    group.add_argument("--regenerate-failed", action="store_true")
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--quiet",       action="store_true")
    args    = parser.parse_args()
    verbose = not args.quiet

    if args.all:
        verify_all(verbose=verbose, use_fallback=not args.no_fallback)
    elif args.instance:
        cert = (verify_instance(args.instance, verbose=True)
                if args.no_fallback else
                verify_with_fallback(args.instance, verbose=True))
        print(f"\nResult: {'PASS ✓' if cert['overall_pass'] else 'FAIL ✗'}")
    elif args.summary:
        print_summary()
    elif args.regenerate_failed:
        regenerate_failed(verbose=verbose)
