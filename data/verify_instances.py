"""
verify_instances.py
===================
Three-step verification pipeline for generated CAP instances.

For every instance:
  Step 1 — QUBO spectral gap check (all instances)
  Step 2 — Full feasibility enumeration (XS n=3 and S n=5 only)
  Step 3 — MILP certification (all instances)

Acceptance criteria (formulation.md Section 9.2):
  spectral_gap ∈ [0.05, 0.50]       — all instances
  n_near_optimal ∈ [3, 50]          — XS and S only
  MILP status == "Optimal"           — all instances

If an instance fails: regenerates with seed+100, retries up to 5 times.
Saves one certificate JSON per instance to data/verified/.

Certificate format:
  - overall_pass: true/false
  - n_near_optimal: int (XS/S) or null (M/L — enumeration not tractable)
  - fallback_seed_used: null or int (seed actually used if original failed)

Usage
-----
Verify all 320 instances:
    python data/verify_instances.py --all

Verify a single instance file:
    python data/verify_instances.py --instance data/instances/cap_n5_m4_c07_s1.json

Print summary table of all certificates:
    python data/verify_instances.py --summary

Regenerate and re-verify failed instances only:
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

# ── Path setup — allow import from src/ ───────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import (
    CAPInstance,
    generate_cap_instance,
    instance_filename,
    load_instance,
    save_instance,
    LABELS,
    STUDY_SIZES,
    STUDY_N_BINS,
    STUDY_CONTENTIONS,
    STUDY_SEEDS,
)
from src.qubo_builder import build_qubo, compute_spectral_gap
from src.milp_solver   import solve_milp

# ── Acceptance thresholds (formulation.md Section 9.2) ───────────────────────

SPECTRAL_GAP_MIN    = 0.05
SPECTRAL_GAP_MAX    = 0.50
N_NEAR_OPTIMAL_MIN  = 3
N_NEAR_OPTIMAL_MAX  = 50
NEAR_OPTIMAL_PCT    = 0.05   # solutions within 5% of optimal energy
MAX_FALLBACK_TRIES  = 5
FALLBACK_SEED_STEP  = 100

# Enumeration is only tractable for these instance sizes
ENUMERATE_SIZES     = {3, 5}   # n_items values → {12q, 20q}

INSTANCES_DIR = _ROOT / "data" / "instances"
VERIFIED_DIR  = _ROOT / "data" / "verified"


# ── Step 1 — Spectral gap ─────────────────────────────────────────────────────

def check_spectral_gap(instance: CAPInstance) -> tuple[float, bool]:
    """
    Build QUBO and compute spectral gap.

    Returns
    -------
    gap  : float
    pass : bool — True if gap ∈ [SPECTRAL_GAP_MIN, SPECTRAL_GAP_MAX]
    """
    Q, _ = build_qubo(instance)
    gap  = compute_spectral_gap(Q)
    ok   = SPECTRAL_GAP_MIN <= gap <= SPECTRAL_GAP_MAX
    return float(gap), bool(ok)


# ── Step 2 — Full enumeration (XS and S only) ─────────────────────────────────

def enumerate_feasible(instance: CAPInstance) -> dict:
    """
    Enumerate all 2^n_vars binary states and identify feasible ones.

    Only called for n_items ∈ {3, 5}:
      n=3, m=4 → 2^12 =   4,096 states  (trivial)
      n=5, m=4 → 2^20 = 1,048,576 states (numpy vectorized, ~200 MB RAM)

    Returns
    -------
    dict with:
        optimal_energy  : float   (lowest feasible QUBO energy)
        n_feasible      : int     (feasible states count)
        n_near_optimal  : int     (feasible states within 5% of optimal energy)
        pass            : bool    (n_near_optimal in [MIN, MAX])
    """
    Q, meta = build_qubo(instance)
    Q_sym   = Q + Q.T - np.diag(np.diag(Q))
    n_vars  = meta["n_vars"]
    n_states = 2 ** n_vars

    # ── Generate all binary states as matrix (n_states, n_vars) ────────────
    # uint8 representation, then unpack bits
    indices = np.arange(n_states, dtype=np.uint64)

    # Unpack bits: (n_states,) → (n_states, n_vars)
    # Handles up to 64 bits; for n_vars=20 this is fine
    bits_per_row = int(np.ceil(n_vars / 8)) * 8  # round up to byte boundary
    X = np.zeros((n_states, bits_per_row), dtype=np.uint8)
    for bit in range(n_vars):
        X[:, bits_per_row - 1 - bit] = (indices >> bit) & 1
    X = X[:, bits_per_row - n_vars:]  # trim to n_vars columns
    # X shape: (n_states, n_vars), dtype uint8

    # ── Compute QUBO energies (vectorized) ──────────────────────────────────
    # E[s] = X[s] @ Q_sym @ X[s]  =  rowsum((X @ Q_sym) * X)
    Xf = X.astype(np.float64)
    E  = np.einsum('ij,ij->i', Xf @ Q_sym, Xf)   # shape (n_states,)

    # ── C1 feasibility: each item assigned to ≤ 1 bin ───────────────────────
    n_items, n_bins = instance.n_items, instance.n_bins
    c1_ok = np.ones(n_states, dtype=bool)
    for i in range(n_items):
        item_cols = slice(i * n_bins, (i + 1) * n_bins)
        c1_ok &= (X[:, item_cols].sum(axis=1) <= 1)

    # ── C2 feasibility: bin capacity not exceeded ────────────────────────────
    demand   = instance.demand    # shape (n_items,)
    capacity = instance.capacity  # shape (n_bins,)
    c2_ok    = np.ones(n_states, dtype=bool)
    for j in range(n_bins):
        # Columns for bin j: {i*n_bins+j : i=0..n_items-1}
        bin_j_cols = np.array([i * n_bins + j for i in range(n_items)])
        load = X[:, bin_j_cols].astype(np.float64) @ demand
        c2_ok &= (load <= capacity[j] + 1e-6)

    feasible = c1_ok & c2_ok
    n_feasible = int(feasible.sum())

    if n_feasible == 0:
        return {
            "optimal_energy":  None,
            "n_feasible":      0,
            "n_near_optimal":  0,
            "pass":            False,
        }

    E_feasible = E[feasible]
    best_energy = float(E_feasible.min())

    # Near-optimal: within NEAR_OPTIMAL_PCT of best energy
    # For minimization with possibly negative energies:
    #   threshold = best_energy + NEAR_OPTIMAL_PCT * |best_energy|
    threshold   = best_energy + NEAR_OPTIMAL_PCT * abs(best_energy)
    n_near      = int(np.sum(E_feasible <= threshold))
    near_ok     = N_NEAR_OPTIMAL_MIN <= n_near <= N_NEAR_OPTIMAL_MAX

    return {
        "optimal_energy":  best_energy,
        "n_feasible":      n_feasible,
        "n_near_optimal":  n_near,
        "pass":            bool(near_ok),
    }


# ── Step 3 — MILP certification ───────────────────────────────────────────────

def certify_milp(instance: CAPInstance) -> tuple[Optional[float], str, float]:
    """
    Run MILP solver and return certified optimal.

    Returns
    -------
    optimal : float or None
    status  : str
    runtime : float
    """
    result = solve_milp(instance)
    return result["objective"], result["status"], result["runtime_s"]


# ── Main verification logic ───────────────────────────────────────────────────

def verify_instance(
    instance_path: str,
    verbose: bool = False,
) -> dict:
    """
    Run all three verification steps on a single instance file.

    Parameters
    ----------
    instance_path : str
        Path to the instance JSON file.
    verbose : bool

    Returns
    -------
    dict — the certificate (also saved to data/verified/).
    """
    fpath    = Path(instance_path)
    instance = load_instance(str(fpath))

    if verbose:
        print(f"\nVerifying: {fpath.name}  "
              f"[{instance.label}, {instance.n_qubits}q, "
              f"contention={instance.contention_ratio}, seed={instance.seed}]")

    do_enumerate = instance.n_items in ENUMERATE_SIZES

    # ── Step 1: Spectral gap ──────────────────────────────────────────────
    gap, gap_ok = check_spectral_gap(instance)
    if verbose:
        status_str = "✓" if gap_ok else "✗"
        print(f"  Step 1 — spectral gap: {gap:.4f}  "
              f"[{SPECTRAL_GAP_MIN}, {SPECTRAL_GAP_MAX}]  {status_str}")

    # ── Step 2: Enumeration (XS/S only) ──────────────────────────────────
    if do_enumerate:
        enum_result = enumerate_feasible(instance)
        n_near_opt  = enum_result["n_near_optimal"]
        enum_pass   = enum_result["pass"]
        n_feasible  = enum_result["n_feasible"]
        if verbose:
            status_str = "✓" if enum_pass else "✗"
            print(f"  Step 2 — enumeration: n_near_optimal={n_near_opt}  "
                  f"[{N_NEAR_OPTIMAL_MIN}, {N_NEAR_OPTIMAL_MAX}]  {status_str}")
    else:
        n_near_opt  = None    # null per Decision 1 (Option A)
        enum_pass   = None    # null — not applicable
        n_feasible  = None
        if verbose:
            print(f"  Step 2 — enumeration: skipped (n_items={instance.n_items} > 5)")

    # ── Step 3: MILP certification ────────────────────────────────────────
    milp_opt, milp_status, milp_rt = certify_milp(instance)
    milp_pass = (milp_status == "Optimal")
    if verbose:
        status_str = "✓" if milp_pass else "✗"
        print(f"  Step 3 — MILP: {milp_status}  optimal={milp_opt:.4f}  "
              f"{milp_rt:.3f}s  {status_str}")

    # ── Overall pass ──────────────────────────────────────────────────────
    # n_near_opt check only applies when enumeration was done
    near_ok_for_overall = (enum_pass if do_enumerate else True)
    overall_pass = gap_ok and near_ok_for_overall and milp_pass

    if verbose:
        result_str = "PASS ✓" if overall_pass else "FAIL ✗"
        print(f"  Overall: {result_str}")

    # ── Build certificate ─────────────────────────────────────────────────
    cert = {
        "instance_file":       fpath.name,
        "n_items":             instance.n_items,
        "n_bins":              instance.n_bins,
        "n_vars":              instance.n_vars,
        "n_qubits":            instance.n_qubits,
        "label":               instance.label,
        "contention_ratio":    instance.contention_ratio,
        "seed":                instance.seed,
        # Step 1
        "spectral_gap":        round(gap, 6),
        "spectral_gap_range":  [SPECTRAL_GAP_MIN, SPECTRAL_GAP_MAX],
        "spectral_gap_pass":   gap_ok,
        # Step 2
        "enumeration_skipped": not do_enumerate,
        "n_feasible":          n_feasible,
        "n_near_optimal":      n_near_opt,
        "n_near_optimal_range": [N_NEAR_OPTIMAL_MIN, N_NEAR_OPTIMAL_MAX],
        "n_near_optimal_pass": enum_pass,
        # Step 3
        "milp_optimal":        round(milp_opt, 6) if milp_opt is not None else None,
        "milp_status":         milp_status,
        "milp_runtime_s":      round(milp_rt, 4),
        "milp_pass":           milp_pass,
        # Summary
        "overall_pass":        overall_pass,
        "fallback_seed_used":  None,
        "verified_at":         datetime.now(timezone.utc).isoformat(),
    }

    # ── Save certificate ──────────────────────────────────────────────────
    _save_certificate(cert, fpath.name)
    return cert


def _save_certificate(cert: dict, instance_fname: str) -> str:
    """Save certificate JSON to data/verified/. Returns path."""
    VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    cert_path = VERIFIED_DIR / instance_fname
    with open(cert_path, "w") as f:
        json.dump(cert, f, indent=2)
    return str(cert_path)


def load_certificate(instance_fname: str) -> Optional[dict]:
    """Load certificate for a given instance filename. Returns None if missing."""
    cert_path = VERIFIED_DIR / instance_fname
    if not cert_path.exists():
        return None
    with open(cert_path) as f:
        return json.load(f)


# ── Fallback regeneration ─────────────────────────────────────────────────────

def verify_with_fallback(
    instance_path: str,
    verbose: bool = False,
) -> dict:
    """
    Verify instance. If it fails, regenerate with seed+100 up to 5 times.

    The first passing instance replaces the original file.
    The certificate records the fallback_seed_used.

    Returns the final certificate (passing or failing after all retries).
    """
    cert = verify_instance(instance_path, verbose=verbose)

    if cert["overall_pass"]:
        return cert

    # Failed — try fallback seeds
    fpath        = Path(instance_path)
    original_seed = cert["seed"]
    n_items       = cert["n_items"]
    n_bins        = cert["n_bins"]
    contention    = cert["contention_ratio"]

    for attempt in range(1, MAX_FALLBACK_TRIES + 1):
        fallback_seed = original_seed + attempt * FALLBACK_SEED_STEP

        if verbose:
            print(f"  → Fallback attempt {attempt}/{MAX_FALLBACK_TRIES}  "
                  f"seed={fallback_seed}")

        # Generate new instance with fallback seed, save over original file
        new_inst = generate_cap_instance(n_items, n_bins, contention, fallback_seed)
        save_instance(new_inst, str(fpath.parent))

        # Re-verify the new instance
        cert = verify_instance(str(fpath), verbose=verbose)

        if cert["overall_pass"]:
            # Record the fallback seed used and re-save certificate
            cert["fallback_seed_used"] = fallback_seed
            _save_certificate(cert, fpath.name)
            if verbose:
                print(f"  → Passed with fallback seed {fallback_seed}")
            return cert

    # All fallbacks exhausted
    if verbose:
        print(f"  ✗ All {MAX_FALLBACK_TRIES} fallback attempts failed. Logging failure.")
    return cert


# ── Batch verification ────────────────────────────────────────────────────────

def verify_all(
    instances_dir: str = str(INSTANCES_DIR),
    verbose:       bool = True,
    use_fallback:  bool = True,
) -> list[dict]:
    """
    Verify all instance JSON files in instances_dir.

    Parameters
    ----------
    instances_dir : str
    verbose : bool
    use_fallback : bool
        If True, regenerate and re-verify failed instances automatically.

    Returns
    -------
    list[dict] — all certificates.
    """
    idir  = Path(instances_dir)
    files = sorted(idir.glob("cap_*.json"))

    if not files:
        print(f"No instance files found in {instances_dir}")
        print("Run: python data/generate_cap_instance.py --all")
        return []

    print(f"Verifying {len(files)} instances...")
    certs = []
    passed = 0
    failed = 0

    for fpath in files:
        if use_fallback:
            cert = verify_with_fallback(str(fpath), verbose=verbose)
        else:
            cert = verify_instance(str(fpath), verbose=verbose)

        certs.append(cert)
        if cert["overall_pass"]:
            passed += 1
        else:
            failed += 1

    print(f"\n{'='*50}")
    print(f"Verification complete: {passed} passed, {failed} failed")
    print(f"Certificates saved to: {VERIFIED_DIR}/")

    if failed > 0:
        print(f"\nFailed instances:")
        for c in certs:
            if not c["overall_pass"]:
                print(f"  {c['instance_file']}  "
                      f"gap_ok={c['spectral_gap_pass']}  "
                      f"milp_ok={c['milp_pass']}  "
                      f"near_ok={c['n_near_optimal_pass']}")

    return certs


def regenerate_failed(
    instances_dir: str = str(INSTANCES_DIR),
    verbose:       bool = True,
) -> list[dict]:
    """
    Find all failed certificates and re-run verify_with_fallback on them.
    """
    cert_files = sorted(VERIFIED_DIR.glob("cap_*.json"))
    failed_certs = []
    for cf in cert_files:
        with open(cf) as f:
            cert = json.load(f)
        if not cert["overall_pass"]:
            failed_certs.append(cert)

    if not failed_certs:
        print("No failed certificates found. All instances passed.")
        return []

    print(f"Regenerating {len(failed_certs)} failed instances...")
    results = []
    for cert in failed_certs:
        inst_path = Path(instances_dir) / cert["instance_file"]
        if not inst_path.exists():
            print(f"  WARNING: {inst_path} not found, skipping.")
            continue
        new_cert = verify_with_fallback(str(inst_path), verbose=verbose)
        results.append(new_cert)

    passed = sum(1 for c in results if c["overall_pass"])
    print(f"\nRegeneration complete: {passed}/{len(results)} now passing.")
    return results


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(instances_dir: str = str(INSTANCES_DIR)) -> None:
    """Print a table summarising all certificates."""
    cert_files = sorted(VERIFIED_DIR.glob("cap_*.json"))

    if not cert_files:
        print("No certificates found. Run --all first.")
        return

    rows = []
    for cf in cert_files:
        with open(cf) as f:
            c = json.load(f)
        rows.append(c)

    # Group by label
    from collections import defaultdict
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)

    print(f"\n{'Label':<6} {'Qubits':<8} {'Total':<7} "
          f"{'Pass':<6} {'Fail':<6} "
          f"{'Avg Gap':<10} {'Avg MILP':<12}")
    print("-" * 60)

    for label in ["XS", "S", "M", "L"]:
        group = by_label.get(label, [])
        if not group:
            continue
        total  = len(group)
        passed = sum(1 for c in group if c["overall_pass"])
        failed = total - passed
        avg_gap  = np.mean([c["spectral_gap"] for c in group if c["spectral_gap"] is not None])
        avg_milp = np.mean([c["milp_optimal"] for c in group if c["milp_optimal"] is not None])
        qubits   = group[0]["n_qubits"]
        print(f"{label:<6} {qubits:<8} {total:<7} {passed:<6} {failed:<6} "
              f"{avg_gap:<10.4f} {avg_milp:<12.2f}")

    print(f"\nTotal: {len(rows)} certificates in {VERIFIED_DIR}/")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify CAP instances for the CAP-QAOA study."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all",       action="store_true",
                       help="Verify all instances in data/instances/")
    group.add_argument("--instance",  type=str,
                       help="Verify a single instance file")
    group.add_argument("--summary",   action="store_true",
                       help="Print summary table of all certificates")
    group.add_argument("--regenerate-failed", action="store_true",
                       help="Regenerate and re-verify only failed instances")
    parser.add_argument("--no-fallback", action="store_true",
                        help="Skip fallback regeneration on failure")
    parser.add_argument("--verbose",  action="store_true", default=True,
                        help="Print per-step details (default: on)")
    parser.add_argument("--quiet",    action="store_true",
                        help="Suppress per-step details")
    args = parser.parse_args()

    verbose = args.verbose and not args.quiet

    if args.all:
        verify_all(
            verbose      = verbose,
            use_fallback = not args.no_fallback,
        )

    elif args.instance:
        if args.no_fallback:
            cert = verify_instance(args.instance, verbose=True)
        else:
            cert = verify_with_fallback(args.instance, verbose=True)
        result = "PASS ✓" if cert["overall_pass"] else "FAIL ✗"
        print(f"\nResult: {result}")

    elif args.summary:
        print_summary()

    elif args.regenerate_failed:
        regenerate_failed(verbose=verbose)
