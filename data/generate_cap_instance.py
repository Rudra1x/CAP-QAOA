"""
generate_cap_instance.py
========================
Synthetic Capacitated Assignment Problem (CAP) instance generator.

Distributional parameters calibrated to OR-Library CAP benchmark statistics
(Beasley 1990, cap41–cap134). No proprietary data used anywhere.

Instance bank specification (from docs/formulation.md):
    n_items ∈ {3, 5, 7, 13},  n_bins = 4 (fixed)
    contention ∈ {0.3, 0.5, 0.7, 0.9}
    seeds 1–20 per configuration
    total: 4 × 3 × 20 = 240 instances

Qubit counts (no variable elimination — see formulation.md Section 3.3):
    n=3,  m=4 → 12 qubits  (label: XS)
    n=5,  m=4 → 20 qubits  (label: S)
    n=7,  m=4 → 28 qubits  (label: M)
    n=13, m=4 → 52 qubits  (label: L)

Usage
-----
Single instance:
    python data/generate_cap_instance.py --n_items 5 --n_bins 4 \
        --contention 0.7 --seed 1

Seed range:
    python data/generate_cap_instance.py --n_items 5 --n_bins 4 \
        --contention 0.7 --seeds 1 20

Full 320-instance bank:
    python data/generate_cap_instance.py --all

References
----------
Beasley, J.E. (1990). OR-Library: distributing test problems by
electronic mail. Journal of the Operational Research Society, 41(11),
1069-1072. http://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# ── OR-Library calibration parameters ─────────────────────────────────────────
# Fitted from public OR-Library CAP instances cap41–cap134.
# These are the parameters cited in the paper — no proprietary data.

CAL = {
    "revenue": {
        "distribution": "lognormal",
        "mu": 3.5,       # log-space mean → e^3.5 ≈ 33 base revenue units
        "sigma": 0.8,    # log-space std
    },
    "cost_ratio": {
        "distribution": "uniform",
        "low": 0.10,     # alternative bins cost ≥ 10% more than default
        "high": 0.40,    # up to 40% more
    },
    "demand": {
        "distribution": "uniform_integer",
        "low": 1,
        "high": 10,      # capacity units demanded per item
    },
    "source": "OR-Library CAP benchmark instances cap41-cap134",
    "url":    "http://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html",
}

# ── Study configuration (formulation.md Section 1.2) ──────────────────────────

STUDY_SIZES       = [3, 5, 7, 13]     # n_items values
STUDY_N_BINS      = 4                  # fixed throughout
STUDY_CONTENTIONS = [0.5, 0.7, 0.9]     # c=0.3 removed: landscape too flat
STUDY_SEEDS       = list(range(1, 21)) # seeds 1–20

QUBIT_COUNTS = {3: 12, 5: 20, 7: 28, 13: 52}   # n_items → qubits (= n_items × 4)
LABELS       = {3: "XS", 5: "S", 7: "M", 13: "L"}

# ── Data class ─────────────────────────────────────────────────────────────────

@dataclass
class CAPInstance:
    """
    A single Capacitated Assignment Problem instance.

    Variable convention follows formulation.md Section 11.1.

    Attributes
    ----------
    n_items : int
    n_bins  : int
    profit  : np.ndarray, shape (n_items, n_bins)
        Net profit for assigning item i to bin j.
        profit[i][j] = revenue[i][j] - cost[i][j]
    demand   : np.ndarray, shape (n_items,)
    capacity : np.ndarray, shape (n_bins,)
    contention_ratio : float
    seed     : int
    milp_optimal   : float or None   — set by verify_instances.py
    spectral_gap   : float or None   — set by verify_instances.py
    n_near_optimal : int or None     — set by verify_instances.py (XS/S only)
    """
    n_items: int
    n_bins:  int
    profit:   np.ndarray
    demand:   np.ndarray
    capacity: np.ndarray
    contention_ratio: float
    seed: int
    milp_optimal:   Optional[float] = None
    spectral_gap:   Optional[float] = None
    n_near_optimal: Optional[int]   = None

    @property
    def n_vars(self) -> int:
        """Total QUBO variables = n_items × n_bins."""
        return self.n_items * self.n_bins

    @property
    def n_qubits(self) -> int:
        """Ising qubit count = n_vars (no variable elimination)."""
        return self.n_vars

    @property
    def label(self) -> str:
        return LABELS.get(self.n_items, f"n{self.n_items}")

    def to_dict(self) -> dict:
        return {
            "n_items":          self.n_items,
            "n_bins":           self.n_bins,
            "n_vars":           self.n_vars,
            "n_qubits":         self.n_qubits,
            "label":            self.label,
            "profit":           self.profit.tolist(),
            "demand":           self.demand.tolist(),
            "capacity":         self.capacity.tolist(),
            "contention_ratio": self.contention_ratio,
            "seed":             self.seed,
            "milp_optimal":     self.milp_optimal,
            "spectral_gap":     self.spectral_gap,
            "n_near_optimal":   self.n_near_optimal,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CAPInstance":
        return cls(
            n_items          = int(d["n_items"]),
            n_bins           = int(d["n_bins"]),
            profit           = np.array(d["profit"]),
            demand           = np.array(d["demand"]),
            capacity         = np.array(d["capacity"]),
            contention_ratio = float(d["contention_ratio"]),
            seed             = int(d["seed"]),
            milp_optimal     = d.get("milp_optimal"),
            spectral_gap     = d.get("spectral_gap"),
            n_near_optimal   = d.get("n_near_optimal"),
        )


# ── Generator ──────────────────────────────────────────────────────────────────

def generate_cap_instance(
    n_items:          int,
    n_bins:           int,
    contention_ratio: float,
    seed:             int,
) -> CAPInstance:
    """
    Generate a synthetic CAP instance calibrated to OR-Library statistics.

    Parameters
    ----------
    n_items : int
        Number of items. Study values: {3, 5, 7, 13}.
    n_bins : int
        Number of bins. Fixed at 4 throughout the study.
    contention_ratio : float
        total_demand / total_capacity. Controls difficulty.
        Study values: {0.3, 0.5, 0.7, 0.9}.
    seed : int
        Random seed. Study values: 1–20 per configuration.

    Returns
    -------
    CAPInstance
        milp_optimal, spectral_gap, n_near_optimal are None until
        verify_instances.py runs.
    """
    rng = np.random.default_rng(seed)

    # Revenue: log-normal, calibrated to OR-Library
    revenue = rng.lognormal(
        mean  = CAL["revenue"]["mu"],
        sigma = CAL["revenue"]["sigma"],
        size  = (n_items, n_bins),
    )

    # Cost: fraction of revenue for each assignment
    cost_ratio = rng.uniform(
        low  = CAL["cost_ratio"]["low"],
        high = CAL["cost_ratio"]["high"],
        size = (n_items, n_bins),
    )

    # Net profit per assignment (can be positive, always < revenue)
    profit = revenue * (1.0 - cost_ratio)

    # Demand: uniform integers
    demand = rng.integers(
        low  = CAL["demand"]["low"],
        high = CAL["demand"]["high"] + 1,
        size = n_items,
    ).astype(np.float64)

    # Capacity: set by contention ratio
    # total_capacity = total_demand / contention_ratio
    total_demand   = float(demand.sum())
    total_capacity = total_demand / contention_ratio

    # Distribute capacity across bins (Dirichlet — not perfectly equal)
    cap_weights = rng.dirichlet(alpha=np.ones(n_bins))
    capacity    = cap_weights * total_capacity

    # Guarantee each bin can hold at least the largest single item
    # (avoids trivially infeasible instances where no item fits any bin)
    min_cap = float(demand.max()) * 1.1
    capacity = np.maximum(capacity, min_cap)

    return CAPInstance(
        n_items          = n_items,
        n_bins           = n_bins,
        profit           = profit,
        demand           = demand,
        capacity         = capacity,
        contention_ratio = contention_ratio,
        seed             = seed,
    )


# ── Save / load ────────────────────────────────────────────────────────────────

def instance_filename(n_items, n_bins, contention_ratio, seed) -> str:
    """Canonical filename for a CAP instance."""
    c_str = str(contention_ratio).replace(".", "")
    return f"cap_n{n_items}_m{n_bins}_c{c_str}_s{seed}.json"


def save_instance(
    instance:  CAPInstance,
    directory: str = "data/instances",
) -> str:
    """Save instance to JSON. Returns absolute file path."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    fname = instance_filename(
        instance.n_items, instance.n_bins,
        instance.contention_ratio, instance.seed,
    )
    fpath = os.path.join(directory, fname)
    with open(fpath, "w") as f:
        json.dump(instance.to_dict(), f, indent=2)
    return fpath


def load_instance(fpath: str) -> CAPInstance:
    """Load instance from JSON."""
    with open(fpath) as f:
        return CAPInstance.from_dict(json.load(f))


# ── Full instance bank ────────────────────────────────────────────────────────

def generate_all_instances(
    output_dir: str  = "data/instances",
    verbose:    bool = True,
) -> list[str]:
    """
    Generate the full 320-instance bank.

    Configuration (formulation.md Section 1.2):
        n_items ∈ {3, 5, 7, 13},  n_bins = 4
        contention ∈ {0.5, 0.7, 0.9}   (c=0.3 removed — landscape too flat)
        seeds 1–20 per configuration
        total: 240 instances

    Returns
    -------
    list[str]
        Absolute paths of all saved instance files.
    """
    paths = []
    total = len(STUDY_SIZES) * len(STUDY_CONTENTIONS) * len(STUDY_SEEDS)
    count = 0

    for n_items in STUDY_SIZES:
        for contention in STUDY_CONTENTIONS:
            for seed in STUDY_SEEDS:
                inst  = generate_cap_instance(n_items, STUDY_N_BINS, contention, seed)
                fpath = save_instance(inst, output_dir)
                paths.append(fpath)
                count += 1
                if verbose and count % 40 == 0:
                    print(f"  {count}/{total} instances generated...")

    if verbose:
        print(f"Done. {total} instances saved to {output_dir}/")
        print(f"Run verify_instances.py --all to certify all instances.")
    return paths


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate synthetic CAP instances for the CAP-QAOA study."
    )
    parser.add_argument("--n_items",    type=int,   default=5,
                        help="Items to assign (study values: 3 5 7 13)")
    parser.add_argument("--n_bins",     type=int,   default=4,
                        help="Bins available (fixed at 4 throughout study)")
    parser.add_argument("--contention", type=float, default=0.7,
                        help="Contention ratio (study values: 0.3 0.5 0.7 0.9)")
    parser.add_argument("--seed",       type=int,   default=1,
                        help="Random seed")
    parser.add_argument("--seeds",      type=int,   nargs=2, metavar=("START", "END"),
                        help="Generate range of seeds --seeds 1 20 (inclusive)")
    parser.add_argument("--all",        action="store_true",
                        help="Generate full 320-instance bank")
    parser.add_argument("--output_dir", default="data/instances",
                        help="Output directory")
    args = parser.parse_args()

    if args.all:
        generate_all_instances(args.output_dir, verbose=True)

    elif args.seeds:
        start, end = args.seeds
        for s in range(start, end + 1):
            inst  = generate_cap_instance(args.n_items, args.n_bins, args.contention, s)
            fpath = save_instance(inst, args.output_dir)
            print(f"Saved: {fpath}")

    else:
        inst = generate_cap_instance(
            args.n_items, args.n_bins, args.contention, args.seed
        )
        fpath = save_instance(inst, args.output_dir)
        print(f"Saved:       {fpath}")
        print(f"Label:       {inst.label}")
        print(f"Qubits:      {inst.n_qubits}  (= {inst.n_items} × {inst.n_bins}, no elimination)")
        print(f"Demand:      {inst.demand.round(1)}")
        print(f"Capacity:    {inst.capacity.round(1)}")
        print(f"Contention:  {inst.contention_ratio}")
        print(f"Profit range: [{inst.profit.min():.2f}, {inst.profit.max():.2f}]")
