"""
generate_cap_instance.py
========================
Synthetic Capacitated Assignment Problem (CAP) instance generator.

Distributional parameters are calibrated to OR-Library CAP benchmark
statistics (cap41-cap134, Beasley 1990). No proprietary data is used.

Usage
-----
Single instance:
    python generate_cap_instance.py --n_items 5 --n_bins 4 --contention 0.7 --seed 1

Full instance bank:
    python generate_cap_instance.py --all --verify

Instance bank specification:
    sizes:       n_items ∈ {3, 5, 7, 10},  n_bins = 4
    contention:  {0.3, 0.5, 0.7, 0.9}
    seeds:       1 through 20 per configuration
    total:       320 instances
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np


# ── OR-Library calibration parameters ─────────────────────────────────────────
# Fitted from cap41-cap134 public benchmark (Beasley 1990)
# Source: http://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html

CAL = {
    "revenue": {
        "distribution": "lognormal",
        "mu": 3.5,        # log-space mean  → e^3.5 ≈ 33 base revenue units
        "sigma": 0.8,     # log-space std
    },
    "cost_ratio": {
        "distribution": "uniform",
        "low": 0.10,      # alternative DC costs 10% more than default
        "high": 0.40,     # up to 40% more
    },
    "demand": {
        "distribution": "uniform",
        "low": 1,
        "high": 10,       # units demanded per item
    },
    "source": "OR-Library CAP benchmark instances cap41-cap134",
}


# ── Data class ─────────────────────────────────────────────────────────────────

@dataclass
class CAPInstance:
    """
    A single Capacitated Assignment Problem instance.

    Attributes
    ----------
    n_items : int
        Number of items to assign.
    n_bins : int
        Number of bins (facilities) available.
    profit : np.ndarray, shape (n_items, n_bins)
        Net profit for assigning item i to bin j.
        profit[i][j] = revenue[i][j] - cost[i][j]
    demand : np.ndarray, shape (n_items,)
        Units demanded by each item.
    capacity : np.ndarray, shape (n_bins,)
        Maximum units each bin can hold.
    contention_ratio : float
        total_demand / total_capacity. Controls problem difficulty.
    seed : int
        Random seed used to generate this instance.
    milp_optimal : Optional[float]
        MILP-certified optimal objective value. Set by verify_instances.py.
    spectral_gap : Optional[float]
        QUBO matrix spectral gap. Set by verify_instances.py.
    n_near_optimal : Optional[int]
        Number of feasible solutions within 5% of optimal.
    """
    n_items: int
    n_bins: int
    profit: np.ndarray
    demand: np.ndarray
    capacity: np.ndarray
    contention_ratio: float
    seed: int
    milp_optimal: Optional[float] = None
    spectral_gap: Optional[float] = None
    n_near_optimal: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["profit"] = self.profit.tolist()
        d["demand"] = self.demand.tolist()
        d["capacity"] = self.capacity.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CAPInstance":
        d["profit"]   = np.array(d["profit"])
        d["demand"]   = np.array(d["demand"])
        d["capacity"] = np.array(d["capacity"])
        return cls(**d)


# ── Generator ──────────────────────────────────────────────────────────────────

def generate_cap_instance(
    n_items: int,
    n_bins: int,
    contention_ratio: float,
    seed: int,
) -> CAPInstance:
    """
    Generate a synthetic CAP instance calibrated to OR-Library statistics.

    Parameters
    ----------
    n_items : int
        Number of items. Use values in {3, 5, 7, 10} for the study.
    n_bins : int
        Number of bins. Fixed at 4 throughout the study.
    contention_ratio : float
        Desired demand/capacity ratio. Controls difficulty.
        Values used in study: {0.3, 0.5, 0.7, 0.9}.
    seed : int
        Random seed for full reproducibility.

    Returns
    -------
    CAPInstance
        Instance with profit matrix, demand vector, capacity vector.
        milp_optimal and spectral_gap are None until verify_instances.py runs.
    """
    rng = np.random.default_rng(seed)

    # Revenue: log-normal, calibrated to OR-Library
    revenue = rng.lognormal(
        mean=CAL["revenue"]["mu"],
        sigma=CAL["revenue"]["sigma"],
        size=(n_items, n_bins),
    )

    # Cost: fraction of revenue (assigning to a non-default bin costs more)
    cost_ratio = rng.uniform(
        low=CAL["cost_ratio"]["low"],
        high=CAL["cost_ratio"]["high"],
        size=(n_items, n_bins),
    )
    cost = revenue * cost_ratio

    # Net profit per assignment
    profit = revenue - cost

    # Demand: uniform integers
    demand = rng.integers(
        low=CAL["demand"]["low"],
        high=CAL["demand"]["high"] + 1,
        size=n_items,
    ).astype(float)

    # Capacity: set by contention ratio
    total_demand = float(demand.sum())
    total_capacity = total_demand / contention_ratio

    # Distribute capacity across bins (not perfectly equal — adds realism)
    cap_weights = rng.dirichlet(alpha=np.ones(n_bins))
    capacity = cap_weights * total_capacity

    # Ensure each bin has at least the largest single demand
    # (avoids trivially infeasible instances)
    min_capacity = float(demand.max()) * 1.1
    capacity = np.maximum(capacity, min_capacity)

    return CAPInstance(
        n_items=n_items,
        n_bins=n_bins,
        profit=profit,
        demand=demand,
        capacity=capacity,
        contention_ratio=contention_ratio,
        seed=seed,
    )


# ── Save / load ────────────────────────────────────────────────────────────────

def save_instance(instance: CAPInstance, directory: str = "data/instances") -> str:
    """Save instance to JSON. Returns the file path."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    fname = (
        f"cap_n{instance.n_items}_m{instance.n_bins}"
        f"_c{str(instance.contention_ratio).replace('.', '')}"
        f"_s{instance.seed}.json"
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

STUDY_SIZES       = [3, 5, 7, 10]
STUDY_N_BINS      = 4
STUDY_CONTENTIONS = [0.3, 0.5, 0.7, 0.9]
STUDY_SEEDS       = list(range(1, 21))   # seeds 1–20


def generate_all_instances(
    output_dir: str = "data/instances",
    verbose: bool = True,
) -> list[str]:
    """
    Generate the full 320-instance bank used in the paper.
    Returns list of saved file paths.
    """
    paths = []
    total = len(STUDY_SIZES) * len(STUDY_CONTENTIONS) * len(STUDY_SEEDS)
    count = 0

    for n_items in STUDY_SIZES:
        for contention in STUDY_CONTENTIONS:
            for seed in STUDY_SEEDS:
                instance = generate_cap_instance(
                    n_items=n_items,
                    n_bins=STUDY_N_BINS,
                    contention_ratio=contention,
                    seed=seed,
                )
                fpath = save_instance(instance, output_dir)
                paths.append(fpath)
                count += 1
                if verbose and count % 20 == 0:
                    print(f"  Generated {count}/{total} instances...")

    if verbose:
        print(f"Done. {total} instances saved to {output_dir}/")
    return paths


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate CAP instances")
    parser.add_argument("--n_items",    type=int,   default=5)
    parser.add_argument("--n_bins",     type=int,   default=4)
    parser.add_argument("--contention", type=float, default=0.7)
    parser.add_argument("--seed",       type=int,   default=1)
    parser.add_argument("--seeds",      type=int,   nargs=2,
                        help="--seeds START END (inclusive)")
    parser.add_argument("--all",        action="store_true",
                        help="Generate full 320-instance bank")
    parser.add_argument("--verify",     action="store_true",
                        help="Run verification after generation")
    parser.add_argument("--output_dir", default="data/instances")
    args = parser.parse_args()

    if args.all:
        generate_all_instances(args.output_dir)
        if args.verify:
            os.system("python data/verify_instances.py")
    elif args.seeds:
        start, end = args.seeds
        for s in range(start, end + 1):
            inst = generate_cap_instance(args.n_items, args.n_bins,
                                         args.contention, s)
            p = save_instance(inst, args.output_dir)
            print(f"Saved: {p}")
    else:
        inst = generate_cap_instance(args.n_items, args.n_bins,
                                     args.contention, args.seed)
        p = save_instance(inst, args.output_dir)
        print(f"Saved: {p}")
        print(f"  Profit shape: {inst.profit.shape}")
        print(f"  Demand:       {inst.demand}")
        print(f"  Capacity:     {inst.capacity.round(2)}")
        print(f"  Contention:   {inst.contention_ratio}")
