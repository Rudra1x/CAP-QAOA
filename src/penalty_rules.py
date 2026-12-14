"""
penalty_rules.py
================
Capacity-penalty weights for the CAP QUBO, all expressed through
src.qubo_unbalanced.build_qubo_unbalanced:

    penalty per bin j = -lam1 * h_j + lam2 * h_j^2,   h_j = C_j - sum_i d_i x_ij

    squared_*     lam1 = 0         (pure squared form, small weight)
    unbalanced_*  lam1, lam2 > 0   (Montanez-Barrera et al. 2024)

Weight sources
--------------
    *_rule    scale-based, no knowledge of the optimum:
                  lam1 = kappa1 * mean(p) / mean(d)
                  lam2 = kappa2 * mean(p) / mean(d)^2
              kappa fitted on training instances only.
    *_oracle  tuned per instance against the MILP optimum. Upper bound
              (ceiling) only — not a usable method.

Weights are read from results/penalty_weights.json, produced by
tests/tune_penalties.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FORMULATIONS = ["squared_rule", "unbalanced_rule", "squared_oracle", "unbalanced_oracle"]


def scales(instance) -> tuple[float, float]:
    """(s_lin, s_quad): profit per unit demand and per unit demand squared."""
    p = float(np.mean(np.asarray(instance.profit, dtype=float)))
    d = float(np.mean(np.asarray(instance.demand, dtype=float)))
    return p / d, p / d ** 2


def rule_weights(instance, kappa1: float, kappa2: float) -> tuple[float, float]:
    s_lin, s_quad = scales(instance)
    return kappa1 * s_lin, kappa2 * s_quad


def resolve_weights(instance, formulation: str, instance_name: str,
                    weights_path: str | Path) -> tuple[float, float]:
    """Return (lam1, lam2) for a formulation on a given instance."""
    pw = json.load(open(weights_path))
    if formulation == "squared_rule":
        return rule_weights(instance, 0.0, pw["rule"]["squared"]["kappa2"])
    if formulation == "unbalanced_rule":
        r = pw["rule"]["unbalanced"]
        return rule_weights(instance, r["kappa1"], r["kappa2"])
    if formulation in ("squared_oracle", "unbalanced_oracle"):
        base = formulation.split("_")[0]
        o = pw["oracle"][base].get(instance_name)
        if o is None:
            raise KeyError(f"No oracle weights for {instance_name}; "
                           "add it to tune_penalties.py and rerun.")
        return o["lam1"], o["lam2"]
    raise ValueError(f"Unknown formulation: {formulation}")
