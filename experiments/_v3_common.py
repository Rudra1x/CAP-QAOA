"""
_v3_common.py — shared settings and reporting for the v3 reruns.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

INSTANCE_PATH = "data/instances/cap_n5_m4_c07_s4.json"   # held-out, rule valid
INSTANCE_NAME = "cap_n5_m4_c07_s4"
FORMULATION   = "squared_rule"
N_RUNS        = 10
N_SHOTS       = 512

METRICS = ["p_optimal", "feasible_frac", "mean_feasible_ar", "approximation_ratio"]


def ceiling(p: int = 1) -> dict | None:
    """Exact best values from the landscape scan, if available."""
    f = ROOT / "results" / f"landscape_summary_{INSTANCE_NAME}_{FORMULATION}.json"
    if not f.exists():
        return None
    s = json.load(open(f))
    return {"baseline": s["baseline"]["p_optimal"],
            "ceiling_p_opt": s["results"].get(f"p{p}_p_optimal", {}).get("p_optimal"),
            "practical_p_opt": s["results"].get(f"p{p}_exp_profit_ar", {}).get("p_optimal")}


def report(df: pd.DataFrame, group: list[str], title: str, p: int = 1) -> None:
    g = df.groupby(group)
    out = pd.DataFrame({
        "runs":       g.size(),
        "P(opt)":     g["p_optimal"].mean(),
        "P(opt) sd":  g["p_optimal"].std(),
        "feasible":   g["feasible_frac"].mean(),
        "E[AR|feas]": g["mean_feasible_ar"].mean(),
        "best AR":    g["approximation_ratio"].mean(),
        "evals":      g["n_iterations"].mean(),
    })
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    print(out.round(4).to_string())
    c = ceiling(p)
    if c:
        print(f"\nReference (exact, p={p}): random P(opt)={c['baseline']:.5f}  "
              f"practical-objective optimum P(opt)={c['practical_p_opt']:.4f}  "
              f"ceiling P(opt)={c['ceiling_p_opt']:.4f}")
