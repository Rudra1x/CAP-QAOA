"""
experiment_runner.py
====================
Orchestrates QAOA experiments with structured result storage.

Storage layout (results/{exp_name}/{backend}/):
    {stem}.csv          one row per run
    {stem}_meta.json    full config + summary stats
    {stem}_iters.csv    one row per optimizer evaluation

Per-run metrics (v2)
--------------------
Best-of-samples AR saturates at 1.0 once the shot count approaches the
size of the feasible space, so each run also records metrics computed on
the FINAL circuit's shots, using both CAP constraints:
    p_optimal         fraction of shots that are the optimal assignment
    feasible_frac     fraction of shots satisfying one-hot + capacity
    mean_feasible_ar  mean profit / optimum over feasible shots

Public API:
    run_experiment(...)       -> pd.DataFrame
    run_experiment_grid(...)  -> pd.DataFrame
    load_experiment(...)      -> pd.DataFrame
    load_index(...)           -> list[dict]
    load_meta(...)            -> dict
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.qaoa_solver  import solve_qaoa
from src.milp_solver  import solve_milp
from src.metrics      import approximation_ratio, aggregate_runs
from src.cap_circuit  import shot_metrics

RESULTS_ROOT = str(_ROOT / "results")


# ══════════════════════════════════════════════════════════════════════
# Instance helpers
# ══════════════════════════════════════════════════════════════════════

def _instance_fields(instance) -> dict:
    if hasattr(instance, "n_items"):
        return {
            "n_items":   instance.n_items,
            "n_bins":    instance.n_bins,
            "c_ratio":   instance.contention_ratio,
            "inst_seed": instance.seed,
            "label":     getattr(instance, "label", f"n{instance.n_items}"),
            "n_qubits":  instance.n_items * instance.n_bins,
        }
    return {
        "n_items":   instance["n_items"],
        "n_bins":    instance["n_bins"],
        "c_ratio":   instance["contention_ratio"],
        "inst_seed": instance["seed"],
        "label":     instance.get("label", f"n{instance['n_items']}"),
        "n_qubits":  instance["n_items"] * instance["n_bins"],
    }


def _final_shot_metrics(result: dict, instance, n_items, n_bins, milp_opt) -> dict:
    dist = result.get("shot_distribution") or []
    if not dist:
        return {}
    counts = Counter(bs for bs, *_ in dist)
    return shot_metrics(dict(counts), instance, n_items, n_bins, milp_opt)


# ══════════════════════════════════════════════════════════════════════
# Main runner
# ══════════════════════════════════════════════════════════════════════

def run_experiment(
    experiment_name: str,
    config:          dict,
    instance,
    n_runs:          int            = 20,
    results_root:    str            = RESULTS_ROOT,
    verbose:         bool           = True,
    milp_result:     Optional[dict] = None,
    key_variable:    Optional[str]  = None,
    key_value:       Optional[str]  = None,
) -> pd.DataFrame:
    f = _instance_fields(instance)

    if milp_result is None:
        if verbose:
            print("  Computing MILP optimal...")
        milp_result = solve_milp(instance)
        if milp_result["status"] != "Optimal":
            raise RuntimeError(f"MILP returned '{milp_result['status']}'.")
    milp_optimal = milp_result["objective"]

    backend_str = config.get("backend", "unknown")
    out_dir     = _get_output_dir(experiment_name, backend_str, results_root)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M")
    stem        = _make_stem(experiment_name, backend_str,
                             key_value or config.get("optimizer", "run"), timestamp)

    if verbose:
        print(f"\n{experiment_name}")
        print(f"  Instance:    {f['label']}, n={f['n_items']}, m={f['n_bins']}, "
              f"{f['n_qubits']}q, contention={f['c_ratio']}")
        print(f"  MILP optimal:{milp_optimal:.4f}")
        print(f"  Config:      {_config_summary(config)}")
        print(f"  Runs:        {n_runs}")
        print(f"  Output:      {out_dir}/{stem}.*")

    all_results, all_iter_rows = [], []

    for run_id in tqdm(range(n_runs), desc=str(key_value or config.get("optimizer", "?")),
                       disable=not verbose):
        result = solve_qaoa(
            instance       = instance,
            backend        = config["backend"],
            optimizer      = config["optimizer"],
            warm_start     = config.get("warm_start",     "milp"),
            cvar_alpha     = config.get("cvar_alpha",     0.1),
            p              = config.get("p",              1),
            n_shots        = config.get("n_shots",        1024),
            seed           = run_id,
            milp_result    = milp_result,
            max_iterations = config.get("max_iterations", 300),
            save_params    = config.get("save_params",    False),
            formulation    = config.get("formulation",    "squared_rule"),
        )
        if result["approximation_ratio"] is None and milp_optimal > 0:
            result["approximation_ratio"] = approximation_ratio(result["objective"],
                                                                milp_optimal)

        row = _flatten_result(result, config, run_id, experiment_name,
                              key_variable, key_value)
        row.update(_final_shot_metrics(result, instance, f["n_items"],
                                       f["n_bins"], milp_optimal))
        all_results.append(row)

        for entry in result.get("iteration_log", []):
            all_iter_rows.append({
                "run_id": run_id, "experiment_name": experiment_name,
                "key_variable": key_variable, "key_value": key_value,
                **entry,
                **{k: config.get(k) for k in
                   ["backend", "optimizer", "warm_start", "cvar_alpha", "p"]},
            })

        pd.DataFrame(all_results).to_csv(out_dir / f"{stem}.csv", index=False)
        if all_iter_rows:
            pd.DataFrame(all_iter_rows).to_csv(out_dir / f"{stem}_iters.csv", index=False)

    df  = pd.DataFrame(all_results)
    agg = aggregate_runs([
        {"approximation_ratio": r["approximation_ratio"], "n_repaired": r["n_repaired"],
         "n_iterations": r["n_iterations"], "runtime_s": r["runtime_s"],
         "objective": r["objective"]}
        for r in all_results
    ])
    for col in ("p_optimal", "feasible_frac", "mean_feasible_ar"):
        if col in df:
            agg[f"mean_{col}"] = float(df[col].mean())
            agg[f"std_{col}"]  = float(df[col].std())

    if verbose:
        print(f"\n  Results:")
        print(f"    best-sample AR:   {agg['mean_ar']:.4f} ± {agg['std_ar']:.4f}")
        if "mean_p_optimal" in agg:
            print(f"    P(optimal):       {agg['mean_p_optimal']:.4f} ± {agg['std_p_optimal']:.4f}")
            print(f"    mean feasible AR: {agg['mean_mean_feasible_ar']:.4f}")
            print(f"    feasible frac:    {agg['mean_feasible_frac']:.4f}")
        print(f"    n_repaired:       {agg['mean_n_repaired']:.1f}")

    meta = {
        "experiment": experiment_name, "backend": backend_str,
        "key_variable": key_variable, "key_value": key_value,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "init_state": "W", "feasibility": "one-hot + capacity",
        "formulation": config.get("formulation", "squared_rule"),
        "config": config,
        "instance": {"n_items": f["n_items"], "n_bins": f["n_bins"],
                     "contention_ratio": f["c_ratio"], "seed": f["inst_seed"],
                     "label": f["label"], "n_qubits": f["n_qubits"]},
        "n_runs": n_runs, "milp_optimal": milp_optimal,
        "files": {"runs": f"{stem}.csv", "iterations": f"{stem}_iters.csv"},
        "summary": agg,
    }
    with open(out_dir / f"{stem}_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    rel = Path(experiment_name) / backend_str / stem
    _append_to_index({
        "experiment": experiment_name, "backend": backend_str,
        "key_variable": key_variable, "key_value": key_value,
        "timestamp": meta["timestamp"], "n_runs": n_runs,
        "mean_ar": round(agg["mean_ar"], 4),
        "mean_p_optimal": round(agg.get("mean_p_optimal", float("nan")), 4),
        "meta_file": str(rel) + "_meta.json",
        "runs_file": str(rel) + ".csv",
        "iters_file": str(rel) + "_iters.csv",
    }, results_root)

    return df


# ══════════════════════════════════════════════════════════════════════
# Grid runner
# ══════════════════════════════════════════════════════════════════════

def run_experiment_grid(
    experiment_name: str,
    base_config:     dict,
    vary_key:        str,
    vary_values:     list,
    instance,
    n_runs:          int  = 20,
    results_root:    str  = RESULTS_ROOT,
    verbose:         bool = True,
) -> pd.DataFrame:
    if verbose:
        print("  Computing MILP optimal (shared across all runs)...")
    milp_result = solve_milp(instance)
    if milp_result["status"] != "Optimal":
        raise RuntimeError(f"MILP returned '{milp_result['status']}'.")
    if verbose:
        print(f"  MILP optimal: {milp_result['objective']:.4f}")

    dfs = []
    for val in vary_values:
        dfs.append(run_experiment(
            experiment_name = experiment_name,
            config          = {**base_config, vary_key: val},
            instance        = instance,
            n_runs          = n_runs,
            results_root    = results_root,
            verbose         = verbose,
            milp_result     = milp_result,
            key_variable    = vary_key,
            key_value       = str(val),
        ))
    return pd.concat(dfs, ignore_index=True)


# ══════════════════════════════════════════════════════════════════════
# Loading utilities
# ══════════════════════════════════════════════════════════════════════

def load_index(results_root: str = RESULTS_ROOT) -> list[dict]:
    p = Path(results_root) / "index.json"
    if not p.exists():
        return []
    with open(p) as fh:
        return json.load(fh)


def load_experiment(exp_name: str, backend: Optional[str] = None,
                    key_value: Optional[str] = None,
                    results_root: str = RESULTS_ROOT) -> pd.DataFrame:
    entries = [e for e in load_index(results_root)
               if e["experiment"] == exp_name
               and (backend   is None or e["backend"]   == backend)
               and (key_value is None or e["key_value"] == key_value)]
    if not entries:
        raise FileNotFoundError(f"No results for {exp_name}/{backend}/{key_value}")
    dfs = [pd.read_csv(Path(results_root) / e["runs_file"]) for e in entries
           if (Path(results_root) / e["runs_file"]).exists()]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def load_meta(exp_name: str, backend: str, key_value: str,
              results_root: str = RESULTS_ROOT) -> dict:
    entries = [e for e in load_index(results_root)
               if e["experiment"] == exp_name and e["backend"] == backend
               and e["key_value"] == key_value]
    if not entries:
        raise FileNotFoundError(f"No index entry for {exp_name}/{backend}/{key_value}")
    with open(Path(results_root) / entries[-1]["meta_file"]) as fh:
        return json.load(fh)


# ══════════════════════════════════════════════════════════════════════
# Private helpers
# ══════════════════════════════════════════════════════════════════════

def _get_output_dir(exp_name: str, backend: str, results_root: str) -> Path:
    out = Path(results_root) / exp_name / backend
    out.mkdir(parents=True, exist_ok=True)
    return out


def _make_stem(exp_name: str, backend: str, key_value: str, timestamp: str) -> str:
    exp_id = exp_name.split("_")[0]
    bk     = backend.replace("_", "").replace("-", "")
    kv     = str(key_value).replace(".", "").replace("-", "")
    return f"{exp_id}_{bk}_{kv}_{timestamp}"


def _append_to_index(entry: dict, results_root: str) -> None:
    p = Path(results_root) / "index.json"
    try:
        with open(p) as fh:
            index = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        index = []
    index.append(entry)
    with open(p, "w") as fh:
        json.dump(index, fh, indent=2)


def _flatten_result(result: dict, config: dict, run_id: int, exp_name: str,
                    key_variable: Optional[str], key_value: Optional[str]) -> dict:
    return {
        "experiment_name":     exp_name,
        "run_id":              run_id,
        "key_variable":        key_variable,
        "key_value":           key_value,
        "approximation_ratio": result.get("approximation_ratio"),
        "objective":           result.get("objective"),
        "milp_optimal":        result.get("milp_optimal"),
        "n_repaired":          result.get("n_repaired"),
        "n_iterations":        result.get("n_iterations"),
        "runtime_s":           result.get("runtime_s"),
        "n_items":             result.get("n_items"),
        "n_bins":              result.get("n_bins"),
        "contention_ratio":    result.get("contention_ratio"),
        "seed":                result.get("seed"),
        "backend":    result.get("backend",    config.get("backend")),
        "optimizer":  result.get("optimizer",  config.get("optimizer")),
        "warm_start": result.get("warm_start", config.get("warm_start")),
        "cvar_alpha": result.get("cvar_alpha", config.get("cvar_alpha")),
        "p":          result.get("p",          config.get("p")),
        "n_shots":    result.get("n_shots",    config.get("n_shots")),
        "formulation": result.get("formulation", config.get("formulation")),
        "lam2":        result.get("lam2"),
        "E_scale":     result.get("E_scale"),
        "n_rzz_per_layer": result.get("n_rzz_per_layer"),
    }


def _config_summary(config: dict) -> str:
    keys = ["backend", "optimizer", "warm_start", "cvar_alpha", "p", "formulation"]
    return "  ".join(f"{k}={config.get(k, '?')}" for k in keys)
