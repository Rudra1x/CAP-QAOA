"""
experiment_runner.py
====================
Orchestrates QAOA experiments with structured result storage.

Storage layout (results/{exp_name}/{backend}/):
    {stem}.csv          ← one row per run
    {stem}_meta.json    ← full config + summary stats (citable in paper)
    {stem}_iters.csv    ← one row per optimizer iteration

Stem convention:
    {exp_id}_{backend}_{key_value}_{YYYYMMDD_HHMM}
    e.g. exp1_iqmnoise_SPSA_20261001_1430

Master index:
    results/index.json  ← one entry per run set; append-only

Public API:
    run_experiment(...)          → pd.DataFrame
    run_experiment_grid(...)     → pd.DataFrame
    load_experiment(...)         → pd.DataFrame
    load_index(...)              → list[dict]
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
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

RESULTS_ROOT = str(_ROOT / "results")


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
    """
    Run n_runs independent QAOA trials for one experiment configuration.

    Parameters
    ----------
    experiment_name : str
        E.g. 'exp1_optimizer_comparison'. Determines subdirectory.
    config : dict
        Solver configuration. Required keys:
            backend, optimizer, warm_start, cvar_alpha, p, n_shots,
            max_iterations.
    instance : CAPInstance or dict
    n_runs : int
        Independent runs. Use 20 for paper results.
    results_root : str
        Root for all results. Default: results/.
    verbose : bool
    milp_result : dict, optional
        Pre-computed MILP. Auto-computed if None.
    key_variable : str, optional
        What is being varied in this call. E.g. 'optimizer'.
        Used in filename and metadata.
    key_value : str, optional
        The value of key_variable. E.g. 'SPSA'.

    Returns
    -------
    pd.DataFrame  — one row per run.
    """
    # ── Instance metadata ─────────────────────────────────────────────
    if hasattr(instance, 'n_items'):
        n_items   = instance.n_items
        n_bins    = instance.n_bins
        c_ratio   = instance.contention_ratio
        inst_seed = instance.seed
        label     = getattr(instance, 'label', f"n{instance.n_items}")
        n_qubits  = instance.n_qubits
    else:
        n_items   = instance['n_items']
        n_bins    = instance['n_bins']
        c_ratio   = instance['contention_ratio']
        inst_seed = instance['seed']
        label     = instance.get('label', f"n{instance['n_items']}")
        n_qubits  = instance.get('n_qubits', instance['n_items'] * instance['n_bins'])

    # ── MILP (once, shared across all runs) ───────────────────────────
    if milp_result is None:
        if verbose:
            print("  Computing MILP optimal...")
        milp_result = solve_milp(instance)
        if milp_result["status"] != "Optimal":
            raise RuntimeError(
                f"MILP returned '{milp_result['status']}'. "
                "Cannot compute ARs without certified optimal."
            )
    milp_optimal = milp_result["objective"]

    # ── Output directory and filename stem ────────────────────────────
    backend_str = config.get("backend", "unknown")
    out_dir     = _get_output_dir(experiment_name, backend_str, results_root)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M")
    stem        = _make_stem(experiment_name, backend_str,
                             key_value or config.get("optimizer", "run"),
                             timestamp)

    if verbose:
        print(f"\n{experiment_name}")
        print(f"  Instance:    {label}, n={n_items}, m={n_bins}, "
              f"{n_qubits}q, contention={c_ratio}")
        print(f"  MILP optimal:{milp_optimal:.4f}")
        print(f"  Config:      {_config_summary(config)}")
        print(f"  Runs:        {n_runs}")
        print(f"  Output:      {out_dir}/{stem}.*")

    # ── Run loop ──────────────────────────────────────────────────────
    all_results   = []
    all_iter_rows = []

    desc = f"{key_value or config.get('optimizer','?')}"
    for run_id in tqdm(range(n_runs), desc=desc, disable=not verbose):
        result = solve_qaoa(
            instance         = instance,
            backend          = config["backend"],
            optimizer        = config["optimizer"],
            warm_start       = config.get("warm_start",     "milp"),
            cvar_alpha       = config.get("cvar_alpha",     0.1),
            p                = config.get("p",              1),
            n_shots          = config.get("n_shots",        1024),
            seed             = run_id,
            milp_result      = milp_result,
            max_iterations   = config.get("max_iterations", 300),
            save_params      = config.get("save_params",    False),
        )

        if result["approximation_ratio"] is None and milp_optimal > 0:
            result["approximation_ratio"] = approximation_ratio(
                result["objective"], milp_optimal
            )

        row = _flatten_result(result, config, run_id, experiment_name,
                              key_variable, key_value)
        all_results.append(row)

        for entry in result.get("iteration_log", []):
            all_iter_rows.append({
                "run_id":          run_id,
                "experiment_name": experiment_name,
                "key_variable":    key_variable,
                "key_value":       key_value,
                **{k: v for k, v in entry.items()},
                **{k: config.get(k) for k in
                   ["backend", "optimizer", "warm_start", "cvar_alpha", "p"]},
            })

        # Incremental save after each run
        pd.DataFrame(all_results).to_csv(
            out_dir / f"{stem}.csv", index=False
        )
        if all_iter_rows:
            pd.DataFrame(all_iter_rows).to_csv(
                out_dir / f"{stem}_iters.csv", index=False
            )

    df = pd.DataFrame(all_results)

    # ── Aggregate + summary ───────────────────────────────────────────
    agg = aggregate_runs([
        {"approximation_ratio": r["approximation_ratio"],
         "n_repaired":          r["n_repaired"],
         "n_iterations":        r["n_iterations"],
         "runtime_s":           r["runtime_s"],
         "objective":           r["objective"]}
        for r in all_results
    ])

    if verbose:
        print(f"\n  Results:")
        print(f"    mean AR:    {agg['mean_ar']:.4f} ± {agg['std_ar']:.4f}")
        print(f"    best AR:    {agg['best_ar']:.4f}")
        print(f"    n_repaired: {agg['mean_n_repaired']:.1f}")
        print(f"    iters:      {agg['mean_iterations']:.0f}")

    # ── Save meta sidecar ─────────────────────────────────────────────
    meta = {
        "experiment":  experiment_name,
        "backend":     backend_str,
        "key_variable": key_variable,
        "key_value":   key_value,
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "config":      config,
        "instance": {
            "n_items":          n_items,
            "n_bins":           n_bins,
            "contention_ratio": c_ratio,
            "seed":             inst_seed,
            "label":            label,
            "n_qubits":         n_qubits,
        },
        "n_runs":      n_runs,
        "milp_optimal": milp_optimal,
        "files": {
            "runs":       f"{stem}.csv",
            "iterations": f"{stem}_iters.csv",
        },
        "summary": agg,
    }
    with open(out_dir / f"{stem}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ── Append to master index ────────────────────────────────────────
    rel_base = Path(experiment_name) / backend_str / stem
    _append_to_index({
        "experiment":   experiment_name,
        "backend":      backend_str,
        "key_variable": key_variable,
        "key_value":    key_value,
        "timestamp":    meta["timestamp"],
        "n_runs":       n_runs,
        "mean_ar":      round(agg["mean_ar"], 4),
        "meta_file":    str(rel_base) + "_meta.json",
        "runs_file":    str(rel_base) + ".csv",
        "iters_file":   str(rel_base) + "_iters.csv",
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
    n_runs:          int   = 20,
    results_root:    str   = RESULTS_ROOT,
    verbose:         bool  = True,
) -> pd.DataFrame:
    """
    Run an experiment across multiple values of one config key.

    Parameters
    ----------
    base_config  : dict — base config; vary_key is overridden per value.
    vary_key     : str  — which config key to sweep, e.g. 'optimizer'.
    vary_values  : list — values to sweep over.

    Returns
    -------
    pd.DataFrame  — all runs concatenated.
    """
    all_dfs = []

    # Compute full MILP result once before the loop so ising_energy
    # is available for warm-start initialization in every optimizer run.
    if verbose:
        print("  Computing MILP optimal (shared across all runs)...")
    from src.milp_solver import solve_milp
    milp_result = solve_milp(instance)
    if milp_result["status"] != "Optimal":
        raise RuntimeError(
            f"MILP returned '{milp_result['status']}'. "
            "Cannot proceed without certified optimal."
        )
    if verbose:
        milp_opt = milp_result["objective"]
        print(f"  MILP optimal: {milp_opt:.4f}")

    for val in vary_values:
        config = {**base_config, vary_key: val}
        df     = run_experiment(
            experiment_name = experiment_name,
            config          = config,
            instance        = instance,
            n_runs          = n_runs,
            results_root    = results_root,
            verbose         = verbose,
            milp_result     = milp_result,
            key_variable    = vary_key,
            key_value       = str(val),
        )

        all_dfs.append(df)

    return pd.concat(all_dfs, ignore_index=True)


# ══════════════════════════════════════════════════════════════════════
# Public loading utilities
# ══════════════════════════════════════════════════════════════════════

def load_experiment(
    exp_name:     str,
    backend:      Optional[str] = None,
    key_value:    Optional[str] = None,
    results_root: str           = RESULTS_ROOT,
) -> pd.DataFrame:
    """
    Load all runs for an experiment from CSV files.

    Parameters
    ----------
    exp_name     : str  — e.g. 'exp1_optimizer_comparison'
    backend      : str  — filter by backend (optional)
    key_value    : str  — filter by key value e.g. 'SPSA' (optional)
    results_root : str

    Returns
    -------
    pd.DataFrame — all matching runs concatenated.
    """
    index   = load_index(results_root)
    entries = [
        e for e in index
        if e["experiment"] == exp_name
        and (backend   is None or e["backend"]   == backend)
        and (key_value is None or e["key_value"] == key_value)
    ]

    if not entries:
        raise FileNotFoundError(
            f"No results found for experiment='{exp_name}' "
            f"backend='{backend}' key_value='{key_value}' "
            f"in {results_root}/index.json"
        )

    dfs = []
    for entry in entries:
        csv_path = Path(results_root) / entry["runs_file"]
        if csv_path.exists():
            dfs.append(pd.read_csv(csv_path))
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def load_index(results_root: str = RESULTS_ROOT) -> list[dict]:
    """Load the master results index."""
    index_path = Path(results_root) / "index.json"
    if not index_path.exists():
        return []
    with open(index_path) as f:
        return json.load(f)


def load_meta(
    exp_name:     str,
    backend:      str,
    key_value:    str,
    results_root: str = RESULTS_ROOT,
) -> dict:
    """Load the metadata sidecar for one specific run set."""
    index   = load_index(results_root)
    entries = [
        e for e in index
        if e["experiment"] == exp_name
        and e["backend"]   == backend
        and e["key_value"] == key_value
    ]
    if not entries:
        raise FileNotFoundError(
            f"No index entry for {exp_name}/{backend}/{key_value}"
        )
    meta_path = Path(results_root) / entries[-1]["meta_file"]
    with open(meta_path) as f:
        return json.load(f)


# ══════════════════════════════════════════════════════════════════════
# Private helpers
# ══════════════════════════════════════════════════════════════════════

def _get_output_dir(
    exp_name:     str,
    backend:      str,
    results_root: str,
) -> Path:
    """Create and return results/{exp_name}/{backend}/."""
    out = Path(results_root) / exp_name / backend
    out.mkdir(parents=True, exist_ok=True)
    return out


def _make_stem(
    exp_name:  str,
    backend:   str,
    key_value: str,
    timestamp: str,
) -> str:
    """
    Build filename stem.
    exp1_optimizer_comparison + iqm_noise + SPSA + 20261001_1430
    → exp1_iqmnoise_SPSA_20261001_1430
    """
    exp_id  = exp_name.split("_")[0]             # 'exp1'
    bk      = backend.replace("_", "").replace("-", "")  # 'iqmnoise'
    kv      = str(key_value).replace(".", "").replace("-", "")
    return f"{exp_id}_{bk}_{kv}_{timestamp}"


def _append_to_index(entry: dict, results_root: str) -> None:
    """Append one entry to results/index.json (thread-safe single process)."""
    index_path = Path(results_root) / "index.json"
    try:
        with open(index_path) as f:
            index = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        index = []
    index.append(entry)
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)


def _flatten_result(
    result:       dict,
    config:       dict,
    run_id:       int,
    exp_name:     str,
    key_variable: Optional[str],
    key_value:    Optional[str],
) -> dict:
    return {
        "experiment_name":   exp_name,
        "run_id":            run_id,
        "key_variable":      key_variable,
        "key_value":         key_value,
        # metrics
        "approximation_ratio": result.get("approximation_ratio"),
        "objective":           result.get("objective"),
        "milp_optimal":        result.get("milp_optimal"),
        "n_repaired":          result.get("n_repaired"),
        "n_iterations":        result.get("n_iterations"),
        "runtime_s":           result.get("runtime_s"),
        # instance
        "n_items":             result.get("n_items"),
        "n_bins":              result.get("n_bins"),
        "contention_ratio":    result.get("contention_ratio"),
        "seed":                result.get("seed"),
        # config
        "backend":    result.get("backend",    config.get("backend")),
        "optimizer":  result.get("optimizer",  config.get("optimizer")),
        "warm_start": result.get("warm_start", config.get("warm_start")),
        "cvar_alpha": result.get("cvar_alpha", config.get("cvar_alpha")),
        "p":          result.get("p",          config.get("p")),
        "n_shots":    result.get("n_shots",    config.get("n_shots")),
    }


def _config_summary(config: dict) -> str:
    keys = ["backend", "optimizer", "warm_start", "cvar_alpha", "p"]
    return "  ".join(f"{k}={config.get(k,'?')}" for k in keys)
