import json
from pathlib import Path

out = Path(__file__).resolve().parent.parent / "results" / "n20_noise_model_summary.json"
json.dump({
    "instance": "cap_n20_m4_c07_s1", "n_qubits": 80, "backend": "iqm_noise",
    "method": "fixed params (MILP warm-start), MPS, no coupling map",
    "n_shots": 256, "n_repeats": 5,
    "ar_per_repeat": [0.7379, 0.6682, 0.7038, 0.7599, 0.6341],
    "mean_ar": 0.7008, "std_ar": 0.0456,
    "mean_n_repaired": 247.4, "feasible_pct": 3.4,
    "milp_optimal": 1031.8999,
}, open(out, "w"), indent=2)
print(f"Saved: {out}")