import pandas as pd
from pathlib import Path

# Load best run from Exp 1 iqm_noise SPSA
results_dir = Path("results/exp1_optimizer_comparison/iqm_noise")
csvs = list(results_dir.glob("*SPSA*.csv"))

if not csvs:
    print("No SPSA results found.")
else:
    df   = pd.read_csv(csvs[0])
    best = df.loc[df["approximation_ratio"].idxmax()]
    print(f"CSV: {csvs[0].name}")
    print(f"Best run seed:  {best['run_id']}")
    print(f"Best AR:        {best['approximation_ratio']}")
    print(f"Iterations:     {best['n_iterations']}")
    print(f"Objective:      {best['objective']}")
    print(f"MILP optimal:   {best['milp_optimal']}")

# Check for saved .npy parameter files
print("\nSearching for saved .npy parameter files...")
npy_files = list(Path("results").rglob("*.npy"))
if npy_files:
    for f in npy_files:
        print(f"  {f}")
else:
    print("  None found — save_params was not set to True in any run.")