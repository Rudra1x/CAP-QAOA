import pandas as pd
from scipy.stats import spearmanr

d = pd.read_csv("results/gap_vs_qaoa.csv")
d = d[d["valid"]]
d["n_items"] = d["instance"].str.extract(r"_n(\d+)_").astype(int)

checks = {
    "one point per instance (per-instance weight)": d[d["formulation"] == "squared_oracle"],
    "n=5 only, both weights": d[d["n_items"] == 5],
    "n=5 only, per-instance weight": d[(d["n_items"] == 5) & (d["formulation"] == "squared_oracle")],
}
for label, sub in checks.items():
    print(f"\n{label}")
    print(f"{'objective':<15} {'p':>2} {'n':>3} {'rho':>7} {'p-value':>9}")
    for (obj, p), g in sub.groupby(["objective", "p"]):
        rho, pv = spearmanr(g["norm_gap"], g["enrichment"])
        print(f"{obj:<15} {p:>2} {len(g):>3} {rho:>7.3f} {pv:>9.3g}")