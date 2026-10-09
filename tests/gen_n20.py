import sys
import json
import shutil
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from data.generate_cap_instance import generate_cap_instance

inst     = generate_cap_instance(n_items=20, n_bins=4, contention_ratio=0.7, seed=1)
out_path = _ROOT / "data" / "instances" / "cap_n20_m4_c07_s1.json"

# Force remove whatever Windows has locked at this path
if out_path.exists() or out_path.is_dir():
    shutil.rmtree(str(out_path), ignore_errors=True)
    out_path.unlink(missing_ok=True)

# Write JSON directly — bypass save_instance
with open(str(out_path), "w") as f:
    json.dump(inst.to_dict(), f, indent=2)

print(f"Generated: {inst.n_items}x{inst.n_bins} = {inst.n_items * inst.n_bins}q")
print(f"File size: {out_path.stat().st_size} bytes")
print(f"Is file:   {out_path.is_file()}")