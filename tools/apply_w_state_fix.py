"""
apply_w_state_fix.py
====================
Patches src/qaoa_solver.py so every item group starts in a W state.

What it does:
  1. Backs up src/qaoa_solver.py -> src/qaoa_solver.py.bak
  2. After every `qc.x(first_q)` line, inserts a call that spreads that
     excitation into a W state over the item's qubit group.
  3. Adds `from src.cap_circuit import spread_w` to the imports.

Safe to run twice: it stops if the file is already patched.

Usage:
    python tools/apply_w_state_fix.py
"""

import shutil
import sys
from pathlib import Path

ROOT   = Path(__file__).resolve().parent.parent
TARGET = ROOT / "src" / "qaoa_solver.py"
ANCHOR = "qc.x(first_q)"
IMPORT = "from src.cap_circuit import spread_w\n"

if not TARGET.exists():
    sys.exit(f"ERROR: {TARGET} not found.")

text = TARGET.read_text(encoding="utf-8")
if "spread_w(" in text:
    print("Already patched — nothing to do.")
    sys.exit(0)

lines   = text.splitlines(keepends=True)
out     = []
n_sites = 0

for line in lines:
    out.append(line)
    if line.strip() == ANCHOR:
        ind = line[: len(line) - len(line.lstrip())]
        out.append(f"{ind}# W state per item group (equal superposition over one-hot states)\n")
        out.append(f"{ind}_grp = layout[i] if layout is not None else "
                   f"[i * n_bins + j for j in range(n_bins)]\n")
        out.append(f"{ind}spread_w(qc, [first_q] + [q for q in _grp if q != first_q])\n")
        n_sites += 1

if n_sites == 0:
    sys.exit(f"ERROR: anchor '{ANCHOR}' not found in {TARGET}. "
             "Upload src/qaoa_solver.py so the patch can be adapted.")

# Insert the import right after `import numpy as np`
for k, line in enumerate(out):
    if line.startswith("import numpy"):
        out.insert(k + 1, IMPORT)
        break
else:
    sys.exit("ERROR: could not find 'import numpy' to place the import. "
             "Upload src/qaoa_solver.py.")

shutil.copy(TARGET, TARGET.with_suffix(".py.bak"))
TARGET.write_text("".join(out), encoding="utf-8")
print(f"Patched {n_sites} initial-state site(s) in {TARGET}")
print(f"Backup saved to {TARGET.with_suffix('.py.bak')}")
