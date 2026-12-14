# Unbalanced penalization test — run from D:\Rudraksh\CAP-QAOA

1. Unzip (adds 3 files, replaces tests/landscape_scan.py):
       Expand-Archive -Force unbalanced_fix.zip .

2. Unit tests (must pass):
       python -m pytest tests/test_qubo_unbalanced.py -v

3. Tune lam1, lam2 by exact enumeration (~5-15 min):
       python tests/tune_unbalanced.py

4. Landscape scan with the new formulation (~30-45 min):
       python tests/landscape_scan.py --formulation unbalanced

The earlier squared-penalty scan files are kept. New outputs are tagged
_unbalanced. To regenerate the squared run with tagged names:
       python tests/landscape_scan.py --formulation squared
