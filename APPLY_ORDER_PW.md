# Penalty-weight study — run from D:\Rudraksh\CAP-QAOA

1. Copy and unzip:
       Copy-Item "$HOME\Downloads\penalty_weights.zip" .
       Expand-Archive -Force penalty_weights.zip .

2. Tune weights (oracle + rules fitted on train, tested on held-out) ~1-3 min:
       python tests\tune_penalties.py

   CHECKPOINT: paste this output before running step 3.

3. Landscape scans on the headline instance (~25 min each):
       python tests\landscape_scan.py --formulation squared_rule
       python tests\landscape_scan.py --formulation unbalanced_rule
       python tests\landscape_scan.py --formulation unbalanced_oracle

4. One comparison table across all scans:
       python tests\compare_scans.py
