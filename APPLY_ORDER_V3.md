# v3 solver + reruns — run from D:\Rudraksh\CAP-QAOA

## 1. Install
    Copy-Item "$HOME\Downloads\solver_v3.zip" .
    Copy-Item src\qaoa_solver.py src\qaoa_solver_v2_backup.py
    Expand-Archive -Force solver_v3.zip .

Replaces: src/qaoa_solver.py, src/experiment_runner.py
Adds:     tests/test_solver_v3.py, experiments/_v3_common.py,
          experiments/exp1_optimizer_v3.py, exp2_warmstart_v3.py,
          exp3_cvar_v3.py, exp7_depth_v3.py

## 2. Test (paste output before step 3)
    python -m pytest tests\test_solver_v3.py -v
    python -m pytest tests\ -v

## 3. Make sure no old result folders remain (Exp5 reuses its old names)
    dir results -Directory
  Any exp*/ablation* folder from v1/v2 should be moved:
    Get-ChildItem results -Directory | Where-Object { $_.Name -match '^(exp|ablation)' -and $_.Name -notmatch '_v3$' } | Move-Item -Destination results\_archive_v1
    if (Test-Path results\index.json) { Move-Item results\index.json results\_archive_v1\index_v2.json }

## 4. Reruns (statevector parts are fast; noise model is the long part)
    python experiments\exp1_optimizer_v3.py --all          # ~3-4 h
    python experiments\exp2_warmstart_v3.py --all          # ~45 min
    python experiments\exp3_cvar_v3.py                     # ~2-3 h
    python experiments\exp7_depth_v3.py --backend statevector
    python experiments\exp7_depth_v3.py --backend iqm_noise   # p=2 may be slow
    python experiments\exp5_problem_scaling.py --backend statevector
    python experiments\exp5_problem_scaling.py --backend iqm_noise   # ~3 h
