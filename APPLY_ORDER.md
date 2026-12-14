# W-state + capacity fix — apply and run order

Run every command from D:\Rudraksh\CAP-QAOA

## 1. Unzip over the repo (overwrites the listed files)
    Expand-Archive -Force wstate_fix.zip .

Files in this bundle:
    src/cap_circuit.py                 NEW  W-state + full feasibility + shot metrics
    src/experiment_runner.py           REPLACED  adds P(optimal), mean feasible AR
    tools/apply_w_state_fix.py         NEW  patches src/qaoa_solver.py
    experiments/exp6_hardware.py       REPLACED  W-state + full feasibility (v2)
    experiments/exp6_hybrid_spsa.py    REPLACED  W-state + real MILP warm-start (v2)
    tests/test_cap_circuit.py          NEW
    tests/extract_best_params.py       REPLACED
    tests/validate_params.py           REPLACED
    tests/run_n20_classical_sim.py     REPLACED
    tests/recheck_capacity.py          NEW

## 2. Patch qaoa_solver.py
    python tools/apply_w_state_fix.py

## 3. Verify (all must pass)
    python -m pytest tests/test_cap_circuit.py -v
    python -m pytest tests/ -v

## 4. Recheck saved v1 hardware jobs (no QPU time)
    python tests/recheck_capacity.py

## 5. Archive v1 results so new runs never mix with them
    New-Item -ItemType Directory -Force results\_archive_v1 | Out-Null
    Get-ChildItem results -Directory | Where-Object { $_.Name -notin @('figures','_archive_v1') } | Move-Item -Destination results\_archive_v1
    Get-ChildItem results -File | Move-Item -Destination results\_archive_v1
    New-Item -ItemType Directory -Force results\_archive_v1\figures | Out-Null
    Get-ChildItem results\figures -Filter *.pdf | Move-Item -Destination results\_archive_v1\figures

## 6. Smoke test, then reruns (simulation)
    python tests/extract_best_params.py
    python tests/validate_params.py
    python experiments/exp1_optimizer_comparison.py --all
    python experiments/exp2_warmstart_comparison.py --all
    python experiments/exp3_cvar_alpha_sweep.py
    python experiments/exp5_problem_scaling.py --backend statevector
    python experiments/exp5_problem_scaling.py --backend iqm_noise
    python experiments/ablation1_no_cvar.py --all
    python experiments/ablation2_no_xy_mixer.py --backend statevector
    python experiments/exp7_circuit_depth.py --backend statevector
    python tests/run_n20_classical_sim.py

## 7. Hardware (next month's credits)
    python experiments/exp6_hardware.py --all
    python experiments/exp6_hybrid_spsa.py --all
