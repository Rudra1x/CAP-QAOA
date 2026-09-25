# CAP-QAOA

**Noise-Robust QAOA for Capacitated Assignment Problems**

> Systematic study of CVaR objective, MILP warm-start, XY constraint-preserving
> mixer, and SPSA optimizer on binary assignment QUBOs under IonQ Forte-1
> hardware-realistic noise and physical hardware.

---

## What This Is

This repository contains the full experimental pipeline for the paper:

> *"Noise-Robust QAOA for Capacitated Assignment Problems: Closing the
> Ideal-to-Hardware Quality Gap via CVaR, MILP Warm-Start, and SPSA"*
> Rudraksh Sharma, Ravi Katukam — AIONOS (2027)

The Capacitated Assignment Problem (CAP) is a binary optimization problem
where items must be assigned to capacity-constrained bins to maximize
net profit. It is a representative benchmark for a broad class of
constrained assignment problems in logistics, scheduling, and resource
allocation.

We study whether the combination of:
- **CVaR** objective (α = 0.1) to suppress noisy measurement outcomes
- **MILP warm-start** to initialize circuit parameters near a good solution
- **XY mixer** to confine quantum evolution to the feasible subspace
- **SPSA** optimizer designed for stochastic noisy objectives

...can recover ideal noiseless simulation quality on physical IonQ Forte-1
hardware. All experiments are fully reproducible using synthetic instances
with certified MILP optima.

---

## Results Summary

| Configuration | Approx. Ratio (Noiseless) | Approx. Ratio (Forte-1 Model) | Approx. Ratio (Hardware) |
|---|---|---|---|
| Standard QAOA + COBYLA | — | — | — |
| + CVaR α=0.1 | — | — | — |
| + MILP warm-start | — | — | — |
| + XY mixer | — | — | — |
| **Full stack (SPSA)** | — | — | — |

> Results will be filled after experiments complete.

---

## Installation

**Requirements:** Python 3.11+, IonQ API key for hardware/noise-model runs.

```bash
git clone https://github.com/your-username/cap-qaoa-study
cd cap-qaoa-study
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your IonQ API key
```

---

## Quick Start

**Step 1 — Generate and verify instances:**
```bash
python data/generate_cap_instance.py --n_items 5 --n_bins 4 \
    --contention 0.7 --seeds 1 20 --verify
```

**Step 2 — Run a single experiment (optimizer comparison, noise model):**
```bash
python experiments/exp1_optimizer_comparison.py \
    --config configs/exp1_default.json \
    --backend forte1_sim \
    --n_runs 20
```

**Step 3 — Reproduce all experiments:**
```bash
python experiments/run_all.py --backend forte1_sim
```

**Step 4 — Generate paper figures:**
```bash
python results/figures/generate_all.py
```

---

## Repository Structure

```
cap-qaoa-study/
│
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── data/
│   ├── generate_cap_instance.py    ← synthetic instance generator
│   ├── verify_instances.py         ← spectral gap + MILP certification
│   ├── calibration_params.json     ← OR-Library fitted distributions
│   ├── instances/                  ← generated instances (gitignored)
│   └── verified/                   ← spectral gap + MILP certificates
│
├── src/
│   ├── qubo_builder.py             ← CAP → QUBO → Ising Hamiltonian
│   ├── milp_solver.py              ← exact solver (PuLP + CBC)
│   ├── qaoa_solver.py              ← CVaR + XY mixer + pluggable optimizer
│   ├── warm_start.py               ← MILP, GW, QSim, random initializations
│   ├── error_mitigation.py         ← ZNE (mitiq) + REM
│   ├── metrics.py                  ← approximation ratio, n_repaired, convergence
│   └── experiment_runner.py        ← orchestrates all experiments
│
├── experiments/
│   ├── run_all.py                  ← runs all experiments in sequence
│   ├── exp1_optimizer_comparison.py
│   ├── exp2_warmstart_comparison.py
│   ├── exp3_cvar_alpha_sweep.py
│   ├── exp4_zne_cvar_interaction.py
│   ├── exp5_problem_scaling.py
│   ├── exp6_real_hardware.py       ← requires IonQ hardware access
│   ├── exp7_circuit_depth.py
│   ├── exp8_parameter_transfer.py
│   ├── ablation1_no_cvar.py
│   └── ablation2_no_xy_mixer.py
│
├── configs/
│   ├── exp1_default.json
│   ├── exp2_default.json
│   └── ...
│
├── results/
│   ├── raw/                        ← CSV outputs (gitignored)
│   ├── figures/                    ← paper figures
│   └── summary/                    ← aggregated tables
│
├── paper/
│   ├── main.tex
│   └── sections/
│
└── tests/
    ├── test_qubo_builder.py
    ├── test_milp_solver.py
    ├── test_qaoa_solver.py
    └── test_metrics.py
```

---

## Experiments

| ID | Name | Key Variable | Runs | Backend |
|----|------|-------------|------|---------|
| Exp 1 | Optimizer comparison | 7 optimizers | 420 | All |
| Exp 2 | Warm-start comparison | 5 init strategies | 200 | Statevec + Forte1 |
| Exp 3 | CVaR alpha sweep | α ∈ {0.05–1.0} | 140 | Forte1 model |
| Exp 4 | ZNE + CVaR interaction | 4 combinations | 80 | Forte1 model |
| Exp 5 | Problem scaling | n ∈ {3, 5, 7, 10} | 160 | All |
| Exp 6 | Real hardware | Full stack | 20 | IonQ Forte-1 HW |
| Exp 7 | Circuit depth | p ∈ {1, 2} | 400 | Statevec + Forte1 |
| Exp 8 | Parameter transfer | 10 target instances | 400 | Forte1 model |
| Abl 1 | No CVaR | α = 1.0 | 40 | Forte1 model |
| Abl 2 | No XY mixer | Standard X mixer | 80 | All |

All experiments are seeded and log every iteration to CSV in `results/raw/`.

---

## Problem Formulation

**Capacitated Assignment Problem (CAP):**

```
maximize  Σ_{i,j}  profit_{ij} × x_{ij}

subject to:
  Σ_j x_{ij}  ≤  1                   for each item i      (C1: one bin per item)
  Σ_i d_i × x_{ij}  ≤  capacity_j    for each bin j       (C2: bin capacity)
  x_{ij} ∈ {0, 1}
```

**QUBO encoding:**

```
minimize  -Σ profit_{ij} x_{ij}
         + λ_1 × Σ_i (Σ_j x_{ij} - 1)²       (C1 penalty)
         + λ_2 × Σ_j (Σ_i d_i x_{ij} - C_j)²  (C2 penalty)
```

**Ising reduction:** After substitution x_{ij} = (1 - σ^z_{ij}) / 2 and
constant folding, the C1 constraint eliminates one variable per item.

For n=5 items, m=4 bins:
```
QUBO variables:  5 × 4 = 20
Ising qubits:    5 × 3 = 15   (after constant folding)
```

**Hardness parameter — contention ratio:**
```
contention = total_demand / total_capacity
```
Values used: {0.3, 0.5, 0.7, 0.9} spanning easy to very tight.

---

## Instance Generation

Synthetic instances calibrated to OR-Library CAP benchmark statistics:

```python
from data.generate_cap_instance import generate_cap_instance

instance = generate_cap_instance(
    n_items=5,
    n_bins=4,
    contention_ratio=0.7,
    seed=42
)
# Returns: profit matrix, demand vector, capacity vector,
#          MILP-certified optimal, spectral gap
```

**Instance bank (320 instances):**
- Sizes: n_items ∈ {3, 5, 7, 10}, n_bins = 4
- Contention: {0.3, 0.5, 0.7, 0.9}
- Seeds: 1–20 per configuration

All instances pass:
1. QUBO spectral gap filter (gap ∈ [0.05, 0.5])
2. Full feasibility enumeration (n_near_optimal ∈ [3, 50])
3. MILP certification (globally optimal solution verified)

---

## QAOA Stack

```python
from src.qaoa_solver import solve_qaoa

result = solve_qaoa(
    instance=instance,
    backend='forte1_sim',    # or 'statevector', 'hardware'
    optimizer='SPSA',        # or COBYLA, ADAM, AMSGrad, Powell, LBFGS
    warm_start='milp',       # or 'none', 'gw', 'qsim', 'milp_qsim'
    cvar_alpha=0.1,          # 1.0 = standard QAOA
    p=1,                     # circuit depth
    n_shots=1024,
    seed=42,
)

print(result['approximation_ratio'])   # solver / MILP optimal
print(result['n_repaired'])            # constraint violations
```

**Circuit architecture:**
1. Initial state: equal superposition (modified by warm-start)
2. Problem unitary: phase separation via Ising Hamiltonian (time γ)
3. Mixer unitary: XY mixer — swaps amplitude between valid states
4. Measurement: n_shots repetitions
5. CVaR decode: best α fraction → mean energy

---

## Metrics

All results report:

| Metric | Definition |
|--------|-----------|
| Approximation ratio (AR) | solver_result / MILP_certified_optimal |
| Mean AR ± std | Across 20 independent runs |
| n_repaired | Constraint violations before repair (target: 0 with XY mixer) |
| Iterations | Optimizer function evaluations to convergence |
| Runtime | Wall-clock seconds including classical overhead |

---

## Backends

| Backend string | What it runs on | Cost |
|---------------|----------------|------|
| `statevector` | Local noiseless simulator | Free |
| `forte1_sim` | IonQ Forte-1 noise model simulator | Free (Qiskit) |
| `forte_e_sim` | IonQ Forte-Enterprise noise model | Free (Qiskit) |
| `hardware` | IonQ Forte-1 physical device | Credits required |

Set your IonQ API key in `.env`:
```
IONQ_API_KEY=your_key_here
```

Hardware access via AWS Braket or Azure Quantum (see `docs/hardware_access.md`).

---

## Running Tests

```bash
pytest tests/ -v
```

All tests must pass on a fresh install before running any experiments.
Tests cover: QUBO construction, MILP optimality, CVaR decode, metric computation.

---

## Reproducing the Paper

To reproduce every result in the paper from scratch:

```bash
# 1. Generate all 320 instances
python data/generate_cap_instance.py --all --verify

# 2. Run all noise-model experiments (no hardware needed)
python experiments/run_all.py --backend forte1_sim --n_runs 20

# 3. Run hardware experiment (requires IonQ access)
python experiments/exp6_real_hardware.py --n_runs 20

# 4. Generate all figures
python results/figures/generate_all.py

# 5. Compile paper
cd paper && pdflatex main.tex
```

All seeds are fixed in `configs/`. All raw results are saved to
`results/raw/` as CSV. Every approximation ratio is computed against the
MILP-certified optimal stored in `data/verified/`.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{sharma2027capqaoa,
  title     = {Noise-Robust QAOA for Capacitated Assignment Problems:
               Closing the Ideal-to-Hardware Quality Gap via
               CVaR, MILP Warm-Start, and SPSA},
  author    = {Sharma, Rudraksh and Katukam, Ravi},
  booktitle = {IEEE International Conference on Quantum Computing
               and Engineering (QCE)},
  year      = {2027},
}
```

---

## Related Work

| Paper | Year | Contribution |
|-------|------|-------------|
| Barkoutsos et al. | 2020 | CVaR objective for QAOA |
| Hadfield et al. | 2019 | XY constraint-preserving mixer |
| Egger et al. | 2021 | MILP warm-start for QAOA |
| Pellow-Jarman et al. | 2024 | Optimizer comparison under QAOA noise |
| Montanez-Barrera et al. | 2024 | QAOA parameter transfer |
| Moncayo-Martinez & He | 2025 | QAOA for supply chain QUBOs |

---

## License

MIT License — see `LICENSE` file.

---

## Authors

**Rudraksh Sharma** — Data Scientist, AIONOS · Qiskit Advocate
`rudraksh.sharma@aionos.ai`

**Ravi Katukam** — Principal Data Scientist, AIONOS
`katukam.ravi@aionos.ai`
