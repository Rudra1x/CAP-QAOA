# CAP-QAOA Study
## Noise-Robust QAOA for Capacitated Assignment Problems

> **Full research roadmap — every step from data generation to paper submission**
> Oct 2026 → Feb 2027

---

## What This Paper Does

We study the Quantum Approximate Optimization Algorithm (QAOA) applied to the
Capacitated Assignment Problem (CAP) — a standard combinatorial optimization
problem where binary decisions assign items to capacity-constrained bins to
maximize net value.

**The core question:** Can the combination of CVaR objective, MILP warm-start,
XY constraint-preserving mixer, and SPSA optimizer produce hardware-realistic
results that match ideal noiseless simulation?

**The core result (from prior work):** Yes — on a noise model. This paper
validates it on real hardware, characterizes why it works, and systematically
compares against all major alternatives.

**What makes this publishable:**
- First systematic comparison of optimizer × warm-start combinations on a
  constrained XY-mixer QUBO under IonQ hardware-realistic noise
- First ZNE + CVaR interaction study on this problem class
- Real hardware validation (IonQ Forte-1 physical device)
- Fully reproducible — synthetic data, open code, seeded experiments

---

## Repository Structure

```
cap-qaoa-study/
│
├── README.md                        ← this file
│
├── data/
│   ├── generate_cap_instance.py     ← synthetic instance generator
│   ├── calibration_params.json      ← OR-Library fitted distributions
│   ├── instances/                   ← 320 generated instances (gitignored)
│   └── verified/                    ← spectral gap + MILP certificates
│
├── src/
│   ├── qubo_builder.py              ← CAP → QUBO matrix
│   ├── milp_solver.py               ← exact solver (PuLP + CBC)
│   ├── qaoa_solver.py               ← CVaR + XY mixer + pluggable optimizer
│   ├── warm_start.py                ← MILP, GW, QSim, random warm-starts
│   ├── error_mitigation.py          ← ZNE (mitiq), REM
│   ├── metrics.py                   ← approximation ratio, n_repaired, convergence
│   └── experiment_runner.py         ← orchestrates all experiments
│
├── experiments/
│   ├── exp1_optimizer_comparison.py
│   ├── exp2_warmstart_comparison.py
│   ├── exp3_cvar_alpha_sweep.py
│   ├── exp4_zne_cvar_interaction.py
│   ├── exp5_problem_scaling.py
│   ├── exp6_real_hardware.py
│   ├── exp7_circuit_depth.py
│   ├── exp8_parameter_transfer.py
│   ├── ablation1_no_cvar.py
│   └── ablation2_no_xy_mixer.py
│
├── results/
│   ├── raw/                         ← CSV outputs from every run
│   ├── figures/                     ← plots for paper
│   └── summary/                     ← aggregated tables
│
├── paper/
│   ├── main.tex                     ← LaTeX paper
│   ├── sections/
│   │   ├── 01_introduction.tex
│   │   ├── 02_background.tex
│   │   ├── 03_formulation.tex
│   │   ├── 04_methodology.tex
│   │   ├── 05_experiments.tex
│   │   ├── 06_results.tex
│   │   ├── 07_discussion.tex
│   │   └── 08_conclusion.tex
│   └── figures/                     ← symlink to results/figures
│
├── requirements.txt
├── .env.example                     ← IonQ API key template
└── tests/
    ├── test_qubo_builder.py
    ├── test_milp_solver.py
    ├── test_qaoa_solver.py
    └── test_metrics.py
```

---

## Timeline Overview

| Phase | What | Duration | Month |
|-------|------|----------|-------|
| 1 | Problem definition | 1 day | Oct 2026 |
| 2 | Synthetic data generator | 3 days | Oct 2026 |
| 3 | Code rewrite — new repo | 5 days | Oct 2026 |
| 4 | Noise model experiments | 3 weeks | Oct–Nov 2026 |
| 5 | Hardware access (parallel to 4) | Ongoing | Nov 2026 |
| 6 | Real hardware validation | 2 days | Dec 2026 |
| 7 | Complete paper draft | 4 weeks | Dec–Jan 2027 |
| 8 | Submit | 1 week | Feb 2027 |

> Paper writing starts during Phase 4 — sections 1–4 are drafted
> while experiments are running. Do not wait until Phase 7 to begin writing.

---

## Phase 1 — Problem Definition

**Duration:** 1 day
**Output:** Written mathematical formulation, no code

### What to do

Write the CAP formulation from scratch using standard OR notation.
Do not import or copy anything from NestOpt-Q.
Do not mention Nestlé, DOM, WISER, or any proprietary context.

### The formulation

**Decision variable:**
```
x_{ij} ∈ {0, 1}    i = item (1...n),  j = bin (1...m)
x_{ij} = 1 if item i is assigned to bin j, else 0
```

**Objective:**
```
maximize  Σ_{i,j} profit_{ij} × x_{ij}
```

**Constraints:**
```
C1 (one-bin): Σ_j x_{ij} ≤ 1                         for each item i
C2 (capacity): Σ_i demand_i × x_{ij} ≤ capacity_j     for each bin j
```

**QUBO encoding:**
```
minimize  -Σ profit_{ij} x_{ij}
         + λ_1 × Σ_i (Σ_j x_{ij} - 1)²      (C1 penalty)
         + λ_2 × Σ_j (Σ_i d_i x_{ij} - C_j)²  (C2 penalty, when violated)
```

**Ising reduction:**
```
x_{ij} = (1 - σ^z_{ij}) / 2

After substitution + constant folding:
- C1 allows elimination of one variable per item
- n_items variables eliminated
- Final qubit count: n_items × n_bins - n_items = n_items × (n_bins - 1)
```

**For n=5 items, m=4 bins:**
```
QUBO variables: 5 × 4 = 20
Ising qubits:   5 × 3 = 15   ← your stress subproblem size
```

### Hardness parameter

The contention ratio is the single parameter controlling problem difficulty:
```
contention_ratio = total_demand / total_capacity
```

| Ratio | Regime | Optimization difficulty |
|-------|--------|------------------------|
| 0.3 | Loose | Easy — most items find a bin |
| 0.5 | Moderate | Medium |
| 0.7 | Tight | Hard — real tradeoffs required |
| 0.9 | Very tight | Very hard — few feasible assignments |

### Checklist — Phase 1

- [ ] Mathematical formulation written (tex or PDF)
- [ ] QUBO encoding derived
- [ ] Ising reduction verified for n=5, m=4 case
- [ ] Contention ratio definition documented
- [ ] No proprietary references anywhere

---

## Phase 2 — Synthetic Data Generator

**Duration:** 3 days
**Output:** `data/generate_cap_instance.py` + 320 instances

### What to do

Write `generate_cap_instance.py` from scratch.
Calibrate distributional parameters using OR-Library benchmark statistics
(publicly available — not from any internal dataset).

### Instance generator specification

```python
def generate_cap_instance(
    n_items: int,          # 3, 5, 7, or 10
    n_bins: int,           # fixed at 4
    contention_ratio: float,  # 0.3, 0.5, 0.7, or 0.9
    seed: int              # 1 through 20 per configuration
) -> dict:
    """
    Returns:
        profit[i][j]   : net profit for assigning item i to bin j
        demand[i]      : quantity demanded by item i
        capacity[j]    : capacity of bin j
        optimal        : MILP-certified optimal value
        spectral_gap   : QUBO matrix spectral gap
        n_near_optimal : number of feasible solutions within 5% of optimal
    """
```

### Distributional parameters (calibrate to OR-Library)

OR-Library CAP instances (cap41–cap134) have these empirical properties:
```
Revenue range:       log-normal, mean ≈ 50–500 per assignment
Cost/revenue ratio:  uniform 0.1–0.4 (alternative bins cost more)
Demand per item:     uniform 1–10 units
Capacity per bin:    set by contention_ratio × total_demand / n_bins
```

### Instance bank

```
Sizes:            n_items ∈ {3, 5, 7, 10},  n_bins = 4
Contention:       c ∈ {0.3, 0.5, 0.7, 0.9}
Seeds:            1 through 20 per configuration
Total:            4 sizes × 4 contention levels × 20 seeds = 320 instances
```

Qubit counts by size:
```
n=3, m=4 → 9 qubits    (small)
n=5, m=4 → 15 qubits   (primary — matches prior stress subproblem)
n=7, m=4 → 21 qubits   (medium)
n=10, m=4 → 30 qubits  (large)
```

### Hardness verification — run for every instance before using

**Step 1 — QUBO spectral gap:**
```python
import numpy as np

def compute_spectral_gap(Q: np.ndarray) -> float:
    eigenvalues = np.linalg.eigvalsh(Q)
    eigenvalues_sorted = np.sort(eigenvalues)
    return float(eigenvalues_sorted[1] - eigenvalues_sorted[0])

# Accept instances where spectral_gap ∈ [0.05, 0.5]
# Reject and regenerate with new seed otherwise
```

**Step 2 — Full enumeration (feasible for ≤ 30 qubits):**
```python
def enumerate_solutions(n_qubits: int, Q: np.ndarray) -> dict:
    """
    Enumerate all 2^n_qubits states.
    Return: optimal_energy, n_feasible, n_near_optimal (within 5% of optimal)
    """
    best = float('inf')
    results = []
    for state in range(2 ** n_qubits):
        x = np.array([int(b) for b in format(state, f'0{n_qubits}b')])
        if is_feasible(x):
            e = float(x @ Q @ x)
            results.append(e)
            best = min(best, e)
    near_optimal = sum(1 for e in results if e <= best * 1.05)
    return {'optimal': best, 'n_near_optimal': near_optimal}
```

**Step 3 — MILP certification:**
```python
# Run milp_solver.py on every instance
# Store certified optimal value for approximation ratio computation
# Discard any instance where MILP reports infeasible
```

**Acceptance criteria per instance:**
- spectral_gap ∈ [0.05, 0.5]
- n_near_optimal ∈ [3, 50]
- MILP certifies feasible
- If criteria not met: regenerate with seed + 100, repeat

### Save calibration parameters

After generation, save these (not the raw data) to `data/calibration_params.json`:
```json
{
  "revenue": {"distribution": "lognormal", "mu": X, "sigma": Y},
  "cost_ratio": {"distribution": "uniform", "low": X, "high": Y},
  "demand": {"distribution": "uniform", "low": X, "high": Y},
  "source": "OR-Library CAP benchmark instances cap41-cap134"
}
```

This JSON is what you cite in the paper. It contains no proprietary data.

### Checklist — Phase 2

- [ ] `generate_cap_instance.py` written from scratch
- [ ] OR-Library calibration parameters documented
- [ ] Spectral gap filter implemented and tested
- [ ] Full enumeration verified on 9-qubit instance by hand
- [ ] MILP certification running on all 320 instances
- [ ] `calibration_params.json` saved (citable in paper)
- [ ] Instance bank generated: 320 instances, all verified

---

## Phase 3 — New Repository

**Duration:** 5 days
**Output:** `cap-qaoa-study/` repository, all modules passing unit tests

### Non-negotiable rules

1. Zero file-level overlap with NestOpt-Q
2. Different variable names, different function signatures
3. No copy-paste — rewrite every algorithm from the same logic
4. Clean git history from day one
5. MIT license

### Module specifications

#### `src/qubo_builder.py`

```python
def build_qubo(instance: dict) -> np.ndarray:
    """
    Converts CAP instance to QUBO matrix Q.
    Returns Q as ndarray shape (n_qubits, n_qubits).
    Sign convention: minimize x^T Q x.
    """

def qubo_to_ising(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Converts QUBO to Ising Hamiltonian via substitution x_i = (1-s_i)/2.
    Returns: J (coupling matrix), h (local fields), offset (constant)
    Performs constant-folding to eliminate redundant variables.
    Returns reduced J, h after folding.
    """

def build_bqm(instance: dict) -> dimod.BinaryQuadraticModel:
    """For D-Wave samplers — same logic, dimod format."""
```

#### `src/milp_solver.py`

```python
def solve_milp(instance: dict) -> dict:
    """
    Solves CAP exactly using PuLP + CBC.
    Returns:
        objective: float (optimal value)
        assignment: dict {item_id: bin_id}
        runtime: float (seconds)
        status: str ('Optimal', 'Infeasible', etc.)
        ising_energy: float (energy of optimal solution in Ising space)
    """
```

Key implementation notes:
- Objective shift to ensure all coefficients positive (prevents CBC misreport)
- Slack variable for "unassigned" option per item (explicit, not implicit)
- Penalty M = 1.01 × max(shifted_profit) to prefer any assignment over unassigned
- C2 enforced only when 2+ items compete for same bin

#### `src/qaoa_solver.py`

```python
def solve_qaoa(
    instance: dict,
    backend: str,          # 'statevector', 'forte1_sim', 'forte_e_sim', 'hardware'
    optimizer: str,        # 'SPSA', 'COBYLA', 'ADAM', 'AMSGrad', 'Powell', 'LBFGS', 'NelderMead'
    warm_start: str,       # 'none', 'milp', 'gw', 'qsim', 'milp_qsim'
    cvar_alpha: float,     # 0.05 to 1.0 (1.0 = standard QAOA)
    p: int,                # circuit depth (1 or 2)
    n_shots: int,          # measurement shots
    seed: int,
) -> dict:
    """
    Returns:
        objective: float
        assignment: dict
        approximation_ratio: float (objective / milp_optimal)
        n_repaired: int (constraint violations before repair)
        n_iterations: int
        runtime: float
        shot_distribution: list[tuple[str, float]] (bitstring, energy)
    """
```

Circuit architecture:
1. Initial state: equal superposition via Hadamard on all qubits
   (modified if warm_start != 'none')
2. Problem unitary: phase separation using Ising Hamiltonian (time = γ)
3. Mixer unitary: XY mixer — swaps amplitude between valid states for same item
4. Measurement: n_shots measurements
5. CVaR decode: keep best α fraction, compute mean energy

XY mixer implementation:
```python
def apply_xy_mixer(circuit, beta, item_qubit_map):
    """
    For each item, apply XX+YY coupling between all pairs of
    its DC qubits. This swaps |01⟩ ↔ |10⟩ and preserves |00⟩, |11⟩.
    Ensures circuit stays within feasible subspace.
    """
    for item_id, qubit_indices in item_qubit_map.items():
        for q1, q2 in combinations(qubit_indices, 2):
            circuit.rxx(2 * beta, q1, q2)
            circuit.ryy(2 * beta, q1, q2)
```

#### `src/warm_start.py`

```python
def get_initial_params(
    warm_start: str,
    instance: dict,
    milp_result: dict,
    n_params: int,
    p: int,
) -> np.ndarray:
    """
    Returns initial [gamma_1, ..., gamma_p, beta_1, ..., beta_p].

    'none'      : random uniform in [0, π] for gamma, [0, π/2] for beta
    'milp'      : gamma initialized from MILP Ising energy
    'gw'        : Goemans-Williamson SDP relaxation → continuous solution → angles
    'qsim'      : load pre-computed optimal params from statevector run
    'milp_qsim' : MILP warm-start, then refine using simulator params
    """

def gw_warm_start(instance: dict, p: int) -> np.ndarray:
    """
    Solve SDP relaxation using cvxpy.
    Map continuous solution to initial angles via:
    gamma_1 = arccos(sdp_obj / max_possible_obj) × (π / 2)
    """
```

#### `src/error_mitigation.py`

```python
def apply_zne(
    circuit,
    backend,
    observable,
    scale_factors: list = [1, 2, 3],
    extrapolation: str = 'linear',  # or 'richardson'
) -> float:
    """
    Zero-Noise Extrapolation via mitiq.
    Runs circuit at scaled noise levels, extrapolates to zero.
    Returns: zero-noise-extrapolated expectation value.
    """

def apply_rem(backend, n_qubits: int, n_shots: int) -> np.ndarray:
    """
    Readout Error Mitigation.
    Runs calibration circuits to build confusion matrix M.
    Returns: correction matrix M^{-1} to apply to measurement results.
    REQUIRED for all real hardware runs.
    """
```

#### `src/metrics.py`

```python
def approximation_ratio(solver_result: dict, milp_result: dict) -> float:
    """solver_objective / milp_optimal"""

def convergence_stats(iteration_log: list) -> dict:
    """
    Returns: n_iterations, iterations_to_90pct_optimal,
             final_objective, std_final (across runs)
    """

def aggregate_runs(results: list[dict]) -> dict:
    """
    Input: list of results from 20 independent runs.
    Returns: mean_ar, std_ar, best_ar, worst_ar,
             mean_n_repaired, mean_iterations, mean_runtime
    """
```

#### `src/experiment_runner.py`

```python
def run_experiment(config: dict) -> pd.DataFrame:
    """
    Runs n_runs independent QAOA trials for a given configuration.
    Logs every iteration of every run.
    Saves CSV to results/raw/{experiment_name}_{config_hash}.csv.
    Returns aggregated metrics DataFrame.
    """
```

### Unit tests — all must pass before experiments start

```
tests/test_qubo_builder.py
    test_small_instance_energy_matches_brute_force()
    test_ising_reduction_preserves_ground_state()
    test_constant_folding_correct_qubit_count()

tests/test_milp_solver.py
    test_trivial_instance_optimal()
    test_infeasible_reported_correctly()
    test_ising_energy_matches_qubo_energy()

tests/test_qaoa_solver.py
    test_statevector_finds_optimal_small_instance()
    test_n_repaired_zero_with_xy_mixer()
    test_cvar_alpha_1_equals_standard_expectation()

tests/test_metrics.py
    test_approximation_ratio_perfect_solution()
    test_approximation_ratio_worst_solution()
    test_aggregate_runs_statistics()
```

Run: `pytest tests/ -v`
All tests must be green before moving to Phase 4.

### Checklist — Phase 3

- [ ] Repository initialized: `git init cap-qaoa-study`
- [ ] MIT LICENSE file added
- [ ] `.env.example` added (IONQ_API_KEY=your_key_here)
- [ ] `.gitignore` set (instances/, results/raw/, .env)
- [ ] `qubo_builder.py` written and tested
- [ ] `milp_solver.py` written and tested
- [ ] `qaoa_solver.py` written and tested (statevector first)
- [ ] `warm_start.py` written (MILP + random; GW can come in Phase 4)
- [ ] `error_mitigation.py` stub written (ZNE in Phase 4, REM in Phase 6)
- [ ] `metrics.py` written and tested
- [ ] `experiment_runner.py` written
- [ ] All 4 test files written
- [ ] `pytest tests/ -v` → all green
- [ ] First commit pushed

---

## Phase 4 — Noise Model Experiments

**Duration:** 3 weeks
**Output:** 10 CSV result files, 10 sets of figures, paper sections 1–4 drafted

> Start drafting paper sections 1–4 immediately when experiments begin running.
> Each experiment takes hours to days — use that time to write.

### Noise models available via qiskit-ionq

```python
BACKENDS = {
    'statevector':  'qasm_simulator',          # noiseless
    'forte1_sim':   'ionq_simulator:ionq.forte-1',    # IonQ Forte-1 noise model
    'forte_e_sim':  'ionq_simulator:ionq.forte-enterprise', # IonQ Forte-E noise model
}
```

### Experiment 1 — Optimizer Comparison

**Research question:** Which classical optimizer produces the best approximation
ratio on a constrained XY-mixer QUBO under IonQ Forte-1 noise?

**Configuration:**
```
Instance:     n=5, m=4, contention=0.7, seed=1 (fixed throughout)
Warm-start:   MILP (fixed)
CVaR alpha:   0.1 (fixed)
XY mixer:     on (fixed)
Circuit depth: p=1 (fixed)
Shots:        1024
Vary:         optimizer ∈ {SPSA, COBYLA, ADAM, AMSGrad, Powell, LBFGS, NelderMead}
Noise levels: statevector | forte1_sim | forte_e_sim
Runs:         20 per optimizer per noise level
Total runs:   7 × 3 × 20 = 420
```

**What to log per run:**
```
optimizer, backend, seed, approximation_ratio, n_repaired,
n_iterations, runtime_s, final_objective, milp_optimal
```

**Expected result:** SPSA best under noise, COBYLA/Nelder-Mead worst.
ADAM and AMSGrad competitive. L-BFGS best under noiseless.

**Figures to generate:**
- Box plot: approximation ratio by optimizer × noise level (3 panels)
- Line plot: convergence curves by optimizer under forte1_sim

---

### Experiment 2 — Warm-Start Comparison

**Research question:** Does MILP warm-start outperform GW and random
initialization under noise?

**Configuration:**
```
Instance:     n=5, m=4, contention=0.7, seed=1 (fixed)
Optimizer:    SPSA (fixed, from Exp 1 result)
CVaR alpha:   0.1 (fixed)
XY mixer:     on (fixed)
p:            1 (fixed)
Shots:        1024
Vary:         warm_start ∈ {none, milp, gw, qsim, milp_qsim}
Noise:        statevector | forte1_sim
Runs:         20 per warm-start per noise level
Total runs:   5 × 2 × 20 = 200
```

**GW warm-start implementation:**
```python
import cvxpy as cp

def gw_warm_start(Q: np.ndarray) -> np.ndarray:
    n = Q.shape[0]
    X = cp.Variable((n, n), symmetric=True)
    constraints = [X >> 0, cp.diag(X) == 1]
    prob = cp.Problem(cp.Minimize(cp.trace(Q @ X)), constraints)
    prob.solve(solver=cp.SCS)
    # Random hyperplane rounding → binary solution → map to angles
```

**Expected result:** MILP warm-start ≥ GW ≥ random on noise model.
MILP+QSim chain may be best overall.

**Figures:**
- Bar chart: mean approximation ratio by warm-start type × noise level
- Bar chart: mean iterations to convergence by warm-start type

---

### Experiment 3 — CVaR Alpha Sweep

**Research question:** Is α=0.1 optimal, or is there a better value?

**Configuration:**
```
Instance:   n=5, m=4, contention=0.7, seed=1
Optimizer:  SPSA
Warm-start: MILP
XY mixer:   on
p:          1
Shots:      1024
Vary:       alpha ∈ {0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0}
Noise:      forte1_sim only
Runs:       20 per alpha = 140 total
```

**Expected result:** α=0.10 optimal. Very low α (0.05) → high variance.
α=1.0 (standard QAOA) → worst approximation ratio under noise.

**Figures:**
- Line + error bars: approximation ratio vs alpha
- Line + error bars: std deviation vs alpha (shows variance at low alpha)
- Key callout: your α=0.1 choice was principled

---

### Experiment 4 — ZNE + CVaR Interaction

**Research question:** Are ZNE and CVaR complementary or redundant?

**Configuration:**
```
Instance:    n=5, m=4, contention=0.7, seed=1
Optimizer:   SPSA
Warm-start:  MILP
XY mixer:    on
p:           1
Shots:       8192 (more shots needed for ZNE accuracy)
Vary:        {CVaR+ZNE, CVaR only, ZNE only, neither}
Noise:       forte1_sim only
Runs:        20 per config = 80 total
```

**ZNE implementation (mitiq):**
```python
import mitiq

def zne_expectation(circuit, backend, observable, scale_factors=[1, 2, 3]):
    return mitiq.zne.execute_with_zne(
        circuit=circuit,
        executor=lambda c: execute_on_backend(c, backend),
        observable=observable,
        factory=mitiq.zne.RichardsonFactory(scale_factors),
    )
```

**Expected result:** Either complementary (CVaR+ZNE > each alone) or redundant
(CVaR+ZNE ≈ CVaR only). Both outcomes are publishable.

**Figures:**
- Bar chart: approximation ratio for all 4 configurations
- Note: which combination is better and by how much

---

### Experiment 5 — Problem Scaling

**Research question:** How does approximation ratio degrade as qubit count grows?

**Configuration:**
```
Vary:       n_items ∈ {3, 5, 7, 10} → qubits ∈ {9, 15, 21, 30}
            contention ∈ {0.5, 0.7}
Fixed:      SPSA, MILP warm-start, CVaR α=0.1, XY mixer, p=1, shots=1024
Noise:      statevector | forte1_sim
Runs:       10 per configuration
Total:      4 × 2 × 2 × 10 = 160 runs
Note:       Real hardware for n=5 only (Phase 6)
```

**Expected result:**
- Noiseless: approximation ratio stays high as n grows
- Noise model: approximation ratio degrades with n
- Identify the qubit count where noise dominates

**Figures:**
- Line plot: approximation ratio vs qubit count, noiseless vs noise model
- Annotation: noise cliff (the point where noise model significantly diverges)

---

### Experiment 6 — Real Hardware Validation

> This is Phase 6. Described there. Placeholder here for ordering.

---

### Experiment 7 — Circuit Depth p=1 vs p=2

**Research question:** Does p=2 improve approximation ratio despite extra noise?

**Configuration:**
```
Instance:    n=5, m=4, contention=0.7, seeds 1-5
Vary:        p ∈ {1, 2}
Fixed:       SPSA, MILP warm-start, CVaR α=0.1, XY mixer
Noise:       statevector | forte1_sim
Runs:        20 per (p, noise, seed) = 400 total
```

**Expected result:**
- Noiseless: p=2 better approximation ratio
- Forte1 noise model: p=1 competitive or better than p=2
- This is the NISQ depth-noise tradeoff quantified for this problem class

**Figures:**
- Grouped bar: approximation ratio for p=1 vs p=2, noiseless vs noisy
- Bar: n_repaired for p=1 vs p=2 (XY mixer should keep both at 0)

---

### Experiment 8 — Parameter Transfer Across Instances

**Research question:** Do MILP-warm-started QAOA parameters transfer across
instances? Does the XY mixer change transferability?

**Configuration:**
```
Train instance:   n=5, m=4, contention=0.7, seed=1
Transfer targets: seeds 2 through 11 (10 instances)
Method:           optimize on seed=1 → apply params directly to seeds 2-11
Compare:          vs fresh optimization on each target instance
Fixed:            SPSA, MILP warm-start, CVaR α=0.1, XY mixer, forte1_sim
Runs:             20 per target per method = 400 total
```

**What to measure:**
```
For each target instance:
- AR with transferred params (no re-optimization)
- AR with fresh optimization (full budget)
- Iterations saved by transfer
```

**Expected result:** MILP warm-start creates a region-biased initialization
that may generalize across instances of similar structure.
XY mixer may or may not preserve this — finding is publishable either way.

---

### Ablation 1 — Remove CVaR

**Purpose:** Confirm CVaR is necessary, not optional.

```
Full stack vs stack without CVaR (α=1.0)
Instance: n=5, contention=0.7, seed=1
Noise: forte1_sim
Runs: 20 each = 40 total
```

---

### Ablation 2 — Remove XY Mixer

**Purpose:** Confirm XY mixer eliminates constraint violations.

```
Full stack vs stack with standard X mixer instead of XY
Instance: n=5, contention=0.7, seed=1
Noise: statevector | forte1_sim
Runs: 20 each = 80 total
Measure: n_repaired specifically
```

Expected: n_repaired = 0 with XY, n_repaired > 0 with X.

---

### Phase 4 Checklist

- [ ] GW warm-start implemented (cvxpy SDP)
- [ ] ZNE integrated (mitiq)
- [ ] Exp 1 complete: optimizer comparison CSVs saved
- [ ] Exp 1 figures generated
- [ ] Exp 2 complete: warm-start comparison CSVs saved
- [ ] Exp 2 figures generated
- [ ] Exp 3 complete: CVaR alpha sweep CSVs saved
- [ ] Exp 3 figures generated
- [ ] Exp 4 complete: ZNE+CVaR interaction CSVs saved
- [ ] Exp 4 figures generated
- [ ] Exp 5 complete: scaling study CSVs saved
- [ ] Exp 5 figures generated
- [ ] Exp 7 complete: p=1 vs p=2 CSVs saved
- [ ] Exp 7 figures generated
- [ ] Exp 8 complete: parameter transfer CSVs saved
- [ ] Exp 8 figures generated
- [ ] Ablation 1 complete
- [ ] Ablation 2 complete
- [ ] Paper sections 1–4 drafted (see Phase 7)

---

## Phase 5 — Hardware Access (Parallel to Phase 4)

**Duration:** Ongoing from first day of Phase 4
**Output:** Confirmed IonQ Forte-1 access + credits

### Apply immediately on Day 1 of Phase 4

**Source 1 — AWS Braket Research Credits**
```
URL:     https://aws.amazon.com/braket/research/
Method:  Online application
Need:    Research abstract (~200 words), institutional affiliation
Timeline: 2–4 weeks for response
IonQ Forte available via Braket
```

**Source 2 — Azure Quantum Credits for Research**
```
URL:     https://quantum.microsoft.com/azure-quantum
Method:  Online application  
Need:    Research description, academic email
Timeline: 1–3 weeks for response
IonQ Aria and Forte available
```

**Source 3 — WISER Connection (highest probability)**
```
Action:  After competition results announced, email WISER organizing team
Message: "We are extending our work to a peer-reviewed publication.
          Could you connect us with IonQ for hardware access?
          We need approximately 20 runs on Forte-1, 15 qubits."
Context: Competition finalists have leverage here.
```

**Backup — IBM Quantum free tier**
```
URL:     https://quantum.ibm.com
Access:  Free, immediate
Hardware: 127-qubit Eagle/Heron (different from IonQ — superconducting)
Value:   Cross-platform comparison strengthens paper
Note:    If IonQ access fails, run Exp 6 on IBM + add "cross-platform" angle
```

### While waiting for access

- Finalize the 15-qubit p=1 circuit to run on hardware
- Implement REM (readout error mitigation) — required before touching hardware
- Write the hardware experiment script so it runs the moment access is granted
- Do NOT make any changes to the circuit after this point

### Checklist — Phase 5

- [ ] AWS Braket application submitted
- [ ] Azure Quantum application submitted
- [ ] WISER team emailed after competition
- [ ] IBM Quantum account created (backup)
- [ ] Final 15-qubit circuit written and frozen
- [ ] REM implementation complete and tested on noise model
- [ ] Exp 6 script written and ready to run

---

## Phase 6 — Real Hardware Validation

**Duration:** 2 days of actual runs (preceded by Phase 5 setup)
**Output:** Exp 6 CSV + figures, hardware vs noise model comparison

### Pre-flight checklist (before spending any credits)

- [ ] REM calibration circuits tested on simulator first
- [ ] Full experiment script dry-run on noise model passes
- [ ] Confirm API key loaded from `.env`, not hardcoded
- [ ] Confirm n_shots and n_runs cost estimated — do not overspend credits
- [ ] Circuit exported and manually inspected for correctness

### Experiment 6 specification

```
Instance:     n=5, m=4, contention=0.7, seed=1
Backend:      IonQ Forte-1 PHYSICAL DEVICE
Stack:        SPSA + MILP warm-start + CVaR α=0.1 + XY mixer + p=1
Shots:        1024 per circuit evaluation
n_runs:       20 independent optimization runs
Mitigation:   REM applied (readout error mitigation)
```

### REM procedure

```python
from qiskit.utils.mitigation import complete_meas_cal, CompleteMeasFitter

# Step 1: Run calibration circuits
cal_circuits, state_labels = complete_meas_cal(qubit_list=range(15))
cal_job = backend.run(cal_circuits, shots=8192)
cal_results = cal_job.result()

# Step 2: Build correction matrix
meas_fitter = CompleteMeasFitter(cal_results, state_labels)

# Step 3: Apply to experiment results
mitigated_counts = meas_fitter.filter.apply(raw_counts)
```

### What to log for every run

```python
{
    'run_id': int,
    'seed': int,
    'n_iterations': int,
    'approximation_ratio': float,
    'n_repaired': int,
    'objective': float,
    'milp_optimal': float,
    'runtime_s': float,
    'shot_distribution': list,  # all (bitstring, count) pairs
    'rem_applied': True,
    'backend': 'ionq_forte1_hardware',
    'date': str,
}
```

### Comparison table to generate

| Configuration | Approx. Ratio | n_repaired | Runtime |
|--------------|--------------|-----------|---------|
| Ideal (noiseless) | | | |
| Forte-1 noise model | | | |
| Forte-1 real hardware | | | |
| Gap: model vs hardware | | | |

The "gap" row is the key result — it characterizes what the noise model
does not capture (drift, crosstalk, recalibration effects).

### Checklist — Phase 6

- [ ] REM calibration run and matrix built
- [ ] 20 optimization runs completed on Forte-1 hardware
- [ ] All run logs saved to `results/raw/exp6_hardware_*.csv`
- [ ] Shot distributions saved (needed for CVaR analysis)
- [ ] Comparison table filled: hardware vs noise model vs ideal
- [ ] Hardware-noise-model gap characterized and noted

---

## Phase 7 — Complete Paper Draft

**Duration:** 4 weeks (starts in Phase 4, completes in Jan 2027)
**Output:** `paper/main.tex` — complete, reviewed draft

### Writing schedule

| When | What to write |
|------|--------------|
| Phase 4 Day 1 | Section 3: Problem Formulation |
| Phase 4 Day 3 | Section 2: Background |
| Phase 4 Week 1 | Section 4: Methodology |
| Phase 4 Week 2 | Section 1: Introduction (draft) |
| As each experiment finishes | Corresponding results subsection |
| After Exp 6 | Section 6: Results (complete) |
| Dec 2026 | Section 7: Discussion |
| Jan 2027 | Section 8: Conclusion + Section 1: Introduction (final) |
| Jan 2027 | Full internal review with co-authors |

### Paper structure

#### Section 1 — Introduction

- Problem: QAOA on NISQ hardware is limited by noise
- Gap: no systematic study of combined noise mitigation for constrained assignment QUBO
- Approach: CAP as representative problem, four-component stack, hardware validation
- Contributions (one sentence each, written LAST after all results known):
  1. First optimizer comparison on XY-mixer constrained assignment QUBO under IonQ noise
  2. First warm-start comparison (MILP vs GW vs QSim) under hardware noise
  3. First ZNE + CVaR interaction study for this problem class
  4. Real hardware validation on IonQ Forte-1

#### Section 2 — Background

Cover:
- QAOA (Farhi et al. 2014)
- CVaR objective (Barkoutsos et al. 2020) — cite the original
- MILP warm-start for QAOA (Egger et al. 2021)
- XY mixer (Hadfield et al. 2019) — cite the original
- SPSA (Spall 1992) — one paragraph on why it handles noise
- Classical optimizer comparison (Pellow-Jarman et al. 2024) — your baseline
- Parameter transfer (Montanez-Barrera et al. 2024) — your Exp 8 context

#### Section 3 — Problem Formulation

- CAP mathematical definition (from Phase 1)
- QUBO encoding — show penalty terms explicitly
- Ising reduction — show constant-folding for n=5, m=4 case
- QUBO spectral gap as hardness metric
- Instance generation methodology — cite OR-Library, show calibration params

#### Section 4 — Methodology

- Four-component stack diagram (CVaR + MILP warm-start + XY mixer + SPSA)
- Circuit architecture at p=1: state prep → phase sep → XY mixer → measure
- CVaR decode: equation for α-CVaR estimator
- Warm-start variants: mathematical description of each
- ZNE procedure: scale factors, Richardson extrapolation
- REM procedure: calibration matrix construction

#### Section 5 — Experimental Setup

- Instance bank: 320 instances, 4 sizes, 4 contention levels, 20 seeds
- Hardness verification: spectral gap filter, MILP certification
- Noise models: statevector / Forte-1 / Forte-E (cite IonQ device specs)
- Hardware: IonQ Forte-1 physical device
- Metrics definition: approximation ratio, n_repaired, convergence iterations
- Statistical procedure: 20 independent runs, mean ± std reported

#### Section 6 — Results

Subsection per experiment. Each subsection:
- One-sentence finding
- Table with numbers
- Reference to figure in appendix or inline

Key results table (fill after all experiments):

| Experiment | Key Finding | Best Config | AR (noise model) | AR (hardware) |
|-----------|-------------|------------|-----------------|--------------|
| Exp 1 | SPSA best under noise | SPSA | | N/A |
| Exp 2 | MILP warm-start best | MILP | | N/A |
| Exp 3 | α=0.1 optimal | α=0.10 | | N/A |
| Exp 4 | CVaR+ZNE: [complementary/redundant] | | | N/A |
| Exp 5 | Noise cliff at ~21 qubits | | | N/A |
| Exp 6 | Hardware matches noise model | Full stack | | |
| Exp 7 | p=2 [better/worse] under noise | | | N/A |
| Exp 8 | Transfer [succeeds/fails] with XY mixer | | | N/A |

#### Section 7 — Discussion

- When does each component matter (CVaR, warm-start, XY mixer, SPSA)
- The residual gap between noise model and hardware — what causes it
- Limitations: p=1 only, single hardware platform, small instances
- Relation to prior work — what your result adds beyond Pellow-Jarman

#### Section 8 — Conclusion

- Three-sentence summary of findings
- Future work:
  - p=2 and beyond as hardware improves
  - Cross-platform comparison (IBM superconducting)
  - Larger instances as qubit counts grow (2028 roadmap)
  - Application to other constrained binary assignment domains

### Figures checklist

- [ ] Fig 1: Four-component QAOA stack architecture diagram
- [ ] Fig 2: CVaR decode illustration (shot distribution, α cutoff)
- [ ] Fig 3: XY mixer vs X mixer — feasible subspace diagram
- [ ] Fig 4: Exp 1 — optimizer comparison box plots (3 panels)
- [ ] Fig 5: Exp 2 — warm-start comparison bar chart
- [ ] Fig 6: Exp 3 — CVaR alpha sweep line plot
- [ ] Fig 7: Exp 4 — ZNE+CVaR interaction bar chart
- [ ] Fig 8: Exp 5 — scaling study noise cliff plot
- [ ] Fig 9: Exp 6 — hardware vs noise model vs ideal comparison table
- [ ] Fig 10: Exp 7 — p=1 vs p=2 grouped bar chart
- [ ] Fig 11: Exp 8 — parameter transfer AR comparison

### Internal review checklist

Before submitting to arXiv:
- [ ] All numbers in the paper match the CSV files exactly
- [ ] All approximation ratios computed from the same MILP-certified optimal
- [ ] Every table has a source CSV noted in comments
- [ ] Limitations section is honest (p=1, noise model, small instances)
- [ ] No mention of Nestlé, DOM, WISER, or competition anywhere
- [ ] Co-author (Ravi) reviewed full draft

---

## Phase 8 — Submit

**Duration:** 1 week
**Output:** arXiv submission + IEEE QCE 2027 submission

### Pre-submission checklist

- [ ] All LaTeX compiles cleanly, no warnings
- [ ] All figures high resolution (PDF or EPS for LaTeX, 300+ DPI for rasters)
- [ ] Bibliography complete — all papers cited in text have BibTeX entries
- [ ] Abstract ≤ 150 words, states problem, approach, key result
- [ ] Paper within page limit (IEEE QCE: 8 pages + references)
- [ ] GitHub repository public with MIT license
- [ ] README in repo explains how to reproduce every experiment
- [ ] `requirements.txt` complete and tested in clean environment
- [ ] Seeds documented — every experiment fully reproducible

### arXiv submission

```
Category: quant-ph (primary), cs.DS (cross-list)
Title:    [final title — decide after all results known]
Authors:  Rudraksh Sharma, Ravi Katukam
Date:     Submit as soon as internal review passes — establishes priority date
```

### IEEE QCE 2027

```
URL:      https://qce.quantum.ieee.org (check for 2027 edition)
Deadline: Typically February–March (verify exact date)
Format:   IEEE conference, 8 pages + references
Template: IEEE two-column conference template
Note:     Extend to journal version after QCE feedback
```

### IEEE Transactions on Quantum Engineering (journal extension)

```
Submit:   ~October 2027, after QCE presentation
Format:   IEEE journal, 10–15 pages
Content:  Full experiments + extended discussion + additional hardware results
```

---

## Dependencies

```
python>=3.11
qiskit>=1.0.0
qiskit-ionq>=0.5.0
scipy>=1.10.0
numpy>=1.24.0
pandas>=2.0.0
PuLP>=2.7.0
dimod>=0.12.0
dwave-samplers>=1.2.0
mitiq>=0.30.0          ← ZNE
cvxpy>=1.3.0           ← GW warm-start SDP
pytest>=7.0.0
matplotlib>=3.7.0
```

Install:
```bash
pip install -r requirements.txt
```

Set up IonQ credentials:
```bash
cp .env.example .env
# Edit .env and add: IONQ_API_KEY=your_key_here
```

---

## Reproducibility Guarantee

Every experiment in this paper can be reproduced exactly:

1. Generate instances: `python data/generate_cap_instance.py --seed 1-20`
2. Verify instances: `python data/verify_instances.py`
3. Run any experiment: `python experiments/exp{N}_{name}.py --config configs/exp{N}.json`
4. Generate figures: `python results/figures/generate_all.py`

All seeds are fixed and logged. All results are saved to versioned CSV files.
The GitHub repository contains everything needed to reproduce the paper from scratch.

---

## Key Rules — Non-Negotiable

1. **No proprietary references.** The problem is CAP. The motivation is supply
   chain optimization broadly. No Nestlé, no DOM, no WISER, no competition.

2. **No file-level overlap.** cap-qaoa-study has zero files copied from NestOpt-Q.
   Every module is rewritten from the same algorithmic logic.

3. **All parameters from public sources.** Calibration parameters come from
   OR-Library statistics. Cite OR-Library in the paper, not any internal data.

4. **20 runs minimum per configuration.** Never report a single run.
   Every result has mean ± std across 20 seeds.

5. **MILP certifies all approximation ratios.** Never report AR without a
   certified optimal to divide by. Run MILP on every test instance.

6. **REM is required for all hardware results.** Hardware results without
   readout error mitigation are not publishable in 2026. Apply it. Always.

---

*README version 1.0 — October 2026*
*cap-qaoa-study · Rudraksh Sharma, Ravi Katukam · AIONOS*
