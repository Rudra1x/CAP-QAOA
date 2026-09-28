# CAP-QAOA Study — Mathematical Formulation

**Version 1.0 · October 2026**
**Authors: Rudraksh Sharma, Ravi Katukam — AIONOS**

> This document is the single source of truth for all mathematical
> definitions, variable conventions, hardware specifications, and
> solver descriptions used in the project. Every module in `src/`,
> every experiment in `experiments/`, and every claim in the paper
> traces back to definitions here. Do not change any definition
> without updating this document first.

---

## 1. Problem Definition

### 1.1 The Capacitated Assignment Problem (CAP)

The Capacitated Assignment Problem is a combinatorial optimization
problem in which a set of items must be assigned to a set of
capacity-constrained bins to maximize total net profit.

**Index sets:**

```
I = {0, 1, ..., n-1}    items to assign
J = {0, 1, ..., m-1}    bins available for assignment
```

**Parameters:**

```
profit[i][j]   ∈ ℝ      net profit for assigning item i to bin j
demand[i]      ∈ ℝ₊     capacity units consumed by item i
capacity[j]    ∈ ℝ₊     maximum capacity of bin j
```

**Decision variable:**

```
x[i][j] ∈ {0, 1}        1 if item i is assigned to bin j, else 0
```

**Objective:**

```
maximize   Σ_{i∈I} Σ_{j∈J}  profit[i][j] · x[i][j]
```

**Constraints:**

C1 — One bin per item (one-hot):

```
Σ_{j∈J}  x[i][j]  ≤  1      for each i ∈ I
```

Each item is assigned to at most one bin. Unassignment is permitted
(items with no profitable assignment remain unassigned).

C2 — Bin capacity:

```
Σ_{i∈I}  demand[i] · x[i][j]  ≤  capacity[j]    for each j ∈ J
```

Total demand across all items assigned to a bin cannot exceed that
bin's capacity.

### 1.2 Relationship to Supply Chain DOM

The Capacitated Assignment Problem is the canonical formulation of
the Distribution Order Management (DOM) problem studied in NestOpt-Q
(Sharma et al., WISER Quantum Challenge 2026). The mapping is:

```
CAP concept      DOM concept
-----------      -----------
item i           focus order i (with inventory shortfall)
bin j            alternative distribution centre j
profit[i][j]     revenue − shipping cost − penalty for order i at DC j
demand[i]        units requested by order i
capacity[j]      available inventory at DC j at dispatch date
x[i][j]          1 if order i is diverted to DC j
```

This paper studies CAP as an abstract benchmark problem. No
proprietary data is used. All instances are synthetically generated
from distributions calibrated to OR-Library CAP benchmarks
(Beasley 1990).

### 1.3 Problem Sizes Used in This Study

```
n_items   n_bins   n_vars (n×m)   Qubits   Label   Hardware target
-------   ------   ------------   ------   -----   ---------------
3         4        12             12       XS      Ablation only
5         4        20             20       S       IQM Garnet (full device)
7         4        28             28       M       IQM Emerald
13        4        52             52       L       IQM Emerald (near-full)
```

n_bins is fixed at 4 throughout the study.
Qubit count equals n_vars with no variable elimination (see Section 3).

---

## 2. QUBO Encoding

### 2.1 Overview

QAOA and the quantum-inspired solvers (SA-QUBO, SQA-QUBO) operate
on a Binary Quadratic Model (BQM) of the form:

```
minimize   x^T Q x
```

where x ∈ {0,1}^N is the binary variable vector and Q ∈ ℝ^{N×N}
is the QUBO matrix (sign convention: minimization throughout).

The CAP objective is maximization. We negate it:

```
minimize   -Σ_{i,j} profit[i][j] · x[i][j]
```

Constraints are enforced as quadratic penalty terms added to the
objective. A feasibility-violating assignment incurs a positive
energy cost that exceeds any possible objective gain.

### 2.2 Variable Ordering

Variables are indexed by a flat integer:

```
v(i, j)  =  i · m + j        i ∈ {0,...,n-1},  j ∈ {0,...,m-1}
```

For n=5, m=4 this gives N = 20 variables:

```
v(0,0)=0   v(0,1)=1   v(0,2)=2   v(0,3)=3
v(1,0)=4   v(1,1)=5   v(1,2)=6   v(1,3)=7
v(2,0)=8   v(2,1)=9   v(2,2)=10  v(2,3)=11
v(3,0)=12  v(3,1)=13  v(3,2)=14  v(3,3)=15
v(4,0)=16  v(4,1)=17  v(4,2)=18  v(4,3)=19
```

### 2.3 QUBO Matrix Construction

**Storage convention:** Upper triangular. Q[a][b] is set only when
a ≤ b. For energy computation, symmetrize: Q_sym = Q + Q^T - diag(Q).

**Term 1 — Objective (diagonal):**

```
Q[v(i,j)][v(i,j)]  -=  profit[i][j]      for all i, j
```

**Term 2 — C1 penalty (one-hot per item):**

Expand (Σ_j x[i][j] - 1)² = Σ_j x[i][j]² + 2·Σ_{j<k} x[i][j]·x[i][k] - 2·Σ_j x[i][j] + 1

The constant +1 is absorbed into the global offset (not stored in Q).
Using x² = x for binary variables:

```
Diagonal terms (j = 0..m-1, for each item i):
  Q[v(i,j)][v(i,j)]  +=  λ_C1 · (1 - 2)   =  -λ_C1

Off-diagonal terms (j < k, for each item i):
  Q[v(i,j)][v(i,k)]  +=  λ_C1 · 2
```

**Term 3 — C2 penalty (capacity per bin):**

Expand (Σ_i demand[i]·x[i][j] - capacity[j])²

```
Diagonal terms (for each item i, bin j):
  Q[v(i,j)][v(i,j)]  +=  λ_C2 · (demand[i]² - 2·capacity[j]·demand[i])

Off-diagonal terms (i < k, for each bin j):
  Q[v(i,j)][v(k,j)]  +=  λ_C2 · 2 · demand[i] · demand[k]
```

**Global offset (not stored in Q):**

```
offset  =  Σ_i λ_C1 · 1  +  Σ_j λ_C2 · capacity[j]²
```

The offset is a constant added to all energies. It shifts the
energy landscape uniformly and does not affect which solution is
optimal.

### 2.4 Penalty Weight Strategy

Penalty weights are set automatically per instance to guarantee
that no constraint violation can be made profitable:

```
max_profit  =  max_{i,j} |profit[i][j]|

λ_C1  =  1.1 · max_profit · m        (one-hot: worst case = m gains)
λ_C2  =  1.1 · max_profit             (capacity: one assignment's worth)
```

The 1.1 safety factor ensures the penalty strictly exceeds the
maximum possible objective gain from a single violation.

This strategy is instance-adaptive and removes the need for
manual penalty tuning. It is cited as a design choice in the
paper's methodology section.

### 2.5 Energy Evaluation

For a binary vector x ∈ {0,1}^N:

```
E(x)  =  x^T · Q_sym · x
       =  Σ_a Q_sym[a][a] · x[a]  +  Σ_{a<b} Q_sym[a][b] · x[a] · x[b]
```

Lower energy = better solution (minimization convention).
The MILP objective and QUBO energy differ by sign and offset:

```
MILP_objective  =  -(E(x_optimal) - offset)
```

### 2.6 Feasibility Check

A binary vector x is feasible if and only if:

```
C1: Σ_j x[i][j] ≤ 1      for all i ∈ I
C2: Σ_i demand[i]·x[i][j] ≤ capacity[j] + ε    for all j ∈ J
```

where ε = 1e-6 is a floating point tolerance.

---

## 3. Ising Transformation

### 3.1 Substitution

The Ising Hamiltonian uses spin variables σ ∈ {-1, +1}.
The standard substitution is:

```
x_a  =  (1 - σ^z_a) / 2

x_a = 0  ↔  σ^z_a = +1  (spin up)
x_a = 1  ↔  σ^z_a = -1  (spin down)
```

Substituting into x^T Q_sym x and expanding:

For diagonal terms Q_sym[a][a]:

```
Q_sym[a][a] · x_a  =  Q_sym[a][a] · (1 - σ^z_a) / 2
                    =  Q_sym[a][a]/2  -  Q_sym[a][a]/2 · σ^z_a
```

For off-diagonal terms Q_sym[a][b] (a ≠ b):

```
Q_sym[a][b] · x_a · x_b
  =  Q_sym[a][b] · (1 - σ^z_a)(1 - σ^z_b) / 4
  =  Q_sym[a][b]/4  -  Q_sym[a][b]/4 · σ^z_a
                    -  Q_sym[a][b]/4 · σ^z_b
                    +  Q_sym[a][b]/4 · σ^z_a · σ^z_b
```

### 3.2 Ising Hamiltonian

Collecting terms, the QUBO energy becomes:

```
E(x)  =  H_Ising(σ)  +  offset_Ising
```

where:

```
H_Ising(σ)  =  Σ_{a<b} J[a][b] · σ^z_a · σ^z_b
             +  Σ_a    h[a]    · σ^z_a

J[a][b]  =  Q_sym[a][b] / 4              (coupling, a ≠ b)
h[a]     =  Q_sym[a][a]/2                (local field, diagonal)
           + Σ_{b≠a} Q_sym[a][b] / 4    (contribution from off-diagonal)

offset_Ising  =  Σ_a Q_sym[a][a]/4  +  Σ_{a<b} Q_sym[a][b]/4
```

### 3.3 No Variable Elimination

**Design decision:** We do not perform Ising variable elimination
despite the fact that the C1 constraint structure allows it.

**Reason:** The XY mixer (Section 5.2) is designed for the full
one-hot qubit space {|100...0⟩, |010...0⟩, ..., |000...1⟩} for
each item. Variable elimination changes the feasible subspace
structure in a way that breaks standard XY mixer operation. The
eliminated variable is represented implicitly by the all-zero state
for its item group, and the XY mixer has no amplitude pathway to
or from this state. Fixing this requires a non-standard modified
mixer with additional justification.

Keeping all N = n×m qubits and using the standard XY mixer from
Hadfield et al. (2019) is cleaner, directly citable, and avoids
implementation risk.

**Qubit count:** N = n × m (no reduction).

### 3.4 Qubit Count Table

```
n=3,  m=4  →  N=12  qubits
n=5,  m=4  →  N=20  qubits
n=7,  m=4  →  N=28  qubits
n=13, m=4  →  N=52  qubits
```

---

## 4. Solver Taxonomy

All solvers operate on the same CAP instance and are evaluated
by the same metric (approximation ratio against MILP optimal).
This ensures fair comparison across paradigms.

### 4.1 Classical Exact — MILP

**Algorithm:** Mixed-Integer Linear Programming via PuLP + CBC solver.

**Role:** Provides the globally optimal solution used as:

- Denominator for all approximation ratio computations
- Ising energy source for MILP warm-start initialization
- Feasibility reference for heuristic output verification

**Key implementation details:**

- Objective: direct LP formulation (no QUBO encoding)
- C1 enforced as equality: Σ_j x[i][j] ≤ 1
- C2 enforced as inequality per bin
- Objective shift applied to ensure all coefficients positive
  (prevents CBC infeasibility misreport on instances with
  negative profit values)

**Output:** Certified optimal value, assignment, runtime, Ising energy.

### 4.2 Quantum-Inspired — SA-QUBO

**Algorithm:** Simulated Annealing on the QUBO formulation.
Uses `dwave-samplers.SimulatedAnnealingSampler`.

**Input:** `dimod.BinaryQuadraticModel` built from the QUBO matrix.

**Key parameters:**

```
num_reads:        20 independent runs per experiment call
num_sweeps:       1000 temperature steps per run
beta_range:       [0.1, 10.0] (inverse temperature schedule)
beta_schedule:    geometric (standard)
```

**Role in study:** Lower baseline for the quantum-inspired tier.
Shows what classical SA achieves on the QUBO without quantum tunneling.

### 4.3 Quantum-Inspired — SQA-QUBO

**Algorithm:** Simulated Quantum Annealing (path-integral Monte Carlo).
Uses `dwave-samplers.PathIntegralAnnealingSampler`.

**Input:** Same dimod BQM as SA-QUBO.

**Key parameters:**

```
num_reads:        20
num_sweeps:       1000
transverse_field_start:  2.0
transverse_field_end:    0.01
```

**Role:** Shows whether quantum tunneling heuristics improve on
classical SA. Directly comparable to SA-QUBO since both receive
the same QUBO.

### 4.4 Quantum-Inspired — Population Annealing

**Algorithm:** Novel solver implemented from scratch (not a library).
Runs parallel SA chains with Boltzmann resampling at each temperature
step. Chains finding better solutions are replicated; chains in poor
regions are discarded.

**Key parameters:**

```
n_population:     100 parallel chains
n_sweeps:         500 temperature steps
beta_schedule:    geometric [0.1, 10.0]
resampling:       Boltzmann weights at each temperature step
```

**Input:** Direct profit, demand, capacity arrays — not QUBO.
Population Annealing operates on the original CAP formulation
and enforces C1 and C2 directly within its move set.

**Role:** Upper bound for the quantum-inspired tier. Establishes
the gap between constrained heuristic quality and exact MILP.

### 4.5 Gate Quantum — QAOA Stack

**Algorithm:** Quantum Approximate Optimization Algorithm (Farhi et al. 2014).

**Full stack:**

```
CVaR objective       α = 0.1 (Barkoutsos et al. 2020)
MILP warm-start      γ_0 initialized from MILP Ising energy
XY mixer             Hadfield et al. 2019 (constraint-preserving)
SPSA optimizer       Spall 1992 (noise-robust classical optimizer)
```

**Three configurations run:**

```
QAOA-Ideal:     statevector simulator (noiseless)   + COBYLA optimizer
QAOA-Noise:     Qiskit Aer IQM noise model          + SPSA optimizer
QAOA-Hardware:  IQM physical device (Garnet/Emerald) + SPSA optimizer
```

QAOA-Ideal uses COBYLA because the statevector is deterministic —
gradient-difference methods work correctly without shot noise.

QAOA-Noise and QAOA-Hardware use SPSA because shot noise corrupts
COBYLA's trust-region management. SPSA was designed for stochastic
noisy objectives and its convergence holds under shot noise.

**Circuit depth:** p = 1 (primary). p = 2 tested in Experiment 7.

**Shots per evaluation:** 1024 (primary). 8192 for Experiment 4 (ZNE).

---

## 5. QAOA Circuit Architecture

### 5.1 Initial State

**Without warm-start (baseline):**

```
|ψ_0⟩  =  H^⊗N |0⟩^⊗N  =  (1/√2^N) Σ_{x∈{0,1}^N} |x⟩
```

Equal superposition of all 2^N computational basis states.

**With MILP warm-start:**
The initial γ parameter is set from the MILP solution's Ising energy
(see Section 7.2). The initial state remains the equal superposition,
but the circuit parameters start near a good region of the landscape.

### 5.2 XY Mixer (Constraint-Preserving)

**Reference:** Hadfield et al. (2019), "From the Quantum Approximate
Optimization Algorithm to a Quantum Alternating Operator Ansatz."

**Purpose:** Replace the standard X mixer with one that preserves
the one-hot constraint structure. The XY mixer swaps amplitude
only between feasible states — states where each item is assigned
to exactly one bin.

**Action on a qubit pair (a, b) belonging to the same item i:**

```
H_XY(a,b)  =  -(β/2) · (X_a X_b + Y_a Y_b)

H_XY swaps:  |01⟩ ↔ |10⟩
H_XY fixes:  |00⟩ and |11⟩  (no change)
```

This means:

- Amplitude moves between "bin a assigned" and "bin b assigned"
- "Neither bin assigned" (|00⟩) state is unreachable from valid states
- "Both bins assigned" (|11⟩) state is unreachable from valid states
- The circuit evolves entirely within the feasible one-hot subspace

**Full XY mixer for one QAOA layer:**

```
U_B(β)  =  Π_{i∈I}  Π_{(a,b): a<b, both in item_i_qubits}  exp(-iβ H_XY(a,b))
```

Applied to all pairs within each item's qubit group. For n=5, m=4:

- 5 item groups, each with 4 qubits
- C(4,2) = 6 qubit pairs per group
- 5 × 6 = 30 XY coupling operations per mixer layer

**Why n_repaired should be 0 with XY mixer:**
Because the mixer never leaves the feasible subspace, every
measurement outcome is already a valid one-hot assignment. No
post-processing repair is needed. Any non-zero n_repaired value
would indicate a bug in the mixer implementation.

### 5.3 Problem Unitary (Phase Separation)

For one QAOA layer with angle γ:

```
U_C(γ)  =  exp(-iγ H_C)
```

where H_C is the Ising Hamiltonian from Section 3.2:

```
H_C  =  Σ_{a<b} J[a][b] · Z_a Z_b  +  Σ_a h[a] · Z_a
```

Implemented as:

- ZZ rotations: `Rzz(2γ·J[a][b], a, b)` for each coupling (a,b)
- Z rotations:  `Rz(2γ·h[a], a)` for each local field

### 5.4 Full Circuit (p=1)

```
|ψ(γ,β)⟩  =  U_B(β) · U_C(γ) · H^⊗N |0⟩^⊗N

1. Apply H to all N qubits                 (equal superposition)
2. Apply U_C(γ)                            (phase separation)
3. Apply U_B(β)                            (XY mixing)
4. Measure all N qubits  (repeat n_shots times)
```

For p=2:

```
|ψ(γ₁,γ₂,β₁,β₂)⟩  =  U_B(β₂) · U_C(γ₂) · U_B(β₁) · U_C(γ₁) · H^⊗N |0⟩^⊗N
```

Parameters: [γ₁, γ₂, β₁, β₂] ∈ ℝ^4 for p=2.

### 5.5 CVaR Objective

**Reference:** Barkoutsos et al. (2020), "Improving Variational
Quantum Optimization using CVaR."

After measuring n_shots bit strings, each is converted to a
CAP assignment x and evaluated for energy E(x).

Standard QAOA objective (expectation value):

```
⟨E⟩  =  (1/n_shots) Σ_s E(x_s)
```

CVaR objective (α=0.1, best 10% of shots):

```
CVaR_α(E)  =  (1/⌈α·n_shots⌉) Σ_{s: E(x_s) ≤ q_α} E(x_s)
```

where q_α is the α-quantile of {E(x_s)}.

Lower CVaR = better (minimization convention).
With 1024 shots and α=0.1: average over best 102 shots.

**Why CVaR is necessary:**
On a noise model or physical device, shot noise corrupts many
measurements. Under standard expectation value, corrupted shots
(high energy) dominate the gradient signal and push the optimizer
toward bad parameter values. CVaR discards these shots and focuses
gradient signal on the best outcomes, making optimization viable
under hardware noise.

---

## 6. Hardware Platforms

### 6.1 IQM Garnet — Primary Hardware Device

```
Type:            Superconducting transmon qubits
Qubits:          20 computational qubits
Topology:        Square lattice (4×5 grid)
Native gates:    PRx(θ,φ) single-qubit, CZ two-qubit
CZ fidelity:     99.51% median (Garnet whitepaper, 2024)
PRx fidelity:    >99.9%
T1:              ~50–100 µs
T2:              ~30–80 µs
Readout:         ~99% fidelity
Access:          IQM Resonance (direct)
SDK:             qiskit-iqm
```

**IQM Garnet square lattice topology (4×5):**

```
 0 — 1 — 2 — 3
 |   |   |   |
 4 — 5 — 6 — 7
 |   |   |   |
 8 — 9 —10 —11
 |   |   |   |
12 —13 —14 —15
 |   |   |   |
16 —17 —18 —19
```

Edges represent available CZ gate connections.
Each qubit connects to 2–4 neighbors.

### 6.2 IQM Emerald — Secondary Hardware Device

```
Type:            Superconducting transmon qubits (same as Garnet)
Qubits:          54 computational qubits
Topology:        Square lattice (scaled)
Native gates:    PRx(θ,φ), CZ (same as Garnet)
CZ fidelity:     99.5% median
Access:          IQM Resonance (direct)
SDK:             qiskit-iqm
```

Emerald is the same architecture as Garnet scaled to 54 qubits.
Gate fidelities are identical. Noise model parameters are reused
from Garnet characterization with appropriate scaling.

### 6.3 IBM — Conditional Hardware (if credits approved)

```
Type:            Superconducting qubits (Eagle/Heron)
Qubits:          127+ (Eagle r3), 133 (Heron r2)
Topology:        Heavy-hex lattice
Native gates:    ECR (entangling), Rz, SX, X
CZ fidelity:     ~99.0–99.5% (varies by backend)
Access:          IBM Quantum Network (pending)
SDK:             qiskit-ibm-runtime
```

IBM heavy-hex topology has lower connectivity than IQM square lattice.
The XY mixer requires more SWAP overhead on IBM compared to IQM.
This difference becomes a cross-platform comparison section in the paper
if IBM credits are approved.

### 6.4 Qubit-to-Physical Mapping on IQM Garnet

For the S instance (n=5, m=4, N=20 qubits), each item's 4 qubits
are assigned to a 2×2 block on the 4×5 lattice:

```
Item 0: physical qubits { 0,  1,  4,  5}   (top-left 2×2 block)
Item 1: physical qubits { 2,  3,  6,  7}   (top-right 2×2 block)
Item 2: physical qubits { 8,  9, 12, 13}   (middle-left 2×2 block)
Item 3: physical qubits {10, 11, 14, 15}   (middle-right 2×2 block)
Item 4: physical qubits {16, 17, 18, 19}   (bottom row)
```

Within each 2×2 block, direct lattice edges:

```
(0,1), (0,4), (1,5), (4,5)   → 4 directly connected pairs
(0,5), (1,4)                  → 2 diagonal pairs (need SWAP)
```

Each item group needs 6 XY couplings (C(4,2) = 6).
4 are direct CZ gates. 2 require one SWAP sequence each.
SWAP overhead: 2 × 3 CZ gates = 6 extra CZ gates per item group.
Total extra CZ gates for n=5: 5 × 6 = 30 additional CZ gates.

This is quantifiable and reported in the paper as circuit depth overhead.

### 6.5 XY Mixer Gate Decomposition for IQM (CZ native)

The XY mixer applies exp(-iβ(XX + YY)/2) to each qubit pair.
Decomposition into PRx and CZ gates:

```
exp(-iβ(XX + YY)/2) on qubits (a, b):

Step 1:  PRx(π/2, π/2)  on b          [= Ry(π/2)]
Step 2:  CZ(a, b)
Step 3:  PRx(2β, 0)     on a
Step 4:  PRx(2β, π/2)   on b
Step 5:  CZ(a, b)
Step 6:  PRx(π/2, -π/2) on b          [= Ry(-π/2)]
```

This requires 2 CZ gates and 4 single-qubit PRx gates per pair.

**Total CZ gate count for one XY mixer layer (n=5, m=4):**

```
Direct pairs:   4 pairs/item × 5 items × 2 CZ/pair  =  40 CZ gates
Diagonal pairs: 2 pairs/item × 5 items × (2+3) CZ  =  50 CZ gates
Total:          90 CZ gates per XY mixer layer
```

(Diagonal pairs include SWAP overhead of 3 additional CZ gates each.)

**Total CZ gate count for one full QAOA layer (p=1):**

```
Problem unitary U_C:  Σ_{a<b} J[a][b]≠0 pairs × 1 Rzz → 1 CZ each
XY mixer U_B:         90 CZ gates
Estimated total:      ~130–180 CZ gates for n=5, m=4, p=1
```

This is within IQM Garnet's coherence window at current fidelity levels.
Exact gate count depends on QUBO sparsity (number of non-zero J[a][b]).

---

## 7. Classical Optimizers for QAOA

### 7.1 COBYLA (Baseline — Noiseless Only)

**Full name:** Constrained Optimization BY Linear Approximations
**Reference:** Powell (1994)

COBYLA builds linear approximations of the objective using
function evaluations at simplex vertices near the current point.
It uses a trust-region framework to limit step size.

**Critical assumption:** Function evaluations are deterministic
and accurate. COBYLA's trust-region management uses the consistency
of evaluations to decide when to expand or contract the search radius.

**Why it fails under shot noise:** Each quantum circuit measurement
is a statistical estimate with shot noise. Evaluating the same
circuit parameters twice gives different values. COBYLA interprets
this inconsistency as a malformed objective landscape and either
contracts to a near-zero trust radius (converges prematurely) or
takes chaotic large steps. Both outcomes produce poor results.

**Use in this study:** QAOA-Ideal (noiseless statevector) only.
This is the legitimate setting for COBYLA. The comparison between
COBYLA-noiseless and SPSA-noisy is a key result.

### 7.2 SPSA (Primary — All Noisy Runs)

**Full name:** Simultaneous Perturbation Stochastic Approximation
**Reference:** Spall (1992)

SPSA estimates the gradient using exactly two function evaluations
regardless of the number of parameters:

```
g_k  =  [f(θ_k + c_k·Δ_k) - f(θ_k - c_k·Δ_k)] / (2·c_k) · Δ_k^{-1}
```

where Δ_k is a random simultaneous perturbation vector with each
component independently ±1 (Rademacher distribution), and c_k is
a decreasing perturbation magnitude.

**Why it handles shot noise:** The random Δ_k is chosen such that
noise in the two evaluations (f+ and f-) cancels statistically
across iterations. Spall (1992) proves convergence to a local
optimum even when each evaluation is corrupted by bounded noise.
COBYLA has no such convergence guarantee under stochastic evaluation.

**Key SPSA hyperparameters:**

```
a:      initial step size (learning rate)       default: 0.1
c:      initial perturbation magnitude          default: 0.1
A:      stability constant (A = 10% of max_iter)
alpha:  step size decay exponent                default: 0.602
gamma:  perturbation decay exponent             default: 0.101
```

These follow Spall's recommended defaults and are not tuned per
instance (to avoid hyperparameter overfitting).

### 7.3 Additional Optimizers (Experiment 1 Comparison)

```
ADAM:      Adaptive Moment Estimation (Kingma & Ba 2014)
           Gradient-based with per-parameter adaptive learning rate.
           Competitive with SPSA under shot noise (Pellow-Jarman 2024).

AMSGrad:   ADAM variant with non-decreasing second moment (Reddi 2018)
           More stable than ADAM in some noisy settings.

Powell:    Direction-set gradient-free method (Powell 1964)
           Surprisingly competitive under moderate noise levels.

L-BFGS:    Limited-memory Broyden–Fletcher–Goldfarb–Shanno
           Best under noiseless simulation. Degrades under shot noise.

Nelder-Mead: Downhill simplex method. Worst under noise (reference only).
```

**Gradient computation for ADAM/AMSGrad under shot noise:**
The parameter-shift rule:

```
∂E/∂θ_k  ≈  [E(θ + π/2·e_k) - E(θ - π/2·e_k)] / 2
```

Each gradient component requires 2 circuit evaluations.
For 2p parameters: 4p evaluations per gradient step.
For p=1 (2 parameters): 4 evaluations per ADAM step.
Shot noise affects each evaluation and accumulates in the gradient.
This is why SPSA (2 evaluations total for all parameters) outperforms
ADAM (4p evaluations) under high noise — fewer noisy evaluations.

---

## 8. Simulation Backend

### 8.1 Qiskit Aer with IQM-Calibrated Noise Model

All simulation experiments (not on physical hardware) use
`qiskit-aer`'s `AerSimulator` with a custom noise model built
from IQM Garnet's published device characterization.

**Source:** IQM Garnet 20Q Whitepaper (2024). Publicly available,
peer-reviewed device benchmarking. Citable in the paper.

**Noise model components:**

```python
# Depolarizing error on CZ gates
p_cz  = 1 - 0.9951       # = 0.0049 (from median CZ fidelity)
error_cz = depolarizing_error(p_cz, num_qubits=2)

# Depolarizing error on single-qubit PRx gates
p_1q  = 1 - 0.999        # = 0.001 (from PRx fidelity)
error_1q = depolarizing_error(p_1q, num_qubits=1)

# Thermal relaxation (T1, T2) per gate duration
t1    = 75e-6             # 75 µs (midpoint of 50–100 µs range)
t2    = 55e-6             # 55 µs (midpoint of 30–80 µs range)
t_cz  = 40e-9             # 40 ns CZ gate duration (typical IQM)
t_1q  = 20e-9             # 20 ns single-qubit gate duration

# Readout error
p_ro  = 1 - 0.99          # = 0.01 (1% readout error)
error_ro = ReadoutError([[0.99, 0.01], [0.01, 0.99]])
```

**Applying the noise model:**

```python
from qiskit_aer.noise import NoiseModel
noise_model = NoiseModel()
noise_model.add_all_qubit_quantum_error(error_cz, ['cx', 'cz'])
noise_model.add_all_qubit_quantum_error(error_1q, ['u1', 'u2', 'u3', 'rx', 'ry', 'rz'])
noise_model.add_all_qubit_readout_error(error_ro)
```

### 8.2 Noise Model for Emerald

IQM states Emerald uses the same proven architecture as Garnet
with the same fidelity targets. We apply identical noise parameters
(99.5% CZ fidelity, same T1/T2) to the Emerald noise model.

In the paper we note this is a conservative approximation —
actual Emerald device characterization may differ. Physical
device experiments provide ground truth.

### 8.3 IBM Noise Model (Conditional)

If IBM credits are approved, `FakeBackend` objects from
`qiskit-ibm-runtime` provide IBM's own device-calibrated noise
models. These are used directly without manual construction.

The IBM noise model uses the same Qiskit Aer simulator infrastructure.
Only the backend configuration changes. Experimental code is
hardware-agnostic at the circuit description level.

---

## 9. Hardness Parameter

### 9.1 Contention Ratio

The contention ratio is the single parameter controlling
problem difficulty:

```
contention_ratio  =  Σ_i demand[i]  /  Σ_j capacity[j]
                  =  total_demand / total_capacity
```

| Ratio | Regime     | Optimization behaviour                                     |
| ----- | ---------- | ---------------------------------------------------------- |
| 0.3   | Loose      | Most items find a profitable bin. Low constraint pressure. |
| 0.5   | Moderate   | Some competition. Moderate tradeoffs required.             |
| 0.7   | Tight      | Significant contention. Real optimization tradeoffs.       |
| 0.9   | Very tight | Few items can divert. Hard constraint satisfaction.        |

**Contention ratios used in this study:** {0.3, 0.5, 0.7, 0.9}

**Primary study instance:** n=5, m=4, contention=0.7, seed=1.
This is used as the fixed instance in all single-instance experiments
(Exp 1, 2, 3, 4, 7). It represents the "tight but not extreme"
regime where optimization decisions genuinely matter.

### 9.2 QUBO Spectral Gap as Hardness Metric

The spectral gap of the QUBO matrix characterizes how
distinguishable the ground state is from excited states:

```
spectral_gap  =  λ_1 - λ_0
```

where λ_0 ≤ λ_1 ≤ ... are eigenvalues of Q_sym sorted ascending.

```
Small gap (< 0.05):   Many near-degenerate solutions. Hard.
                       Discard — QAOA cannot distinguish ground state.
Target range [0.05, 0.50]:  Interesting optimization landscape.
                              Accept.
Large gap (> 0.50):   One dominant solution. Easy.
                       Discard — trivial problem.
```

All instances in the study are verified to have spectral_gap
in [0.05, 0.50] before experiments begin.

---

## 10. Metrics

### 10.1 Approximation Ratio (Primary Metric)

```
AR  =  solver_objective / milp_optimal
```

where:

- `solver_objective` is the best objective value found by the solver
  being evaluated (for QAOA: best over all shots in all runs)
- `milp_optimal` is the MILP-certified globally optimal value

AR ∈ (0, 1]. AR = 1.0 means optimal. AR = 0.95 means 95% of optimal.

**For all solvers:** objective is the CAP profit (maximization).
MILP objective and QUBO energy are related by:

```
solver_objective  =  -(best_qubo_energy - offset)
milp_optimal      =  -(qubo_ground_state_energy - offset)
```

### 10.2 n_repaired

Number of measured bit strings that violated the C1 (one-hot)
constraint and required post-processing repair.

With the XY mixer correctly implemented, n_repaired should be 0
for all QAOA runs. Non-zero values indicate a mixer bug.

For heuristic solvers (SA-QUBO, SQA-QUBO), n_repaired may be
non-zero and is reported as-is.

### 10.3 Reporting Convention

All results report mean ± std across 20 independent runs.
The primary metric is mean approximation ratio.
Best AR (across 20 runs) is also reported for reference.

---

## 11. Variable Naming Convention

The following naming convention is used consistently across
all source files, tests, and experiments.

### 11.1 Instance Variables

```python
n_items    : int          # number of items to assign
n_bins     : int          # number of bins
n_vars     : int          # = n_items * n_bins (total QUBO variables)
profit     : np.ndarray   # shape (n_items, n_bins)
demand     : np.ndarray   # shape (n_items,)
capacity   : np.ndarray   # shape (n_bins,)
contention_ratio : float  # total_demand / total_capacity
seed       : int          # random seed for generation
```

### 11.2 QUBO Variables

```python
Q          : np.ndarray   # shape (n_vars, n_vars), upper triangular
Q_sym      : np.ndarray   # shape (n_vars, n_vars), symmetric
lambda_c1  : float        # C1 penalty weight
lambda_c2  : float        # C2 penalty weight
offset     : float        # global constant offset (for energy conversion)
```

### 11.3 Ising Variables

```python
J          : np.ndarray   # shape (n_vars, n_vars), coupling matrix
h          : np.ndarray   # shape (n_vars,)         local fields
offset_ising : float      # Ising energy offset (= offset from QUBO)
```

### 11.4 QAOA Variables

```python
gamma      : np.ndarray   # shape (p,)   phase separation angles
beta       : np.ndarray   # shape (p,)   mixing angles
params     : np.ndarray   # shape (2p,)  concatenated [gamma, beta]
n_shots    : int          # measurements per circuit evaluation
cvar_alpha : float        # CVaR quantile (0.1 = best 10% of shots)
p          : int          # circuit depth (number of QAOA layers)
```

### 11.5 Result Variables

```python
objective           : float   # best objective found (maximization)
approximation_ratio : float   # objective / milp_optimal
n_repaired          : int     # constraint violations repaired
n_iterations        : int     # optimizer function evaluations
runtime_s           : float   # wall-clock time in seconds
shot_distribution   : list    # [(bitstring, energy), ...]
iteration_log       : list    # [{'iteration': int, 'objective': float}, ...]
```

### 11.6 Index Function

```python
def v(i: int, j: int, n_bins: int) -> int:
    """Flat QUBO index for item i, bin j."""
    return i * n_bins + j
```

---

## 12. Key References

| Reference                 | Year | What it defines                                |
| ------------------------- | ---- | ---------------------------------------------- |
| Farhi, Goldstone, Gutmann | 2014 | QAOA algorithm                                 |
| Hadfield et al.           | 2019 | XY mixer for constrained QAOA                  |
| Barkoutsos et al.         | 2020 | CVaR objective for QAOA                        |
| Egger et al.              | 2021 | MILP warm-start for QAOA                       |
| Spall                     | 1992 | SPSA algorithm                                 |
| Pellow-Jarman et al.      | 2024 | Optimizer comparison under QAOA noise          |
| IQM Garnet whitepaper     | 2024 | Device characterization (noise model source)   |
| Beasley                   | 1990 | OR-Library CAP benchmarks (calibration source) |

---

*Formulation v1.0 — October 2026*
*cap-qaoa-study / docs/formulation.md*
*Any change to this document requires updating all downstream*
*modules and tests that depend on the changed definition.*
