# Route-or-Cut LightSABRE

**A divide-and-conquer NISQ compiler Proof-of-Concept unifying heavy-hex SWAP routing and pre-decomposition Quasiprobability Decomposition (QPD) circuit cutting.**

Instead of forcing a NISQ router (SABRE / LightSABRE) to drag logical qubits across sparse IBM heavy-hex coupling maps—or blindly cutting gates *after* lowering them to native `{cz, ecr}`—**Route-or-Cut LightSABRE** prices **hardware SWAP infidelity** and **QPD shot overhead** in the same additive log-space currency, automatically discovers weak inter-cluster bridge gates *before native decomposition*, and compiles the resulting islands onto **strictly physically disjoint, low-error heavy-hex patches**.

![Shot-Matched RMSE Benchmark on IBM FakeTorino](results/route_or_cut_rmse.svg)

---

## Why This Works (The 3 Core Ideas)

1. **The 1,721× Compiler IR Trap (Cut *Before* Decomposing):**
   - Cutting a parameterized rotation $R_{ZZ}(\theta) = e^{-i\frac{\theta}{2} Z \otimes Z}$ directly via its exact 6-channel Local Operations (LO) QPD costs $\gamma(\theta) = 1 + 2|\sin\theta|$ (shot variance factor $\Gamma = \gamma(\theta)^2$).
   - For two weak bridges of $R_{ZZ}(0.20)$, cutting **pre-decomposition** costs **$\Gamma = 3.81\times$** shots.
   - Lowering each $R_{ZZ}(0.20)$ to two native `CZ` gates first and then cutting costs **$3^8 = 6{,}561\times$ shots (1,721× worse!)**.
2. **One Unified Additive Currency:**
   - Hardware survival fidelity is multiplicative: $F \approx \exp\!\left(-\sum \epsilon_{\text{gate}}\right)$.
   - QPD sampling overhead is multiplicative: $\Gamma = \exp\!\left(+\sum 2\ln\gamma_i\right)$.
   - In log-space, SWAP noise and QPD shot overhead are directly comparable.
3. **Automatic Divide-and-Conquer on Heavy-Hex:**
   - **Mode B (`RouteOrCutCompiler`)**: Profiles routing pain on a monolithic LightSABRE pass, runs **Stoer-Wagner min-cut + Fiedler spectral sweeps** on the log-cut-weighted interaction graph to automatically discover weak bridges within `gamma_max` (no manual hints), and routes each disconnected island onto **physically disjoint heavy-hex patches** via IBM `Target` masking.
   - **Mode A (`ModeAInlineRouter`)**: Reference implementation of the inline bidirectional SABRE micro-loop that opportunistically cuts long-range, lookahead-anti-aligned bridge gates whenever $\widehat{\Delta\mathcal{L}}_{\text{route}} / (2\ln\gamma) > \tau$ within remaining log-budget $B_{\text{rem}} = \ln \Gamma_{\max}$.

```mermaid
flowchart LR
    A["Pre-Decomp Circuit (Rzz / Rxx / Ryy)"] --> B["Pass 1: Noise-Aware LightSABRE Blame Profile"]
    B --> C["Pass 2: Stoer-Wagner + Fiedler Min-Cut (<= Gamma_max)"]
    C -- "No feasible cut" --> D["Keep Monolithic L3"]
    C -- "Weak bridges found" --> E["Insert Exact 6-Channel LO QPD Cuts"]
    E --> F["Pass 3: Target-Masked Disjoint Heavy-Hex Patch Routing"]
    F --> G["Honest Shot-Matched QPD Recombination"]
```

---

## Verified IBM `FakeTorino` (133q Heron r1) Benchmark

**Experimental Protocol (zero shot cheating):**
- **Backend:** Authentic IBM `FakeTorino` (133q Heron r1) calibration noise (`sx`, `x`, `cz` errors, $T_1/T_2$ thermal relaxation, and readout errors extracted directly from `FakeTorino().target`).
- **Workload:** 12-qubit Clustered QAOA ($p=2$, two dense 6q clusters joined by two weak $R_{ZZ}(0.20)$ bridges), evaluating the full normalized Ising Hamiltonian $\langle H \rangle$ (including cross-cluster $Z_u Z_v$ terms; exact $\langle H \rangle = +0.478631$).
- **Baseline:** Noise-aware best-of-3-seeds Qiskit 2.6.3 LightSABRE `L3`.
- **Route-or-Cut:** Fully automatic `RouteOrCutCompiler(backend, gamma_max=10.0)`—automatically discovered both bridges `rzz(0.20)` on `(1, 7)` and `(4, 10)` and placed Island 0 (`[62, 63, 64, 65, 73, 82]`) and Island 1 (`[23, 24, 25, 26, 27, 35]`) onto strictly disjoint Heron patches.
- **Fair Shot Accounting:** 200 Monte Carlo trials per shot budget $N$; both methods spend the exact same $N$ total shots (Route-or-Cut explicitly pays the full $\Gamma = 3.81\times$ estimator variance penalty).

### Hardware & Compilation Scorecard

| Metric (`FakeTorino`, 133q Heron r1) | Noise-Aware LightSABRE `L3` (12q) | Auto Route-or-Cut (Disjoint 6q + 6q) | Delta |
| :--- | :---: | :---: | :---: |
| **Native `CZ` Gates** | `188` | `79 + 78 = 157` | **`-31 CZ` (-16.5%)** |
| **Max 2Q Depth** | `71` | **`63`** (`63` / `57`) | **`-8` (-11.3%)** |
| **Est. Survival Fidelity** | `15.89%` | **`29.53%`** (`57.0%` × `51.8%`) | **`1.86×` higher** |
| **Recovered Noisy $\langle H \rangle$** | `+0.2293` *(exact `+0.4786`)* | **`+0.2958`** | **`+29.0%` stronger signal** |
| **Pre-Decomp vs. Post-`CZ` QPD Cost** | — | **`3.81×`** *(vs. `6,561×` post-`CZ`)* | **`1,721×` savings** |

### Shot-Matched RMSE Scoreboard (200 Trials / Budget)

| Total Shots $N$ | `L3` RMSE (`Bias / Std`) | Route-or-Cut RMSE (`Bias / Std`) | Winner |
| ---: | :---: | :---: | :--- |
| **500** | `0.2481` (`-0.248 / 0.013`) | **`0.1882`** (`-0.185 / 0.033`) | **Route-or-Cut (1.32×)** |
| **1,000** | `0.2503` (`-0.250 / 0.010`) | **`0.1843`** (`-0.183 / 0.025`) | **Route-or-Cut (1.36×)** |
| **2,000** | `0.2494` (`-0.249 / 0.007`) | **`0.1837`** (`-0.183 / 0.016`) | **Route-or-Cut (1.36×)** |
| **4,000** | `0.2492` (`-0.249 / 0.005`) | **`0.1818`** (`-0.181 / 0.012`) | **Route-or-Cut (1.37×)** |
| **10,000** | `0.2492` (`-0.249 / 0.003`) | **`0.1824`** (`-0.182 / 0.007`) | **Route-or-Cut (1.37×)** |
| **25,000** | `0.2492` (`-0.249 / 0.002`) | **`0.1832`** (`-0.183 / 0.005`) | **Route-or-Cut (1.36×)** |
| **64,000** | `0.2493` (`-0.249 / 0.001`) | **`0.1826`** (`-0.183 / 0.003`) | **Route-or-Cut (1.37×)** |
| **200,000** | `0.2493` (`-0.249 / 0.001`) | **`0.1829`** (`-0.183 / 0.002`) | **Route-or-Cut (1.36×)** |

### Bridge-Angle $\theta$ Stress Test ($N = 4{,}000$ Shots)

![Bridge-Angle Phase Transition Sweep](results/angle_sweep.svg)

As bridge rotation $\theta$ increases from `0.10` to `π/2`, QPD shot overhead grows from $\Gamma = 2.07\times$ to $81.0\times$ and estimator standard deviation rises `5.7×` (`0.0073` → `0.0416`). At $N = 4{,}000$ shots on bias-dominated NISQ hardware, cutting 2 bridges still beats monolithic `L3` across all tested angles—while at smaller shot budgets ($N \lesssim 500$) or higher cut counts ($K \ge 4\text{–}6$), the exponential $\Gamma = \prod \gamma_i^2$ variance wall takes over and `RouteOrCutCompiler` automatically respects `gamma_max` to fall back cleanly to monolithic routing.

---

## Quickstart

```bash
git clone https://github.com/zach1020/route-or-cut-lightsabre.git
cd route-or-cut-lightsabre
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Minimal Example

```bash
PYTHONPATH=. python examples/quickstart.py
```

```python
from qiskit_ibm_runtime.fake_provider import FakeTorino
from route_or_cut import RouteOrCutCompiler, build_clustered_qaoa

backend = FakeTorino()
bundle = build_clustered_qaoa(p_layers=2, bridge_angle=0.20)

# Automatically discovers weak bridges and routes islands onto disjoint heavy-hex patches
compiler = RouteOrCutCompiler(backend=backend, gamma_max=10.0)
plan = compiler.compile(bundle.circuit)

print(plan.reason)
print(f"CZ: {plan.monolithic_stats['cz']} -> {plan.total_cz} | Gamma = {plan.gamma_sq:.2f}x")
for isl in plan.islands:
    print(f"Island {isl.island_id}: logical {isl.global_qubits} -> physical {isl.phys_qubits}")
```

### Run Tests & Reproduce Benchmarks

```bash
# 26 unit tests: exact <1e-14 QPD channel verification (Rzz/Rxx/Ryy/CZ/CX),
# automatic Mode B bridge discovery, Mode A inline router, & noiseless unbiasedness
PYTHONPATH=. pytest -v

# Reproduce IBM FakeTorino 8-point shot-matched RMSE benchmark (~35s)
PYTHONPATH=. python benchmarks/run_faketorino_benchmark.py

# Reproduce bridge-angle theta sweep (~4–6 min)
PYTHONPATH=. python benchmarks/run_angle_sweep.py
```

---

## Repository Layout

```text
route-or-cut-lightsabre/
├── route_or_cut/
│   ├── qpd.py          # Exact 6-channel LO QPD for Rzz, Rxx, Ryy, CZ, CX (<1e-14 verified)
│   ├── hardware.py     # IBM heavy-hex Target masking, calibration noise extraction, distances
│   ├── compiler.py     # Mode B (auto Stoer-Wagner/Fiedler + disjoint patches) & Mode A (inline SABRE)
│   ├── executor.py     # Multi-island QPD recombination & fair shot-matched Monte Carlo engine
│   ├── workloads.py    # Clustered QAOA & Clustered Trotter Ising benchmark generators
│   └── plotting.py     # Zero-dependency dark-theme SVG chart generators
├── examples/
│   └── quickstart.py
├── benchmarks/
│   ├── run_faketorino_benchmark.py
│   └── run_angle_sweep.py
├── tests/
│   ├── test_qpd.py
│   └── test_compiler.py
├── results/
│   ├── faketorino_benchmark.json
│   ├── route_or_cut_rmse.svg
│   ├── angle_sweep.json
│   └── angle_sweep.svg
└── docs/
    └── TECHNICAL_GUIDE.md
```

---

## Honest Limitations — When It Wins vs. When It Loses

| Route-or-Cut Wins When… | Stick to Monolithic Routing When… |
| :--- | :--- |
| The circuit has **modular / clustered structure** with sparse or weak-angle bridges (QAOA on modular graphs, Trotterized Ising/Heisenberg with small $\Delta t$, fragmented chemistry). | Entanglement is **dense and volume-law** across every bipartition (deep QPE, Shor, random circuits) where cutting exceeds $K \gtrsim 8\text{–}12$ full cuts. |
| You are estimating **expectation values** $\langle H \rangle$ (VQE, QAOA, physics observables). | You need **raw uncut bitstring samples** from a dense output distribution. |
| Hardware is **bias-dominated** (SWAP chains and 2Q depth severely attenuate signal). | The circuit is already tiny/shallow enough to execute at >90% fidelity monolithically. |

See [docs/TECHNICAL_GUIDE.md](docs/TECHNICAL_GUIDE.md) for the complete mathematical derivation and compiler design notes.

## License

MIT — see [LICENSE](LICENSE).
