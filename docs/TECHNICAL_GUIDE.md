# Route-or-Cut LightSABRE — Technical Guide

> **Core Idea:** Instead of forcing a NISQ router like SABRE / LightSABRE to pay heavy SWAP chains across sparse IBM heavy-hex qubits—or blindly cutting gates before knowing which ones hurt routing—**Route-or-Cut LightSABRE** unifies **hardware SWAP infidelity** and **circuit-cutting sampling overhead** in the same additive log-space currency, automatically cutting weak bridge gates *before native decomposition* so the remaining circuit splits into clean, physically disjoint heavy-hex patches.

---

## 1. Why Monolithic Routing Breaks Down on Heavy-Hex

Modern IBM superconducting processors (**Heron r1 `Torino` 133q**, **Heron r2 `Fez` 156q**, **Eagle r3 `Brisbane` 127q**) use a **heavy-hex lattice** where every physical qubit connects to only **2 or 3 neighbors**. That sparsity suppresses frequency-collision crosstalk, but creates a severe compiler bottleneck:

1. **Every non-adjacent 2-qubit interaction requires `SWAP` gates.** On IBM Heron (`{rz, sx, x, cz}`), one `SWAP` decomposes into **3 native `CZ` gates** plus single-qubit `SX` pulses.
2. **Virtual-$Z$ is free; `CZ` and 2Q depth are lethal.** `rz(θ)` is a zero-duration microwave frame shift (~0% error), while `CZ` error (~0.3%–1.5% per edge) and $T_1/T_2$ idle decoherence accumulate multiplicatively across 2Q depth.
3. **One bad cross-cluster edge poisons the entire layout.** Even when a 12-qubit circuit easily fits on a 133-qubit chip, forcing two densely connected 6-qubit clusters to interact across weak bridge gates forces LightSABRE to pack them together across noisier edges and drag qubits back and forth through heavy-hex loops.

---

## 2. Exact 6-Channel LO Quasiprobability Decomposition (QPD)

Suppose two clusters $A$ and $B$ interact through a weak parameterized gate $R_{ZZ}(\theta) = e^{-i\frac{\theta}{2} Z \otimes Z}$. We cannot replace an entangling gate with a *single* local operation, **but we can write its exact quantum channel as a signed weighted sum of 6 purely local operations** on $A$ and $B$:

$$\mathcal{U}_{R_{ZZ}(\theta)}(\rho) = \cos^2\!\frac{\theta}{2}\,(\mathcal{I}\otimes\mathcal{I}) + \sin^2\!\frac{\theta}{2}\,(\mathcal{Z}\otimes\mathcal{Z}) + \cos\frac{\theta}{2}\sin\frac{\theta}{2}\Big[\mathcal{R}_Z(+\tfrac{\pi}{2})\otimes\mathcal{M}_Z - \mathcal{R}_Z(-\tfrac{\pi}{2})\otimes\mathcal{M}_Z + \mathcal{M}_Z\otimes\mathcal{R}_Z(+\tfrac{\pi}{2}) - \mathcal{M}_Z\otimes\mathcal{R}_Z(-\tfrac{\pi}{2})\Big]$$

Every term is **100% local** (zero 2-qubit gates between $A$ and $B$):
- $\mathcal{I}$: identity.
- $\mathcal{Z}$, $\mathcal{R}_Z(\pm\pi/2)$: free virtual-$Z$ frame shifts on IBM hardware.
- $\mathcal{M}_Z(\sigma) = P_0 \sigma P_0 - P_1 \sigma P_1$: mid-circuit projective $Z$-measurement whose classical outcome bit $b \in \{0, 1\}$ multiplies that shot's observable value by $(-1)^b$.

By local Clifford conjugation, the exact same 6-channel structure extends immediately to $R_{XX}(\theta)$ (via $H \otimes H$), $R_{YY}(\theta)$ (via $H S^\dagger \otimes H S^\dagger$), $\text{CZ}$, and $\text{CX}$ (all verified to $<10^{-14}$ entrywise density-matrix error in `tests/test_qpd.py`).

### Sampling Overhead $\Gamma$ & The 1,721× Compiler IR Trap

Normalizing the signed coefficients by their $\ell_1$-norm gives:

$$\gamma(\theta) = \sum_k |c_k| = 1 + 2|\sin\theta|, \qquad \Gamma = \prod_{i \in C} \gamma(\theta_i)^2$$

Sampling branch $k$ with probability $p_k = |c_k| / \gamma$ and reweighting each shot by $\operatorname{sign}(c_k)\cdot\gamma$ produces a **100% unbiased** expectation estimator whose variance scales by $\Gamma$.

| Strategy for 2 Weak Bridges of $R_{ZZ}(0.20)$ | Per-Gate 1-Norm $\gamma$ | Total Shot Overhead $\Gamma = \prod \gamma^2$ |
| :--- | :---: | :---: |
| **Cut pre-decomposition** (`Rzz(0.20)` preserved in IR) | $1 + 2\sin(0.20) = \mathbf{1.3973}$ | **$\mathbf{3.81\times}$** |
| **Cut post-decomposition** (each `Rzz` lowered to `2 × CZ` first) | $3.0$ per `CZ` ($4$ `CZ` cuts) | **$3^{8} = \mathbf{6{,}561\times}$ (1,721× worse!)** |

**Key compiler rule:** Always preserve parameterized 2-qubit blocks (`Rzz(θ)`, `Rxx(θ)`, `Ryy(θ)`) with an exact `qpd_gamma()` query until *after* routing/cutting, deferring `{cz, ecr}` native basis translation to a post-routing pass.

---

## 3. Unified Log-Space Currency & Compiler Architectures

Both hardware survival fidelity and QPD sampling overhead are multiplicative:
- Hardware survival fidelity: $F \approx \exp\!\left(-\sum \epsilon_{\text{gate}}\right)$
- QPD sampling overhead: $\Gamma = \exp\!\left(+\sum 2\ln\gamma_i\right)$

Taking logarithms puts **SWAP infidelity** and **QPD shot overhead** into the **same additive log-space currency**.

### Mode B — Automatic Two-Phase Cut-and-Split (`RouteOrCutCompiler`)
1. **Pass 1 (Blame Profiling):** Transpile monolithically with noise-aware LightSABRE `L3` and build the logical 2-qubit interaction graph weighted by log-cut cost $2\ln\gamma(g)$ and heavy-hex routing pain.
2. **Pass 2 (Budgeted Cut Selection):** Combine exact **Stoer-Wagner minimum cut** and **Fiedler spectral sweeps** of the weighted graph Laplacian to automatically discover balanced, low-$\Gamma$ bridge cuts within the user's `gamma_max` budget (falling back cleanly to monolithic routing if no feasible cut fits).
3. **Pass 3 (Disjoint Patch Routing):** Split the pruned circuit into connected components and iteratively transpile each island onto **strictly physically disjoint** high-fidelity heavy-hex patches using IBM `Target` qubit masking.

### Mode A — Inline Opportunistic Gate-Cut (`ModeAInlineRouter`)
Runs directly inside the bidirectional SABRE routing loop with remaining log-budget $B_{\text{rem}} = \ln \Gamma_{\max}$:
1. Warm up layout with bidirectional traversal so dense local clusters settle together.
2. When no gate in Front Layer $F$ is adjacent, check candidate bridge gates $g = (u, v) \in F$ that are far apart ($\text{hops} \ge d_{\min}$) and anti-aligned with lookahead set $E$ (moving $u \to v$ worsens $H_E$).
3. Cut $g$ inline when $2\ln\gamma(g) \le B_{\text{rem}}$ and $\widehat{\Delta\mathcal{L}}_{\text{route}}(g; F, E) / (2\ln\gamma(g)) > \tau$, then relax the layout with reverse traversal ignoring cut gates.

---

## 4. Honest Bias–Variance Accounting (Shot-Matched RMSE)

For any observable $\langle H \rangle$ estimated with a fixed total shot budget $N$:

$$\text{RMSE}(N) = \sqrt{\underbrace{\big(\mathbb{E}[\hat{H}_{\text{noisy}}] - \langle H \rangle_{\text{exact}}\big)^2}_{\text{Hardware Noise Bias}^2} + \underbrace{\frac{\sigma_{\text{eff}}^2}{N}}_{\text{Shot Variance}}}$$

- **Monolithic `L3`** has lower shot variance ($\sigma_{\text{L3}}^2 / N$), **but suffers heavy noise bias** as SWAPs and 2Q depth attenuate the quantum signal toward depolarized noise.
- **Route-or-Cut** pays higher shot variance ($\approx \Gamma \cdot \sigma^2 / N$), **but slashes noise bias** by reducing `CZ` count, lowering 2Q depth, and isolating each cluster onto cleaner disjoint patches.
- **Route-or-Cut wins strictly whenever** the reduction in $\text{Bias}^2$ exceeds the extra shot variance $\Delta(\sigma^2)/N$ at shot budget $N$—and **loses** when $\Gamma$ explodes (large $\theta$ or many cuts at small $N$) or when circuits are already shallow enough to run with high monolithic fidelity.
