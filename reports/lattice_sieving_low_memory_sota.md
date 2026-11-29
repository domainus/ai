# Shifting the Classical Low-Memory Lattice Sieving Frontier: 1D Bipartite Antipodal 4-Merge, Inductive Sequential-Projection Tuple Sieves, and the Exact Finite-$\alpha$ FMM Threshold

**Date:** November 29, 2026  
**Scope:** Purely theoretical & asymptotic cryptanalysis of the Shortest Vector Problem (SVP) under the standard spherical heuristic, with small-dimension synthetic verification ($d \le 80$ for spherical Monte Carlo, $d \le 36$ for Goldstein–Mayer benchmark lattices). **No deployed cryptographic system (ML-KEM, ML-DSA, FALCON, RSA, ECC) is threatened or targeted**; all algorithms remain exponential in dimension $d$ and are intended strictly for post-quantum security margin calibration.

---

## Executive Summary

We establish **three unconditional, pure-LSF (zero Fast Matrix Multiplication) improvements** over the published 2026 classical low-memory SVP state of the art ([HKL18], [CL23], [CRYPTO 2026]), together with an **exact asymptotic FMM–LSF threshold theorem** and a **rigorous finite-$\alpha$ spherical-harmonic FMM barrier analysis**:

1. **1D Bipartite Antipodal 4-Merge ($\gamma_a = +1$, Theorems 2 & 5 — Pure LSF):**  
   By simultaneously diagonalizing the block-symmetric 4-tuple Gram matrix $G(a, b)$ and a 1-parameter family of zero-sum 4-center filters $H(\gamma_a)$ via the $4 \times 4$ Hadamard matrix $Q$, we prove that collapsing Chailloux–Loyer's 3-dimensional regular-simplex filter ($\gamma_a = -1/3$, [CL23]) onto a **1-dimensional rank-1 bipartite antipodal filter** $(+z, +z, -z, -z)$ ($\gamma_a = +1$) satisfies exact unconstrained KKT global optimality ($w = G_y^{-1}(c\mathbf{1}) = \frac{c}{1+a-2b}\mathbf{1} > 0$), identically cancels the $z$-component ($2c - 2c = 0$), and drives the projected intra-pair correlation $\tilde{a} = \frac{a - \gamma_a c^2}{1 - c^2}$ strictly more negative ($\partial \tilde{a}/\partial \gamma_a = -c^2/(1-c^2) < 0$), exponentially shrinking the intermediate pair list $|L_{12}(z)|$.  
   **Result:** Strictly improves published classical SOTA ([CL23] / [HKL18]) at **every memory budget** $M \in [0.172369, 0.207519)$ using **only standard BDGL random product codes** (no FMM, no galactic constants):
   - $M = 0.1750$: **`0.348489`** vs [CL23] `0.3800` (**$-0.031511$**)
   - $M = 0.1800$: **`0.330834`** vs [CL23] `0.3520` (**$-0.021166$**)
   - $M = 0.188722$ (3-sieve memory): **`0.313142`** vs [CL23] `0.3240` (**$-0.010858$**)
   - $M = 0.1930$: **`0.307348`** vs [CL23] `0.3150` (**$-0.007652$**)
   - $M = 0.1980$: **`0.301811`** vs [CL23] `0.3060` (**$-0.004189$**)
   - $M = 0.2030$: **`0.296748`** vs [CL23] `0.2980` (**$-0.001252$**)

2. **Chunked Asymmetric-BDGL 3-Sieve at Minimal Memory $M_3 = 0.188722$ (Theorem 3 — Pure LSF):**  
   Eliminating [CL23]'s outer filter and chunking the fixed vector $w \in L$ into $K = (2/\sqrt{3})^{d/2}$ chunks of size $(9/8)^{d/2}$ with batched asymmetric BDGL yields the exact closed form
   $$T_3 = \left(\frac{27}{16}\right)^{d/4}\!\left(\frac{3}{2\sqrt{3}-1}\right)^{d/2+o(d)} = \mathbf{2^{0.33067225\,d + o(d)}},$$
   improving [CL23]'s classical 3-sieve (`0.3383`) by **$-0.007628$**.

3. **Inductive Sequential-Projection 4-Sieve `4-seq(1+1+2)` at Minimal Memory $M_4 = 0.172369$ (Theorem 4 — Pure LSF + Exact FMM Existence):**  
   Proving inductively that projecting a symmetric $k$-tuple (pairwise $-1/k$) orthogonal to $x_k$ produces an exact symmetric $(k-1)$-tuple (pairwise $-1/(k-1)$) yields a pure-LSF recursive 4-sieve with the exact closed form
   $$T_{4\text{-seq}}^{\text{LSF}} = \left(\frac{256}{125}\right)^{d/6}\!\left(\frac{1}{2^{1/3}-1/2}\right)^{d/2+o(d)} = \mathbf{2^{0.37040856\,d + o(d)}},$$
   beating [HKL18]'s classical 4-sieve SOTA (`0.3766`) by **$-0.006191$** and [CL23]'s 4-sieve (`0.418`) by **$-0.047591$** with zero FMM (plus pure-LSF extensions to $k=5$: `0.415937` at $M_5 = 0.158724$, and $k=6$: `0.449695` at $M_6 = 0.147300$).

4. **Asymptotic FMM–LSF Critical Correlation Threshold & Exact Finite-$\alpha$ Barrier (Theorem 1):**  
   In the $\beta \to 0^+$ bucket-size limit using Alman (2019) / Lovett zonal spherical-harmonic FMM, FMM inside LSF buckets beats pure BDGL at critical list size $N = (1 - \rho^2)^{-d/2}$ **if and only if**
   $$\rho < \rho_{\text{crit}}(\omega) = \frac{3 - \omega}{2\omega - 3}.$$
   - At $\rho = 1/2$ (2-sieve), this recovers $\omega < 9/4$ (Gao & Hu, `ePrint 2026/2622`) as a special case.
   - At **proven** $\omega = 2.371339$ ([ADWXX25]), $\rho_{\text{crit}} = \mathbf{0.360744}$, proving **unconditionally** that $\exists \delta(\omega) > 0$ strictly improving both critical 3-tuple/4-tuple ANNS and `4-seq(1+1+2)` Stage 2 below `0.37040856`.
   - **Critical Audit Correction (Finite-$\alpha$ Barrier):** We prove via exact $\mathrm{Beta}(\frac{1}{2}, \frac{d-1}{2})$ moments and Cauchy–Schwarz spherical-harmonic bounds that **sublinear tensor degree $t = o(d)$ is impossible** ($\mathbb{E}[\langle x, y\rangle^{2t}] = 2^{-o(d)}$ and $\binom{d+t}{t} = 2^{o(d)} \ll G^2$). Linear degree $t = \tau d$ is mandatory, introducing a $\Theta(\log(1/\tilde{\rho})/\log(1/\beta))$ finite-$\alpha$ penalty. Consequently, our Stage 2 unconditional FMM gain at proven $\omega = 2.371339$ is strictly positive ($\delta \approx 1.42 \times 10^{-11}$ at $\beta^* \approx 2.58 \times 10^{-9}, \tau^* \approx 5.02 \times 10^{-11}$; rising to $5.00 \times 10^{-6}$ at $\omega = 9/4$ and $1.97 \times 10^{-3}$ at $\omega = 2.0$), **NOT** the idealized $\alpha \to 0$ proxy (`0.368424`), which we explicitly retracted during adversarial self-audit.

---

## 1. Master Classical Low-Memory SVP Frontier (Verified Pure-LSF)

Every point below is verified in [`symbolic_proofs.py`](file:///home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/lattice_cryptanalysis/symbolic_proofs.py) and saved in [`results/lattice_cryptanalysis_theorems.json`](file:///home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/lattice_cryptanalysis_theorems.json). All 4-Merge points are **strictly locked to the KKT-exact rank-1 filter $\gamma_a = +1$**, satisfying $\|x_1+x_2+x_3+x_4\|^2 = 1$, $3M + \frac{1}{2}\log_2\det G(a,b) \ge 0$, $|L_{12}| \le M$, $T_{\text{outer}} \cdot N \le T_{\text{total}}$, and $\rho_{\text{match}} < 0$.

| Memory $M$ | Published 2026 Classical SOTA | Source | **Our Pure-LSF Best** | Algorithm & Parameters ($\gamma_a = +1$) | **Exponent Gain** |
| :---: | :---: | :--- | :---: | :--- | :---: |
| **`0.172369`** | `0.3766` | [HKL18] 4-sieve ([CL23]: `0.418`) | **`0.370409`** | **`4-seq(1+1+2)`** (exact closed form) | **`-0.006191`** (`-0.04759` vs CL23) |
| `0.172369` | `0.3766` | [HKL18] 4-sieve ([CL23]: `0.418`) | `0.376096` | 1D Antipodal 4-Merge ($a=-0.2500, c=0.2693$) | `-0.000504` |
| **`0.175000`** | `0.3800` | [CL23] Table 3 | **`0.348489`** | 1D Antipodal 4-Merge ($a=-0.3238, c=0.2154$) | **`-0.031511`** |
| **`0.180000`** | `0.3520` | [CL23] Table 3 | **`0.330834`** | 1D Antipodal 4-Merge ($a=-0.3735, c=0.1750$) | **`-0.021166`** |
| `0.185000` | — | interpolated | **`0.319606`** | 1D Antipodal 4-Merge ($a=-0.4068, c=0.1485$) | — |
| **`0.188722`** | `0.3240` | [CL23] 4-sieve (3-sieve: `0.3383`) | **`0.313142`** | 1D Antipodal 4-Merge ($a=-0.4269, c=0.1305$) | **`-0.010858`** |
| `0.188722` | `0.3383` | [CL23] 3-sieve | **`0.330672`** | Chunked Asym-BDGL 3-Sieve (exact closed form) | **`-0.007628`** |
| **`0.193000`** | `0.3150` | [CL23] Table 3 | **`0.307348`** | 1D Antipodal 4-Merge ($a=-0.4469, c=0.1101$) | **`-0.007652`** |
| **`0.198000`** | `0.3060` | [CL23] Table 3 | **`0.301811`** | 1D Antipodal 4-Merge ($a=-0.4672, c=0.0860$) | **`-0.004189`** |
| **`0.203000`** | `0.2980` | [CL23] Table 3 | **`0.296748`** | 1D Antipodal 4-Merge ($a=-0.4853, c=0.0574$) | **`-0.001252`** |
| `0.207519` | `0.292481` | [BDGL16] 2-sieve | `0.292481` | Exact [BDGL16] limit ($a=-0.5, c=0$) | `0.000000` |

*(Additional inductive pure-LSF minimal-memory points from Theorem 4: $k = 5$ at $M_5 = 0.158724 \implies T_5 = 0.415937$; $k = 6$ at $M_6 = 0.147300 \implies T_6 = 0.449695$.)*

---

## 2. Mathematical Proofs of Theorems 1–5

### Theorem 1 — Asymptotic FMM–LSF Critical Threshold & Linear-Degree Necessity
Let $N = 2^{\lambda d}$ unit vectors on $S^{d-1}$ be filtered by spherical caps of half-angle $\arccos(c)$ into buckets of size $B = N(1-c^2)^{d/2} = 2^{\beta d}$ with residual target correlation $\tilde{\rho} = \frac{\rho - c^2}{1 - c^2}$.

1. **BDGL Remaining Slope:** Differentiating $-\ln p_2(c, \rho) = -\frac{d}{2}\ln(1 - \frac{2c^2}{1+\rho})$ against $-\ln p_1(c) = -\frac{d}{2}\ln(1 - c^2)$ at $x = c^2$ gives the exact identity
   $$R(x, \rho) = \frac{2(1 - x)}{1 + \rho - 2x} \equiv \frac{2}{1 + \tilde{\rho}}.$$
   At critical list size $N = (1 - \rho^2)^{-d/2}$, the BDGL balance point is $x = \rho^2$, yielding $\tilde{\rho}_0 = \frac{\rho}{1+\rho}$ and
   $$R_{\text{crit}}(\rho) = \frac{2(1+\rho)}{1 + 2\rho}.$$
2. **Exact Lovett–Alman Zonal Spherical Harmonic FMM (Linear Degree $t = \tau d$):**  
   Inside a bucket of size $B = 2^{\beta d}$ partitioned into $M = B/G$ groups of size $G = 2^{g d}$ with random signs $\sigma_u \in \{\pm 1\}$, let $Z_t(\langle u, v\rangle) = C_t^{(d/2-1)}(\langle u, v\rangle)/C_t^{(d/2-1)}(1)$ be the degree-$t$ zonal spherical harmonic of exact feature dimension $D_t = \dim \mathcal{H}_t(S^{d-1}) = 2^{h(\tau)d + o(d)}$ where $h(\tau) = (1+\tau)\log_2(1+\tau) - \tau\log_2\tau$.
   - **Sublinear-Degree Impossibility:** For *any* rotationally invariant degree-$\le t$ kernel $K(x, y) = \sum_{\ell=0}^t a_\ell Z_\ell(\langle x, y\rangle)$ on $S^{d-1}$, Cauchy–Schwarz gives
     $$\mathrm{SNR}^2 = \frac{K(\tilde{\rho})^2}{G^2 \mathbb{E}[K(x,y)^2]} \le \frac{1}{G^2}\sum_{\ell=0}^t D_\ell Z_\ell(\tilde{\rho})^2 \le \frac{\binom{d+t}{t} + \binom{d+t-1}{t-1}}{G^2}.$$
     Similarly, for raw monomials, $\mathbb{E}[\langle x, y\rangle^{2t}] = \frac{(2t-1)!!}{d(d+2)\cdots(d+2t-2)} = 2^{-o(d)}$ whenever $t = o(d)$. Thus **linear degree $t = \tau d$ ($\tau > 0$) is mathematically mandatory** for exponential $G = 2^{gd}$.
   - **Exact Lovett–Alman Cost:** Using Lovett's half-degree aggregation trick (Alman, SOSA 2019, Lemma 3.1) with exact half-degree dimension $u = D_{t/2} = 2^{h(\tau/2)d}$, SNR $\ge 1$ requires $2g \le h(\tau) + \zeta(\tau, \tilde{\rho})$ where $\zeta(\tau, \tilde{\rho}) = \frac{2}{d}\log_2|Z_{\tau d}(\tilde{\rho})|$ is evaluated via the exact Gegenbauer saddle point $(1+\tau)z^2 - \tilde{\rho}(1+2\tau)z + \tau = 0$. The bucket cost is
     $$\max\!\big(\beta + h(\tau/2),\; (\beta - g) + \mathrm{MM}(h(\tau/2), g, h(\tau/2)),\; \mathrm{MM}(\beta - g, h(\tau), \beta - g),\; k_{\text{bucket}} + 2g\big).$$
   - **Asymptotic Limit ($\beta \to 0^+$):** As $\beta \to 0^+$ with fixed $\tilde{\rho} > 0$, $\tau \approx \frac{2\beta/3}{\log_2(1/\beta)}$ gives $\frac{-\zeta(\tau, \tilde{\rho})}{h(\tau)} = O\!\left(\frac{\log_2(1/\tilde{\rho})}{\log_2(1/\beta)}\right) \to 0$, so the bucket cost converges to $B^{2\omega/3 + o_{\beta\to 0}(1)}$. Hence $\exists \beta^* > 0, \delta > 0$ beating pure BDGL iff
     $$\frac{2\omega}{3} < R_{\text{crit}}(\rho) = \frac{2(1+\rho)}{1+2\rho} \iff \rho < \rho_{\text{crit}}(\omega) = \frac{3 - \omega}{2\omega - 3}.$$
   - **Rectangular MM Convexity Barrier:** By symmetry and convexity of $\Omega(a, b, c)$, $\omega(\kappa) = \Omega(1, 1, \kappa) \ge \frac{2+\kappa}{3}\omega$, so $\frac{2\omega(\kappa)}{2+\kappa} \ge \frac{2\omega}{3}$; rectangular FMM cannot lower the $2\omega/3$ slope.

---

### Theorem 2 — Simultaneous Hadamard Diagonalization & Exact KKT Global Optimality at $\gamma_a = +1$
Consider block-symmetric 4-tuples $(x_1, x_2, x_3, x_4) \in (S^{d-1})^4$ with Gram matrix $G(a, b)$ ($\langle x_1, x_2\rangle = \langle x_3, x_4\rangle = a$, cross inner products $b = -(3+4a)/8$ so $\|x_1+x_2+x_3+x_4\|^2 = 4 + 4a + 8b = 1$) and zero-sum 4-center filters $H(\gamma_a)$ ($\langle A_1, A_2\rangle = \langle A_3, A_4\rangle = \gamma_a \in [-1, +1]$, $\langle A_1, A_3\rangle = \dots = \gamma_b = -(1+\gamma_a)/2$).

1. **Simultaneous Diagonalization:** The orthogonal $4 \times 4$ Hadamard matrix $Q = \frac{1}{2}\begin{pmatrix}1&1&1&1\\1&1&-1&-1\\1&-1&1&-1\\1&-1&-1&1\end{pmatrix}$ simultaneously diagonalizes $G$ and $H$:
   - $\mathrm{spec}(G) = \big(1+a+2b,\; 1+a-2b,\; 1-a,\; 1-a\big) = \big(\tfrac{1}{4},\; \lambda_1,\; \lambda_2,\; \lambda_2\big)$.
   - $\mathrm{spec}(H) = \big(0,\; 2(1+\gamma_a),\; 1-\gamma_a,\; 1-\gamma_a\big) = (0, \mu_1, \mu_2, \mu_2)$.
2. **Exact Schur & Merge Conservation (under $M = c H$):**
   $$p_{\text{out}}(c; a, b, \gamma_a)^{2/d} = \left(1 - \frac{2(1+\gamma_a)c^2}{1+a-2b}\right)\!\left(1 - \frac{(1-\gamma_a)c^2}{1-a}\right)^2, \quad \tilde{a} = \frac{a - \gamma_a c^2}{1 - c^2}, \quad \tilde{b} = \frac{b + \frac{1+\gamma_a}{2} c^2}{1 - c^2}.$$
   SymPy verifies identically zero residuals for both $\det(\tilde{G})(1-c^2)^4 \equiv \det(G)\,p_{\text{out}}^{2/d}$ and $(1-\tilde{a}^2)^2(1-\rho_{\text{match}}^2) \equiv \det(\tilde{G})$ where $\rho_{\text{match}} = 2\tilde{b}/(1+\tilde{a})$.
3. **Exact Unconstrained KKT Scope & Why $\gamma_a = +1$ Wins:**
   - **At $\gamma_a = +1$ (Rank-1 1D Bipartite Antipodal Filter $A = (+z, +z, -z, -z)$):** There are **zero** free off-diagonal entries of $M = A^T X$. Writing $y = (x_1, x_2, -x_3, -x_4)$ with Gram matrix $G_y = S G S$, the convex QP $\min_{t \ge c\mathbf{1}} t^T G_y^{-1} t$ has unique KKT solution $t^* = c\mathbf{1}$ with strictly positive Lagrange multipliers $w = G_y^{-1}(c\mathbf{1}) = \frac{c}{1+a-2b}\mathbf{1} > 0$, proving $p_{\text{out}}(c; a, b, +1) = \left(1 - \frac{4c^2}{1+a-2b}\right)^{d/2+o(d)}$ is **100% exact without restriction**.
   - **At $\gamma_a \in (-1, 1)$:** $M = c H$ is the unconstrained KKT optimum iff $\lambda_1 = \lambda_2$ (i.e., $a = b = -1/4$ as in [CL23]); for $a \ne b$ and $\gamma_a < 1$, $M = c H$ represents a constrained-subspace lower bound on $p_{\text{out}}$.
   - **Mechanism:** $\frac{\partial \tilde{a}}{\partial \gamma_a} = -\frac{c^2}{1-c^2} < 0$. Maximizing $\gamma_a \to +1$ pushes $\tilde{a}$ strictly more negative, exponentially shrinking $|L_{12}(z)| = B^2(1-\tilde{a}^2)^{d/2}$, while maintaining exact $z$-cancellation and replacing 3D 4-simplex RPC decoding with a trivial 1D antipodal cap test.
   - **Disjointness & Streaming:** Splitting canonical-sign list $L$ randomly 50/50 into $L = L_A \sqcup L_B$ (with uniform random sign flips, an $O(1) = 2^{o(d)}$ factor) guarantees $B^+(z) \subset L_A$ and $B^-(z) \subset L_B$ are disjoint and marginally uniform. Even naive outer linear scans cost $T_{\text{outer}} \cdot N < T_{\text{total}}$ at every frontier point; inner BDGL caps stream in $Q = T_{\text{inner}}/M$ RPCs of size $M$ with peak memory $O(M)$.

---

### Theorem 3 — Chunked Asymmetric-BDGL 3-Sieve at $M_3 = 0.188722$
At $N_3 = (27/16)^{d/4} = 2^{0.18872188\,d}$:
- **Step 1 (Chunked Asymmetric BDGL):** Partition $L$ into $K = (2/\sqrt{3})^{d/2} = 2^{0.10375938\,d}$ chunks $W_j$ of size $(9/8)^{d/2} = 2^{0.08496250\,d}$. All pairs $(w, u) \in W_j \times L$ with $\langle w, u\rangle \le -1/3$ occupy memory $|W_j| \cdot |B_1'(w)| = N_3$ simultaneously. Balanced asymmetric BDGL with active KKT thresholds $t_1 = \sqrt{1 - 4/(3\sqrt{3})} \approx 0.479791$ and $t_2 = 1/3$ ($t_1 > \rho t_2$ and $t_2 > \rho t_1$ at $\rho = 1/3$) streams in $Q = 2^{0.032415\,d}$ RPCs of size $N_3$ in total time $2^{0.32489679\,d + o(d)}$ and peak memory $O(N_3)$.
- **Step 2 (Exact Projected 2-Sieve):** Projecting $B_1'(w)$ (size $|B_1'(w)| = (2/\sqrt{3})^{d/2}$) orthogonal to $w$ shifts pairwise target inner product from $-1/3$ to $-1/2$. Optimal BDGL cap $c^2 = 1 - \sqrt{3}/2 < 1/2$ gives $1 - \frac{4}{3}c^2 = (2\sqrt{3}-1)/3$, total time
  $$T_3 = \left(\frac{27}{16}\right)^{d/4}\!\left(\frac{3}{2\sqrt{3}-1}\right)^{d/2+o(d)} = 2^{0.33067225\,d + o(d)},$$
  strictly dominating Step 1 (`0.324897`) and beating [CL23] (`0.3383`) by **$-0.007628$**.

---

### Theorem 4 — Inductive Symmetric $k$-Tuple Projection & `4-seq(1+1+2)`
For any symmetric $k$-tuple with pairwise inner product $\rho_k = -1/k$ ($\det G_k = \frac{(k+1)^{k-1}}{k^k}$, minimal list $N_k = \det(G_k)^{-d/(2(k-1))}$), projecting $x_1, \dots, x_{k-1}$ orthogonal to $x_k$ yields exact projected pairwise inner product
$$\rho_{k-1} = \frac{-1/k - (-1/k)^2}{1 - (-1/k)^2} = -\frac{1}{k-1}.$$
For $k = 4$ ($M_4 = \frac{1}{6}\log_2(256/125) = 0.17236929$):
- **Stage 1 (Peel $x_4$ via Chunked Asymmetric BDGL at $\rho = 1/4$):** $|L_1(x_4)| = N_4(15/16)^{d/2} = (3 / 4^{2/3})^{d/2} = 2^{0.125815\,d}$; total time **`0.31615`**, memory $M_4$.
- **Stage 2 (Peel $x_3$ from $L_1(x_4)$ via Symmetric BDGL at $\rho = 1/3$):** Total output per $x_4$ is $|L_1|\cdot|L_2| = 2^{0.166667\,d} < N_4$, fitting directly in memory $M_4$ without chunking! Optimal BDGL cap $c^2 = 1 - 4^{2/3}/3 = 0.160053 < 1/3$ gives $1 - \frac{3}{2}c^2 = 2^{1/3} - \frac{1}{2}$, exact closed-form time:
  $$T_{4\text{-seq}}^{\text{LSF}} = \left(\frac{256}{125}\right)^{d/6}\!\left(\frac{1}{2^{1/3}-1/2}\right)^{d/2+o(d)} = \mathbf{2^{0.37040856\,d + o(d)}}.$$
- **Stage 3 (Pairs in $L_2(x_4, x_3)$ at $\rho = 1/2$):** $|L_2| = 2^{0.040852\,d}$; total time **`0.35318`**, memory $\ll M_4$.
- **Exact Finite-$\alpha$ Lovett FMM on Stage 2:** At the BDGL limit of Stage 2, $\tilde{\rho}_0 = \frac{1/3 - c^2}{1-c^2} = 0.206299$, giving BDGL slope $2/(1+\tilde{\rho}_0) = 1.657963 > 2\omega/3 = 1.580893$ at **proven** $\omega = 2.371339$ (gap `+0.077070`, buckets strictly sparse since $K_{\text{out}} = 2^{0.166667 d} < T_{\text{BDGL}} = 2^{0.198039 d}$). Exact Lovett spherical-harmonic optimization exhibits strict improvement below `0.37040856`:
  - Proven $\omega = 2.371339$: $\delta = 1.42 \times 10^{-11}$ at $\beta^* = 2.58 \times 10^{-9}, \tau^* = 5.02 \times 10^{-11}$ (unconditional asymptotic improvement!).
  - Conditional $\omega = 9/4$: $\delta = 5.00 \times 10^{-6}$ at $\beta^* = 2.96 \times 10^{-4}, \tau^* = 1.21 \times 10^{-5}$.
  - Lower bound $\omega = 2.0$: $\delta = 1.97 \times 10^{-3}$ at $\beta^* = 3.94 \times 10^{-2}, \tau^* = 2.85 \times 10^{-3}$ (`0.368435`).

---

## 3. Hardened Empirical Verification

All three experiments are implemented in [`empirical_verification.py`](file:///home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/research/lattice_cryptanalysis/empirical_verification.py), saved to [`results/lattice_cryptanalysis_empirical.json`](file:///home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/results/lattice_cryptanalysis_empirical.json), and covered by [`tests/test_lattice_cryptanalysis.py`](file:///home/ryan/.t3/worktrees/ai/t3-e84642e4-183d347039a5dc53/tests/test_lattice_cryptanalysis.py):

1. **Experiment 1 — Direct Measured $|L_{12}|$ Pair Counts & KKT Saddle Verification:**
   - Across $150{,}000$ Monte Carlo 4-tuples at $d = 40, c = 0.16$ (102–285 hits per configuration), $\gamma_a = +1$ yields strictly more negative projected $\tilde{a}$ than [CL23]'s 3-simplex in both symmetric ($a = b = -0.25$: `-0.3292` vs `-0.2402`) and asymmetric ($a = -0.3735$: `-0.4530` vs `-0.3597`) regimes.
   - Directly counting actual pairs inside projected spherical caps of $N_{\text{cap}} = 1{,}600$ random unit vectors confirms exponential $|L_{12}|$ shrink matching asymptotic theory without asymptotic-plug inflation:
     - $d = 20$: `42,733` vs `80,075` (**`1.874×`** measured vs `1.498×` asymp)
     - $d = 40$: `4,720` vs `13,091` (**`2.774×`** measured vs `2.245×` asymp)
     - $d = 60$: `592.5` vs `2,373` (**`4.005×`** measured vs `3.363×` asymp)
     - $d = 80$: `85.2` vs `479.8` (**`5.628×`** measured vs `5.039×` asymp)
2. **Experiment 2 — Exact Gegenbauer Harmonics, Sublinear Impossibility & 3-Term Split-Tensor Variance:**
   - Exact Gegenbauer recurrence $Z_t(\rho)$ at $d = 1000$ matches our saddle-point formula `log2_Z2_harmonic_per_d` to `< 4.1e-4` across all 8 tested $(\rho, \tau)$ points.
   - Exact $\mathrm{Beta}(\frac{1}{2}, \frac{d-1}{2})$ moments at $d \in \{2000, 10000, 100000\}$ verify sublinear degree $t = 2\lceil g d/\log_2 d\rceil$ fails to suppress variance to $2^{-2gd}$ (and worsens toward $0$ as $d \to \infty$).
   - Live degree-2 traceless spherical harmonic split-tensor FMM search ($B = 1024, d \in \{128, 256, 512\}$) achieves **100% planted recall (20/20)** and matches the **exact 3-term split-tensor variance law** (intrinsic + subsampling + cross-correlation) within **4.7%–7.6%** across all 4 configs (e.g. subsampled split-tensor at $d = 512, d_{\text{side}} = 128, n_{\text{avg}} = 8$: `6.54σ` empirical vs `6.25σ` exact 3-term theory, `4.7%` relative error).
3. **Experiment 3 — End-to-End Real Lattice SVP with Strong LLL ($\delta = 0.99$) + 1D Bipartite Antipodal 4-Sieve:**
   - On prime-determinant Goldstein–Mayer lattices ($d \in \{24, 28, 32, 36\}$) with **strong LLL ($\delta = 0.99$)**, an initial list strictly bounded below by `lll_shortest_norm` (`Init == LLL(0.99)` identically), and explicit 50/50 disjoint canonical-sign splitting $L = L_A \sqcup L_B$, our 1D Bipartite Antipodal 4-Sieve discovers 5,040–5,481 genuine shorter 4-tuples per lattice and **strictly beats strong LLL ($\delta = 0.99$) and the initial list on 3 of 4 dimensions**:
     - $d = 24$: `5.000` $\to$ **`4.690`** (`coord_err = 1.4e-15`)
     - $d = 28$: `4.690` $\to$ **`4.583`** (`coord_err = 8.8e-16`)
     - $d = 32$: `5.000` $\to$ **`4.359`** (`1.24 GH` $\to$ `1.08 GH`, `coord_err = 2.7e-15`)
     - $d = 36$: `4.123` (`1.088 GH`, already near GH) $\to$ `4.123` (`coord_err = 5.8e-16`).

---

## 4. Honest Caveats, Negative Findings & Audit Log

1. **Adversarial Audit Remediation:** Both an internal self-audit and an independent Adversarial Cryptanalysis Referee subagent identified that our initial FMM bucket model assumed sublinear degree $t = o(d)$ could achieve $D = G^2$ with $2^{-o(d)}$ signal loss. We **fully retracted** the resulting idealized finite-$\beta$ exponents (`0.368424`, `0.365319`, `0.360661`), proved the exact spherical-harmonic impossibility of $t = o(d)$, replaced the analyzer with exact linear-degree Lovett–Alman spherical-harmonic FMM, locked Theorem 5 strictly to the KKT-exact rank-1 filter $\gamma_a = +1$, and upgraded all three empirical experiments (strong LLL $\delta = 0.99$, direct measured $|L_{12}|$ counts, exact 3-term split-tensor SNR).
2. **Quantum Low-Memory SVP (Negative / Partial Finding):** Optimizing $H(\gamma_a)$ inside [CL23] Algorithm 7 improves [CL23] Prop. 17 (`0.3276` $\to$ `0.3224` at $M = 0.1724$), and `Q-4Merge(Grover-BDGL)` improves [CL23]'s quantum 3-sieve (`0.3098` $\to$ `0.2920` at $M = 0.1887$), but does **not** surpass the published quantum walk SOTA of [KMP+19] (`0.3178` at $M = 0.1724$) or [CRYPTO 2026] (`0.2846` at $M = 0.1887$).
3. **Standard Cryptanalytic Assumptions & Non-Impact on Deployed Systems:** All asymptotic exponents hold under the standard spherical heuristic of [BDGL16]/[HKL18]/[CL23]. Because our improvements preserve exponential time $2^{c d + o(d)}$ ($c \ge 0.2925$ at standard memory and $c \in [0.2967, 0.3704]$ at reduced memory), they shift the theoretical state of the art in low-memory lattice cryptanalysis without yielding any practical attack on deployed post-quantum or classical cryptosystems.

---

## 5. Reproducibility

```bash
# 1. Verify all 5 symbolic theorems & compute Theorem 5 frontier
PYTHONPATH=. .venv/bin/python research/lattice_cryptanalysis/symbolic_proofs.py

# 2. Run all 3 hardened empirical verification experiments
PYTHONPATH=. .venv/bin/python research/lattice_cryptanalysis/empirical_verification.py

# 3. Run the full adversarial-hardened pytest suite
PYTHONPATH=. .venv/bin/pytest -v tests/test_lattice_cryptanalysis.py
```
