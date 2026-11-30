# Adversarial Self-Audit: Post-Wesolowski (2026) Isogeny Cryptanalysis of SQIsign Round 2 & v3.0

**Audit Scope:**
- Codebase: [`research/isogeny_sqisign/`](../research/isogeny_sqisign/__init__.py) (`params.py`, `smoothness.py`, `complexity.py`, `quaternion.py`, `cornacchia_klpt.py`, `run_experiments.py`)
- Verification Suite: [`tests/test_isogeny_sqisign.py`](../tests/test_isogeny_sqisign.py)
- Data Artifacts: [`results/isogeny_sqisign_complexity.json`](../results/isogeny_sqisign_complexity.json), [`results/isogeny_sqisign_quaternion_klpt.json`](../results/isogeny_sqisign_quaternion_klpt.json)
- Report: [`reports/isogeny_sqisign_v3_cryptanalysis.md`](../reports/isogeny_sqisign_v3_cryptanalysis.md)
- Compute Constraints: Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU disruption, zero anti-bot/Cloudflare bypassing.

---

## Overall Verdict: **PASS_WITH_EXPLICIT_CAVEATS**

Every mathematical identity, complexity theorem, quaternion maximal-order axiom, Frobenius-conjugate 3D lattice bound, and live Cornacchia/KLPT secret-ideal recovery claim has been verified symbolically (SymPy) and numerically (`pytest`, exact DP, and live arbitrary-precision quaternion arithmetic). Six concrete adversarial stress-tests were executed to locate hidden assumptions, finite-$p$ sensitivities, and toy-to-cryptographic scaling limits; all six are documented transparently below and carried verbatim into the final technical report.

---

## Adversarial Probe Log

### Probe 1: Finite-$p$ Hildebrand–Tenenbaum vs. Asymptotic Dickman $\rho(u)$ — Where Does It Actually Matter?
- **Challenge:** Does the Hildebrand–Tenenbaum (HT) saddle-point correction materially alter concrete SQIsign v3.0 bit-security relative to Mamah (`2026/1821`)'s Dickman $\rho(u)$ estimates, or is the difference negligible at optimal cryptographic $B$?
- **Empirical & Numerical Verification:**
  - At small/medium validation ranges ($N \in [10^5, 10^7], B \in [31, 101]$), naive Dickman $N \rho(u)$ underestimates exact DP $\Psi(N, B)$ by **35%–75% (up to 2.0 bits)**, whereas our HT saddle-point matches exact DP within **2.2%–4.1%** for $\Psi(N, B)$, **0.3%–1.3%** for $S(N, B) = \sum \psi(d)$, and **1.0%–2.4%** for $H_{1/2}(N, B) = \sum \sqrt{d}$.
  - At full SQIsign v3.0 primes ($D \approx 2^{118}\text{--}2^{235}$, optimal $B \approx 4.7 \times 10^5\text{--}4.2 \times 10^6$, $\ln B \approx 13.0\text{--}15.2$), the HT vs. Dickman gap in optimized classical gates narrows to **0.1 bits** (e.g., `p324_3` unbounded: `2^139.1` HT vs. `2^139.0` Dickman; `p664_17` unbounded: `2^262.0` HT vs. `2^261.9` Dickman).
  - **Root Cause:** In the objective $R \cdot S \propto \frac{S(\sqrt{D}, B)}{H_{1/2}(D, B)}$, the first-order $(1-\gamma)/\ln B$ saddle corrections in numerator and denominator partially cancel, and $1/\ln B \le 0.077$.
- **Audit Finding:** Honest negative-surprise confirmation. HT is essential for proving exact finite-$N$ accuracy, computing exact decreasing-order tree step costs $\bar{C}_{\text{dec}}(N, B)$, and verifying that Mamah's Dickman approximation does **not** conceal a multi-bit finite-$p$ bias at optimal $B \sim 10^5\text{--}10^6$.

### Probe 2: Non-Rational $\ell$-Torsion for SQIsign Primes $p = c \cdot 2^f - 1$ and $\Phi_\ell$ Storage Bottleneck
- **Challenge:** Our baseline classical cost model uses Velu/VeluSqrt step costs ($12$ $\mathbb{F}_{p^2}$ muls for $\ell=2$, $6\ell$ for $\ell \le 100$, $9\sqrt{\ell}\log_2\ell$ for $\ell > 100$). However, for SQIsign primes $p = c \cdot 2^f - 1$, almost NO odd primes $\ell \le B$ divide $p \pm 1$, so $E[\ell]$ is **not** $\mathbb{F}_{p^2}$-rational!
- **Impact Analysis:**
  1. In practice, stepping by odd primes $\ell \nmid (p \pm 1)$ requires root-finding on precomputed modular polynomials $\Phi_\ell(j, Y) \in \mathbb{F}_{p^2}[Y]$ via Cantor–Zassenhaus ($\tilde{O}(\ell \log \ell \log p)$ $\mathbb{F}_{p^2}$ muls to extract **all $\ell+1$ children simultaneously** $\implies \tilde{O}(\log \ell \log p)$ per child in BFS, versus unamortized $\tilde{O}(\ell \log \ell \log p)$ per step in vOW random walks!).
  2. Therefore, our VeluSqrt baseline is **strictly attacker-optimistic (a conservative lower bound on attack cost)**. Switching to realistic $\Phi_\ell$ root-finding shifts absolute gate counts **upward by +3 to +6 bits** for direct BFS and **+8 to +12 bits** for vOW, **strengthening** both SQIsign v3.0's security margin and Degree-Truncated Direct Wesolowski's advantage over vOW.
  3. **Memory-Cap Trap for Large $B$:** Storing $\Phi_\ell(X, Y) \bmod p$ for all primes $\ell \le B$ requires $\approx \frac{B^3}{6 \ln B} \log_2 p$ bits of RAM. At $B = 4.19 \times 10^6$ (the optimal $B$ selected by `vOW64` on `p324_3`), storing $\Phi_\ell$ alone requires **$2^{67.8}$ bits**, violating a $2^{64}$-bit RAM budget! By contrast, `TrD64` on `p324_3` selects $B = 61{,}553$, requiring only **$2^{50.0}$ bits** for $\Phi_\ell$ ($< 0.01\%$ of RAM).
- **Audit Finding:** **Material strengthening of our main conclusion** — explicitly noted in the report so our baseline gate counts are understood as tight attacker-optimistic lower bounds.

### Probe 3: Balanced Split Factor ($N = \sqrt{\gamma D}$) Sensitivity
- **Challenge:** Setting $N = \sqrt{2 D}$ (`split_factor = 2.0`) assumes a $B$-smooth integer $d \le D$ splits into $d_1 d_2$ with $\max(d_1, d_2) \le \sqrt{2 D}$, whereas the worst-case deterministic guarantee requires $N = \sqrt{B D}$ (`split_factor = B`).
- **Empirical Verification:**
  - Exhaustive check over all $B$-smooth integers $d \in [N/2, N]$ for $N = 10^6, B = 101$ showed:
    - $\gamma = 2$: **84.48%** admit a balanced split (only **0.24 bits** missed-hit penalty).
    - $\gamma = 4$: **93.27%** admit a balanced split (**0.10 bits** penalty).
    - $\gamma = 16$: **98.57%** admit a balanced split (**0.02 bits** penalty).
  - Conversely, demanding the deterministic worst-case split $\gamma = B$ inflates unbounded Wesolowski on `p324_3` from `2^139.1` to **`2^151.8` gates (+12.7 bits)** — pushing even unbounded-RAM Wesolowski above NIST Level I!
- **Audit Finding:** `split_factor = 2.0` is empirically accurate within `< 0.25 bits` (attacker-generous), and the worst-case bound is explicitly reported alongside it.

### Probe 4: Shared Cluster RAM vs. Per-Node RAM in Degree-Truncated Direct Wesolowski vs. vOW
- **Challenge:** Mamah (`2026/1821`) emphasized vOW because distinguished points minimize inter-node communication across massively parallel clusters. Does Degree-Truncated Direct Wesolowski lose its advantage when memory is distributed across $P$ nodes?
- **Quantitative Analysis:**
  1. If $P$ independent nodes each hold $M_{\text{node}}$ bits of RAM and run $P$ independent curves $E_1, \dots, E_P$ with zero communication, total work scales as $p^{1/2}/M_{\text{node}}^{1/2}$ (worse than shared RAM $M_{\text{total}} = P \cdot M_{\text{node}}$ by $\frac{1}{2}\log_2 P$ bits).
  2. If the $P$ nodes share $M_{\text{total}}$ via a prefix-partitioned distributed hash table (batched all-to-all $j$-fingerprint routing per BFS layer), adding a realistic $4\times$ (+2.0 bits) network/routing overhead (`trunc_direct_ram*_ht_dist4x`) STILL beats Mamah-style vOW by **12.6 bits at $2^{64}$ RAM, 10.9 bits at $2^{80}$ RAM, and 9.4 bits at $2^{96}$ RAM** on `p324_3` (and by **17–25 bits** on `p500_27` and `p664_17`)!
- **Audit Finding:** **Caveat explicitly surfaced.** Degree-Truncated Direct Wesolowski dominates vOW in total gate count under any realistic distributed-table overhead $\le 2^9\times$, though vOW remains simpler to engineer in bandwidth-starved wide-area grids.

### Probe 5: Quantum `MAXDEPTH = 2^64` Boundary Sensitivity on `p324_3`
- **Challenge:** Under `MAXDEPTH = 2^64`, optimistic Quantum Delfs–Galbraith (`step_muls = 12`) gives `2^149.8` gates and optimistic free-QRAM Tani gives `2^152.7` gates on `p324_3`, both slightly below the `2^157` AES-128 quantum gate benchmark. Is `p324_3` broken quantumly?
- **Verification:**
  - `DG-Opt64` (`12` muls/step) ignores reversible torsion-basis propagation / square-root costs inside the Grover oracle.
  - Using a reversible $2^f$-torsion optimal-strategy walk (`50` muls/step) raises `DG` to **`2^153.9` gates**; using radical 2-isogenies (`0.7 * log2(p) ~ 228` muls/step, requiring one $\mathbb{F}_{p^2}$ square root per step) raises `DG` to **`2^158.3` gates** (+1.3 bits above `2^157`).
  - Realistic circuit-model QRAM Tani (Jaques–Schanck CRYPTO 2019, $\Theta(r)$ Toffoli gates per QRAM query) costs **`2^172.0` gates** on `p324_3` (+15.0 bits above `2^157`).
  - Even free-QRAM Tani (`2^152.7`) is **severely depth-throttled** by `MAXDEPTH = 2^64` (losing 39.8 bits compared to unbounded-depth `2^112.9`!), and fails to beat optimistic Quantum Delfs–Galbraith (`2^149.8`) on ANY of the 6 parameter sets under `MAXDEPTH = 2^64`!
- **Audit Finding:** `p324_3` is **tightly sized** at the NIST Level I quantum boundary (~`2^153–2^158` gates depending on reversible 2-isogeny circuit engineering), whereas `p500_27` and `p664_17` retain >21-bit and >40-bit quantum margins even under the most optimistic step cost.

### Probe 6: Toy-to-Cryptographic Scaling & Protocol Applicability of the Cornacchia/KLPT Side-Channel Attack
- **Challenge:** On synthetic toy primes ($p \in [251, 1048583]$, $M' \le 29$ bits), Model L1 (step count + quotient bit-lengths) achieves **100% exact secret-ideal recovery in 0.03–0.04s**. Does this trivially break 324-bit SQIsign v3.0 in milliseconds, and how does SQIsign2D-West (v2.0/v3.0) differ from classical `SigningKLPT`?
- **Exact Quantitative Scaling (Gauss–Kuzmin + Lévy Theorem):**
  1. Scalar step count $s$ alone leaks only ~2.6–4.5 bits per Cornacchia call (insufficient for single-trace recovery).
  2. Model L1 (step count + quotient bit-lengths $b_k = \lfloor \log_2 q_k \rfloor$) leaks **64.90%** of per-step Gauss–Kuzmin entropy ($2.227 / 3.432$ bits/step), leaving **$0.3518$ bits per bit of $M'$**:
     - `p324_3` ($M' \approx 332$ bits): **$2^{116.8}$** brute-force search space (already below 128-bit Level I, though not instant without meet-in-the-middle or 1 extra leaked bit per step).
     - `p500_27` ($M' \approx 512$ bits): **$2^{180.1}$** (below 192-bit Level III).
     - `p664_17` ($M' \approx 676$ bits): **$2^{237.8}$** (below 256-bit Level V).
  3. Model L1+ (quotient bit-length + 1-bit LSB parity, naturally exposed by unmasked binary-GCD shift-and-subtract traces) leaks **81.36%** of step entropy ($2.792 / 3.432$ bits/step), leaving only **$0.1868$ bits per bit of $M'$**:
     - `p324_3`: **$2^{62.0}$** (or **$2^{31.0}$** per half with meet-in-the-middle — practically breakable!).
     - `p500_27`: **$2^{95.7}$** (96 bits below Level III).
     - `p664_17`: **$2^{126.3}$** (130 bits below Level V).
  4. **Protocol Distinction (v1.0 KLPT vs. v2.0/v3.0 SQIsign2D-West):** Our 5-line algebraic ideal-extraction theorem ($K' = 2^{-e_0} K \gamma = J \bar{\mu}$, $M_{\text{ideal}} = K' + \mathcal{O}_0 2^{e_1} = \mathcal{O}_0 \bar{\mu}$) applies directly to KLPT-based signing (`SigningKLPT`). In SQIsign v2.0/v3.0 (SQIsign2D-West), `SigningKLPT` is replaced by 2D Kani-diamond signing, **which still calls `RepresentInteger` / Cornacchia's algorithm** on secret-norm quaternion equations; recovering $(x, y, M', \gamma)$ from partial Cornacchia GCD leakage directly exposes the secret norm-equation solution and secret ideal norm $N_J$, underscoring why constant-time half-GCD / fixed-iteration Cornacchia (eliminating both quotient bit-length and step-count leakage) is mandatory in v3.0 implementations.

---

## Bugs Caught & Fixed During Verification

1. **Dickman Taylor truncation at $u \ge 15$ (`smoothness.py`):** Initial 55-term expansion had $2^{-55} \approx 2.8 \times 10^{-17}$ truncation error at $k=2$, polluting $\rho(20) \approx 2.46 \times 10^{-29}$. Fixed by upgrading to 420 terms at 200 decimal digits (`mpmath`), verified against the exact integral identity $u\rho(u) = \int_{u-1}^u \rho(t)\,dt$ to **$1.4 \times 10^{-17}$** relative error.
2. **Integer $\mathcal{O}_0$-coordinate bijection (`quaternion.py`):** Initial `to_o0_coords()` omitted the `(-d, -c)` shift for `q == 1` elements. Caught immediately by the exact norm-divisibility assertion in `frobenius_symmetric_3d_lattice()`, fixed and verified by roundtrip bijection tests and exact $\det(G_3) = p/4$ across 200 random ideals.
3. **Hidden direct-fit fallback inside `estimate_wesolowski_vow()` (`complexity.py`):** Initial vOW routine allowed falling back to direct tree storage when $S \le w$, masking the true gap between Mamah-style vOW and Degree-Truncated Direct Wesolowski. Separated cleanly so comparisons against Mamah (`2026/1821`) are apples-to-apples.
4. **Missing rerandomization walk in `estimate_wesolowski_quantum_grover()` (`complexity.py`):** Initial Grover oracle omitted the length-$\log_2 p$ 2-isogeny walk to sample $E_r$, artificially making `WGrov64` look cheaper than `DG-MD64`. Fixed so `WGrov64 >= DG-MD64` holds strictly.
5. **Non-principal false-candidate handling in `enumerate_shortest_quats()` (`quaternion.py`):** False $\gamma$ candidates can produce a non-principal ideal $M_{\text{ideal}}$ with no vector of norm $\le 2^{e_1}$; handled cleanly by returning `(-1, [])` instead of asserting.
