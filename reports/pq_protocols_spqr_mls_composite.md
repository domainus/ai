# Post-Quantum Protocol & Composite Standard Cryptanalysis: Signal SPQR Triple Ratchet, PQ-MLS TreeKEM (ETK 2025/229), RFC 10073 Parallel Composites vs CFRG Silithium/Mothma, and draft-ietf-hpke-pq

**Date:** 2026-11-29  
**Branch:** `research/pq-protocols-spqr-mls-composite`  
**Compute Environment:** Strictly CPU-only exact cryptographic arithmetic ($\mathrm{GF}(2^{16})$, $\mathrm{GF}(2^{128})$, NIST P-256, RFC 8032 Ed25519, RFC 7748 X25519, FIPS 203 ML-KEM-768 NTT, FIPS 204 $q=8380417$ Fiat-Shamir-with-Aborts, FIPS 197 + NIST SP 800-38D AES-128-GCM), discrete-event simulation, and SymPy symbolic verification  
**Verification Status:** 17/17 `pytest` tests passing · 6/6 SymPy symbolic proofs verified · 7/7 programmatic adversarial self-audits passing · All live PoCs verified against exact protocol and primitive implementations

---

## Executive Summary

Real-world post-quantum cryptography (PQC) deployment depends not merely on standalone NIST primitive hardness (`ML-KEM`, `ML-DSA`), but on **protocol-level composition**: sparse erasure-coded ratcheting in Signal's **SPQR Triple Ratchet** (Oct 2025), asynchronous group key agreement with external operations in **PQ-MLS / RFC 9420 TreeKEM** (`ETK`, ePrint 2025/229), PKIX/TLS/MLS hybrid signatures in **RFC 10073** vs CFRG nested/bound constructions (**Mothma**, **Silithium**), and post-quantum **HPKE** (`draft-ietf-hpke-pq`, `-03` to `-05`) under **ML-KEM** binding failures (Schmieg, ePrint 2024/523).

We construct an end-to-end, live CPU cryptographic verification and cryptanalysis suite testing every protocol assumption directly—without mocked primitives—and establish **six principal findings**:

1. **Signal SPQR Erasure-Code PCS Healing-Delay & Stealthy Selective-Drop Starvation (Pillar 1):**
   - Verified on a live $\mathrm{GF}(2^{16})$ systematic Cauchy-Reed-Solomon codec reconstructing exact 1,184-byte `ML-KEM-768` encapsulation keys ($k_{\text{ek}}=29$) and 1,088-byte ciphertexts ($k_{\text{ct}}=26$) at 42-byte chunks: SPQR reduces peak per-message header bloat by **23.75×** (`48 B` vs `1,140 B`), but widens the baseline post-quantum Post-Compromise Security (PCS) healing window by **27.5×** (`55` vs `2` SPQR-carrying chunks; `108` vs `2` total bidirectional messages in 1:1 turn-taking due to strict `ek -> ct` phase serialization).
   - **Mid-Epoch Compromise Amplification:** A device compromise uniformly distributed over an ongoing SPQR epoch requires $\frac{3K-1}{2(1-p)}$ messages (`82.27` mean / `107` p95 at $p=0$; `164.07` mean / `220` p95 at $p=0.50$, **1.49× mean / 1.98× worst-case** over epoch-aligned compromise).
   - **Stealthy Minority-Direction Starvation (Theorem 1D):** Under asymmetric chat ($b_A : b_B = 10:1$), an active network adversary constrained to a stealthy **8% global drop budget** who targets exclusively the minority responder's packets pushes Bob's effective drop rate to `88%`, inflating exposed conversation messages from `340.9` (uniform 8%) to **`2,403.5` messages** (**7.05×** selective-drop amplification; **218.5×** over dense ML-KEM). Once $\delta \ge \delta^* = \frac{b_B}{b_A + b_B}$ (`9.09%` at 10:1; `4.76%` at 20:1), PQ PCS suffers **100% permanent starvation** ($\infty$) while classical DH still heals in 1 RTT (expanding specifically the quantum harvest-now-decrypt-later window).
   - **Adaptive Hardening:** Dynamically scaling minority-turn chunks up to `256 B` ($k_{\text{ct}}: 26 \to 5$) achieves a **4.00×** honest speedup (`308 -> 77` msgs) and **5.02×** reduction under targeted 8% drops (`2,403.5 -> 478.9` msgs).

2. **PQ-MLS / RFC 9420 TreeKEM `ETK` (2025/229) Growing-Group Phase Transition at $f_{\text{ext}} = 50\%$ & Blanking Bandwidth Explosion (Pillar 2):**
   - Modeling exact RFC 9420 Left-Balanced Binary Ratchet Trees with adversary taint tracking confirms that without fresh PSKs (`ETK`), **100% of consecutive external commits preserve full `epoch_secret` and `external_secret` compromise**, expanding steady-state PCS healing time by exact factor $\frac{1}{1 - f_{\text{ext}}}$ (`1.94×` observed vs `2.00×` theory at $f_{\text{ext}}=0.50$; `3.94×` vs `4.00×` at $f_{\text{ext}}=0.75$).
   - **New Phase Transition (Theorem 2B):** In an unbounded growing MLS group where external joins append leaves at rate $f_{\text{ext}}$, the single-leaf PCS survival function decays only polynomially as $(1 + f_{\text{ext}} t / N_0)^{-(1-f_{\text{ext}})/f_{\text{ext}}}$, yielding exact mean $\frac{N_0}{1 - 2 f_{\text{ext}}}$ for $f_{\text{ext}} < \frac{1}{2}$ (empirically `48.84` vs `48.0` theory at $N_0=24, f_{\text{ext}}=0.25$) and **diverging to $\mathbb{E}[T_{\text{heal}}] = +\infty$ for $f_{\text{ext}} \ge 0.50$** (observed `11.79×` / p95 `2,945` epochs at $f_{\text{ext}}=0.50$, and `48.33×` / p95 capped at `5,000` epochs at $f_{\text{ext}}=0.75$).
   - **ETK$^{\text{PSK}}$ Qualification (Audit 4):** Injecting a fresh PSK immediately heals `epoch_secret` and resets `external_secret` in **1 epoch**, protecting subsequent external commits, **but does not heal compromised leaf keys**—a subsequent non-PSK internal commit still re-taints `epoch_secret` until compromised leaves update or are removed.
   - **PQ-MLS Blanking Explosion:** External churn ($f_{\text{ext}}=0.75$) inflates copath resolution from ideal $\log_2(1024)=10$ to **`53.66` mean (`106.8` p95) ciphertexts** (`5.37×`), pushing single-Commit `UpdatePath` payloads from `2.02 KB` (`X25519`) to **`69.73 KB`** (`ML-KEM-768`) and **`71.75 KB`** (`X-Wing`, `34.5×` classical MLS).

3. **Live RFC 9420 EUF-CMA vs SUF-CMA Group-Split PoC Connecting Pillars 2 and 3:**
   - Because RFC 9420 hashes raw `signature` bytes inside both `ProposalRef` (Section 5.2) and `confirmed_transcript_hash` (Section 8.2), malleating **only** the signature of an honest Commit under **ECDSA-P256** (FIPS 186-5 verifier), **RFC 10073 `ML-DSA + ECDSA-P256`** (classically), or **RFC 10073 `ML-DSA + Ed25519`** (post-Shor) causes two honest group partitions to **both accept the same Commit as valid yet derive incompatible `epoch_secret`s**—permanently splitting the MLS group without forging any message. Strict RFC 8032 Ed25519 (classically), `Mothma`, `Silithium`, and `Dual-SUF-Hybrid` block the split 100%.

4. **RFC 10073 Parallel Composite SUF-CMA Breaks & Adversarial Discovery of `Silithium` PQ-Broken MSIS Vulnerability (Pillar 3):**
   - Live CPU PoCs across 25 trials confirm **25/25** classical `(r, n-s)` SUF-CMA breaks on RFC 10073 `ML-DSA + ECDSA-P256`, **25/25** post-Shor quantum SUF-CMA breaks on **both** RFC 10073 low-S ECDSA and RFC 10073 Ed25519 (while honestly confirming **EUF-CMA is still retained** for new messages), and **25/25** literal-`M'` key-reuse component strips (demonstrating why RFC 10073 provides only *weak* non-separability).
   - **Adversarial Audit Discovery (PoC 3D):** While both CFRG `Mothma` and `Silithium` achieve **25/25** post-Shor SUF-CMA defense, **neither** survives a PQ-broken adversary: `Mothma` falls 25/25 to outer ML-DSA re-signing, and **`Silithium` falls live to an MSIS perturbation** ($\|\Delta z\|_\infty = 1, \|\Delta w\|_\infty = 1 < \beta = 24$) that preserves `HighBits(A z - c t)` and hence keeps the shared challenge $c$ and Schnorr response $(R, s_{\text{EC}})$ completely unchanged!
   - **Zero-Overhead Hardening (`Dual-SUF-Hybrid` / Chained-Silithium):** Binding $R \to \sigma_{\text{PQ}} = \mathrm{ML\text{-}DSA}(M \parallel R) \to c_{\text{EC}} = H(M \parallel R \parallel \sigma_{\text{PQ}}) \to s_{\text{EC}}$ blocks **25/25** post-Shor attacks, **25/25** PQ-broken re-sign/MSIS attacks, and **100%** MLS group splits at **zero extra wire bytes** over `Silithium` (`+65 B` over ML-DSA-65, `3,374 B` total).

5. **Live FIPS 203 `ML-KEM-768` Schmieg (`2024/523`) `MAL-BIND` Breaks & `X-Wing` HSM Boundary Propagation (Pillar 4):**
   - On a bit-exact pure-Python **FIPS 203 `ML-KEM-768`** implementation (`ek=1,184 B, dk=2,400 B, ct=1,088 B`), replacing only the 32-byte cached $h = H(ek)$ slot inside expanded $dk_2$ breaks **both `MAL-BIND-K-PK` and `MAL-BIND-K-CT` simultaneously** with full FO re-encryption **passing** (`K_1 == K_2` for $ek_1 \ne ek_2, c_1 \ne c_2$).
   - **Seed-Storage Nuance (PoC 4B & Audit 6):** Storing 64-byte `(d || z)` seeds blocks `h`-injection (`MAL-BIND-K-CT`), **yet still breaks `MAL-BIND-K-PK`** on any rejecting ciphertext whenever two keys share $z$ because FIPS 203's $J(z \parallel c)$ omits $H(ek)$. Mixing $H(ek)$ into $J$ or deriving $(d, z)$ from a single 32-byte master seed eliminates the collision.
   - **X-Wing Expanded-Key HSM Boundary Propagation (PoC 4C):** Because `X-Wing` (`MLKEM768-X25519`, `KEM_ID=0x647a`) omits $ek_M$ and $ct_M$ from its outer `SHA3-256` combiner, calling an expanded-key FIPS 203 ML-KEM HSM beneath X-Wing propagates `h`-injection straight into **HPKE AEAD key collisions**. Switching to a **Full-Transcript Combiner** (`QSF / HPKE-FullBind`) blocks propagation unconditionally.

6. **Live Multi-Recipient `PQ-HPKE` AES-128-GCM $\mathrm{GF}(2^{128})$ Key-Commitment Collision (Pillar 4):**
   - Verified bit-for-bit against **NIST SP 800-38D Test Case 2**, our $\mathrm{GF}(2^{128})$ Invisible-Salamanders solver constructs **10/10** single 48-byte ciphertexts + 128-bit GCM tags (e.g., tag `d8fbe5fcad44bdaece0952ffc66f9ba5`) that pass AES-128-GCM authentication under **two independent real `ML-KEM-768` HPKE recipients** while decrypting to `"APPROVE_PAY_9999"` for Recipient 1 and `"REJECT__PAY_0000"` for Recipient 2. Appending an exporter-derived `key_commit_tag` blocks **10/10** collisions.

---

## 1. Formal Mathematical Theorems & SymPy Symbolic Verification

All six structural theorems below are symbolically verified via SymPy in [`adversarial_audit.py`](../research/pq_protocols/adversarial_audit.py) (`6/6` passing).

### Theorem 1 (SPQR Mid-Epoch Amplification & Stealthy Minority-Direction Starvation)
Let an SPQR epoch require $K = k_{\text{ek}} + k_{\text{ct}}$ erasure chunks ($k_{\text{ek}} = \lceil |\text{ek}|/C \rceil$, $k_{\text{ct}} = \lceil |\text{ct}|/C \rceil$) under i.i.d. packet drop rate $p \in [0, 1)$.
1. **Clean & Mid-Epoch Expectations (SymPy Proof 1):** An epoch-aligned compromise heals in $M_{\text{full}} \sim \mathrm{NB}(K, 1-p)$ messages with $\mathbb{E}[M_{\text{full}}] = \frac{K}{1-p}$. A state compromise distributed uniformly across all $K$ positions $u \in \{1, \dots, K\}$ of an in-flight epoch (leaving $K-u$ tainted chunks plus a fresh $K$-chunk epoch) heals in:
   $$\mathbb{E}[M_{\text{mid}}] = \frac{1}{K}\sum_{u=1}^{K}\frac{2K-u}{1-p} = \frac{3K-1}{2(1-p)} \xrightarrow[K \to \infty]{} \frac{3}{2}\,\mathbb{E}[M_{\text{full}}] \quad \left(\frac{82}{55} = 1.4909\times \text{ at } K=55\right),$$
   with strictly interior ($u \in \{1,\dots,K-1\}$) mean $\frac{3K}{2(1-p)}$ and worst-case $(2K-1)/(1-p)$.
2. **Asymmetric Selective-Drop Starvation Threshold (SymPy Proof 2):** In burst-asymmetric chat $(b_A, b_B)$ with $r = b_A / b_B \ge 1$, an adversary with global drop budget $\delta \in (0, 1)$ targeting exclusively Bob's replies achieves $p_B^{\text{eff}}(\delta) = \min\!\left(1, \delta(1+r)\right)$. Permanent PQ starvation ($p_B^{\text{eff}} = 1$) occurs at the exact critical drop budget:
   $$\delta^* = \frac{b_B}{b_A + b_B} = \frac{1}{1+r}, \qquad \mathcal{A}_{\text{ct}}(\delta, r) = \frac{1 - \delta}{1 - \delta(1+r)} \quad (\delta < \delta^*),$$
   strictly increasing in $r$ ($\frac{\partial \mathcal{A}_{\text{ct}}}{\partial r} = \frac{\delta(1-\delta)}{(1-\delta(1+r))^2} > 0$).

### Theorem 2 (PQ-MLS `ETK` Steady-State Expansion & Growing-Group $f_{\text{ext}} = 1/2$ Phase Transition)
Consider an RFC 9420 TreeKEM group under `ETK` (`ePrint 2025/229`) with $k$ compromised leaves, initial size $N_0$, internal uniform updates at rate $1 - f_{\text{ext}}$, and external commits without PSK at rate $f_{\text{ext}} \in [0, 1)$.
1. **Steady-State Coupon-Collector Expansion:** Under constant-size churn ($N(t) = N_0$), expected epochs until all $k$ compromised leaves heal is $\mathbb{E}[E_{\text{heal}}^{\text{steady}}] = \frac{N_0 H_k}{1 - f_{\text{ext}}}$ (exact multiplier $\frac{1}{1 - f_{\text{ext}}}$ over internal-only TreeKEM).
2. **Growing-Group Phase Transition (SymPy Proof 3):** When external joins append leaves ($N(t) = N_0 + f_{\text{ext}} t$), the single-leaf healing hazard rate $h(t) = \frac{1 - f_{\text{ext}}}{N_0 + f_{\text{ext}} t}$ yields polynomial survival $S(t) = \left(1 + \frac{f_{\text{ext}} t}{N_0}\right)^{-(1-f_{\text{ext}})/f_{\text{ext}}}$. Integrating $S(t)$ over $[0, \infty)$ establishes a sharp phase transition at $f_{\text{ext}} = \frac{1}{2}$:
   $$\mathbb{E}[T_{\text{heal}}^{\text{growing}}] = \begin{cases} \dfrac{N_0}{1 - 2 f_{\text{ext}}} & \text{if } 0 \le f_{\text{ext}} < \frac{1}{2}, \\[8pt] +\infty & \text{if } f_{\text{ext}} \ge \frac{1}{2}. \end{cases}$$

### Theorem 3 (ECDSA Algebraic Malleability & Dual-SUF-Hybrid Uniqueness — SymPy Proof 4)
Over a prime-order elliptic curve group $\langle G \rangle$ of order $n$:
1. Every valid ECDSA signature $(r, s)$ with $s \equiv k^{-1}(z + r \cdot sk) \pmod n$ has a distinct valid twin $(r, n-s)$ yielding scalar $u_1' + u_2' \cdot sk \equiv -k \pmod n$ and point $-kG = (x_{kG}, -y_{kG})$ with identical $x$-coordinate $r$, breaking SUF-CMA of FIPS 186-5 ECDSA and RFC 10073 `ML-DSA + ECDSA`.
2. In `Dual-SUF-Hybrid` ($R = kG$, $\sigma_{\text{PQ}} = \mathrm{ML\text{-}DSA}(pk_{\text{bind}} \parallel M \parallel R)$, $c_{\text{EC}} = H(pk_{\text{bind}} \parallel M \parallel R \parallel \sigma_{\text{PQ}}) \bmod n$, $s_{\text{EC}} = k + c_{\text{EC}} sk \bmod n$), fixing $(R, \sigma_{\text{PQ}})$ uniquely determines $s_{\text{EC}} \bmod n$ (zero sign ambiguity), while mutating either $R$ breaks PQ security and mutating $\sigma_{\text{PQ}}$ breaks EC-Schnorr security—yielding **Dual-Resilient SUF-CMA**.

### Theorem 4 (ML-KEM Expanded-Key FO Cancellation & $\mathrm{GF}(2^{128})$ Salamanders Invertibility — SymPy Proofs 5–6)
1. **ML-KEM `h`-Injection (SymPy Proof 6):** Setting the cached hash field $h_{\text{cache}}$ in expanded $dk_2^*$ to $H(ek_1)$ and crafting $c_2 = \mathrm{K\text{-}PKE.Enc}(ek_2, m, r_1)$ where $(K_1, r_1) = G(m \parallel H(ek_1))$ identically satisfies $\mathrm{ReEnc}(ek_2, \mathrm{Dec}(dk_{\text{PKE},2}, c_2), r_1) = c_2$ and outputs $K_1$, simultaneously breaking `MAL-BIND-K-PK` and `MAL-BIND-K-CT`.
2. **Multi-Recipient AES-GCM Collision Existence (SymPy Proof 5):** In characteristic 2, $H_1^2 \oplus H_2^2 = (H_1 \oplus H_2)^2 \ne 0$ whenever $H_1 \ne H_2$, guaranteeing an exact unique $O(1)$ compensating ciphertext block $C_2 \in \mathrm{GF}(2^{128})$ equating the 128-bit GHASH tags of any two distinct HPKE recipients.

---

## 2. Pillar 1: Signal SPQR Triple Ratchet Discrete-Event Cryptanalysis

All Pillar 1 experiments are implemented in [`spqr_simulator.py`](../research/pq_protocols/spqr_simulator.py) and logged in [`pq_protocols_spqr.json`](../results/pq_protocols_spqr.json).

### Live $\mathrm{GF}(2^{16})$ Systematic Cauchy-Reed-Solomon Verification
Constructing $\mathrm{GF}(2^{16}) = \mathbb{F}_2[x]/(x^{16}+x^{12}+x^3+x+1)$ (verified exact multiplicative order $65{,}535 = 3 \times 5 \times 17 \times 257$) with systematic Cauchy parity rows $C_{r,j} = ((k+r) \oplus j)^{-1}$ reconstructs exact 1,184-byte `ML-KEM-768` `ek` ($k_{\text{ek}}=29$) and 1,088-byte `ct` ($k_{\text{ct}}=26$) with **0 bit errors** under: (i) 45% random drops + arbitrary shuffling, (ii) 15-packet contiguous burst erasure + full reversal, and (iii) **20/20** randomized fuzz subsets including a pure-parity subset with **zero** systematic chunks (Audit 2).

### Experiment 1A: i.i.d. Loss Sweep — SPQR (42B) vs Dense ML-KEM-768 (`trials = 4,000`)

| Drop Rate $p$ | SPQR Aligned Mean | SPQR Aligned p95 | Theory Rel. Err | SPQR Mid-Epoch Mean | SPQR Mid-Epoch p95 | Dense ML-KEM Mean | SPQR / Dense Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | `55.00` | `55.0` | `0.00%` | `82.27` | `107.0` | `2.00` | **27.5×** |
| `0.05` | `57.89` | `61.0` | `0.00%` | `86.40` | `112.0` | `2.11` | **27.5×** |
| `0.10` | `61.16` | `66.0` | `0.07%` | `91.50` | `119.0` | `2.22` | **27.5×** |
| `0.20` | `68.74` | `76.0` | `0.02%` | `101.47` | `134.0` | `2.51` | **27.4×** |
| `0.30` | `78.59` | `88.0` | `0.02%` | `116.42` | `155.0` | `2.84` | **27.7×** |
| `0.50` | `110.14` | `127.0` | `0.13%` | `164.07` | `220.0` | `4.05` | **27.2×** |
| `0.70` | `183.47` | `219.0` | `0.08%` | `272.23` | `369.0` | `6.67` | **27.5×** |

### Experiment 1B: Burst Asymmetry, Stealthy 8% Selective-Drop Starvation, & Adaptive Hardening

| Chat Ratio $b_A : b_B$ | Starvation Budget $\delta^*$ | SPQR Honest ($p=0$) | Dense ($p=0$) | SPQR Unif. 8% | SPQR Targeted 8% ($p_B^{\text{eff}}$) | Selective Amp. | Hardened 256B ($p=0$) | Hardened 256B (Targ. 8%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1:1` | `50.00%` | `108.0` | `2.0` | `117.9` | `118.1` (`0.16`) | `1.00×` | `108.0` (`1.00×`) | `117.7` |
| `2:1` | `33.33%` | `120.0` | `3.0` | `130.1` | `144.9` (`0.24`) | `1.11×` | `81.0` (`1.48×`) | `93.4` |
| `5:1` | `16.67%` | `186.0` | `6.0` | `203.7` | `329.4` (`0.48`) | `1.62×` | `66.0` (`2.82×`) | `99.1` |
| **`10:1`** | **`9.09%`** | **`308.0`** | `11.0` | `340.9` | **`2,403.5` (`0.88`)** | **`7.05×`** | **`77.0` (`4.00×`)** | **`478.9`** |
| **`20:1`** | **`4.76%`** | **`567.0`** | `21.0` | `612.5` | **`12,600+` (`1.00`, 100% STALL)** | **`>20.6×` ($\infty$)** | **`126.0` (`4.50×`)** | `12,600+` ($p_B=1$) |

*Reordering Buffer Stress Test:* Under 70% packet reordering (`max_jitter=60`), a naive bounded-window erasure decoder ($W=36$) suffers an **8.60×** delay blowup (`822.5` vs `95.7` msgs, `28.0%` stall rate), confirming that Signal SPQR's unbounded epoch accumulator is architecturally mandatory.  
*Honest Calibration (Audit 1):* Signal's Triple Ratchet retains 1-RTT classical X25519 DH healing; SPQR's amplification specifically widens the **post-quantum / HNDL exposure window**, not classical-adversary security.

![Signal SPQR Triple Ratchet PCS Healing & Adversarial Amplification](figures/pq_protocols_spqr_healing.png)

---

## 3. Pillar 2: PQ-MLS / RFC 9420 TreeKEM & `ETK` (ePrint 2025/229)

All Pillar 2 models and live PoCs are implemented in [`mls_treekem_etk.py`](../research/pq_protocols/mls_treekem_etk.py) and logged in [`pq_protocols_mls_etk.json`](../results/pq_protocols_mls_etk.json).

### Experiment 2A: `ETK` External-Commit PCS Window Expansion ($N_0 = 32, k_{\text{comp}} = 2$, `trials = 400`)

| External Fraction $f_{\text{ext}}$ | Steady Theory $\frac{1}{1-f_{\text{ext}}}$ | Steady Observed (Epochs / Mult.) | Growing Observed (Epochs / Mult.) | Growing p95 (Epochs) | Regime |
|---:|---:|---:|---:|---:|---|
| `0.00` | `1.00×` | `49.3` (`1.00×`) | `47.6` (`0.97×`) | `123.2` | Internal-only baseline |
| `0.10` | `1.11×` | `52.4` (`1.06×`) | `63.5` (`1.29×`) | `183.0` | Sub-critical ($f < 0.5$) |
| `0.25` | `1.33×` | `64.2` (`1.30×`) | `94.9` (`1.92×`) | `276.0` | Sub-critical ($f < 0.5$) |
| **`0.50`** | **`2.00×`** | `95.6` (`1.94×`) | **`581.7` (`11.79×`)** | **`2,945.2`** | **Critical Phase Transition ($\mathbb{E}=\infty$)** |
| **`0.75`** | **`4.00×`** | `194.5` (`3.94×`) | **`2,384.4` (`48.33×`)** | **`5,000.0` (cap)** | **Super-critical Divergent ($\mathbb{E}=\infty$)** |

**`ETK` vs `ETK^PSK` State-Machine Verification:**
- Without PSK (`ETK`): **5/5** consecutive external commits following leaf-0 compromise remain fully compromised (`epoch_secret_tainted = True`, `external_secret_tainted = True`).
- With fresh PSK (`ETK^PSK`): Epoch 1 heals **immediately** (`epoch_secret_tainted = False`) and resets `external_secret`, keeping Epoch 2's subsequent external commit healed—**however (Audit 4)**, Epoch 3's non-PSK internal commit by an honest member encrypts to unhealed leaf 0 and **re-taints `epoch_secret`** until leaf 0 updates or is removed.

### Experiment 2B: PQ-MLS Blanking/Resolution Blowup & Commit Bandwidth

| Group Size $N$ | $f_{\text{ext}}$ | Mean Copath CTs (p95) | Blowup vs $\log_2 N$ | X25519 Commit (KB) | ML-KEM-768 Commit (KB) | X-Wing Commit (KB) | PQ / Classical Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `16` | `0.00` | `4.00` (`4.0`) | `1.00×` | `0.28` | `10.03` | `10.31` | `35.7×` |
| `16` | `0.75` | `8.20` (`13.0`) | `2.05×` | `0.41` | `14.49` | `14.91` | `35.1×` |
| `64` | `0.00` | `6.00` (`6.0`) | `1.00×` | `0.41` | `14.47` | `14.88` | `35.6×` |
| `64` | `0.75` | `22.28` (`34.8`) | `3.71×` | `0.92` | `31.77` | `32.68` | `34.7×` |
| `256` | `0.00` | `8.00` (`8.0`) | `1.00×` | `0.53` | `18.91` | `19.44` | `35.6×` |
| **`256`** | **`0.75`** | **`29.25` (`57.0`)** | **`3.66×`** | `1.20` | **`41.49`** | **`42.68`** | **`34.7×`** |
| `1024` | `0.00` | `10.00` (`10.0`) | `1.00×` | `0.66` | `23.34` | `24.00` | `35.6×` |
| **`1024`** | **`0.75`** | **`53.66` (`106.8`)** | **`5.37×`** | `2.02` | **`69.73`** | **`71.75`** | **`34.5×`** |

### Experiment 2C: Live RFC 9420 EUF-CMA vs SUF-CMA Group-Split PoC
Delivering an honest Commit with original signature $\sigma_A$ to Partition A and malleated signature $\sigma_B \ne \sigma_A$ to Partition B:
- **ECDSA-P256 (FIPS 186-5):** Both accept (`True`), `ProposalRef` diverges, `confirmed_transcript_hash` diverges, **`epoch_secret` splits** (`8b6a903149665d2e...` vs `27eb38facc221cfb...`).
- **RFC 10073 `ML-DSA + ECDSA-P256` (classical):** Both accept, **`epoch_secret` splits**.
- **RFC 10073 `ML-DSA + Ed25519` (post-Shor):** Both accept, **`epoch_secret` splits**.
- **Strict RFC 8032 Ed25519 (classical), `Mothma`, `Silithium`, `Dual-SUF-Hybrid`:** **100% split blocked** (and lax Ed25519 omitting $S < L$ is shown live to fail!).

![PQ-MLS TreeKEM ETK PCS Window & Bandwidth Audit](figures/pq_protocols_mls_etk.png)

---

## 4. Pillar 3: RFC 10073 Parallel Composite Signatures vs CFRG `Mothma`, `Silithium` & Hardened `Dual-SUF-Hybrid`

All Pillar 3 primitives (pure-Python NIST P-256, RFC 8032 Ed25519, and $q=8380417$ Fiat-Shamir-with-Aborts ML-DSA) and live PoCs are implemented in [`composite_signatures.py`](../research/pq_protocols/composite_signatures.py) and logged in [`pq_protocols_composite_sigs.json`](../results/pq_protocols_composite_sigs.json).

### Live Cryptanalytic PoC Summary (`25/25` Trials Across Every Construction)

| Hybrid Construction | ML-DSA-65 Sig Size | Classical EUF-CMA | Classical SUF-CMA | Post-Shor SUF-CMA | PQ-Broken SUF-CMA | Key-Reuse Non-Separability | Live PoC Result |
|---|---:|:---:|:---:|:---:|:---:|---|---|
| Naive Parallel (`ML-DSA + ECDSA`) | `3,373 B` | **HOLDS** | BROKEN | BROKEN | BROKEN | None (25/25 raw strip) | Breaks all SUF & strip |
| **RFC 10073 (`ML-DSA + ECDSA-P256`)** | `3,381 B` | **HOLDS** | **BROKEN (`25/25`)** | **BROKEN (`25/25`)** | BROKEN | Weak (`25/25` $M'$ strip) | $(r, n-s)$ breaks SUF; EUF retained |
| **RFC 10073 (`ML-DSA + Ed25519`)** | `3,373 B` | **HOLDS** | **HOLDS** | **BROKEN (`25/25`)** | BROKEN | Weak (`25/25` $M'$ strip) | Shor fresh $r'$ breaks SUF |
| **CFRG `Mothma` (Nested PQ > T)** | `3,405 B` | **HOLDS** | **HOLDS (`25/25`)** | **HOLDS (`25/25`)** | **BROKEN (`25/25`)** | **Strong** (`0/25` strip) | PQ re-sign breaks SUF |
| **CFRG `Silithium` (Shared Challenge)** | `3,374 B` | **HOLDS** | **HOLDS (`25/25`)** | **HOLDS (`25/25`)** | **BROKEN (MSIS)** | **Strong** (`0/25` strip) | Live MSIS $\Delta z$ keeps $(c, R, s_{\text{EC}})$! |
| **`Dual-SUF-Hybrid` (Hardened)** | **`3,374 B`** | **HOLDS** | **HOLDS (`25/25`)** | **HOLDS (`25/25`)** | **HOLDS (`25/25`)** | **Strong** (`0/25` strip) | **Zero-overhead Dual-SUF** |

**Key Adversarial Discovery on `Silithium` (PoC 3D):** Because ML-DSA's rejection loop guarantees `LowBits` slack $\ge \beta$ (`24` in our instance, `10/10` verified), any PQ-breaking MSIS vector $(\Delta z, \Delta w)$ with $A \Delta z = \Delta w \pmod q$ and $\|\Delta w\|_\infty < \beta$ shifts $z \to z + \Delta z$ **without altering `HighBits(A z - c t)`**, leaving `Silithium`'s shared challenge $c$ and Schnorr response $(R, s_{\text{EC}})$ intact (live-verified on an exact MSIS trapdoor with $\|\Delta z\|_\infty = \|\Delta w\|_\infty = 1$: `silithium_msis_forgery_valid = True`, `dual_suf_rejects_same_msis = True`). Our **zero-overhead `Dual-SUF-Hybrid`** hashes $\sigma_{\text{PQ}}$ into $c_{\text{EC}}$ after ML-DSA signs $R$, closing both post-Shor AND PQ-broken SUF-CMA at identical `3,374 B` wire size.

![RFC 10073 vs CFRG Mothma, Silithium and Dual-SUF-Hybrid Security Matrix](figures/pq_protocols_composite_matrix.png)

---

## 5. Pillar 4: `draft-ietf-hpke-pq` & Real FIPS 203 `ML-KEM-768` `MAL-BIND` (`2024/523`) Audit

All Pillar 4 primitives (exact FIPS 203 `ML-KEM-768` NTT, RFC 7748 X25519, `X-Wing`, RFC 9180 HPKE `KeySchedule`, and NIST SP 800-38D verified AES-128-GCM) are implemented in [`hpke_pq_malbind.py`](../research/pq_protocols/hpke_pq_malbind.py) and logged in [`pq_protocols_hpke_malbind.json`](../results/pq_protocols_hpke_malbind.json).

### Live CPU PoCs on Real FIPS 203 `ML-KEM-768` (`ek = 1,184 B, dk = 2,400 B, ct = 1,088 B`)

| PoC | Target Standard / Configuration | Live Attack Outcome | Exact Verified Artifact / Defense |
|---|---|---|---|
| **PoC 4A** | FIPS 203 `ML-KEM-768` Expanded `dk` (`2,400 B`) | **100% LIVE BREAK** of both `MAL-BIND-K-PK` & `MAL-BIND-K-CT` | Replaced 32B `dk[2336:2368]` with $H(ek_1)$; FO re-encryption **PASSES**; $K_1 = K_2 = \texttt{ccc2ddb41ef61765...}$ with $ek_1 \ne ek_2, c_1 \ne c_2$. **Blocked 100%** by seed-based decapsulation. |
| **PoC 4B** | FIPS 203 `ML-KEM-768` 64B Seed `(d \|\| z)` | **100% LIVE BREAK** of `MAL-BIND-K-PK` | Honest `KeyGen_internal(d1, z1)` & `(d2, z1)` both return $J(z_1 \parallel c) = \texttt{158cd28e3b3022e4...}$ on rejecting $c$. **Blocked 100%** by mixing $H(ek)$ into $J$ or 32B master-seed derivation. |
| **PoC 4C** | `draft-ietf-hpke-pq` `X-Wing` (`0x647a`) over Expanded HSM `dk` | **100% LIVE PROPAGATION** into HPKE AEAD key | `X-Wing` omits $ek_M, ct_M$ from its `SHA3-256` combiner $\implies$ `h`-injection forces identical HPKE AES-128-GCM keys for distinct `(pk, ct)`. **Blocked 100%** by Full-Transcript Combiner (`QSF / HPKE-FullBind`) or strict 32B master seed. |
| **PoC 4D** | Multi-Recipient `PQ-HPKE` (`0x0041`) + AES-128-GCM | **10/10 LIVE COLLISIONS** (`NIST SP 800-38D TC2` verified) | Single 48B ciphertext + tag `d8fbe5fcad44bdaece0952ffc66f9ba5` passes GCM under **both** real ML-KEM-768 HPKE recipients: R1 reads `"APPROVE_PAY_9999"`, R2 reads `"REJECT__PAY_0000"`. **Blocked 10/10** by exporter-derived `key_commit_tag`. |

![draft-ietf-hpke-pq and FIPS 203 ML-KEM-768 Binding & Key-Commitment Audit](figures/pq_protocols_hpke_malbind.png)

---

## 6. Adversarial Self-Audit Summary & Actionable Standards Hardening

All **7/7** programmatic adversarial self-audits in [`adversarial_audit.py`](../research/pq_protocols/adversarial_audit.py) ([`pq_protocols_audit.json`](../results/pq_protocols_audit.json)) pass and enforce strict scientific calibration:

1. **Audit 1 (SPQR Scope Calibration):** Confirms SPQR chunking expands the **post-quantum / HNDL** window (`55` vs `2` chunks), while classical X25519 Double Ratchet still heals in 1 RTT.
2. **Audit 2 ($\mathrm{GF}(2^{16})$ Codec Fuzzing):** Confirms **20/20** random subsets—including 0-systematic pure-parity sets—reconstruct `ek` losslessly.
3. **Audit 3 (`ETK` Phase Transition Empirical Check):** At $N_0=24, f_{\text{ext}}=0.25$, empirical growing-group mean is **`48.84`** vs Theorem 2B prediction **`48.0`** (`1.75%` error; steady-state `33.34` vs `32.0`), blowing up to p95 `515.7` at the $f_{\text{ext}}=0.50$ phase boundary.
4. **Audit 4 (`ETK^PSK` Caveat):** Proves fresh PSKs heal `epoch_secret`/`external_secret` for 1 epoch + follow-up external commits, but do **not** eliminate leaf taint until compromised leaves update or are removed.
5. **Audit 5 (RFC 10073 EUF-CMA Retention):** Explicitly verifies RFC 10073 **retains EUF-CMA** for new messages even when ECDSA is completely broken; the vulnerability is strictly **SUF-CMA** (which breaks RFC 9420 MLS transcript integrity!) and **weak non-separability** under key reuse.
6. **Audit 6 (ML-KEM Seed-Storage Nuance):** Proves 64-byte `(d || z)` seed storage alone is insufficient for `MAL-BIND-K-PK` unless `z` is uniquely derived from a 32-byte master seed or `H(ek)` is hashed into `J`.
7. **Audit 7 (NIST SP 800-38D + 10-Pair Salamanders):** Verifies bit-exact NIST TC2 AES-128-GCM + AAD tamper rejection + 10/10 live multi-recipient collisions and 10/10 Key-Committing HPKE blocks.

### Concrete Defensive Hardening Recommendations

| Protocol / Standard | Primary Weak Point Verified Live | Concrete Minimal-Overhead Hardening |
|---|---|---|
| **Signal SPQR Triple Ratchet** | `7.05×`–$\infty$ selective minority-drop PQ starvation in asymmetric chat; `1.49×`–`1.98×` mid-epoch delay | Adaptive minority-turn chunk scaling ($C \to 256\text{ B}$ cuts 10:1 delay **4.0×–5.0×**); piggyback SPQR chunks on delivery/read ACKs; retain unbounded per-epoch erasure accumulators. |
| **PQ-MLS / RFC 9420 (`ETK`)** | Growing-group $f_{\text{ext}} \ge 0.50$ infinite-mean PCS phase transition; `71.75 KB` blanked PQ commits; EUF-only group split | Enforce `ETK^PSK` for external commits + periodic forced-update/eviction of silent leaves (`f_ext` capped below `0.25`); mandate **SUF-CMA** ciphersuites (`Mothma`/`Silithium`/`Dual-SUF-Hybrid`); adopt lazy/batched tree rebalancing. |
| **RFC 10073 vs CFRG Hybrids** | Classical ECDSA `(r, n-s)` & post-Shor SUF-CMA breaks; `M'` key-reuse stripping; `Silithium` PQ-broken MSIS SUF gap | Never deploy RFC 10073 parallel composites in SUF-sensitive protocols (MLS, transparency logs); adopt **`Dual-SUF-Hybrid` (Chained-Silithium)** for zero-overhead dual-resilient SUF-CMA (`+65 B` over ML-DSA-65). |
| **`draft-ietf-hpke-pq` & FIPS 203** | Expanded-key `h`-injection (`MAL-BIND-K-PK`/`K-CT`), seed shared-`z` `MAL-BIND-K-PK`, X-Wing HSM propagation, AES-GCM Salamanders | Store 32-byte master seeds (`SHAKE256 -> (d, z, sk_X)`) or hash `H(ek_M), H(ct_M)` in hybrid combiners (`QSF / HPKE-FullBind`); bind exporter-derived `key_commit_tag` in multi-recipient HPKE envelopes. |

---

## Reproducibility

```bash
# Run full 4-pillar experiments, SymPy proofs, adversarial audits, JSON export & 4 figures
python -m research.pq_protocols.run_experiments

# Verify all 17 unit, integration, symbolic, and artifact tests
pytest tests/test_pq_protocols.py -v
```
