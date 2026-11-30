# Cryptanalysis of NISTIR 8552 Cryptographic Accordions, Multi-Key Key-Commitment Collapses (ePrint 2026/2811 vs CACH), NIST Rijndael-256 (SoK 2026/1035), RFC 10032 AEGIS-128L/256, and Q1 vs Q2 Quantum Simon Attacks (ePrint 2026/1001)

**Date:** 2026-11-29  
**Branch:** `research/symmetric-accordions-rijndael256-q2`  
**Compute Environment:** CPU-only exact finite-field arithmetic ($\mathbb{F}_{2^{128}}$, $\mathbb{F}_{2^8}$, $\mathbb{F}_2^n$), 80-digit `mpmath`, exact `scipy.optimize.milp`, exact FWHT quantum statevector simulation, and `SymPy` symbolic proof verification  
**Verification Status:** 21/21 `pytest` tests passing · 5/5 SymPy symbolic proofs verified · 8/8 programmatic adversarial self-audits passing · All attacks & distinguishers live-verified at full 128-bit / 256-bit block widths on CPU

---

## Executive Summary

Between April 2025 and November 2026, symmetric-key cryptography underwent a rapid structural inflection across four converging standardization and cryptanalysis fronts: (1) **NISTIR 8552** (*Requirements for Cryptographic Accordions*) defining wide-block tweakable strong pseudorandom permutations (`Acc128`, `BBBAcc`, `Acc256`), (2) **Chang–Hiraga–Naito–Sasaki–Sugawara (`ePrint 2026/2811`, Nov 2026)** proving that adding extra keys to lift accordions beyond the birthday bound collapses Encode-then-Encipher (`EtE`) key-committing security to **$O(1)$** unless wrapped by the **`CACH`** transform, (3) NIST's evaluation of **Rijndael-256** (`SoK 2026/1035`) alongside **IRTF CFRG `RFC 10032`** finalizing **`AEGIS-128L`/`AEGIS-256`**, and (4) **Li–Zhen–Fan–Hao–Gao (`ePrint 2026/1001`)** advancing **Distributed Simon** Q2 quantum attacks with sharply reduced per-node qubit overhead.

Our unified CPU-verifiable cryptanalysis establishes six concrete, reproducible findings:

1. **Exact Bit-vs-Block Unit Trap Catch (NISTIR 8552 `Acc128` & `BBBAcc`):**
   - NISTIR 8552 specifies single-key operational caps in **bits** ($2^{48}$ bits = `32 TiB` for `Acc128`; $\ge 2^{64}$ bits = `2 EiB` for `BBBAcc`), whereas academic VIL-SPRP theorems (Crowley et al. `HCTR2`, `CHCTR2`, `HCTR++`) parameterize advantage in **$n$-bit blocks** ($\sigma = D_{\text{bits}}/n$).
   - Confusing bits with 128-bit blocks shifts data by $2^7 = 128\times$, inflating `HCTR2`'s exact Crowley et al. quadratic advantage by **$n^2 = 2^{14} = 16{,}384\times$** (from $2^{-45.38}$ at the true $2^{41}$-block cap to $2^{-31.38}$ at $2^{48}$ blocks — an explicit error caught and corrected from legacy `sp800_230_hbs_and_accordions.py`). On cubic $2n/3$ BBB accordions (`CHCTR2`, `HCTR++`), confusing $2^{57}$ blocks with $2^{64}$ blocks triggers a linear-to-cubic crossover ($639.8\times = 9.32$ bits inflation, escalating to $n^3 = 2^{21} = 2{,}097{,}152\times$ deep in the cubic regime).
2. **Live Full-128-Bit $O(1)$ Key-Committing Breaks on `EtE-CHCTR2` & `EtE-HCTR+` vs `CACH-CHCTR2` Defense (`ePrint 2026/2811`):**
   - On **real FIPS 197 AES-128 + RFC 8452 POLYVAL**, we prove symbolically (SymPy) and demonstrate **live on CPU (20/20 = 100%, `56.7 ms` per collision, 6 AES calls)** an $O(1)$ CMT-4 attack on 2-layer cascaded **`EtE_P-CHCTR2`** with full $\tau = 128$-bit zero prefix: swapping layer keys $(K_1, K_2) \leftrightarrow (K_2, K_1)$ makes the ciphertext head block $U = F(K_1, MM_1) \oplus F(K_2, MM_2)$ **identically invariant**, reducing full-128-bit key-commitment collision to **two $2 \times 2$ Vandermonde linear solves over $\mathbb{F}_{2^{128}}$**.
   - On multi-key **`EtE_P-HCTR+`** (independent hash keys $H_1, H_2$), a single $3 \times 3$ linear solve over $\mathbb{F}_{2^{128}}$ breaks **same-tweak ($T = T'$) CMT-1** for **arbitrary zero-padding length $\tau$** in **4 AES calls (`36.5 ms`, 20/20 = 100%)**.
   - Wrapping `CHCTR2` with our **`CACH-CHCTR2`** Hirose/Davies-Meyer AES commitment transform rejects **20/20 (100%)** of the live `EtE-CHCTR2` collisions and empirically restores optimal $\Theta(2^{\tau/2})$ birthday scaling across $\tau \in \{12, 16, 20, 22\}$ bits (fitted slope `0.470` vs theoretical `0.500`).
3. **Live `GF(2^128)` `POLYVAL` $\leftrightarrow$ `GHASH` Isomorphism, Invisible Salamanders, & Dual Forbidden Attack:**
   - Verified RFC 8452 Appendix A `POLYVAL`, FIPS 197 `AES-128`, and **50/50 (0 mismatches)** exact bit/byte-reversal isomorphism between `POLYVAL` and `GHASH`.
   - Live CPU verification of **20/20 (`5.6 ms`)** `AES-128-GCM` Invisible Salamanders $O(1)$ CMT-1 collisions and **10/10 `GHASH` (`292.5 ms`) + 10/10 `POLYVAL` (`264.4 ms`)** exact 128-bit hash-key recovery + universal forgery via characteristic-2 Cantor-Zassenhaus trace splitting.
   - Live reproduction of **Khairallah (`ePrint 2026/591`)** on **`HCTR++` (`ePrint 2026/383`)**: non-symmetric plaintext-dependent re-keying (v1 flaw) yields `0/20` decryption round-trips vs `20/20` under tweak-symmetric v2 re-keying.
4. **RFC 10032 `AEGIS-128L` vs `AEGIS-256` Tag-Length Cliff:**
   - Truncating `AEGIS-256` to a **128-bit tag** caps key-commitment (`CMT-1`/`CMT-4`) at **64 bits** despite its 256-bit key and 256-bit nonce; deploying the **256-bit tag** lifts key-commitment to **128 bits** alongside 256-bit forgery, 224-bit multi-user security ($u = 2^{32}$), and $2^{112.5}$-message random-nonce safety (vs `AEGIS-128L`'s 96-bit multi-user ceiling and $2^{48.5}$-message random-nonce cap).
5. **Exact MILP, Diffusion, Live 4R Integral, & 6R Impossible-Differential Audit of Real 14-Round `Rijndael-256` (`SoK 2026/1035`):**
   - Exact Mouha-style MILP (`scipy.optimize.milp`) proves a striking structural divergence between `AES-128` ($N_b=4$, ShiftRows `{0,1,2,3}`) and `Rijndael-256` ($N_b=8$, ShiftRows `{0,1,3,4}`): minimum active S-boxes are `[1, 5, 9, 25, 26, 30]` (AES-128) vs **`[1, 5, 9, 25, 41, 50]`** (Rijndael-256) — jumping to **41 active S-boxes ($2^{-246}$)** at Round 5 and **50 ($2^{-300}$)** at Round 6 because Round 2's `{0,1,3,4}` shifts spread 16 active bytes across all 8 columns!
   - Conversely, slower full diffusion (**3 rounds** vs **2 rounds** in AES-128) creates **strictly longer structural distinguishers** verified live on real 14-round `Rijndael-256`: a **4-round 1-byte $\Lambda$-set integral distinguisher** preserving **8 exact all-256-distinct (`A`) output bytes across 5/5 random keys** (cleanly breaking at Round 5; AES-128 breaks at Round 4), and **1,024 exact 6-round MDS impossible differentials** (2 full rounds deeper than AES-128's 4-round / 256-pair limit, cleanly terminating at 7R). Full 14-round `Rijndael-256` retains **4–5 rounds (28.6%–35.7%) single-key margin**, with a critical caution against related-key / Davies-Meyer usage due to the shared $N_k=8$ key schedule.
6. **Live Exact FWHT Statevector + Full-128-Bit Q2 Simon Breaks & Distributed Simon (`ePrint 2026/1001`) vs `Acc256` Q1 Resistance:**
   - Both a true full-amplitude **Fast Walsh-Hadamard Transform (FWHT)** quantum statevector simulator (8–9 qubits, exact preimage-fiber collapse with accidental collisions) and a full-width **128-bit Born-distribution Q2 emulator** break **all four real AES-128 modes in $O(n)$ queries (8/8 = 100%)**: `CBC-MAC` (`129.6` queries $\to$ universal forgery), `PMAC` (`128.9` queries $\to$ exact 128-bit mask $L$), `AES-128-GCM` (`129.0` queries $\to$ exact 128-bit GHASH key $H$), and **`HCTR2`** (`257.6` queries across 2 tweak passes $\to$ exact 128-bit POLYVAL key $H$).
   - Live **`ePrint 2026/1001` Distributed Simon** simulation across $k \in \{1, 2, 4, 8\}$ quantum nodes cuts per-node input qubits from `128 -> 65 -> 33 -> 17` (`7.53x` reduction) and per-node queries from `130 -> 64 -> 32 -> 17.9` while recovering the exact 128-bit global period on every partition.
   - Under realistic **Q1 (classical queries + offline quantum)** threat models, **`Acc256` (`HCTR2[Rijndael-256]`)** and **`RFC 10032 AEGIS-256 (256b tag)`** achieve full **128-bit post-quantum security** (`192b` under NIST `MAXDEPTH` = $2^{64}$), eliminating the 64-bit internal-state / Grover cliff of 128-bit primitives without incurring multi-key BBB commitment fragility.

---

## 1. Symbolic Theorems Verified in SymPy

All five structural theorems below are machine-checked symbolically via `SymPy` in [`research/symmetric_accordions/adversarial_audit.py`](../research/symmetric_accordions/adversarial_audit.py):

1. **Theorem 1 (Bit-vs-Block Advantage Inflation):** Let $D$ be total processed data in bits and $n$ be block size in bits, so true block count is $\sigma = D/n$. Substituting $D$ in place of $\sigma$ inflates quadratic birthday advantage $\frac{3\sigma^2}{2^{n+1}}$ by exactly **$n^2$** ($2^{14} = 16{,}384\times$ for $n=128$; $2^{16} = 65{,}536\times$ for $n=256$) and asymptotic cubic BBB advantage $\frac{4\sigma^3}{2^{2n}}$ by exactly **$n^3$** ($2^{21} = 2{,}097{,}152\times$ for $n=128$).
2. **Theorem 2 (`EtE_P-CHCTR2` Commutative Head Invariance & Vandermonde Solvability):** For 2-layer cascaded `HCTR2` (`CHCTR2`) with keys $(K_1, K_2)$ and $\tau=n$-bit zero prefix $P_0 = 0^n$, the ciphertext head block satisfies
   $$U(K_1, K_2, MM_1, MM_2) = F(K_1, MM_1) \oplus F(K_2, MM_2) = U(K_2, K_1, MM_2, MM_1)$$
   where $F(K_i, MM_i) := MM_i \oplus E_{K_i}(MM_i) \oplus \Psi_{H_i}(\operatorname{XCTR}_{K_i}(S_i))$ is independent of $(T, V)$. Swapping $(K_1, K_2) \leftrightarrow (K_2, K_1)$ yields $U \equiv U'$ identically, and the remaining consistency equations reduce to two $2 \times 2$ Vandermonde linear systems over $\mathbb{F}_{2^n}$ with exact determinants $\alpha_1^3 \alpha_2^3 (\alpha_1 - \alpha_2)$ and $\alpha_1 \alpha_2 (\alpha_1 - \alpha_2)$, strictly nonzero for all distinct nonzero hash keys $H_1 \ne H_2$.
3. **Theorem 3 (`EtE_P-HCTR+` Multi-Key Hash-Freedom Non-Singularity):** In a multi-key BBB accordion with independent top/bottom hash keys $(H_1, H_2)$ vs $(H_1', H_2')$ and fixed $(K_e, K_s, T)$, the $3 \times 3$ collision system over $\mathbb{F}_{2^n}^3$ has symbolically factored determinant divisible by $(\alpha_1 - \beta_1)(\alpha_2 - \beta_2) \not\equiv 0$, yielding $O(1)$ same-tweak CMT-1 collisions for arbitrary zero-padding length $\tau$.
4. **Theorem 4 (Exact Simon Post-Hadamard Born Orthogonality):** For any $f: \mathbb{F}_2^n \to \{0,1\}^m$ with 2-to-1 period $s \ne 0$ and collapsed fiber $\{x_0, x_0 \oplus s\}$, the exact post-Hadamard Born probability $P(y) = \left|\frac{1}{\sqrt{2^{n+1}}}\left((-1)^{y \cdot x_0} + (-1)^{y \cdot (x_0 \oplus s)}\right)\right|^2 = \frac{1 + (-1)^{y \cdot s}}{2^n}$ vanishes identically for every $y \cdot s \equiv 1 \pmod 2$ and equals $2^{-(n-1)}$ for every $y \cdot s \equiv 0 \pmod 2$ (verified exhaustively across all nonzero $s$ for $n \in \{2, 3, 4\}$).
5. **Theorem 5 (Characteristic-2 Q2 Period Cancellation for `GCM` & `HCTR2`):** In $\mathbb{F}_2[\dots]$, both `AES-GCM`'s GHASH tag oracle under shift $(b \oplus 1,\; x \oplus (\alpha_0 \oplus \alpha_1)H)$ and `HCTR2`'s POLYVAL middle-state oracle under shift $(b \oplus 1,\; x \oplus (T_0 \oplus T_1)H^3)$ cancel identically to zero, exposing the exact 128-bit secret hash key $H$ in $O(n)$ Q2 queries.

---

## 2. Unified Advantage-Normalized SPRP, Multi-User, & Bit-vs-Block Margins

Computed via 80-digit `mpmath` in [`research/symmetric_accordions/security_margins.py`](../research/symmetric_accordions/security_margins.py) and persisted in [`results/symmetric_accordions_margins.json`](../results/symmetric_accordions_margins.json):

| Mode / Standard | Block / Key / Tag | NIST / RFC Cap (Bits $\to$ Blocks) | $\log_2 \mathrm{Adv}$ at Cap | Max Data at $\varepsilon = 2^{-32}$ (Det. / Rand-IV) | CMT-4 Key Commit | Multi-User Key ($u=2^{32}$) |
|---|---:|---|---:|---|---:|---:|
| **AES-128-GCM** (SP 800-38D) | 128 / 128 / 128 | $2^{43}$b ($2^{36}$ blk, `1 TiB`) | $-57.0$ | $2^{55.5}$b ($2^{48.5}$ blk) / $2^{44.5}$b* | **0b ($O(1)$!)** | 96b |
| **AES-256-GCM** (SP 800-38D) | 128 / 256 / 128 | $2^{43}$b ($2^{36}$ blk, `1 TiB`) | $-57.0$ | $2^{55.5}$b ($2^{48.5}$ blk) / $2^{44.5}$b* | **0b ($O(1)$!)** | 224b |
| **HCTR2 (`Acc128`)** (NISTIR 8552) | 128 / 256 / 128† | **$2^{48}$b ($2^{41}$ blk, `32 TiB`)** | **$-45.38$** | $2^{54.7}$b ($2^{47.7}$ blk) / Nonce-free | **42.7b** (`EtE_A`) | 224b |
| **HCTR++ (`BBBAcc`)** (2026/383) | 128 / 256 / 128† | **$2^{64}$b ($2^{57}$ blk, `2 EiB`)** | $-71.0$ | $2^{81.0}$b ($2^{74.0}$ blk) / Nonce-free | **0b ($O(1)$!)** | 224b |
| **EtE-CHCTR2 (`BBBAcc`)** (2026/2811) | 128 / 256 / 128† | **$2^{64}$b ($2^{57}$ blk, `2 EiB`)** | $-71.0$ | $2^{81.0}$b ($2^{74.0}$ blk) / Nonce-free | **0b ($O(1)$!)** | 224b |
| **CACH-CHCTR2** (ePrint 2026/2811) | 128 / 256 / 256 | $2^{64}$b ($2^{57}$ blk, `2 EiB`) | $-71.0$ | $2^{81.0}$b ($2^{74.0}$ blk) / Nonce-free | **128.0b** | 224b |
| **BBBAcc-3n/4** (Reference) | 128 / 256 / 256 | $2^{80}$b ($2^{73}$ blk, `128 ZiB`) | $-55.0$ | $2^{94.5}$b ($2^{87.5}$ blk) / Nonce-free | 128.0b | 224b |
| **Acc256 (`Rijndael-256`)** (8552) | 256 / 256 / 256 | $2^{104}$b ($2^{96}$ blk) | $-63.4$ | **$2^{119.7}$b ($2^{111.7}$ blk)** / Nonce-free | **128.0b** | 224b |
| **AEGIS-128L (128b tag)** (RFC 10032) | 256‡ / 128 / 128 | $2^{64}$b ($2^{56}$ steps) | $-72.0$ | $2^{104.0}$b / $2^{61.5}$b ($2^{48.5}$ msgs) | **64.0b** | 96b |
| **AEGIS-128L (256b tag)** (RFC 10032) | 256‡ / 128 / 256 | $2^{64}$b ($2^{56}$ steps) | $-72.0$ | $2^{104.0}$b / $2^{61.5}$b ($2^{48.5}$ msgs) | **128.0b** | 96b |
| **AEGIS-256 (128b tag)** (RFC 10032) | 128‡ / 256 / 128 | $2^{64}$b ($2^{57}$ steps) | $-199.0$ | $2^{231.0}$b / $2^{124.5}$b ($2^{112.5}$ msgs) | **64.0b** | 224b |
| **AEGIS-256 (256b tag)** (RFC 10032) | 128‡ / 256 / 256 | $2^{64}$b ($2^{57}$ steps) | $-199.0$ | $2^{231.0}$b / $2^{124.5}$b ($2^{112.5}$ msgs) | **128.0b** | 224b |

*\*Random-IV limits evaluated at 32-block average message size ($q = \sigma/32$); 1-block messages hit $2^{-32}$ at $2^{32.5}$ msgs for 96b GCM IV, $2^{48.5}$ msgs for 128b AEGIS-128L IV, and $2^{112.5}$ msgs for 256b AEGIS-256 IV. †Zero-padding redundancy $\tau=128$ under EtE. ‡AEGIS step rate (256b/step for 128L, 128b/step for 256).*

![Advantage-Normalized SPRP/AEAD Margins and Key-Commitment Landscape](figures/fig1_accordion_sprp_bit_vs_block_margins.png)

---

## 3. Live CPU Key-Committing Lab (`ePrint 2026/2811` vs `CACH`) & `GF(2^128)` Verification

Executed at **full 128-bit block size** (real FIPS 197 AES-128 + exact RFC 8452 `POLYVAL` + exact NIST SP 800-38D `GHASH`) in [`research/symmetric_accordions/key_commitment_lab.py`](../research/symmetric_accordions/key_commitment_lab.py) and saved to [`results/symmetric_accordions_key_commitment.json`](../results/symmetric_accordions_key_commitment.json):

| Live Full-128-Bit CPU Experiment | Mechanism | Trials | Verified Rate | Cost / Collision | Mean CPU Latency |
|---|---|---:|---:|---|---:|
| **FIPS 197 AES-128 & RFC 8452 `POLYVAL` $\leftrightarrow$ `GHASH`** | Official test vectors + bit/byte-reversal isomorphism | 50 | **50/50 (100%)** | Exact identity | < 1 ms |
| **`AES-128-GCM` Invisible Salamanders (CMT-1)** | 1 linear solve over $\mathbb{F}_{2^{128}}$ | 20 | **20/20 (100%)** | **1 $\mathbb{F}_{2^{128}}$ inv ($O(1)$)** | **5.6 ms** |
| **Live `EtE_P-CHCTR2` (`ePrint 2026/2811`, CMT-4)** | Swapped-key $(K_1,K_2)\leftrightarrow(K_2,K_1)$ + two $2\times 2$ Vandermonde solves | 20 | **20/20 (100%)** | **6 AES calls ($O(1)$)** | **56.7 ms** |
| **Live `EtE_P-HCTR+` (`ePrint 2026/2811`, CMT-1, $T=T'$)** | Independent $(H_1,H_2) \ne (H_1',H_2')$ + one $3\times 3$ linear solve | 20 | **20/20 (100%)** | **4 AES calls ($O(1)$)** | **36.5 ms** |
| **`CACH-CHCTR2` Defense Rejection (`ePrint 2026/2811`)** | 256-bit Hirose/Davies-Meyer AES commitment tag | 20 | **20/20 Rejected (0% bypass)** | $\Theta(2^{\tau/2})$ birthday | 100% safe |
| **`HCTR++` Inversion Audit (`2026/383` vs `2026/591`)** | v1 plaintext-dependent re-key vs v2 tweak-only re-key | 20 | **0/20 (v1) vs 20/20 (v2)** | Reproduces Khairallah bug | — |
| **Nonce-Misuse Forbidden Attack (`GHASH`, 4 blocks)** | Char-2 Cantor-Zassenhaus trace splitting + forgery | 10 | **10/10 (100%)** | Poly-time root find | 292.5 ms |
| **Nonce-Misuse Forbidden Attack (`POLYVAL`, 4 blocks)** | RFC 8452 map + Cantor-Zassenhaus + forgery | 10 | **10/10 (100%)** | Poly-time root find | 264.4 ms |

### Concrete Live-Verified Full-128-Bit `EtE_P-CHCTR2` Collision Vector
The single 3-block ciphertext below (`U || V1 || V2`) decrypts to the **exact same 100%-valid `EtE_P` plaintext with full `0^{128}` zero prefix** under **two distinct AES-128 key pairs** $(K_1, K_2)$ and $(K_2, K_1)$:
- `K1 = aaf912da04acce2dbf4cc3066759d1a3`, `K2 = eaf18f5de5e69e77739c6f145f1fd95e`
- `T  = [4fb3c3dba2e71ca70d1d3519f6915d4c, 3194692ab2d58af771965bbad44c7beb]`
- `T' = [b86247fefa2fa263040f3c62b71045be, 7b55d90b72950de205d31fcc53f6ed0f]`
- `C  = (U=8f444486676c60f7cccccaec5255ced2, V1=d75fb44849d5a13a34916968828755ae, V2=4803ab06f89fb64c1692745d9a2c6da6)`
- Decrypted message under BOTH `(K1, K2, T)` and `(K2, K1, T')`: `00000000000000000000000000000000 || b780a5dff9545045558e2a6de3891163 || 2237fb7054378fe12e4012a3e5c38c14`.

### Empirical `CACH-CHCTR2` Birthday Scaling Verification
Truncating `CACH-CHCTR2`'s committing tag to $\tau \in \{12, 16, 20, 22\}$ bits confirms optimal birthday-bound scaling $\sqrt{\pi/2}\cdot 2^{\tau/2}$ (`83.2` vs `80.2` at $\tau=12$, `353.3` vs `320.8` at $\tau=16$, `1139.0` vs `1283.4` at $\tau=20$, `2253.4` vs `2566.8` at $\tau=22$; fitted log-slope **`0.470`** vs theoretical `0.500`), in stark contrast to the flat $O(1)$ cost of `EtE-CHCTR2`, `EtE-HCTR+`, and `AES-GCM`.

![O(1) Multi-Key EtE Collapse vs CACH-CHCTR2 Birthday Defense and Live GF(2^128) Verification](figures/fig2_key_commitment_ete_vs_cach.png)

---

## 4. Exact Reduced-Round `Rijndael-256` Cryptanalysis & Margin Audit (`SoK 2026/1035`)

Implemented on a bit-exact 14-round `Rijndael-256` engine (`50/50` round-trip verified) in [`research/symmetric_accordions/rijndael256_audit.py`](../research/symmetric_accordions/rijndael256_audit.py) and saved to [`results/symmetric_accordions_rijndael256.json`](../results/symmetric_accordions_rijndael256.json):

### 4.1 Exact MILP Active S-Boxes & Diffusion Asymmetry (`AES-128` vs `Rijndael-256`)

| Rounds | AES-128 ($N_b=4$, SR `{0,1,2,3}`) minAS | AES-128 Max Trail $\log_2 p$ | Rijndael-256 ($N_b=8$, SR `{0,1,3,4}`) minAS | Rijndael-256 Max Trail $\log_2 p$ | R256 Alg. Deg. Bound |
|---:|---:|---:|---:|---:|---:|
| 1R | 1 | $-6$ | 1 | $-6$ | 7 |
| 2R | 5 | $-30$ | 5 | $-30$ | 49 |
| 3R | 9 | $-54$ | 9 | $-54$ | 255 |
| 4R | 25 | $-150$ | 25 | $-150$ | 255 |
| **5R** | **26** | **$-156$** | **41** | **$-246$** | 255 |
| **6R** | **30** | **$-180$** | **50** | **$-300$** | 255 |

- **Key Structural Insight:** While 1–4 rounds have identical minimum active S-boxes (`1, 5, 9, 25`), at **Round 5** `Rijndael-256` jumps sharply to **41 active S-boxes** (`-246b`) vs `26` (`-156b`) in AES-128 — because Round 2's `{0, 1, 3, 4}` ShiftRows spreads 16 active bytes from columns `{0, 4, 5, 7}` across **all 8 columns** (column counts `[2, 2, 1, 2, 4, 2, 1, 2]`) before Round 3's MixColumns, forcing all 8 MDS columns active simultaneously.
- **Exact Structural Distinguishers Verified Live:**
  1. **Full Diffusion:** `2 rounds` (AES-128) vs **`3 rounds`** (Rijndael-256: `1 -> 4 -> 16 -> 32` bytes).
  2. **Live 1-Byte $\Lambda$-Set Integral Distinguisher (256 plaintexts, 5 random keys):** Because columns `2` and `6` receive only **1 active byte** before Round 3's MixColumns, **8 exact output bytes remain all-256-distinct (`A`, XOR sum `0x00`) after 4 rounds** of real `Rijndael-256` across **5/5 random keys** (cleanly breaking at Round 5), whereas real `AES-128` loses all balanced/distinct bytes at Round 4 (`0/16`).
  3. **Exact Automated MDS Impossible-Differential Search:** `AES-128` admits **256 4-round** single-byte impossible differentials and **0 at 5 rounds**; `Rijndael-256` admits **1,024 6-round** impossible differentials (pigeonhole contradiction $k_f + k_b \le 2 + 2 = 4 < 5$ across Round 3's MixColumns — **2 full rounds deeper** than AES-128!) and **0 at 7 rounds**.

### 4.2 Full 14-Round `SoK 2026/1035` Security Margin Audit (`Rijndael-256` vs `AES-256`)

| Attack Family | Rijndael-256 Max Rounds | R256 Margin (of 14R) | AES-256 Max Rounds | AES-256 Margin (of 14R) | Assessment |
|---|---:|---:|---:|---:|---|
| Integral / Square (Single-Key) | 9R | **5R (35.7%)** | 8R | 6R (42.9%) | Safe (4R distinguisher $\to$ 9R @ $\sim 2^{240+}$) |
| Impossible Differential (Single-Key) | 10R | **4R (28.6%)** | 7R | 7R (50.0%) | Safe (6R distinguisher $\to$ 10R @ $\sim 2^{244.2}$ data) |
| Meet-in-the-Middle / DS (Single-Key) | 10R | **4R (28.6%)** | 9R | 5R (35.7%) | Safe (high memory $\sim 2^{200+}$) |
| Truncated Diff. / Rebound (Known-Key) | 10R | **4R (28.6%)** | 8R | 6R (42.9%) | Single-key key-recovery remains $\le 9$R |
| Related-Key Boomerang | 12R | **2R (14.3%)** | 14R | 0R (0.0%) | **CAUTION:** Do NOT use in Davies-Meyer / unhardened related-key modes |
| Full-Round Biclique | 14R | 0R (1.6b shortcut) | 14R | 0R (1.6b shortcut) | Marginal exhaustive-search constant factor ($\sim 2^{254.4}$) |

![Rijndael-256 Exact MILP Active S-Boxes and SoK 2026/1035 14-Round Margin Audit](figures/fig3_rijndael256_cryptanalysis_margins.png)

---

## 5. Live CPU Q2 Simon Simulator, Distributed Simon (`ePrint 2026/1001`), & Q1 `Acc256` Resilience

Executed in [`research/symmetric_accordions/quantum_simon_sim.py`](../research/symmetric_accordions/quantum_simon_sim.py) and saved to [`results/symmetric_accordions_quantum_simon.json`](../results/symmetric_accordions_quantum_simon.json):

### 5.1 True Full-Amplitude FWHT Statevector (8–9 Qubits) & Full-128-Bit Real AES-128 Q2 Breaks

| Target Mode | FWHT Statevector (8–9q) | Full-128-Bit Q2 Queries (Mean, 8 trials) | Recovered Cryptographic Secret / Break | Success Rate |
|---|---:|---:|---|---:|
| **`CBC-MAC` (`AES-128`)** | 8 queries (exact $s=269$) | **129.62** ($n=129$) | Universal existential forgery on unseen messages | **8/8 (100%)** |
| **`PMAC` (`AES-128`)** | 8 queries (exact $L$, fiber `2.51`) | **128.88** ($n=128$) | Exact 128-bit secret mask $L = E_K(0^{128})$ | **8/8 (100%)** |
| **`AES-128-GCM` / `GMAC`** | 13 queries (exact $s=436$) | **129.00** ($n=129$) | Exact 128-bit secret GHASH key $H = E_K(0^{128})$ | **8/8 (100%)** |
| **`HCTR2` (`AES-128` + `POLYVAL`)** | 10 queries (exact $s=411$, fiber `3.26`) | **257.62** (2 passes) | Exact 128-bit secret POLYVAL key $H = E_K(0^{128})$ + SPRP break | **8/8 (100%)** |

Empirical query scaling across widths $n \in \{16, 32, 64, 128\}$ tracks the exact theoretical expectation $E[Q] = \sum_{j=0}^{n-2} (1 - 2^{j-(n-1)})^{-1} \approx n + 0.61$ within $< 0.35$ queries (`16.92 vs 16.61`, `32.84 vs 32.61`, `64.92 vs 64.61`, `128.76 vs 128.61`).

### 5.2 Live `ePrint 2026/1001` Distributed Simon Partitioning ($n = 128$ bits)

| Quantum Nodes $k$ | Input Qubits / Node | Qubit Reduction Factor | Mean Queries / Node | Total Queries | Global $\mathbb{F}_2$ Rank | Exact 128b Period Recovered |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 (Centralized) | 128 | 1.00× | 130.0 | 130 | 127 | **True** |
| 2 nodes | 65 | 1.97× | 64.0 | 128 | 127 | **True** |
| 4 nodes | 33 | 3.88× | 32.0 | 128 | 127 | **True** |
| 8 nodes | **17** | **7.53×** | **17.9** | 143 | 127 | **True** |

### 5.3 Q2 Superposition vs Realistic Q1 Threat Model (`Acc256` & `AEGIS-256` Resistance)

While Q2 superposition queries break `CBC-MAC`, `PMAC`, `GCM`, `HCTR2`, and even `Acc256` in $O(n)$ queries, Q2 requires an **unphysical quantum encryption oracle** executing the victim's secret key in coherent superposition. Under the physically realistic **Q1 model** (classical oracle queries + offline quantum computation, including Bonnetain et al.'s Offline Simon algorithm):
- 128-bit block modes (`AES-256-GCM`, `HCTR2/Acc128`) remain constrained by their **64-bit internal state / birthday collision ceiling** (and $2^{n/3} = 2^{42.7}$ on idealized EM/FX-like offline-Simon structures).
- **`CACH-CHCTR2` (`BBBAcc`)** lifts the internal state barrier to **$85.3$ bits** ($2n/3$) while preserving 128-bit CMT-4 key-commitment and 128-bit Grover key security.
- **`Acc256` (`HCTR2[Rijndael-256]`)** and **`RFC 10032 AEGIS-256` (256-bit tag)** achieve **$\ge 128$-bit Q1 post-quantum security across every axis** (128b Grover key search, 128b internal birthday/collision, 128b CMT-4 key-commitment, and **192-bit** key security under NIST `MAXDEPTH` = $2^{64}$).

![Distributed Simon Per-Node Qubit Reduction and Q1 vs Q2 Security Landscape](figures/fig4_quantum_q1_vs_q2_simon.png)

---

## 6. Programmatic Adversarial Self-Audit Summary

All 8 adversarial audit gates in [`results/symmetric_accordions_audit.json`](../results/symmetric_accordions_audit.json) passed (`5/5` SymPy proofs, `8/8` audits):

| Gate | Adversarial Check | Result |
|---|---|---|
| **Audit 1** | Bit-vs-Block unit trap (`2^48` bits = `2^41` blocks, `16,384x` error vs legacy `48.0` blocks) | **PASS** |
| **Audit 2** | `HCTR++` v1 vs v2 Khairallah (`ePrint 2026/591`) decryption inversion reproduction (`0/20` vs `20/20`) | **PASS** |
| **Audit 3** | `EtE-CHCTR2` & `EtE-HCTR+` $O(1)$ non-degeneracy ($K_1 \ne K_2$, exact `0^{128}` prefixes) | **PASS** |
| **Audit 4** | `CACH-CHCTR2` non-bypassability (`20/20` rejected) & birthday scaling slope (`0.470` $\approx 0.50$) | **PASS** |
| **Audit 5** | FIPS 197 + RFC 8452 `POLYVAL` $\leftrightarrow$ `GHASH` (`0/50` mismatches) + dual CZ Forbidden Attack (`10/10` each) | **PASS** |
| **Audit 6** | Real `Rijndael-256` round-trip (`50/50`), 3R diffusion, 4R integral (breaks 5R), 6R imp-diff (breaks 7R) | **PASS** |
| **Audit 7** | Q2 FWHT + 128b real breaks (`8/8` all 4 modes) vs honest Q1 threat realism (`Acc256` $\ge 128$b) | **PASS** |
| **Audit 8** | Distributed Simon (`ePrint 2026/1001`) monotonic per-node qubit reduction (`128 -> 65 -> 33 -> 17`) | **PASS** |

---

## 7. Actionable Cryptographic Engineering Recommendations

1. **Never deploy multi-key BBB Accordions (`CHCTR2`, `HCTR++`, `HCTR+`, `THCTR`, `TCT2`) with naive `EtE` zero-padding** for Authenticated Encryption — always wrap them with **`CACH`** (`ePrint 2026/2811`) with a 256-bit committing tag for 128-bit CMT-4 security.
2. **Always enforce `256-bit` tags on `RFC 10032 AEGIS-128L` and `AEGIS-256`** whenever key-commitment matters (multi-tenant / password-derived / envelope encryption), and prefer **`AEGIS-256` (256b tag)** for post-quantum and large-fleet multi-user deployments ($224$b at $u=2^{32}$, unlimited random 256b nonces).
3. **Always audit NISTIR 8552 limits in explicit units** (`bits` vs `n-bit blocks`): `Acc128` caps at $2^{41}$ 128-bit blocks (`32 TiB`), NOT $2^{48}$ blocks (`4 PiB`).
4. **Prefer `Acc256` (`HCTR2[Rijndael-256]`) for long-horizon post-quantum wide-block encryption**, pairing it with `CACH` / `EtE_P` ($\tau=256$b) while avoiding unhardened related-key or Davies-Meyer hashing invocations of `Rijndael-256`.

---

## Reproducibility

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python research/symmetric_accordions/run_all.py
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest tests/test_symmetric_accordions.py -v
```
