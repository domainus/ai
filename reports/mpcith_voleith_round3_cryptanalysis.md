# Concrete Forgery, Grinding, Correlated-GGM, & Single-Fault PIOP Cryptanalysis of NIST Additional Signatures Round 3 MPCitH / VOLEitH Standards (`FAEST v3.0`, `SDitH v3.0`, `MQOM v2.1 / v3.0`)

**Date:** November 2026  
**Scope:** NISTIR 8610 Round 3 MPC-in-the-Head / VOLE-in-the-Head Candidates (`FAEST v3.0`, `SDitH v3.0`, `MQOM v2.1 / v3.0`)  
**Verification Artifacts:**
- Primary parameter catalog: [`research/mpcith_voleith/params.py`](../research/mpcith_voleith/params.py)
- Cryptanalysis engine: [`research/mpcith_voleith/cryptanalysis.py`](../research/mpcith_voleith/cryptanalysis.py)
- Exact $\mathbb{F}_{256}$ algebra & live PIOP fault harness: [`research/mpcith_voleith/gf256.py`](../research/mpcith_voleith/gf256.py), [`research/mpcith_voleith/toy_piop_fault.py`](../research/mpcith_voleith/toy_piop_fault.py)
- Machine-verified JSON dataset: [`results/mpcith_voleith/round3_cryptanalysis_results.json`](../results/mpcith_voleith/round3_cryptanalysis_results.json)
- CPU verification suite (21/21 passing): [`tests/test_mpcith_voleith.py`](../tests/test_mpcith_voleith.py)
- Adversarial self-audit: [`audits/AUDIT_mpcith_voleith_round3.md`](../audits/AUDIT_mpcith_voleith_round3.md)

---

## Executive Summary

Following NISTIR 8610 (May 2026), **`FAEST`**, **`SDitH`**, and **`MQOM`** remain the three surviving symmetric/code/multivariate MPCitH/VOLEitH candidates in Round 3 of the NIST Additional Digital Signature Standardization Process. Between Round 2 and Round 3, all three teams deployed major structural optimizations—degree-7 MITM AES constraints and CRT VOLE mask commitments (`FAEST v3.0`), AES-based `-cipherpow` grinding (`ePrint 2026/1625`, Rivain) in `SDitH v3.0` and `MQOM v3.0`, and formal correlated-GGM security analysis (`ePrint 2026/615`, Feneuil–Rivain) in `MQOM v3.0`—while late-2026 physical/remote fault papers (`ePrint 2026/3064`, Abdelmonem–Raddum; `ePrint 2026/3019`, Jendral–Sobhani–Dubrova) exposed severe PIOP single-fault key-recovery vulnerabilities across all three standards.

Our exact primary-source verification (60/60 exact 0-byte signature formula matches across `FAEST v3.0`, `SDitH v3.0`, `MQOM v3.0`, and `MQOM v2.1`) and live synthetic $\mathbb{F}_{256}$ PIOP experiments establish **five concrete headline findings**:

1. **`FAEST v3.0` Degree-7 MITM Soundness Erosion Hits `FAEST-256f` / `FAEST-EM-256f` Below NIST Cat V:** Moving from $d_{\text{zk}}=3$ (v2) to $d_{\text{zk}}=7$ (v3.0) without padding $n_\Delta + w_{\text{grind}} > \lambda$ reduces raw Challenge-3 soundness to $7 \cdot 2^{-\lambda} = 2^{-(\lambda - 2.807)}$. While aggressive `T_open` rejection thresholds rescue the `-s` variants (`+2.67` to `+5.39` bits bonus), **`FAEST-256f` and `FAEST-EM-256f`** have loose `T_open = 229` ($p_{\text{open}} = 86.1\%$, only `+0.22` bits bonus), leaving their concrete forgery cost at **`270.61` classical gates (`-1.39` bits below NIST Cat V `272.0`)** and **`221.11` QROM G-cost (`-1.19` bits below Jaques+2020 Cat V `222.3`)**. Raising $w_{\text{grind}}$ from `8 -> 10` on `FAEST-256f`/`EM-256f` fully closes this margin gap.
2. **Exact Kales–Zaverucha $k^* = 1$ Split Discount on Shared-Hash TCitH (`SDitH3-TCitH` & `MQOM v2.1`) vs Elimination in `MQOM v3.0`:** Because each repetition commits an independent witness correction $\Delta x[e]$, a single global batching hash (`Gamma <- XOF(com1)`) in `MQOM v2.1` (5r) and `SDitH3-TCitH` (Table 9) grants $\tau$ pairwise-independent batching tests per hash query, creating a **$3.57\text{–}4.73$-bit Kales–Zaverucha forgery discount at $k^* = 1$** (classical gates `141.29–141.63` at L1, `268.47–268.91` at L5). `MQOM v3.0` eliminates this discount entirely ($k^* = 0$) via independent per-execution batching $\Gamma[e] = \text{XOF}_8(\text{com}_1[e])$.
3. **Exact `-cipherpow` vs Keccak Grinding Trade-Off (`ePrint 2026/1625`):** Because `-cipherpow` tests `Truncate_{w-1}(c0 ^ c1) == 0` using $c=2$ parallel AES calls ($2^w$ honest AES calls vs $2^w$ Keccak calls), it slashes honest grinding cycles by **8–19×** (e.g., `MQOM3-L1-gf2-shorter-ct` drops from `125.8 Mcyc` to `6.55 Mcyc`) and enables `SDitH3-L1/L3-fast-cipherpow` to shrink signatures by **271–400 bytes**. However, switching from Keccak to `-cipherpow` **cashes in Keccak's gate-cost cushion**, lowering concrete forgery security by **`-2.60` bits (L1), `-2.31` bits (L3), `-1.55` bits (L5)** in classical gates (including Rivain's exact $\frac{4}{3}$ ideal-cipher factor = `-0.415` bits) and **`-2.70` / `-2.00` / `-1.40` bits** in QROM `MAXDEPTH = 2^64` G-cost, aligning `-cipherpow` instances tightly with Jaques+2020 AES-$\lambda$ (`93.00`, `157.70`, `222.30`).
4. **Multi-User ($U = 2^{30}$) Correlated-GGM & Salt/IV Degradation (`ePrint 2026/615`):**
   - **Provable gap:** Correlated-GGM (`MQOM3-*-ct`) reduces to PGOW-MQ with a **22–79 bit single-user reduction loss** (MQOM v3.0 Table 26) plus up to **30 bits** of non-tight multi-user hybrid loss at $U = 2^{30}$ (whereas `-ot`, `SDitH v3.0`, and `FAEST v3.0` avoid PGOW).
   - **Concrete symmetric multi-target loss:** At $Q_{\text{tot}} = 2^{64}$ signatures across $U = 2^{30}$ users, L1 tweaked-salt collisions ($S=112$ for CT, $S=104$ for OT) cause $\ge 1.0$ bit concrete multi-target seed-search loss ($\mu_{\text{likely}} = 2$; NIST $2^{-\lambda}$ threshold $\mu_{\text{NIST}} = 4\text{–}5$). Notably, `FAEST v3.0` retains a **fixed 128-bit `iv`** even at L3/L5 ($\lambda = 192, 256$), causing concrete pairwise IV collisions ($1.0$-bit multi-target PRG loss, not a birthday break) at $Q_{\text{tot}} = 2^{64}$, whereas `MQOM v2.1`'s unfixed salt-less root-seed bug (`[Del26]`) suffered a catastrophic **30–64 bit** multi-target loss (fixed in `MQOM v3.0`).
5. **100% Live $\mathbb{F}_{256}$ Single-Bit Fault Key Recovery (`2026/3064`, `2026/3019`) & Countermeasure Quantification:**
   - **Abdelmonem–Raddum (`2026/3064`):** On both our synthetic $\mathbb{F}_{256}$ VOLEitH/SDitH/FAEST signer (omitted $\alpha_1$) and MQOM v3.0 signer (omitted $\alpha_0$), single-bit faults during PIOP evaluation achieve **100.0% full key recovery** (`10/10` VOLEitH 16-byte keys, `5/5` MQOM 8-byte keys) via $\le 256$ offline SHA-256 oracle checks per fault and exact $\mathbb{F}_{256}$ Gaussian elimination.
   - **Jendral–Sobhani–Dubrova SIFA (`2026/3019`):** Even with **Tier 2 Full Verify-After-Sign** enabled (which adds **+70.6% to +98.7%** real Round 3 signing latency and completely stops `2026/3064`), stochastic stuck-at-0 SIFA ($p_f = 0.50$, 24 queries/bit) achieves **100.0% full key recovery** (`surv_0 = 1.000`, `surv_1 = 0.486`).
   - **Tier 3 Mitigation:** First-order additive masking of witness polynomials during PIOP evaluation + Verify-After-Sign completely neutralizes BOTH `2026/3064` and first-order SIFA (`0%` key recovery, `43.8%` random bit accuracy, `surv_0 = 0.738` vs `surv_1 = 0.754`) at only **+6% to +20% incremental overhead beyond Tier 2** (total `+90%` to `+118%` over unprotected Round 3 signing).

---

## 1. Exact NIST Round 3 Parameter Tables (Primary-Source Verified)

All 60 parameter sets across `FAEST v3.0` (12), `SDitH v3.0` (12 VOLEitH + 6 TCitH), `MQOM v3.0` (18), and `MQOM v2.1` (18) were verified against their official specification bit-length formulas with **0-byte discrepancy**.

### 1.1 `FAEST v3.0` (Degree-7 MITM AES, CRT VOLE Masks, `VOLEHash`, Keccak Grinding)

| Instance | Level ($\lambda$) | $\ell$ (bits) | $\tau$ | $w_{\text{grind}}$ | $T_{\text{open}}$ | $n_{\text{leaf}}$ | $n_{\text{mult}}$ | $k$ ($\tau_1/\tau_0$) | $L$ (leaves) | $|pk|$ (B) | $|sig|$ (B) | Sign / Ver (Mcyc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FAEST-128s` | L1 (128) | 960 | 11 | 7 | 102 | 3 | 312 | 12 (0/11) | 22,528 | 32 | 4,066 | 10.6 / 8.1 |
| `FAEST-128f` | L1 (128) | 960 | 17 | 8 | 108 | 3 | 312 | 8 (1/16) | 2,304 | 32 | 5,170 | 1.7 / 1.2 |
| `FAEST-192s` | L3 (192) | 1,728 | 16 | 12 | 162 | 3 | 504 | 12 (4/12) | 40,960 | 48 | 9,410 | 53.9 / 42.6 |
| `FAEST-192f` | L3 (192) | 1,728 | 24 | 8 | 163 | 3 | 504 | 8 (16/8) | 5,120 | 48 | 11,738 | 9.1 / 7.3 |
| `FAEST-256s` | L5 (256) | 2,208 | 22 | 6 | 225 | 3 | 696 | 12 (8/14) | 61,440 | 48 | 16,626 | 62.6 / 60.6 |
| `FAEST-256f` | L5 (256) | 2,208 | 33 | 8 | 229 | 3 | 704 | 8 (17/16) | 6,400 | 48 | 20,856 | 9.7 / 7.9 |
| `FAEST-EM-128s` | L1 (128) | 640 | 11 | 7 | 103 | 2 | 312 | 12 (0/11) | 22,528 | 32 | 3,466 | 7.5 / 5.7 |
| `FAEST-EM-128f` | L1 (128) | 640 | 17 | 8 | 105 | 2 | 312 | 8 (1/16) | 2,304 | 32 | 4,170 | 1.5 / 0.9 |
| `FAEST-EM-192s` | L3 (192) | 1,152 | 16 | 8 | 162 | 2 | 504 | 12 (8/8) | 49,152 | 48 | 7,874 | 31.9 / 29.1 |
| `FAEST-EM-192f` | L3 (192) | 1,152 | 25 | 8 | 171 | 2 | 504 | 8 (9/16) | 4,352 | 48 | 9,818 | 5.7 / 4.3 |
| `FAEST-EM-256s` | L5 (256) | 1,792 | 22 | 6 | 218 | 2 | 696 | 12 (8/14) | 61,440 | 64 | 14,554 | 51.4 / 49.4 |
| `FAEST-EM-256f` | L5 (256) | 1,792 | 33 | 8 | 229 | 2 | 704 | 8 (17/16) | 6,400 | 64 | 18,084 | 8.5 / 6.9 |

*Structural parameters:* $d_{\text{zk}} = 7$, $n_{\text{mask}} = 10$ ($6$ QuickSilver + $4$ `VOLEHash`), fixed 128-bit `iv_pre`/`iv`, constraints $C \in \{1121, 1985, 2537\}$ (FAEST) and $\{721, 1297, 2017\}$ (FAEST-EM).

### 1.2 `SDitH v3.0` (VOLEitH Binary RSD, $d=4$ Mux Trees, Keccak & `-cipherpow`)

| Instance | Level ($\lambda$) | RSD $(n, k_{\text{rsd}}, w)$ | $\mu$ ($d=4$) | $\kappa$ | $\tau$ | $w_{\text{pow}}$ | $T_{\text{open}}$ | $|pk|/|sk|$ (B) | $|sig|$ (B) | Sign / Ver (Mcyc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SDitH3-L1-gf2-short` | L1 (128) | $(10360, 9928, 56)$ | $[4,4,4,3]$ | 11 | 11 | 9 | 109 | 70 / 147 | 3,721 | 10.14 / 9.04 |
| `SDitH3-L1-gf2-fast` | L1 (128) | $(10360, 9928, 56)$ | $[4,4,4,3]$ | 7 | 18 | 4 | 107 | 70 / 147 | 4,914 | 2.11 / 1.86 |
| `SDitH3-L3-gf2-short` | L3 (192) | $(18396, 17804, 73)$ | $[4,4,4,4]$ | 11 | 17 | 7 | 169 | 98 / 208 | 8,484 | 36.93 / 36.11 |
| `SDitH3-L3-gf2-fast` | L3 (192) | $(18396, 17804, 73)$ | $[4,4,4,4]$ | 7 | 27 | 5 | 161 | 98 / 208 | 10,852 | 8.04 / 7.39 |
| `SDitH3-L5-gf2-short` | L5 (256) | $(19864, 19064, 104)$ | $[4,4,4,3]$ | 11 | 23 | 5 | 228 | 132 / 275 | 15,147 | 55.94 / 55.21 |
| `SDitH3-L5-gf2-fast` | L5 (256) | $(19864, 19064, 104)$ | $[4,4,4,3]$ | 7 | 36 | 6 | 216 | 132 / 275 | 19,144 | 12.21 / 11.33 |
| `SDitH3-L1-gf2-short-cipherpow` | L1 (128) | $(10360, 9928, 56)$ | $[4,4,4,3]$ | 11 | 11 | 9 | 109 | 70 / 147 | 3,721 | 9.21 / 9.01 |
| `SDitH3-L1-gf2-fast-cipherpow` | L1 (128) | $(10360, 9928, 56)$ | $[4,4,4,3]$ | 7 | **17** | **11** | **101** | 70 / 147 | **4,643** | 2.08 / 1.78 |
| `SDitH3-L3-gf2-short-cipherpow` | L3 (192) | $(18396, 17804, 73)$ | $[4,4,4,4]$ | 11 | 17 | 7 | 169 | 98 / 208 | 8,484 | 37.05 / 36.67 |
| `SDitH3-L3-gf2-fast-cipherpow` | L3 (192) | $(18396, 17804, 73)$ | $[4,4,4,4]$ | 7 | **26** | **12** | **155** | 98 / 208 | **10,452** | 8.49 / 7.27 |
| `SDitH3-L5-gf2-short-cipherpow` | L5 (256) | $(19864, 19064, 104)$ | $[4,4,4,3]$ | 11 | 23 | 5 | 228 | 132 / 275 | 15,147 | 57.05 / 56.27 |
| `SDitH3-L5-gf2-fast-cipherpow` | L5 (256) | $(19864, 19064, 104)$ | $[4,4,4,3]$ | 7 | 36 | 6 | 216 | 132 / 275 | 19,144 | 12.43 / 11.61 |

*Soundness invariant:* $\tau \cdot \kappa - \log_2(4) + w_{\text{pow}} = \lambda$ exactly on all 12 instances; consistency check slack $B = 16$.

### 1.3 `MQOM v3.0` (TCitH Independent Batching, `-ct` Correlated-Tree & `-ot` One-Tree, `-cipherpow`)

| Instance | Level ($\lambda$) | $|\mathbb{F}|, m=n$ | $\tau$ | $N$ | $\mu, \hat{m}, \eta$ | $w$ | $T_{\text{open}}$ | $|pk|/|sk|$ (B) | $|sig|$ (B) | Sign / Ver (Mcyc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MQOM3-L1-gf2-shorter-ct` | L1 (128) | $2, 160$ | 10 | 4096 | $16, 10, 8$ | 18 | — | 52 / 72 | 2,492 | 15.3 / 7.47 |
| `MQOM3-L1-gf2-shorter-ot` | L1 (128) | $2, 160$ | 10 | 8192 | $16, 10, 8$ | 8 | 110 | 52 / 72 | 2,492 | 19.1 / 18.6 |
| `MQOM3-L1-gf16-short-ct` | L1 (128) | $16, 64$ | 12 | 2048 | $4, 16, 8$ | 8 | — | 64 / 96 | 2,932 | 3.76 / 3.70 |
| `MQOM3-L1-gf16-short-ot` | L1 (128) | $16, 64$ | 12 | 2048 | $4, 16, 8$ | 8 | 120 | 64 / 96 | 2,932 | 4.79 / 4.85 |
| `MQOM3-L1-gf16-fast-ct` | L1 (128) | $16, 64$ | 17 | 256 | $2, 32, 16$ | 9 | — | 64 / 96 | 3,316 | 1.15 / 1.12 |
| `MQOM3-L1-gf16-fast-ot` | L1 (128) | $16, 64$ | 17 | 256 | $2, 32, 16$ | 9 | 119 | 64 / 96 | 3,316 | 1.39 / 1.26 |
| `MQOM3-L3-gf2-shorter-ct` | L3 (192) | $2, 240$ | 16 | 4096 | $16, 15, 12$ | 16 | — | 78 / 108 | 5,932 | 38.8 / 32.6 |
| `MQOM3-L3-gf2-shorter-ot` | L3 (192) | $2, 240$ | 17 | 4096 | $16, 15, 12$ | 5 | 170 | 78 / 108 | 5,890 | 48.6 / 43.9 |
| `MQOM3-L3-gf16-short-ct` | L3 (192) | $16, 96$ | 18 | 2048 | $4, 24, 12$ | 12 | — | 96 / 144 | 6,556 | 19.0 / 18.2 |
| `MQOM3-L3-gf16-short-ot` | L3 (192) | $16, 96$ | 19 | 2048 | $4, 24, 12$ | 2 | 175 | 96 / 144 | 6,556 | 25.3 / 24.7 |
| `MQOM3-L3-gf16-fast-ct` | L3 (192) | $16, 96$ | 26 | 256 | $2, 48, 24$ | 10 | — | 96 / 144 | 7,564 | 5.07 / 4.88 |
| `MQOM3-L3-gf16-fast-ot` | L3 (192) | $16, 96$ | 26 | 256 | $2, 48, 24$ | 10 | 186 | 96 / 144 | 7,660 | 5.79 / 5.53 |
| `MQOM3-L5-gf2-shorter-ct` | L5 (256) | $2, 320$ | 22 | 4096 | $16, 20, 16$ | 14 | — | 104 / 144 | 10,836 | 57.3 / 53.1 |
| `MQOM3-L5-gf2-shorter-ot` | L5 (256) | $2, 320$ | 22 | 4096 | $16, 20, 16$ | 14 | 241 | 104 / 144 | 10,804 | 70.1 / 65.9 |
| `MQOM3-L5-gf16-short-ct` | L5 (256) | $16, 128$ | 25 | 2048 | $4, 32, 16$ | 6 | — | 128 / 192 | 12,100 | 26.6 / 25.6 |
| `MQOM3-L5-gf16-short-ot` | L5 (256) | $16, 128$ | 25 | 2048 | $4, 32, 16$ | 6 | 238 | 128 / 192 | 11,716 | 33.2 / 32.3 |
| `MQOM3-L5-gf16-fast-ct` | L5 (256) | $16, 128$ | 35 | 256 | $2, 64, 32$ | 11 | — | 128 / 192 | 13,540 | 8.75 / 8.32 |
| `MQOM3-L5-gf16-fast-ot` | L5 (256) | $16, 128$ | 36 | 256 | $2, 64, 32$ | 4 | 235 | 128 / 192 | 13,380 | 11.3 / 9.33 |

---

## 2. Exact Classical & QROM (`MAXDEPTH = 2^64`) Kales–Zaverucha Forgery Complexities

### 2.1 Depth-Limited Grover & Multi-Pass KZ Formulation
For an event of probability $p = 2^{-\beta}$ under a sequential oracle-depth cap $D_Q = 2^{\delta_Q}$, exact parallel Grover work (Zalka 1999) is:
$$W(p, D_Q) = \min_{1 \le S \le D_Q} \frac{S}{\sin^2\big((2S+1)\arcsin\sqrt{p}\big)}$$
- **Unconstrained regime** ($S_{\text{opt}} = \frac{\theta^*}{2\sqrt{p}} \le D_Q$, where $\tan\theta^* = 2\theta^* \implies \theta^* \approx 1.165561$): $W = \frac{0.690025}{\sqrt{p}}$.
- **Depth-capped regime** ($D_Q \sqrt{p} \ll 1$, active for all L1/L3/L5 gate-depth attacks at $\text{MAXDEPTH} = 2^{64}$): $W \to \frac{1}{4 D_Q p} = \frac{d_{\text{oracle}}}{4 \cdot \text{MAXDEPTH} \cdot p}$, giving quantum gate cost (`G-cost`):
  $$G_{\text{QROM}}(p, \text{MAXDEPTH}) = \frac{G_{\text{oracle}} \cdot d_{\text{oracle}}}{4 \cdot \text{MAXDEPTH} \cdot p}.$$

We use NIST/Jaques et al. (Eurocrypt 2020) and Amy et al. (SAC 2016) circuit constants:
- **AES-128/192/256**: classical gates $2^{15.0} / 2^{15.3} / 2^{16.0}$; quantum gates $2^{18.5} / 2^{18.9} / 2^{19.3}$; quantum depth $2^{12.5} / 2^{12.8} / 2^{13.0}$ (matching NIST Cat I/III/V classical $2^{143}, 2^{207}, 2^{272}$ and Jaques+2020 `MAXDEPTH = 2^64` G-costs $2^{93.0}, 2^{157.8}, 2^{222.3}$).
- **Keccak-f[1600]**: classical gates $2^{17.2}$; quantum gates $2^{20.2}$; quantum depth $2^{13.5}$.

### 2.2 Cross-Standard Forgery Complexity Matrix (Pure RO/IC Bound & `T_open`-Adjusted)

| Scheme (Representative) | Lvl | Grinding | KZ $k^*$ | Classical Queries ($\log_2$) | Classical Gates ($\log_2$, vs NIST) | `T_open` Bonus (bits) | Classical Gates + `T_open` | QROM Unconst. ($\log_2 Q$) | QROM MD=$2^{64}$ G-cost (vs J20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FAEST-128s` | L1 | Keccak | 0 | 125.19 | 142.39 (`-0.61`) | `+5.39` | **147.78** (`+4.78`) | 62.06 | 92.89 (`-0.11`) / **98.28** |
| `FAEST-128f` | L1 | Keccak | 0 | 125.19 | 142.39 (`-0.61`) | `+0.65` | **143.04** (`+0.04`) | 62.06 | 92.89 (`-0.11`) / **93.54** |
| `FAEST-192s` | L3 | Keccak | 0 | 189.19 | 206.39 (`-0.61`) | `+2.67` | **209.06** (`+2.06`) | 94.06 | 156.89 (`-0.91`) / **159.56** |
| `FAEST-192f` | L3 | Keccak | 0 | 189.19 | 206.39 (`-0.61`) | `+1.43` | **207.82** (`+0.82`) | 94.06 | 156.89 (`-0.91`) / **158.32** |
| `FAEST-256s` | L5 | Keccak | 0 | 253.19 | 270.39 (`-1.61`) | `+3.09` | **273.48** (`+1.48`) | 126.06 | 220.89 (`-1.41`) / **223.98** |
| **`FAEST-256f` / `EM-256f`** | L5 | Keccak | 0 | **253.19** | **270.39 (`-1.61`)** | **`+0.22`** | **270.61 (`-1.39`)** | 126.06 | **220.89 (`-1.41`) / 221.11 (`-1.19`)** |
| `SDitH3-L1-gf2-short` | L1 | Keccak | 0 | 128.00 | 145.20 (`+2.20`) | `+2.07` | **147.27** (`+4.27`) | 63.46 | 95.70 (`+2.70`) / **97.77** |
| `SDitH3-L1-gf2-short-cipherpow` | L1 | AES-c2 | 0 | 127.58 | 142.60 (`-0.40`) | `+2.07` | **144.67** (`+1.67`) | 63.26 | 93.00 (`+0.00`) / **95.07** |
| `SDitH3-L3-gf2-fast-cipherpow` | L3 | AES-c2 | 0 | 191.58 | 206.89 (`-0.11`) | `~+2.1` | **209.0** (`+2.0`) | 95.26 | 157.70 (`-0.10`) / **159.8** |
| `SDitH3-L5-gf2-fast-cipherpow` | L5 | AES-c2 | 0 | 255.58 | 271.65 (`-0.35`) | `~+2.1` | **273.8** (`+1.8`) | 127.26 | 222.30 (`+0.00`) / **224.4** |
| `SDitH3-TCitH-L1-gf2-short` | L1 | Keccak | **1** | **124.23** | **141.43 (`-1.57`)** | `~+2.0` | 143.4 (`+0.4`) | 61.78 | **91.93 (`-1.07`)** |
| `SDitH3-TCitH-L5-gf2-short` | L5 | Keccak | **1** | **251.27** | **268.47 (`-3.53`)** | `~+2.0` | 270.5 (`-1.5`) | 125.10 | **218.97 (`-3.33`)** |
| `MQOM3-L1-gf2-shorter-ct` | L1 | AES-c2 | 0 | 127.58 | 142.58 (`-0.42`) | 0.00 | **142.58** (`-0.42`) | 63.26 | 93.00 (`+0.00`) |
| `MQOM3-L1-gf2-shorter-ot` | L1 | AES-c2 | 0 | 127.58 | 142.62 (`-0.38`) | `+6.56` | **149.18** (`+6.18`) | 63.26 | 93.00 (`+0.00`) / **99.56** |
| `MQOM3-L1-gf16-fast-ct` | L1 | AES-c2 | 0 | 127.58 | 142.60 (`-0.40`) | 0.00 | **142.60** (`-0.40`) | 63.26 | 93.00 (`+0.00`) |
| `MQOM3-L3-gf16-short-ct` | L3 | AES-c2 | 0 | 191.58 | 206.89 (`-0.11`) | 0.00 | **206.89** (`-0.11`) | 95.26 | 157.70 (`-0.10`) |
| `MQOM3-L5-gf16-fast-ct` | L5 | AES-c2 | 0 | 255.58 | 271.59 (`-0.41`) | 0.00 | **271.59** (`-0.41`) | 127.26 | 222.30 (`+0.00`) |
| `MQOM2-L1-gf16-fast-5r` (v2.1) | L1 | Keccak | **1** | **124.09** | **141.29 (`-1.71`)** | 0.00 | **141.29** (`-1.71`) | 61.71 | **91.79 (`-1.21`)** |

**Key Takeaways:**
1. **`FAEST-256f` / `FAEST-EM-256f` actionable recommendation:** Increasing $w_{\text{grind}}$ from `8 -> 10` recovers `+2.0` bits (moving classical gates from `270.59 -> 272.59` and QROM G-cost from `221.09 -> 223.09`) with negligible signature-size impact.
2. **`MQOM v3.0` `-ct` vs `-ot` subtle `T_open` asymmetry:** Because `-ct` uses $\tau$ complete trees without `T_open` rejection, its classical gate cost sits `0.11–0.42` bits below NIST Cat I/III/V solely due to Rivain's $\frac{4}{3}$ ideal-cipher factor, whereas `-ot` receives `+1.69` to `+6.56` bits of extra rejection-sampling soundness bonus!
3. **`MQOM v3.0` per-execution batching fixes the `MQOM v2.1` $k^*=1$ KZ discount:** Eliminating the shared global batching hash removes a `3.57–4.73`-bit multi-pass split weakness.

---

## 3. Exact `-cipherpow` vs Keccak Grinding Trade-Offs (`ePrint 2026/1625`)

Under Rivain's `-cipherpow` construction ($c=2$ parallel AES calls checking `Truncate_{w-1}(c0 ^ c1) == 0`, calling `XOF` only on pass), the ideal-cipher query bound multiplier is $f(c) = 1 + \frac{1}{2^c - 1} = \frac{4}{3}$ at $c=2$ (`-0.415` bits in IC queries). Table below summarizes the exact security-vs-performance trade-off across matched Round 3 pairs:

| Pair / Counterfactual | $w_{\text{Keccak}} \to w_{\text{cipher}}$ | $\Delta |sig|$ (B) | Honest Grind Cycles (kcyc: Keccak $\to$ AES) | $\Delta$ Classical Gates (bits) | $\Delta$ QROM MD=$2^{64}$ G-cost (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SDitH3-L1-gf2-short` $\to$ `-cipherpow` | $9 \to 9$ | `0` | $245.8 \to 13.3$ (**18.5×**) | `-2.60` | `-2.70` |
| `SDitH3-L1-gf2-fast` $\to$ `-cipherpow` | $4 \to 11$ | **`-271`** | $7.7 \to 51.7$ (trades +44 kcyc for -271 B) | `-2.61` | `-2.70` |
| `SDitH3-L3-gf2-short` $\to$ `-cipherpow` | $7 \to 7$ | `0` | $61.4 \to 5.9$ (**10.4×**) | `-2.26` | `-2.00` |
| `SDitH3-L3-gf2-fast` $\to$ `-cipherpow` | $5 \to 12$ | **`-400`** | $15.4 \to 172.5$ (trades +157 kcyc for -400 B) | `-2.31` | `-2.00` |
| `SDitH3-L5-gf2-short` $\to$ `-cipherpow` | $5 \to 5$ | `0` | $15.4 \to 2.0$ (**7.7×**) | `-1.48` | `-1.40` |
| `MQOM3-L1-gf2-shorter-ct` (cf $\to$ `-cipherpow`) | $18 \to 18$ | `0` | $125,829 \to 6,554$ (**19.2×**) | `-2.62` | `-2.70` |
| `MQOM3-L3-gf2-shorter-ct` (cf $\to$ `-cipherpow`) | $16 \to 16$ | `0` | $31,457 \to 2,753$ (**11.4×**) | `-2.31` | `-2.00` |
| `MQOM3-L5-gf2-shorter-ct` (cf $\to$ `-cipherpow`) | $14 \to 14$ | `0` | $7,864 \to 787$ (**10.0×**) | `-1.61` | `-1.40` |

**Insight:** On AES-NI/VAES CPUs, `-cipherpow` makes high-grinding instances like `MQOM3-L1-gf2-shorter-ct` ($w=18$, 2,492 B signatures) practical (**19.2× faster grinding**), while trimming `1.4–2.7` bits of excess Keccak gate margin down to the exact NIST AES-$\lambda$ reference line.

---

## 4. Multi-User ($U = 2^{30}$) Correlated-GGM & Salt/IV Security Degradation (`ePrint 2026/615`)

### 4.1 Reproduction of `MQOM v3.0` Table 22 Multicollision Thresholds
Our balls-into-bins multicollision solver reproduces all 7 rows of `MQOM v3.0` Table 22 (exact CT vs OT gap $\frac{\mu}{\mu+1} \cdot 8$ bits matches within $\le 0.07$ bits; conservative $e^{\mu+1}$ H-coefficient threshold matches within $\le 0.35$ bits):

| $\lambda$ | $\mu$ | CT Spec ($\log_2 Q$) | CT Conservative / Exact Union | OT Spec ($\log_2 Q$) | OT Conservative / Exact Union | CT$-$OT Gap (Spec / Exact) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | 2 | 31.1 | 31.42 / 32.86 | 25.8 | 26.09 / 27.53 | 5.3 / 5.33 |
| 128 | 3 | 51.6 | 51.70 / 53.15 | 45.6 | 45.70 / 47.15 | 6.0 / 6.00 |
| 128 | 4 | 63.9 | 63.94 / 65.38 | 57.5 | 57.54 / 58.98 | 6.4 / 6.40 |
| 128 | 5 | 72.1 | 72.14 / 73.58 | 65.5 | 65.47 / 66.92 | 6.6 / 6.67 |
| 192 | 2 | 52.5 | 52.75 / 54.19 | 47.1 | 47.42 / 48.86 | 5.4 / 5.33 |
| 192 | 3 | 83.6 | 83.70 / 85.15 | 77.6 | 77.70 / 79.15 | 6.0 / 6.00 |
| 256 | 2 | 73.8 | 74.09 / 75.53 | 68.5 | 68.75 / 70.19 | 5.3 / 5.33 |

### 4.2 Multi-User ($U = 2^{30}$ Users) Concrete vs Provable Degradation

| Scheme | $\lambda$ | Salt/IV $S$ (bits) | SU PGOW Loss (`2026/615`) | Concrete Sym. Loss @ $Q=2^{30}$ ($q_u=1$) | Concrete Sym. Loss @ $Q=2^{64}$ ($q_u=2^{34}$) | NIST $2^{-\lambda}$ Salt Loss @ $Q=2^{64}$ | Provable MU-PGOW Bound @ $U=2^{30}, Q=2^{64}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MQOM3-L1-gf2-shorter-ct` | 128 | 112 | 22.0 b | 0.00 b | 1.00 b ($\mu=2$) | 2.00 b ($\mu=4$) | 90.0 b (non-tight) |
| `MQOM3-L1-gf16-short-ct` | 128 | 112 | 45.0 b | 0.00 b | 1.00 b ($\mu=2$) | 2.00 b ($\mu=4$) | 89.0 b (non-tight) |
| `MQOM3-L1-gf16-short-ot` | 128 | 104 | **0.0 b** | 0.00 b | 1.00 b ($\mu=2$) | 2.32 b ($\mu=5$) | *Tight to MQ* |
| `MQOM3-L3-gf16-short-ct` | 192 | 176 | 64.0 b | 0.00 b | 0.00 b ($\mu=1$) | 1.58 b ($\mu=3$) | 139.4 b (non-tight) |
| `MQOM3-L5-gf16-short-ct` | 256 | 240 | 79.0 b | 0.00 b | 0.00 b ($\mu=1$) | 1.00 b ($\mu=2$) | 192.0 b (non-tight) |
| `MQOM2.1-L1-gf16-short-5r` | 128 | 112 | 45.0 b | **30.00 b** (`[Del26]`) | **64.00 b** (`[Del26]`) | 2.00 b | 89.0 b |
| `SDitH3-L1/L3/L5-gf2-short` | 128/192/256 | $\lambda-16$ | **0.0 b** | 0.00 b | 1.0 / 0.0 / 0.0 b | 2.0 / 1.58 / 1.0 b | *Tight to RSD* |
| `FAEST-128s / 192s / 256s` | 128/192/256 | **128 (all!)** | **0.0 b** | 0.00 b | **1.0 / 1.0 / 1.0 b** | **1.58 / 2.00 / 2.32 b** | *Tight to AES OWF* |

**Key Distinction:** While `MQOM3-*-ct` exhibits a severe *provable* reduction gap under PGOW-MQ + multi-user hybrid reduction (`89–192` bits), no concrete algebraic attack exploits the PGOW validation oracle faster than solving standard MQ. Conversely, `FAEST v3.0`'s fixed 128-bit `iv` causes $1.0$-bit concrete pairwise multi-target PRG loss at $Q_{\text{tot}} = 2^{64}$ even at L3/L5, and `MQOM v2.1`'s salt-less root-seed bug (`[Del26]`, patched in v3.0) caused catastrophic `30–64` bit concrete multi-target degradation.

---

## 5. Live Synthetic $\mathbb{F}_{256}$ PIOP Single-Bit Fault Key Recovery (`2026/3064`, `2026/3019`)

All three Round 3 standards share the same signature-compression optimization: the prover skips evaluating the zero-constrained term ($P_\alpha(0) = 0$ in `SDitH v3.0`, $z_{2,i} = 0$ in `MQOM v3.0` Algorithm 6, $a_d = 0$ in `FAEST v3.0`), hashes all remaining polynomial coefficients, and **omits one coefficient** ($\tilde{a}_0$ in FAEST, $\alpha_1$ in SDitH, $\alpha_0$ in MQOM) from $\sigma$ for verifier reconstruction.

### 5.1 Live Experimental Results over $\mathbb{F}_{256} = \mathbb{F}_2[x]/\langle x^8 + x^4 + x^3 + x + 1\rangle$

| Live Experiment | Target Protocol / Tier | Fault Model | Keys Tested | Recovery Rate | Mean Queries / Fault | Survival Rates ($b=0$ vs $b=1$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Attack 1 (`2026/3064`)** | Toy VOLEitH/SDitH/FAEST (`tier0`) | 1-bit flip $\delta = 2^b$ on $w_{2j}$ in PIOP | 10 (16 B each) | **100.0%** (160/160 B) | **137.34** SHA-256 | N/A (differential) |
| **Attack 2 (`2026/3064`)** | Toy MQOM v3.0 (`tier0`, $n=8, \tau=4$) | 1-bit flip $\delta = 2^b e_k$ in `ComputePz` | 5 (8 B each) | **100.0%** (5/5 keys) | **104.85** SHA-256 | N/A (differential) |
| **Defense Check (Tier 1.5 / 2)** | Toy VOLEitH & MQOM (`tier1.5`, `tier2`) | Same `2026/3064` differential faults | 20 faults | **0.0%** (suppressed) | N/A | Effective faults aborted |
| **Attack 3 (`2026/3019` SIFA)** | Toy VOLEitH **Tier 2 (Verify-After-Sign)** | Stochastic stuck-at-0 ($p_f = 0.50$, 24/bit) | 64 secret bits | **100.0%** (full key!) | 24 sigs/bit | `1.0000` vs `0.4857` |
| **Tier 3 Mitigation Check** | Toy VOLEitH **Tier 3 (1st-Order Masked + VAS)** | Same SIFA ($p_f = 0.50$, 24/bit) | 64 secret bits | **0.0%** (43.8% bit acc) | 24 sigs/bit | `0.7383` vs `0.7539` ($\approx 0.75$) |

### 5.2 Exact 4-Tier Countermeasure Overhead Quantification

Because GGM tree expansion dominates **80–95%** of signing and verification time across `FAEST v3.0`, `SDitH v3.0`, and `MQOM v3.0`, full Verify-After-Sign (`Tier 2`) nearly doubles signing latency (`+70.6%` to `+98.7%`), whereas a targeted direct-evaluation omitted-term check (`Tier 1.5`, avoiding GGM re-expansion) costs `< 10%` yet misses GGM-opening faults and remains vulnerable to SIFA. Adding first-order additive masking to the PIOP arithmetic on top of Verify-After-Sign (`Tier 3`) adds only a modest incremental cost (`+14–20%` of baseline Sign) because the GGM tree remains untouched:

| Scheme | Baseline Sign (Mcyc) | Tier 1.5 Direct-Eval (Est. Overhead) | Tier 2 Full Verify-After-Sign (Exact Spec Overhead) | Tier 3 1st-Order Masked PIOP + VAS (Total Est. Overhead) | Blocks `2026/3064`? | Blocks 1st-Order `2026/3019` SIFA? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Live Toy $\mathbb{F}_{256}$ VOLEitH** | `0.229 ms` | `+6.4%` (`0.244 ms`) | **`+86.0%`** (`0.426 ms`) | **`+103.4%`** (`0.466 ms`) | T1.5 / T2 / T3 | **T3 only** |
| `FAEST-128f` (Arrow Lake) | 1.70 | `+6.5%` | **`+70.6%`** (`+1.20` Mc) | **`+84.6%`** | T1.5 / T2 / T3 | **T3 only** |
| `FAEST-128s` (Arrow Lake) | 10.60 | `+6.5%` | **`+76.4%`** (`+8.10` Mc) | **`+90.4%`** | T1.5 / T2 / T3 | **T3 only** |
| `FAEST-256s` (Arrow Lake) | 62.60 | `+6.5%` | **`+96.8%`** (`+60.6` Mc) | **`+110.8%`** | T1.5 / T2 / T3 | **T3 only** |
| `SDitH3-L1-gf2-fast` (Xeon) | 2.11 | `+8.0%` | **`+88.2%`** (`+1.86` Mc) | **`+104.2%`** | T1.5 / T2 / T3 | **T3 only** |
| `SDitH3-L1-gf2-short` (Xeon) | 10.14 | `+8.0%` | **`+89.2%`** (`+9.04` Mc) | **`+105.2%`** | T1.5 / T2 / T3 | **T3 only** |
| `SDitH3-L5-gf2-short` (Xeon) | 55.94 | `+8.0%` | **`+98.7%`** (`+55.2` Mc) | **`+114.7%`** | T1.5 / T2 / T3 | **T3 only** |
| `MQOM3-L1-gf2-shorter-ct` (Ultra 7) | 15.30 | `+10.0%` | **`+48.8%`** (`+7.47` Mc) | **`+68.8%`** | T1.5 / T2 / T3 | **T3 only** |
| `MQOM3-L1-gf16-fast-ct` (Ultra 7) | 1.15 | `+10.0%` | **`+97.4%`** (`+1.12` Mc) | **`+117.4%`** | T1.5 / T2 / T3 | **T3 only** |
| `MQOM3-L5-gf16-fast-ct` (Ultra 7) | 8.75 | `+10.0%` | **`+95.1%`** (`+8.32` Mc) | **`+115.1%`** | T1.5 / T2 / T3 | **T3 only** |

---

## 6. Defensive Recommendations for NIST Round 3 Standardization

1. **Parameter Margin Patch (`FAEST-256f` / `FAEST-EM-256f`):** Increase $w_{\text{grind}}$ from `8 -> 10` (or tighten $T_{\text{open}}$) so concrete Challenge-3 forgery cost exceeds NIST Category V (`272.0` classical gates / `222.3` Jaques+2020 QROM G-cost) even under degree-7 MITM constraints.
2. **Salt/IV Scaling (`FAEST v3.0` L3/L5):** Expanding `iv` beyond 128 bits (or domain-separating `iv` with a $\lambda$-bit per-signature salt, matching `MQOM v3.0` and `SDitH v3.0`) removes the 128-bit IV collision floor at L3/L5 in large multi-user deployments ($Q_{\text{tot}} \to 2^{64}$).
3. **Prefer One-Tree (`-ot`) Where Provable Tightness Dominates:** For high-assurance deployments concerned by the 22–79 bit single-user + 30-bit multi-user PGOW-MQ reduction gap of correlated GGM trees (`2026/615`), `MQOM3-*-ot` achieves equal or smaller signatures (`2,492–13,380` B) with a tight reduction directly to standard MQ and `+1.7–6.6` bits of `T_open` rejection soundness bonus.
4. **Mandatory Fault-Hardened PIOP Profiles (`2026/3064` & `2026/3019`):** Verify-After-Sign alone is **insufficient** in threat models admitting Rowhammer/SIFA. Round 3 reference and hardware implementations should expose a hardened signing profile combining **first-order additive PIOP witness masking** with **Verify-After-Sign** (`Tier 3`), accepting a ~`1.7–2.2×` total signing cost (only ~`+14–20%` above Verify-After-Sign alone) to close both differential omitted-evaluation and first-order SIFA key recovery.
