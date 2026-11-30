# Practical Feasibility of Factoring a Properly Generated RSA-2048 Modulus

**Literature cutoff: November 29, 2026.** This review is grounded in primary computation announcements and papers, original quantum resource estimates and revisions, experimental error-correction demonstrations, and NIST cryptographic standards. The newest verified classical record was announced on September 19, 2026 (RSA-896), and the newest verified quantum compilation preprints appeared in November 2026.

**Explicit verdict.** **No public result demonstrates general-purpose factoring of a properly generated RSA-2048 modulus.** Classically, the public record reached **RSA-896 (896 bits / 270 decimal digits)** on September 19, 2026, leaving a **1,152-bit gap** and an extrapolated GNFS cost on the order of $10^{12}$ modern GPU-years ($\sim 6.3 \times 10^{14}$ reference CPU core-years). Quantumly, full-size fault-tolerant resource estimates have fallen by nearly three orders of magnitude in physical qubits since 2019—from **20 million** (planar surface code, 2021) to **<1 million** (planar surface code, 2025), **94,000** (qLDPC Pinnacle, Feb 2026), and **22,593** (biased-noise cat qubits, Oct 2026)—while real quantum factoring experiments remain at small toy moduli ($N = 15, 21$). Practical RSA breaks in the wild stem from flawed key generation, protocol oracles, or side-channel/fault leakage rather than general factoring.

---

## 1. The Target and Governing Standards

A properly generated RSA-2048 modulus $N = pq$ is the product of two independently and randomly generated 1,024-bit secret primes $p, q$, where the adversary observes only the public key $(N, e)$ with no side-channel, protocol, or fault oracle:

- **Key generation:** [NIST FIPS 186-5](https://doi.org/10.6028/NIST.FIPS.186-5) (§5.1, Appendix A.1.1) and [NIST SP 800-56B Rev. 2](https://doi.org/10.6028/NIST.SP.800-56Br2) (§6) mandate an approved random-bit generator, secret/destroyed seeds, equal-length primes separated by $|p - q| > 2^{n/2 - 100}$, and private exponent lower bounds ($d > 2^{n/2}$) to exclude Fermat, Wiener, and Boneh–Durfee attacks.
- **Security strength & PQC transition:** [NIST SP 800-57 Part 1 Rev. 5](https://doi.org/10.6028/NIST.SP.800-57pt1r5) (§5.6.1.1, Table 2) assigns RSA-2048 **112 bits of classical security strength**. [NIST IR 8547](https://csrc.nist.gov/pubs/ir/8547/ipd) (*Transition to Post-Quantum Cryptography Standards*) establishes a transition roadmap deprecating quantum-vulnerable public-key algorithms—including RSA-2048—after **2030** and disallowing them after **2035**, driven by the quantum threat rather than classical GNFS feasibility.

---

## 2. Ranked Major Breakthroughs

Ranked by material impact on the estimated resources required to factor a generic, properly generated RSA-2048 modulus:

1. **Shor’s quantum factoring algorithm (1994).** Reduced integer factorization from subexponential to polynomial time $O(n^2 \log n \log \log n)$ via quantum order finding, establishing the only known algorithmic route to arbitrary RSA-size moduli. Physical feasibility depends entirely on circuit compilation and fault-tolerant error correction. [Shor, SIAM J. Comput. 1997](https://doi.org/10.1137/S0097539795293172)
2. **General Number Field Sieve (GNFS) and RSA Challenge records through RSA-896 (1990–2026).** GNFS established the asymptotic $L_N[1/3, (64/9)^{1/3}]$ classical barrier. Measured records progressed from **RSA-155** (512 bits, 1999) and **RSA-768** (768 bits, 2009) to **RSA-240** (795 bits, 2019) and **RSA-250** (829 bits, 2020) on CPUs, and leaped in September 2026 to **RSA-260** (862 bits) and **RSA-896** (896 bits) via AI-assisted GPU ports of CADO-NFS. These records empirically calibrate GNFS scaling and bring RSA-1024 into hyperscaler range (~$30M), but leave a 1,152-bit ($>10^{10}\times$) classical gap to RSA-2048. [Lenstra & Lenstra 1993](https://doi.org/10.1007/BFb0091534) · [RSA-768](https://doi.org/10.1007/978-3-642-14623-7_18) · [Boudot et al. 2020 (RSA-240/250)](https://arxiv.org/abs/2006.06197) · [Lu / Cognition 2026 (RSA-260)](https://cognition.com/blog/factoring-rsa-260) · [Weis 2026 (RSA-896)](https://saweis.net/)
3. **Ekerå–Håstad short discrete log & Gidney–Ekerå surface-code compilation (2017–2021).** Ekerå–Håstad cut the exponent register for balanced RSA moduli from $2n$ to $\sim 1.5n$ (and smaller with multiple runs). Gidney–Ekerå combined windowed modular arithmetic, coset representation, and explicit 2D planar surface-code routing/distillation to bring the full RSA-2048 estimate to **20 million noisy physical qubits in ~8 hours**—roughly a $100\times$ spacetime-volume reduction over earlier physical baselines. [Ekerå–Håstad 2017](https://doi.org/10.1007/978-3-319-59879-6_20) · [Gidney–Ekerå 2021](https://doi.org/10.22331/q-2021-04-15-433)
4. **Approximate residue arithmetic, yoked surface codes, and magic-state cultivation (2024–2025).** Chevignard, Fouque, and Schrottenloher (CFS 2024) pushed logical width near $n/2$ using residue number systems (RNS), initially at $\sim 2 \times 10^{12}$ Toffolis. Gidney (May 2025) streamlined approximate RNS arithmetic to **6.5 billion expected Toffolis** across **1,399 logical qubits**, packed idle qubits into yoked surface-code cold storage, and replaced bulky distillation factories with magic-state cultivation—cutting the planar surface-code requirement by **>20×** to **897,864 (<1 million) physical qubits in ~5 expected days** under unchanged $10^{-3}$ noise and $1\ \mu\text{s}$ cycle assumptions. [CFS 2024](https://eprint.iacr.org/2024/222) · [Gidney 2025](https://arxiv.org/abs/2505.15917) · [Yoked surface codes](https://doi.org/10.1038/s41467-025-59714-1)
5. **High-rate qLDPC, reconfigurable neutral-atom, and biased-noise cat-qubit architectures (2026).** Moving off 2D nearest-neighbor surface codes slashed projected physical qubit counts by another order of magnitude in 2026: **Pinnacle** (Webster et al., Feb 2026) reached **94,000 physical qubits for 1 month** (135k for 1 week; 381k for 1 day) with generalized bicycle qLDPC codes; **Cain et al.** (Mar 2026) mapped RSA-2048 onto reconfigurable neutral atoms (**102,000 qubits in 97 days**, or 11,033 qubits in ~43,000 days); **Mundada et al.** (Apr 2026) modeled heterogeneous modular chips (**190k–381k qubits in <10 days**); and **Pappalardo et al.** (Oct 2026) compiled onto biased-noise LDPC-cat qubits for **22,593 physical cat qubits in 3.14 expected days** (assuming ~100-year bit-flip lifetimes, or ~44,850 qubits for ~1.3-hour lifetimes). Each reaches full RSA-2048 in its resource model under stronger hardware-specific premises. [Pinnacle v2](https://arxiv.org/abs/2602.11457v2) · [Cain et al.](https://arxiv.org/abs/2603.28627) · [Mundada et al.](https://arxiv.org/abs/2604.06319v2) · [Pappalardo et al. v2](https://arxiv.org/abs/2610.37839v2)
6. **Sub-billion-Toffoli RNS circuit compilations (November 2026).** Sharma & Lau reduced logical RNS factoring cost to **2.55 billion Toffolis at 1,806 logical qubits** via shared lookups and lazy residues. Li et al. used LLM-guided verifiable compilation to push expected logical cost **below 1 billion Toffolis for the first time** (**0.984B at 2,485 logical qubits**; **0.950B at 2,919 logical qubits** under strict accounting). These are logical-level results; translating them into physical layouts requires full routing, factory, and error-budget accounting for the wider registers. [Sharma–Lau](https://arxiv.org/abs/2611.08907) · [Li et al.](https://arxiv.org/abs/2611.31158)
7. **Regev’s multidimensional factoring algorithm & pebbling refinements (2023–2025).** Regev (2023) asymptotically reduced per-shot quantum gates from $O(n^2)$ to $\tilde{O}(n^{3/2})$ at the cost of $\sim \sqrt{n}$ independent runs and larger space; Ragavan–Vaikuntanathan (2024), Ekerå–Gärtner (2024), and Kahanamoku-Meyer et al. (2025) reduced its space/pebbling overhead, though Shor-RNS compilations currently remain ahead in end-to-end RSA-2048 physical resource totals. [Regev 2023](https://arxiv.org/abs/2308.06572) · [Kahanamoku-Meyer et al. 2025](https://quantum-journal.org/)

---

## 3. Comparison of Demonstrated vs. Projected Capabilities

| Category | Milestone / Study | Target | Measured or Projected Resources | Key Assumptions / Limitations |
|---|---|---|---|---|
| **Classical demo** | Kleinjung et al. (2009) | RSA-768 (768 bits) | ~1,500 core-years sieving (2.2 GHz AMD Opteron ref.) | GNFS on CPU cluster; measured record. [Report](https://doi.org/10.1007/978-3-642-14623-7_18) |
| **Classical demo** | Boudot et al. (2019) | RSA-240 (795 bits) | ~1,000 core-years total (76 poly, 794 sieve, 83 LA; Xeon Gold 6130 ref.) | CADO-NFS on CPUs; measured record. [Report](https://arxiv.org/abs/2006.06197) |
| **Classical demo** | Boudot et al. (2020) | RSA-250 (829 bits) | ~2,700 ref. CPU core-years (2,450 sieve, 250 LA); matrix $4.05 \times 10^8$ rows | CADO-NFS on CPUs; measured record. [Report](https://arxiv.org/abs/2006.06197) |
| **Classical demo** | Lu / Cognition (Sep 3, 2026) | **RSA-260 (862 bits)** | **~13.5 GPU-years** (~4,900 GPU-days; up to 2,048 B200/H100 GPUs; ~$400k; ~7,010 CPU core-yr equiv.) | GPU-ported CADO-NFS (Devin-assisted); verified $p \times q = \text{RSA-260}$. [Write-up](https://cognition.com/blog/factoring-rsa-260) |
| **Classical demo** | Weis / Anthropic (Sep 19, 2026) | **RSA-896 (896 bits)** | **~30 GPU-years** over ~10 days (up to 2,048 idle GPUs) | GPU-ported CADO-NFS (Claude-assisted); verified $p \times q = \text{RSA-896}$. [Announcement](https://saweis.net/) |
| **Classical projection** | Leading-term GNFS scaling | **RSA-1024 / RSA-2048** | **RSA-1024:** ~900–1,050 GPU-yr (~$31M). **RSA-2048:** **~$1.05 \times 10^{12}$ GPU-yr** (~$3.6 \times 10^{16}$) or **$6.29 \times 10^{14}$ CPU core-yr** | Extrapolation across 1,152 bits; assumes no asymptotic algorithm faster than GNFS. |
| **Quantum demo** | Vandersypen (2001); Martín-López (2012); Falcó et al. (2026) | $N = 15, 21$ | 7 NMR spins ($N=15$); photonic recycled qubits ($N=21$); 2026 QMIO/IBM Shor vs. Regev benchmark ($N=15$) | Compiled toy instances; no fault-tolerant factoring or scaling advantage. [2026 study](https://arxiv.org/abs/2606.17647) |
| **Hybrid / NISQ claim** | Yan et al. (2022) & critique (2023) | Up to 48-bit selected inputs | 10 superconducting qubits (classical LLL + QAOA); claimed 372 qubits for RSA-2048 | Follow-up showed relation collection fails on random $\ge 80$-bit integers even with idealized QAOA. [Yan](https://arxiv.org/abs/2212.12372) · [Critique](https://arxiv.org/abs/2307.09651) |
| **Quantum hardware QEC** | Google Willow (2024/2025); AWS Ocelot (2025); Alice & Bob (2025); Manetsch et al. (2025) | Memory / arrays (not factoring) | $d=7$ surface-code memory (101 qubits, $\epsilon_L \approx 1.43 \times 10^{-3}$/cyc); Ocelot $d=3 \to 5$ cat rep. code; ~44 min idle cat bit-flip; 6,100 neutral atoms | Proves below-threshold memory, noise bias, or array scale—not concurrent logical arithmetic + routing + magic-state factories. [Willow](https://arxiv.org/abs/2408.13687) · [Ocelot](https://arxiv.org/abs/2409.13025) · [Manetsch](https://doi.org/10.1038/s41586-025-09641-4) |
| **Quantum projection** | Gidney–Ekerå (2021) | RSA-2048 | ~6,200 logical / **20M physical qubits**, ~7.4–8 h expected | 2D planar surface code, $p = 10^{-3}$, $1\ \mu\text{s}$ cycle, $10\ \mu\text{s}$ reaction. [Paper](https://doi.org/10.22331/q-2021-04-15-433) |
| **Quantum projection** | Gouzien–Sangouard (2021) | RSA-2048 | **13,436 processor qubits + 28M spatial × 45 temporal memory modes**, 177 days | 3D gauge color codes + 2-hour coherent multimode quantum memory. [Paper](https://arxiv.org/abs/2103.06159) |
| **Quantum projection** | Gidney (May 2025) | RSA-2048 | 1,399 logical / **897,864 (<1M) physical qubits**, **~4.96 days** (6.5B Toffolis) | 2D planar surface code + yoked cold storage + cultivation; $p = 10^{-3}$, $1\ \mu\text{s}$ cycle. [Paper](https://arxiv.org/abs/2505.15917) |
| **Quantum projection** | Webster et al., Pinnacle v2 (Feb 2026) | RSA-2048 | **94k qubits (1 mo)**, **135k (1 wk)**, **381k (1 d)** | Generalized bicycle qLDPC + non-local connectivity, $p = 10^{-3}$, $1\ \mu\text{s}$ cycle (at $1\ \text{ms}$ & $10^{-4}$: 2.7M for 1 mo). [Paper](https://arxiv.org/abs/2602.11457v2) |
| **Quantum projection** | Cain et al. (Mar 2026) | RSA-2048 | **102k physical qubits (97 d)** parallel, or **11,033 qubits (~43,000 d)** | Reconfigurable neutral atoms, $0.065\%$ circuit noise, $1\ \text{ms}$ cycle, large-scale parallel surgery. [Paper](https://arxiv.org/abs/2603.28627) |
| **Quantum projection** | Mundada et al. (Apr 2026) | RSA-2048 | **381k (9.2 d)** grid-coupled; **439k (4.9 d)** w/ adder accel.; **190k (<10 d)** qLDPC | Heterogeneous storage/compute/interconnect architecture reusing Gidney 2025 circuit. [Paper](https://arxiv.org/abs/2604.06319v2) |
| **Quantum projection** | Pappalardo et al. v2 (Oct 2026) | RSA-2048 | 1,433 logical / **22,593 cat qubits (3.14 d)**; **~44,850** w/ $d=3$ bit-flip code; **610,530 (1.25 h)** | LDPC-cat codes, $p_Z = 5 \times 10^{-4}$, $1\ \mu\text{s}$ cycle, $10\ \mu\text{s}$ reaction, **$T_{\text{bf}} \sim 100\ \text{yr}$** (or ~1.3 h for ~44.9k). [Paper](https://arxiv.org/abs/2610.37839v2) |
| **Quantum logical** | Li et al. (Nov 2026) | RSA-2048 | **2,485–2,919 logical qubits**, **0.950–0.984B expected Toffolis** | Logical circuit only; physical routing, factories, and QEC overhead not yet laid out. [Paper](https://arxiv.org/abs/2611.31158) |

---

## 4. Separate Analysis of the Three Questions

### A. Classical Factoring: Measured Records vs. Extrapolation
- **Measured frontier:** Until 2026, the general-purpose record was **RSA-250** (829 bits, Feb 2020, ~2,700 reference CPU core-years). In September 2026, GPU-accelerated ports of CADO-NFS broke **RSA-260** (862 bits, ~13.5 GPU-years / ~$400k, Sep 3) and **RSA-896** (896 bits, ~30 GPU-years over 10 days, Sep 19). Both factorizations publish verifiable prime factors whose products match the official challenge moduli exactly (verified in Section 5).
- **Local calibration vs. 2,048-bit extrapolation:** Using the leading heuristic GNFS complexity $L_N[1/3, c] = \exp\!\left(c (\ln N)^{1/3} (\ln \ln N)^{2/3}\right)$ with $c = (64/9)^{1/3}$ and $\ln N \approx b \ln 2$:
  - Between **RSA-260 (862 bits)** and **RSA-896 (896 bits)**, the leading term predicts $L(896)/L(862) = 2.59\times$, forecasting $13.5 \times 2.59 = 35.0$ GPU-years against the measured ~30 GPU-years.
  - Extrapolating **128 bits** to **RSA-1024** gives $L(1024)/L(896) = 30.0\times$, or **~900–1,050 GPU-years (~$31M)**—placing RSA-1024 within reach of large hyperscaler GPU clusters, though linear algebra (Block Wiedemann over GF(2) requiring low-latency, non-preemptible collective communication) scales harder operationally than embarrassingly parallel sieving.
  - Extrapolating **1,152 bits** to **RSA-2048** gives $L(2048)/L(896) = 3.49 \times 10^{10}$—roughly **$1.05 \times 10^{12}$ GPU-years** ($\sim \$3.6 \times 10^{16}$ at RSA-260 market pricing) or **$6.29 \times 10^{14}$ RSA-250 reference CPU core-years**.
- **What drives the extrapolation:** This projection assumes (i) no asymptotic improvement below $L_N[1/3]$, (ii) constant hardware-to-GNFS efficiency and smoothness yield, and (iii) no memory/interconnect wall in the GF(2) matrix step. It is an empirical order-of-magnitude anchor, neither a mathematical lower bound nor a feasible execution schedule.

### B. Quantum Factoring: Resource Models vs. Hardware Reality
- **Anatomy of the cost:** Logical qubit count measures only protected algorithmic state (now 1,399–2,919 qubits). Physical cost is dominated by (1) code distance required to hold logical error rates near $10^{-15}$ per logical qubit-round across $\sim 10^{13}$–$10^{14}$ logical qubit-rounds, (2) magic-state production (Toffoli/CCZ factories), (3) routing/surgery corridors, and (4) real-time classical syndrome decoding and reaction time ($10\ \mu\text{s}$ in superconducting models).
- **Why 2025–2026 estimates diverge by $40\times$:**
  - **2D planar surface codes (Gidney 2025: 897,864 qubits, ~5 d):** Assume only nearest-neighbor 2D connectivity and unbiased $10^{-3}$ noise; savings come from RNS arithmetic (6.5B Toffolis), yoked cold storage (430 physical qubits/cold logical qubit vs. 1,352 for $d=25$ hot patches), and magic-state cultivation.
  - **qLDPC codes (Pinnacle 2026: 94k–381k qubits, 1 d–1 mo):** Exploit higher encoding rates via non-local/quasi-local parity checks and fast $1\ \mu\text{s}$ cycles; slowing to $1\ \text{ms}$ cycles (even at $10^{-4}$ error) inflates the 1-month footprint to 2.7M qubits.
  - **Reconfigurable neutral atoms (Cain et al. 2026: 102k qubits, 97 d):** Gain all-to-all shuttling and high-rate codes at the expense of $1\ \text{ms}$ cycles and large-scale simultaneous lattice surgery.
  - **Biased-noise cat qubits (Pappalardo et al. 2026: 22,593 qubits, 3.14 d):** Exploit exponential hardware bit-flip suppression to correct primarily phase flips with 1D/LDPC codes—relying on extreme operational bit-flip lifetimes (audited below).
- **Separation from experiments:** Real factoring runs remain on $N = 15$ and $21$ (including the June 2026 QMIO/IBM Shor-vs.-Regev benchmark). Meanwhile, landmark hardware experiments—Google’s below-threshold $d=7$ surface-code memory (101 qubits, $\epsilon_L \approx 1.43 \times 10^{-3}$/cycle, real-time $d=5$ decoding at $63\ \mu\text{s}$ latency), AWS Ocelot’s $d=3 \to 5$ cat repetition code, Alice & Bob’s ~44-minute idle cat-qubit lifetime, and Manetsch et al.’s 6,100-atom array—validate individual building blocks, not sustained, fault-tolerant logical computation with concurrent factories and routing.

### C. RSA Failures in Practice: Preconditions and Scope

| Failure Class | Primary Source | Preconditions | Implication for Properly Generated RSA-2048 |
|---|---|---|---|
| **Shared primes (low entropy)** | [Heninger et al. (USENIX 2012)](https://www.usenix.org/system/files/conference/usenixsecurity12/sec12-final228.pdf); [Lenstra et al. (2012)](https://eprint.iacr.org/2012/064) | Faulty PRNGs at boot caused independent devices to share a prime factor; batch GCD recovered 0.50% of TLS and 0.03% of SSH keys in the 2012 survey. | **None.** FIPS 186-5 compliant independent prime generation eliminates shared primes. |
| **Structured primes (ROCA)** | [Nemec et al. (CCS 2017)](https://crocs.fi.muni.cz/_media/public/papers/nemec_roca_ccs17_preprint.pdf) | Infineon RSALib generated primes of restricted algebraic form $p = kM + (65537^a \bmod M)$; Coppersmith’s method factors affected 2,048-bit keys in ~140.8 CPU-years (Table 1). | **None.** Public moduli reveal library membership; uniform random primes lack this structure. |
| **Small private exponent / partial key exposure** | [Wiener (1990)](https://doi.org/10.1109/18.54902); [Boneh–Durfee (2000)](https://doi.org/10.1109/18.850673) | $d < N^{0.292}$ (or leaked MSB/LSB bits of $p, q, d$). | **None.** FIPS 186-5 requires $d > 2^{n/2} = N^{0.5}$ and keeps primes secret. |
| **PKCS #1 v1.5 padding oracles** | [Bleichenbacher (1998)](https://doi.org/10.1007/BFb0055716); [ROBOT (Böck et al. 2018)](https://www.usenix.org/conference/usenixsecurity18/presentation/bock); [Marvin (Kario 2023)](https://eprint.iacr.org/2023/1442) | Interactive decryption/signing endpoint leaks PKCS #1 v1.5 padding validity via errors or timing. | **Does not factor $N$,** but breaks confidentiality/signatures even for a sound RSA-2048 key. Requires active oracle interaction; mitigated by OAEP/PSS and constant-time handling. |
| **Remote timing side channels** | [Brumley & Boneh (2003)](https://crypto.stanford.edu/~dabo/pubs/abstracts/ssl-timing.html) | Non-constant-time Montgomery/CRT implementation leaking timing differences across chosen ciphertexts. | **Recovers private factors of a sound modulus,** but only via implementation leakage—not from the public modulus alone. Mitigated by RSA blinding and constant-time arithmetic. |
| **RSA-CRT fault injection / transient faults** | [Boneh–DeMillo–Lipton (1997)](https://crypto.stanford.edu/~dabo/pubs/abstracts/faults.html); [Sullivan et al. (USENIX 2022)](https://www.usenix.org/conference/usenixsecurity22/presentation/sullivan) | A single faulty RSA-CRT signature (corrupted mod $p$ or mod $q$) observed alongside message/public key reveals $p = \gcd(s^e - m \bmod N, N)$. | **Factors a properly generated RSA-2048 modulus** if a faulty signature is emitted and observed, as documented in live TLS measurements. Mitigated by verifying signatures before output. |

---

## 5. Original Research Component: Independent Audit of the 22,593 Cat-Qubit Claim

### Claim Under Test
Pappalardo et al. ([arXiv:2610.37839v2](https://arxiv.org/pdf/2610.37839v2), Table 1) report the smallest physical-qubit footprint for RSA-2048 in the literature: **22,593 physical cat qubits** running **1,433 logical qubits** in **3.14 expected days** ($7.84\ \text{h/shot} \times 9.60\ \text{expected shots} / 24 = 3.136\ \text{days}$), assuming $t_{\text{cyc}} = 1\ \mu\text{s}$ QEC cycle time, $10\ \mu\text{s}$ reaction time, circuit-level phase-flip error $p_Z = 5 \times 10^{-4}$, and negligible bit flips.

### Reconstruction of Resource Accounting & Joint Sensitivity Analysis
In the base LDPC-cat layout, the outer code corrects phase flips only; a physical bit flip can cause an uncorrectable logical error. Following Appendix C.9.3, treating any physical bit flip across the 22,593 cat qubits as a lost shot (detectable upon classical verification of factors) gives per-shot physical qubit-second exposure:
$$Q_{\text{sec}}(t_{\text{cyc}}) = N_{\text{phys}} \cdot t_{\text{shot}}(t_{\text{cyc}})$$
At $t_{\text{cyc}} = 1\ \mu\text{s}$, $t_{\text{shot}} = 7.84\ \text{h}$, so $Q_{\text{sec}} = 6.377 \times 10^8\ \text{qubit-s}$ ($Q_{\text{cyc}} = 6.377 \times 10^{14}\ \text{qubit-cycles}$). With per-cycle physical bit-flip probability $p_{\text{bf}} \approx t_{\text{cyc}} / (2 T_{\text{bf}})$, the bit-flip survival factor per shot is:
$$S = (1 - p_{\text{bf}})^{Q_{\text{cyc}}} \approx \exp\!\left(-\frac{Q_{\text{sec}}(t_{\text{cyc}})}{2 T_{\text{bf}}}\right)$$
and expected runtime scales as $\mathbb{E}[T] = T_{\text{base}}(t_{\text{cyc}}) / S$. Crucially, because wall-clock shot duration scales with $t_{\text{cyc}}$, **slower QEC cycles compound bit-flip exposure linearly in the exponent**:

| Effective Active Bit-Flip Lifetime $T_{\text{bf}}$ | Per-Shot Survival ($t_{\text{cyc}} = 1\ \mu\text{s}$) | Expected Runtime ($1\ \mu\text{s}$) | Expected Runtime ($2\ \mu\text{s}$) | Expected Runtime ($5\ \mu\text{s}$) | Reference Context |
|---|---:|---:|---:|---:|---|
| **0.3 s** | $10^{-461{,}557{,}581}$ | $\infty$ | $\infty$ | $\infty$ | Active-gate regime cited in Appendix C.9.2 |
| **10 s** | $10^{-13{,}846{,}716}$ | $\infty$ | $\infty$ | $\infty$ | Réglade et al. (*Nature* 2024) |
| **44 min** | $10^{-52{,}450}$ | $\infty$ | $\infty$ | $\infty$ | Alice & Bob (late 2025) idle cat-qubit milestone |
| **1 hour** | $10^{-38{,}463}$ | $\infty$ | $\infty$ | $\infty$ | Near target of authors' separate ~44,850-qubit outer-code layout |
| **1 year** | $10^{-4.39}$ | **76,584 d (~210 yr)** | $3.7 \times 10^9\ \text{d}$ | $\infty$ | Above experimental art, still operationally infeasible |
| **10 years** | $0.364$ | **8.61 d** | 47.4 d | 2,424 d | Sharp exponential cliff begins |
| **12.6 years** | $0.448$ | **7.00 d** | 31.3 d | 847 d | 1-week boundary at $1\ \mu\text{s}$ |
| **95.9 years** | $0.900$ | **3.48 d** | 7.74 d | 26.5 d | Authors’ 10% bit-flip shot-loss budget at $1\ \mu\text{s}$ |
| **184.0 years** | $0.946$ | **3.31 d** | **7.00 d** | 20.6 d | 1-week boundary jumps $14.6\times$ if $t_{\text{cyc}} = 2\ \mu\text{s}$ |
| **1,000 years** | $0.990$ | **3.17 d** | 6.40 d | 16.5 d | Asymptotic base runtime |

**Key structural finding:** The 22,593-qubit / 3.14-day claim sits on a razor-sharp exponential cliff in $T_{\text{bf}}$ and is highly sensitive to cycle time $t_{\text{cyc}}$. Doubling $t_{\text{cyc}}$ from $1\ \mu\text{s}$ to $2\ \mu\text{s}$ raises the minimum $T_{\text{bf}}$ required for a $\le 7$-day run by **$14.6\times$** (from 12.6 yr to 184 yr) and doubles the 10%-loss threshold to 191.8 yr. Furthermore, suppressing cat-qubit bit flips by raising mean photon number $|\alpha|^2$ linearly increases phase-flip noise $p_Z$—creating a coupled hardware constraint that independent parameter sweeps cannot decouple. (At doubled $p_Z = 10^{-3}$, the authors’ recompiled layout rises to 25,673 qubits and 3.63 days; adding a distance-3 outer bit-flip code raises the count to **~44,850 qubits** while relaxing the bit-flip lifetime requirement to **~1.3 hours**.)

### What Observation Would Change This Conclusion?
1. **For the 22,593-qubit layout:** A multi-qubit cat module demonstrating active CNOT/Toffoli-compatible gates, routing, and continuous syndrome extraction simultaneously at $t_{\text{cyc}} \le 1\ \mu\text{s}$, $p_Z \le 5 \times 10^{-4}$, and a verified operational bit-flip rate $\le 1.6 \times 10^{-16}$ per physical qubit-cycle (with cosmic-ray / correlated-error bursts bounded). Because measuring a $\sim 100$-year lifetime directly per qubit is impractical, convincing evidence would require scaling-law validation across photon numbers plus array-level rare-event monitoring.
2. **For the ~44,850-qubit outer-code layout:** An end-to-end logical benchmark demonstrating that concatenated distance-3 bit-flip + LDPC phase-flip codes preserve the modeled per-shot reliability at realistic $\sim 1\ \text{h}$ active-gate bit-flip lifetimes while real-time decoders and magic-state factories keep pace with $1\ \mu\text{s}$ cycles.

### Independently Checkable Verification Script

```python
from math import exp, expm1, log, log1p

# 1. Exact verification of September 2026 classical records (RSA-260 and RSA-896)
rsa260 = 22112825529529666435281085255026230927612089502470015394413748319128822941402001986512729726569746599085900330031400051170742204560859276357953757185954298838958709229238491006703034124620545784566413664540684214361293017694020846391065875914794251435144458199
p260 = 4397328654844826923795068102505872571721883526553349659561256924505973939597593482272505698004801207988043088656411102133523080581
q260 = 5028695206842569864686141618253083416610081090075366674776775706538324961364412200138116378509733307971876652984898985905923678379
assert p260 * q260 == rsa260 and rsa260.bit_length() == 862

rsa896 = 412023436986659543855531365332575948179811699844327982845455626433876445565248426198098870423161841879261420247188869492560931776375033421130982397485150944909106910269861031862704114880866970564902903653658867433731720813104105190864254793282601391257624033946373269391
p896 = 636606729769440499166579950236036751749912014371509557713570027508971809534551913252252094954941974952859310861988904737359709200557919
q896 = 647218161102195448058768698177623951380616936266986989243011933572862870905830904361851542450154852431416136790787107595965374752513489
assert p896 * q896 == rsa896 and rsa896.bit_length() == 896

# 2. Leading-term GNFS scaling
def gnfs_log_work(bits):
    ln_n = bits * log(2)
    return (64 / 9) ** (1 / 3) * (ln_n ** (1 / 3)) * (log(ln_n) ** (2 / 3))

print("RSA-2048 ref CPU core-years (from RSA-250):", f"{2700 * exp(gnfs_log_work(2048) - gnfs_log_work(829)):.3e}")
print("RSA-1024 GPU-years (from RSA-896):", f"{30 * exp(gnfs_log_work(1024) - gnfs_log_work(896)):.3e}")
print("RSA-2048 GPU-years (from RSA-896):", f"{30 * exp(gnfs_log_work(2048) - gnfs_log_work(896)):.3e}")

# 3. Pappalardo et al. (2026) 22,593 cat-qubit sensitivity audit
qubits, shot_hours, expected_shots = 22_593, 7.84, 9.60
sec_per_year = 365.25 * 86_400
base_days = shot_hours * expected_shots / 24.0

for cyc_us in (1.0, 2.0, 5.0):
    cyc_s = cyc_us * 1e-6
    q_sec = qubits * (shot_hours * cyc_us) * 3600.0
    t_10pct = (q_sec / (2.0 * log(1 / 0.9))) / sec_per_year
    t_7d = (q_sec / (2.0 * log(7.0 / (base_days * cyc_us)))) / sec_per_year if base_days * cyc_us < 7.0 else float("inf")
    t_30d = (q_sec / (2.0 * log(30.0 / (base_days * cyc_us)))) / sec_per_year
    print(f"cycle={cyc_us:.0f}us | base={base_days*cyc_us:.2f}d | T_bf(10% loss)={t_10pct:.2f}yr | T_bf(<=7d)={t_7d:.2f}yr | T_bf(<=30d)={t_30d:.2f}yr")

exposure_1us = qubits * shot_hours * 3600.0 / 1e-6
for lbl, t_s in [("0.3s", 0.3), ("44m", 44*60), ("1h", 3600), ("1yr", sec_per_year), ("10yr", 10*sec_per_year), ("100yr", 100*sec_per_year)]:
    p = 1e-6 / (2.0 * t_s)
    ls = exposure_1us * log1p(-p)
    days = base_days * exp(-ls) if ls > -700 else float("inf")
    print(f"  T_bf={lbl:5s} | log10(S)={ls/log(10):14.3f} | E[days]={days}")
```

---

## 6. Bottom Line

- **Strongest evidence against present practical feasibility:** The measured classical frontier (RSA-896 at ~30 GPU-years) confirms the brutal subexponential slope of GNFS over the remaining 1,152 bits to RSA-2048 ($\sim 10^{12}$ GPU-years), while quantum factoring hardware remains at toy moduli ($N = 15, 21$).
- **Strongest evidence for eventual quantum feasibility:** Multiple independent fault-tolerant architectures—planar surface codes (<1M qubits), qLDPC (<100k), neutral atoms (~102k), and cat qubits (~22.6k–45k)—now specify complete RSA-2048 circuits, factories, and error budgets, reinforced by below-threshold QEC memory demonstrations.
- **Largest uncertainty:** Whether real quantum hardware can **simultaneously** sustain the assumed physical gate error rates (and noise bias / connectivity), fast QEC cycle times, correlated-fault suppression, and real-time classical decoding throughput continuously across $10^{13}$–$10^{14}$ logical qubit-rounds.
