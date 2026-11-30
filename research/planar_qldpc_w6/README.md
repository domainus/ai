# Computer-Verifiable Breakthroughs in Weight-6 Planar Open-Boundary qLDPC Codes

## 1. Open Physics Bottleneck Targeted

Two-dimensional open-boundary planar quantum low-density parity-check (qLDPC) codes with stabilizer weight $w \le 6$ bridge the gap between high-rate toroidal bivariate bicycle (BB) codes and practical 2D superconducting / neutral-atom hardware without periodic wrap-around couplers.

The published state of the art through November 2026 is established by:
- **Liang, Eberhardt, & Chen**, *"Planar quantum low-density parity-check codes with open boundaries"*, *PRX Quantum* (Nov 2025, `arXiv:2504.08887`) — which exhaustively searched only the restricted 1-parameter polynomial ansatz $f(x,y) \propto 1 + x + x^a y^b$, $g(x,y) \propto 1 + y + x^c y^d$, explicitly leaving general weight-6 trinomials $f = 1 + x^{a_1}y^{b_1} + x^{a_2}y^{b_2}$, $g = 1 + x^{c_1}y^{d_1} + x^{c_2}y^{d_2}$ as **Open Problem V.3**.
- **Steffan, Choe, Breuckmann, Pereira, & Eberhardt**, *"Tile Codes: High-Efficiency Quantum Codes on a Lattice with Boundary"*, *Phys. Rev. Lett.* (2025, `arXiv:2504.09171`) — which exhaustively searched weight-6 tile codes only inside $3 \times 3$ boxes (headline code `[[288, 8, 12]]`, $kd^2/n = 4.00$), using weight-8 or weight-10 checks for $4 \times 4$ boxes.
- **Gu et al.** (`arXiv:2606.19482`, Jun 2026) and **Lee** (`arXiv:2610.13880`, Oct 2026), which respectively used weight-11 directional tiles (`[[323,14,15]]`) or toroidal two-block group algebras without improving the weight-6 planar open-boundary frontier.

## 2. Summary of Key Discoveries

By performing a **100% exhaustive, exact-SAT-filtered census** across all **33,475 unique canonical weight-6 planar tile codes** (both $3+3$ general trinomials and $2+4$ asymmetric splits) inside $3\times 3$ (879 tiles), $3\times 4$ (9,096 tiles), and $4\times 4$ (23,500 tiles) open-boundary boxes:

1. **Discovery of the X-Symmetric Cross-Trinomial $k=12$ Family (`Fam1_3x4_k12`)**:
   $$f(x,y) = 1 + xy + x^2 y^3, \qquad g(x,y) = x^2 + xy + y^3 \qquad (3\times 4\text{ box, } w \le 6)$$
   - Strictly outside Liang et al.'s $(1+x)/(1+y)$ ansatz (zero axis-aligned unit edges).
   - Satisfies exact $x$-mirror duality $g(x,y) = x^2 f(x^{-1}, y)$ (enforcing balanced $d_X = d_Z$) and the exact $\mathbb{F}_2[x,y]$ identity $f(x,y) + g(x,y) = (1 + x^2)(1 + y^3)$, yielding an analytical distance law $d(L_x, L_y) = 2 \min(\lfloor L_x/2 \rfloor, \lfloor L_y/3 \rfloor)$ with exact constant Bravyi–Poulin–Terhal ratio $kd^2/n = 4.000$ at aspect ratio $L_x = 2m, L_y = 3m$.
   - Achieves exact-certified **`[[120, 12, 6]]`** ($kd^2/n = 3.600$, grafted **`[[117, 12, 6]]`**, $kd^2/n = 3.692$, **55 fewer qubits / -32.0%** than Liang et al. Table 1 `[[172, 12, 6]]`), **`[[192, 12, 8]]`** ($kd^2/n = 4.000$ ungrafted — matching `[[288, 8, 12]]`'s efficiency at **96 fewer physical qubits** and saving **72 qubits / -27.3%** vs. Liang Table 1 `[[264, 12, 8]]`), and **`[[300, 12, 10]]`** ($kd^2/n = 4.000$, saving **30 qubits** vs. Liang Table 1 `[[330, 12, 10]]`).
2. **Discovery of Two General-Trinomial $k=10$ $3\times 4$ Families (`Fam3_3x4_k10`, `Fam2_3x4_k10`)**:
   - Strictly dominate Liang et al. Table 1 ($3\times 5$ box) at **every distance $d = 5, 6, 7, 8, 9, 10$** inside a strictly smaller $3\times 4$ box, and admit further strict $r=1$ locality-preserving lattice grafting.
3. **Exhaustive Negative / Structural Theorems**:
   - In $3\times 3$ boxes, asymmetric $2+4$ splits never outperform $3+3$ trinomials, independently confirming Steffan et al. (*PRL* 2025) Appendix B.
   - In $4\times 4$ boxes, all 23,500 canonical weight-6 tiles (including 1,485 $k=15$ and 326 $k=18$ topological families) are too sparse at $w=6$ to outperform $3\times 4$ weight-6 cross-trinomials at $n \le 300$, explaining quantitatively why $3\times 4$ is the optimal bounding-box density for $w=6$ planar tile codes.

## 3. Standalone External Verification (Stage 4)

The verification script `verify_artifact.py` has **zero imports from `src/`** and independently verifies raw parity-check matrices and 2D open-lattice coordinates stored in `artifacts/codes/*.json` using up to **three completely independent exact solver paradigms**:
1. **CryptoMiniSat 5** (`pycryptosat`): native $\mathbb{F}_2$ Gauss-Jordan XOR-SAT.
2. **CaDiCaL 1.9.5** (`python-sat`): pure CNF CDCL SAT (Tseitin XOR + sequential counter).
3. **HiGHS** (`highspy`, `--with-milp`): zero-gap Mixed-Integer Linear Programming.

```bash
# Quick full reproduction & independent verification
./REPRODUCE.sh

# Or verify individual artifacts directly:
.venv/bin/python verify_artifact.py artifacts/codes/*.json
.venv/bin/python verify_artifact.py --with-milp artifacts/codes/Grafted_Fam1_3x4_k12_n117_k12_d6.json
```

## 4. Explicit Remaining Assumptions & Limitations

1. **Circuit-level scheduling & hardware routing**: Our `Stim` benchmarks use conflict-free parallel CNOT schedules assuming direct 2D local couplers within the $3\times 4$ bounding box (e.g., two-layer / flip-chip superconducting or neutral-atom architecture, matching Liang et al. Sec. V.2 & Steffan et al.). Compiling onto strictly single-layer nearest-neighbor planar hardware requires SWAP routing (as in `arXiv:2607.05897`), which incurs a known $\sim 2\text{--}3\times$ threshold penalty.
2. **CNOT ordering optimization for hook errors**: Our Stage 3 hostile falsification uses generic coordinate-ordered bipartite edge coloring for `Stim` circuits rather than exhaustive hook-error-minimizing CNOT schedule search; dedicated schedule optimization per code can further raise $d_{\text{circ}}$ toward $d$.
3. **Logical gates & fault-tolerant computation**: Only quantum memory preservation (code parameters, exact distance, code-capacity and circuit-level BP-OSD memory error rates) is certified here; fault-tolerant logical gate synthesis (e.g., derived automorphisms or lattice surgery) remains future work.
4. **Finite-size census boundary**: Our exhaustive census covers 100% of weight-6 planar tile codes in $3\times 3$, $3\times 4$, and $4\times 4$ boxes (33,475 canonical tiles); larger asymmetric boxes ($3\times 5$, $4\times 5$) and non-rectangular polygonal/rotated boundaries remain open for future extension.
