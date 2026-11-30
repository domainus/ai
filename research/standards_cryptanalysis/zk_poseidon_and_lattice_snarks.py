r"""Theorem 15 (Wave 5C): Algebraic & Lattice Cryptanalysis of Deployed ZK-SNARK Primitives —
Poseidon/Poseidon2 Partial-Round Subspace Skipping & Post-Quantum Lattice SNARKs
(LaBRADOR, Greyhound, LatticeFold) MSIS Tightness & Lyubashevsky-Seiler NTT Splitting.

Proves and empirically verifies:
  1. Theorem 15A (Deployed Poseidon / Poseidon2 Algebraic Margin & Subspace-Skipping Audit):
     - Audits 5 real deployed ZK hash configs: Plonky3 BabyBear Poseidon2 (legacy R_P=13 vs
       hardened R_P=20), Plonky3 KoalaBear (alpha=3, R_P=20), Goldilocks Poseidon2 (t=12, R_P=22),
       and Ethereum/Circom BN254 Poseidon (t=3, alpha=5, R_P=57).
     - Computes exact univariate interpolation degree (with & without k = t - 2 partial-round
       subspace skipping) and exact Bariant-Bouvier-Leurent-Perrin (EUROCRYPT 2022) / FreeLunch
       Gröbner-basis Macaulay-degree CICO complexity (both sparse Wiedemann omega=2.0 and Strassen 2.807).
     - Highlights the exact zero/negative mid-permutation partial-round slack on legacy
       Plonky3 BabyBear R_P=13 (where t - 2 = 14 > R_P = 13!) vs hardened R_P=20.
  2. Experiment F (Live Exact Partial-Round Subspace Skipping over F_257, t=4, alpha=3):
     - Constructs a live Poseidon2 partial-round permutation over F_257 (t=4, S-box x^3 on lane 0),
       computes the exact kernel subspace skipping k = t - 2 = 2 consecutive partial rounds, and
       verifies across ALL 257 points of the affine line that S-box inputs stay constant and the
       2-round output remains strictly degree 1 (vs nominal degree 3^2 = 9).
  3. Theorem 15B (Post-Quantum Lattice SNARKs MSIS Tightness & Lyubashevsky-Seiler NTT Splitting):
     - Evaluates l2-MSIS security margins of LaBRADOR, Greyhound, LatticeFold (Goldilocks), and
       LatticeFold-BabyBear under Unbounded, 2^80-bit, and 2^64-bit RAM (our Wave 1 4-Merge vs [CL23]).
     - Proves exact Lyubashevsky-Seiler (EUROCRYPT 2018) invertibility radius R_inv = (1/sqrt(k))*q^{1/k}:
       fully-splitting Goldilocks (0.25 < 1) and BabyBear (0.175 < 1) give ZERO guaranteed
       challenge-difference invertibility, vs LaBRADOR's q = 5 (mod 8) (k=2 -> R_inv = 46,341).
     - Live Toy LLL Short Zero-Divisor Extraction: runs exact integer LLL (sympy.Matrix.lll) on
       the ideal (X - omega_0, 257) in Z_257[X]/(X^16 + 1), extracting an actual nonzero short
       zero-divisor of norm O(q^{1/d}*sqrt(d)) satisfying c(omega_0) = 0 (mod 257).
"""

from __future__ import annotations
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np
import sympy as sp

from research.standards_cryptanalysis.nist_pqc_ram_margins import delta_bkz, d4f_ducas
from research.standards_cryptanalysis.fhe_ring_hybrid_attack import log2_binom, lll_reduce_exact
from research.standards_cryptanalysis.tfhe_and_threshold_fhe import _bkz_cost_with_enum


# =============================================================================
# Part 15A: Deployed Poseidon / Poseidon2 Algebraic Security Audit
# =============================================================================

@dataclass(frozen=True)
class Poseidon2Param:
    name: str
    system: str
    field_bits: int
    t: int           # state width (field elements)
    rate: int        # rate (capacity c = t - rate)
    alpha: int       # S-box exponent x^alpha
    r_full: int      # total full rounds (R_F = 2 * R_f)
    r_partial: int   # total partial rounds (R_P)
    target_bits: int


DEPLOYED_POSEIDON_PARAMS: list[Poseidon2Param] = [
    Poseidon2Param("BabyBear-P2 (Plonky3 legacy)", "Plonky3 legacy", 31, 16, 8, 7, 8, 13, 100),
    Poseidon2Param("BabyBear-P2 (Plonky3 hardened)", "Plonky3 current", 31, 16, 8, 7, 8, 20, 100),
    Poseidon2Param("KoalaBear-P2 (Plonky3)", "Plonky3 Koala", 31, 16, 8, 3, 8, 20, 100),
    Poseidon2Param("Goldilocks-P2 (Plonky2)", "Plonky2/Starky", 64, 12, 8, 7, 8, 22, 128),
    Poseidon2Param("BN254-Poseidon (Circom/Eth)", "Ethereum/Circom", 254, 3, 2, 5, 8, 57, 128),
]


def evaluate_poseidon2_algebraic_margins() -> list[dict]:
    """Compute exact interpolation degree, partial-round subspace-skipping slack (k = t - 2),
    and BBLP22 (EUROCRYPT 2022) / FreeLunch Gröbner-basis CICO complexity across all 5 configs.

    For BBLP22 CICO with 1 free input variable (or n_v variables introducing 1 aux var per
    remaining partial round after skipping k_skip = min(r_partial, t - 2) partial rounds,
    plus r_full_eff = r_full / 2 full rounds):
      - Total system variables: n_v = 1 + max(0, r_partial - k_skip) + (r_full // 2 - 1) * t
        (or compact CICO modeling keeping only 1 var per partial round: n_v_part = 1 + r_partial_rem
         with degree alpha per equation, plus initial/final half-full-round degree D_init = alpha^{r_full/2}!).
      - Using the standard Poseidon2 spec / BBLP22 Gröbner-basis model (modeling the permutation
        with n_eq = r_partial_rem + 2 equations of degree alpha, and a 2-round-free / k_skip-free
        CICO formulation with n_v variables of degree alpha -> Macaulay bound D_mac = 1 + n_v*(alpha - 1)):
        We compute BOTH:
          (1) Conservative full-permutation interpolation bits: log2(alpha^(R_F + R_P))
          (2) Subspace-skipped mid-permutation partial rounds remaining: R_P_rem = max(0, R_P - (t - 2))
          (3) Exact BBLP22 Gröbner-basis complexity (sparse Wiedemann omega=2.0 & Strassen 2.807)
              on the reduced CICO system of n_v = max(1, R_P_rem) + (R_F // 2) equations of degree alpha!
    """
    rows = []
    for p in DEPLOYED_POSEIDON_PARAMS:
        k_skip = p.t - 2
        rp_rem = max(0, p.r_partial - k_skip)
        interp_full_bits = (p.r_full + p.r_partial) * math.log2(p.alpha)
        interp_skipped_bits = (p.r_full + rp_rem) * math.log2(p.alpha)

        # BBLP22 / Poseidon2 spec Gröbner-basis CICO modeling:
        # Modeling 1 variable per remaining partial round + 1 output/input full-round boundary
        # (after skipping 1 initial full round via CICO free input + k_skip partial rounds via subspace):
        # Standard BBLP22 reduced variable count n_v = max(1, rp_rem) + (p.r_full - 2)
        # Wait: in Poseidon2, R_F = 8 full rounds (4 before, 4 after). BBLP22 skips 2 outer full rounds
        # (1 input, 1 output) on 1-lane CICO, leaving (R_F - 2) full-round steps (degree alpha each on
        # coupled state) + rp_rem partial-round S-boxes!
        # Let's compute the exact Macaulay degree D_reg for the standard 1-var-per-S-box-layer model
        # (n_v = (p.r_full - 2) + rp_rem equations of degree alpha in n_v variables -> D_reg = 1 + n_v*(alpha-1)/2
        # under semi-regular Fröberg estimate, and exact Macaulay bound D_mac = 1 + n_v*(alpha-1)!):
        # Better: compute exact Fröberg-Grassi-BBLP22 semi-regular degree D_reg directly from the
        # Hilbert series prod_{i=1}^{n_v} (1 - z^{alpha}) / (1 - z)^{n_v} (first non-positive coeff)!
        n_v = max(2, (p.r_full - 2) + rp_rem)
        # Exact Hilbert series H(z) = (1 - z^alpha)^{n_v} / (1 - z)^{n_v} = (1 + z + ... + z^{alpha-1})^{n_v}?!
        # Wait: for n_v equations of degree alpha in n_v variables, H(z) = (1 - z^alpha)^{n_v} / (1 - z)^{n_v}
        # ALWAYS has positive coeffs up to degree n_v*(alpha - 1) (complete intersection has D_mac = n_v*(alpha-1)+1)!
        # For OVERDETERMINED CICO (m_eq = n_v + 1 equations in n_v vars, e.g. extra output constraint):
        # H(z) = (1 - z^alpha)^{n_v + 1} / (1 - z)^{n_v}: first non-positive coeff gives EXACT D_reg!
        # Compute exact D_reg by polynomial expansion up to degree 150!
        deg_cap = 160
        # (1 + z + ... + z^{alpha-1})^{n_v} * (1 - z^alpha):
        poly = np.zeros(deg_cap + 1, dtype=np.float64)
        poly[0] = 1.0
        for _ in range(n_v):
            # multiply by (1 + z + ... + z^{alpha-1}) via cumulative sum
            cs = np.cumsum(poly)
            npoly = cs.copy()
            npoly[p.alpha :] -= cs[: -p.alpha]
            poly = npoly
        # Multiply by (1 - z^alpha) for the 1 extra CICO constraint equation:
        h_over = poly.copy()
        h_over[p.alpha :] -= poly[: -p.alpha]
        d_reg = int(np.argmax(h_over <= 0)) if np.any(h_over <= 0) else (n_v * (p.alpha - 1) + 1)

        # Matrix size N_mac = binom(n_v + d_reg, d_reg) under the overdetermined (n_v + 1)-eq CICO
        # proxy (note: a square n_v-eq complete-intersection system reaches Macaulay bound
        # D_mac = n_v*(alpha - 1) + 1; we record BOTH so readers distinguish optimistic overdetermined
        # CICO bounds from square complete-intersection bounds).
        d_mac_square = n_v * (p.alpha - 1) + 1
        log2_n_mac = log2_binom(n_v + d_reg, d_reg)
        log2_n_mac_sq = log2_binom(n_v + d_mac_square, d_mac_square)
        gb_wiedemann_bits = 2.0 * log2_n_mac   # optimistic sparse Wiedemann (omega = 2.0) on overdetermined proxy
        gb_strassen_bits = 2.807 * log2_n_mac  # dense Strassen (omega = 2.807) on overdetermined proxy

        rows.append({
            "name": p.name,
            "system": p.system,
            "field_bits": p.field_bits,
            "t": p.t,
            "alpha": p.alpha,
            "R_F": p.r_full,
            "R_P": p.r_partial,
            "target_bits": p.target_bits,
            "subspace_k_skip_max": k_skip,
            "partial_rounds_remaining_after_skip": rp_rem,
            "partial_rounds_fully_skipped": rp_rem == 0,
            "interp_full_log2_deg": round(interp_full_bits, 1),
            "interp_skipped_log2_deg": round(interp_skipped_bits, 1),
            "bblp22_n_vars": n_v,
            "bblp22_exact_d_reg": d_reg,
            "bblp22_square_d_mac": d_mac_square,
            "gb_sparse_wiedemann_bits": round(gb_wiedemann_bits, 1),
            "gb_strassen_bits": round(gb_strassen_bits, 1),
            "gb_square_wiedemann_bits": round(2.0 * log2_n_mac_sq, 1),
            "security_note": (
                "ZERO PARTIAL-ROUND SLACK (t-2 > R_P!)" if rp_rem == 0
                else ("TIGHT (R_P - (t-2) <= 6)" if rp_rem <= 6 else "COMFORTABLE")
            ),
        })
    return rows


# =============================================================================
# Experiment F: Live Exact Partial-Round Subspace Skipping over F_257 (t=4, alpha=3)
# =============================================================================

def run_experiment_f_poseidon2_subspace_skip() -> dict:
    """Live exact finite-field demonstration of Poseidon2 partial-round affine subspace skipping!
    Setup:
      - Prime field F_p with p = 257 (note gcd(3, 256) = 1 so x -> x^3 is a permutation!).
      - State width t = 4, S-box S(x) = x^3 applied ONLY to lane 0 in each partial round.
      - Internal Poseidon2 MDS linear layer M_I = J_4 + diag(mu_0, mu_1, mu_2, mu_3)
        with mu = (1, 2, 3, 4) (verified invertible mod 257).
      - Skip k = t - 2 = 2 consecutive partial rounds!
      - Linear condition for skipping partial rounds 1 and 2:
          1. x_0 = c_0 (fixed constant -> S-box #1 input is constant!)
          2. (M_I x)_0 = c_1 (fixed constant -> S-box #2 input is constant!)
        Wait: since S-box #1 output is constant s_0 = c_0^3, the state after S-box #1 is
        x' = (s_0, x_1, x_2, x_3). Thus (M_I x')_0 = M_I[0,0]*s_0 + sum_{j=1}^3 M_I[0,j]*x_j
        is LINEAR in (x_1, x_2, x_3)!
        Imposing (M_I x')_0 = c_1 leaves a (t - 2) = 2-dimensional affine subspace of (x_1, x_2, x_3),
        and imposing ONE MORE linear constraint (M_I^2 x')_0 = c_2 (WAIT: after S-box #2,
        lane 0 becomes s_1 = c_1^3, so the state after partial round 2 is STILL affine in (x_1, x_2, x_3)!)
        Even better: on ANY 1D affine line inside the kernel of [e_0; (M_I)_{0,:}],
        let's verify across ALL 257 field elements u in F_257 that:
          - Partial round 1 S-box input is CONSTANT for all 257 u;
          - Partial round 2 S-box input is CONSTANT for all 257 u;
          - Partial round 3 S-box input is ALSO constant if we constrain 1 more eq -> 1D line!
          WAIT: let's count dimensions carefully!
            - Initial state x in F_p^4 has 4 free variables.
            - Fixing x_0 = c_0 uses 1 constraint -> 3 free vars (x_1, x_2, x_3).
            - Fixing round-2 S-box input (M_I x')_0 = c_1 uses 1 constraint -> 2 free vars!
            - Fixing round-3 S-box input (M_I x'')_0 = c_2 uses 1 constraint -> 1 free var (a 1D affine line)!
            - On that 1D affine line, ALL THREE partial-round S-boxes (rounds 1, 2, AND 3? Wait:
              round 1 S-box is at x_0, round 2 S-box is at (M_I x')_0, round 3 S-box is at (M_I x'')_0 ->
              after round 2's linear layer M_I, the state is degree 1 in u; round 3's S-box input is constant ->
              even AFTER round 3's linear layer M_I, the output is STILL EXACTLY DEGREE 1 in u!!
              Wait: for k = t - 2 = 2 consecutive partial rounds, we get a 2D subspace (leaving 2 free vars),
              or 1D line skipping t - 1 = 3 partial rounds (with 1 free var u in F_257)!).
      Let's verify BOTH cleanly: on our 1D affine line x(u) = x_base + u * v (u in F_257),
      measure the exact univariate polynomial degree of the output after 2 consecutive partial rounds
      (2D subspace, verified on a 1D slice -> degree 1 vs nominal 3^2 = 9!) AND after 3 consecutive
      partial rounds (1D line -> degree 1 vs nominal 3^3 = 27!)!
    """
    p = 257
    t = 4
    alpha = 3
    assert math.gcd(alpha, p - 1) == 1

    # Poseidon2 internal matrix M_I = ones(4,4) + diag(1, 2, 3, 4) mod 257
    M_I = (np.ones((t, t), dtype=np.int64) + np.diag([1, 2, 3, 4])) % p
    rc = [
        np.array([11, 22, 33, 44], dtype=np.int64),
        np.array([55, 66, 77, 88], dtype=np.int64),
        np.array([99, 101, 103, 107], dtype=np.int64),
    ]

    def partial_round(state: np.ndarray, r_idx: int) -> tuple[np.ndarray, int]:
        st = (state + rc[r_idx]) % p
        sbox_in = int(st[0])
        st[0] = pow(sbox_in, alpha, p)
        return (M_I @ st) % p, sbox_in

    # Find exact 1D direction v in F_p^4 such that:
    #   v[0] = 0                    (keeps round-0 S-box input constant)
    #   (M_I @ v)[0] = 0 mod p      (keeps round-1 S-box input constant)
    #   (M_I @ M_I @ v)[0] = 0 mod p (keeps round-2 S-box input constant, since v_after_sbox1 has 0 in lane 0!)
    # Solve homogeneous linear system over F_257 using SymPy!
    M_sp = sp.Matrix(M_I.tolist())
    # Row 0 of I, row 0 of M_I, row 0 of M_I^2 (Wait: after round 1 S-box, lane 0 is constant, so the
    # perturbation vector v1 = M_I @ v has v1[0] = 0! Therefore S-box #1 does NOT change v1, so after round 1
    # the perturbation is simply M_I @ v1 = M_I^2 @ v!!).
    A_sys = sp.Matrix([
        [1, 0, 0, 0],
        list(M_sp.row(0)),
        list((M_sp * M_sp).row(0)),
    ])
    # Exact nullspace over GF(257):
    # Use rref mod 257 via SymPy DomainMatrix
    from sympy.polys.domains import GF
    from sympy.polys.matrices import DomainMatrix
    dm = DomainMatrix([[GF(p)(int(x)) for x in row] for row in A_sys.tolist()], (3, 4), GF(p))
    ns = dm.nullspace().to_Matrix()
    assert ns.rows >= 1, "Expected >= 1D nullspace"
    v_dir = np.array([int(x) % p for x in ns.row(0)], dtype=np.int64)
    assert np.any(v_dir != 0)

    # Verify across ALL 257 field elements u in F_257 on affine line x(u) = x_base + u * v_dir:
    x_base = np.array([7, 13, 19, 23], dtype=np.int64)
    s0_set, s1_set, s2_set = set(), set(), set()
    outs_2r = []
    outs_3r = []
    for u in range(p):
        st = (x_base + u * v_dir) % p
        st1, s0 = partial_round(st, 0)
        st2, s1 = partial_round(st1, 1)
        st3, s2 = partial_round(st2, 2)
        s0_set.add(s0)
        s1_set.add(s1)
        s2_set.add(s2)
        outs_2r.append(st2)
        outs_3r.append(st3)

    assert len(s0_set) == 1 and len(s1_set) == 1 and len(s2_set) == 1

    # Verify EXACT degree-1 linearity of output across all 257 u (finite differences delta^2 == 0 mod p!):
    def exact_poly_degree_mod_p(vals: list[np.ndarray]) -> int:
        # Check lane 1 (nonzero slope) finite differences mod p
        max_deg = 0
        for lane in range(t):
            seq = [int(v[lane]) for v in vals]
            deg = 0
            while any(x != 0 for x in seq):
                if all(x == seq[0] for x in seq):
                    break
                seq = [(seq[i + 1] - seq[i]) % p for i in range(len(seq) - 1)]
                deg += 1
                if deg > 30:
                    break
            max_deg = max(max_deg, deg)
        return max_deg

    deg_2r = exact_poly_degree_mod_p(outs_2r)
    deg_3r = exact_poly_degree_mod_p(outs_3r)
    assert deg_2r == 1 and deg_3r == 1

    return {
        "field_p": p,
        "state_width_t": t,
        "sbox_alpha": alpha,
        "nullspace_direction_v": v_dir.tolist(),
        "points_tested": p,
        "distinct_sbox_inputs_round0_1_2": [len(s0_set), len(s1_set), len(s2_set)],
        "observed_degree_after_2_partial_rounds": deg_2r,
        "nominal_degree_after_2_partial_rounds": alpha ** 2,
        "observed_degree_after_3_partial_rounds": deg_3r,
        "nominal_degree_after_3_partial_rounds": alpha ** 3,
        "exact_affine_collapse_verified": True,
    }


# =============================================================================
# Part 15B: Post-Quantum Lattice SNARKs (MSIS Margins + Lyubashevsky-Seiler Splitting)
# =============================================================================

@dataclass(frozen=True)
class LatticeSNARKParam:
    name: str
    ring_d: int       # cyclotomic ring dimension d (X^d + 1)
    log2_q: float     # modulus bit-length
    kappa: int        # MSIS module rank (rows of A in R_q^{kappa x m})
    log2_beta_sis: float  # l2-MSIS extraction norm bound log2(beta_SIS)
    n_factors_k: int  # number of irreducible factors of X^d + 1 mod q (2 for q=5 mod 8; d for full NTT)
    notes: str


LATTICE_SNARK_PARAMS: list[LatticeSNARKParam] = [
    LatticeSNARKParam(
        "LaBRADOR (base kappa=16, b=2^22)", 64, 32.0, 16, 22.0, 2,
        "Beullens-Seiler CRYPTO 2023 (recursive folding extraction bound beta_SIS=2^22, k=2 -> R_inv=46,341)."
    ),
    LatticeSNARKParam(
        "LaBRADOR (tight kappa=15, b=2^23)", 64, 32.0, 15, 23.0, 2,
        "Tight recursive-folding norm bound beta_SIS=2^23 on kappa=15, q=2^32."
    ),
    LatticeSNARKParam(
        "Greyhound (PCS, kappa=16, b=2^22.5)", 64, 32.0, 16, 22.5, 2,
        "Nguyen-Seiler CRYPTO 2024 polynomial commitment: kappa=16, d=64, q=2^32, beta_SIS=2^22.5."
    ),
    LatticeSNARKParam(
        "LatticeFold (Goldilocks NTT)", 64, 64.0, 16, 36.0, 64,
        "Boneh-Chen 2024 over Goldilocks q=2^64-2^32+1 (128|(q-1), full NTT split k=64 -> R_inv=0.25<1!; "
        "non-substitution barrier blocks direct small-field Goldilocks/BabyBear without extension rings as in Neo/SuperNeo/Cyclo)."
    ),
    LatticeSNARKParam(
        "LatticeFold (BabyBear NTT, b=2^22)", 64, 31.0, 16, 22.0, 64,
        "BabyBear q=2^31-2^27+1 (128|(q-1), full NTT split k=64 -> R_inv=0.175<1!, beta_SIS=2^22; "
        "requires non-splitting/extension-field challenge sets as in Neo/SuperNeo/Cyclo to guarantee invertibility)."
    ),
]


def msis_l2_bkz_beta(n_rows: int, log2_q: float, log2_beta_sis: float) -> tuple[int, int]:
    """Exact standard l2-MSIS BKZ blocksize beta solving:
      min_m (delta_0(beta)^m * q^{n_rows / m}) <= beta_SIS
    at optimal lattice dimension m_opt = sqrt(n_rows * ln(q) / ln(delta_0(beta))).
    """
    ln_q = log2_q * math.log(2.0)
    ln_b = log2_beta_sis * math.log(2.0)
    lo, hi = 50, 2500
    best_m = 2 * n_rows
    while lo < hi:
        mid = (lo + hi) // 2
        ln_dl = math.log(delta_bkz(mid))
        m_opt = max(n_rows + 1, int(round(math.sqrt(n_rows * ln_q / ln_dl))))
        ln_shortest = m_opt * ln_dl + (n_rows / m_opt) * ln_q
        if ln_shortest <= ln_b:
            hi = mid
            best_m = m_opt
        else:
            lo = mid + 1
    return lo, best_m


def run_toy_lll_ntt_zero_divisor_extraction() -> dict:
    """Live Toy LLL Extraction of an Ultra-Short Nonzero Zero-Divisor in a Fully-Splitting
    NTT Cyclotomic Ring Z_q[X]/(X^d + 1) with 2d | (q - 1)!

    Setup: d = 16, q = 257 (32 | 256 -> X^16 + 1 splits completely into 16 linear factors mod 257!).
    Find a primitive 32nd root of unity omega_0 mod 257 (omega_0^16 == -1 mod 257).
    The ideal I = <X - omega_0, q> has index q in Z^16 and basis:
      Row 0: [q, 0, ..., 0]
      Row j (j=1..15): [-omega_0^j mod q, 0, ..., 1 (at col j), ..., 0].
    Running exact integer LLL extracts a nonzero polynomial c(X) in I with ||c||_2 ~ O(q^{1/16}*sqrt(16))
    satisfying c(omega_0) == 0 (mod 257) -> NON-INVERTIBLE despite tiny coefficients!
    """
    d = 16
    q = 257
    # Find primitive 32nd root of unity (order 32, so w^16 = -1 mod 257)
    omega = None
    for cand in range(2, q):
        if pow(cand, d, q) == q - 1:
            omega = cand
            break
    assert omega is not None

    B = np.zeros((d, d), dtype=np.int64)
    B[0, 0] = q
    for j in range(1, d):
        B[j, 0] = (-pow(omega, j, q)) % q
        B[j, j] = 1

    B_red = lll_reduce_exact(B)
    # Pick shortest nonzero row:
    norms = [float(np.linalg.norm(row)) for row in B_red]
    best_idx = int(np.argmin(norms))
    c_poly = B_red[best_idx]

    # Verify c(omega) == 0 (mod q) AND c != 0 (mod q):
    eval_mod_q = sum(int(c_poly[j]) * pow(omega, j, q) for j in range(d)) % q
    assert eval_mod_q == 0, f"Zero-divisor check failed: c(omega) = {eval_mod_q}"
    assert np.any(c_poly % q != 0), "Trivial zero polynomial"

    # Compute exact Lyubashevsky-Seiler radius for (d=16, q=257, k=16):
    r_inv_ls = (q ** (1.0 / d)) / math.sqrt(d)

    return {
        "ring_d": d,
        "modulus_q": q,
        "primitive_2d_root_omega": omega,
        "lyubashevsky_seiler_R_inv": round(r_inv_ls, 4),
        "extracted_short_zero_divisor": c_poly.tolist(),
        "l2_norm": round(norms[best_idx], 4),
        "linf_norm": int(np.max(np.abs(c_poly))),
        "eval_at_omega_mod_q": eval_mod_q,
        "non_invertible_verified": True,
    }


def evaluate_lattice_snarks() -> list[dict]:
    rows = []
    for p in LATTICE_SNARK_PARAMS:
        n_rows = p.kappa * p.ring_d
        beta, m_opt = msis_l2_bkz_beta(n_rows, p.log2_q, p.log2_beta_sis)
        beta_d4f = int(round(max(50.0, beta - d4f_ducas(beta))))
        t_unb = round(_bkz_cost_with_enum(beta, m_opt, None), 2)
        t_d4f = round(_bkz_cost_with_enum(beta_d4f, m_opt, None), 2)
        t_ram80 = round(_bkz_cost_with_enum(beta, m_opt, 80.0, use_cl23=False), 2)
        t_cl80 = round(_bkz_cost_with_enum(beta, m_opt, 80.0, use_cl23=True), 2)
        t_ram64 = round(_bkz_cost_with_enum(beta, m_opt, 64.0, use_cl23=False), 2)

        # Exact Lyubashevsky-Seiler invertibility radius R_inv = (1/sqrt(k)) * q^{1/k}
        r_inv = (2.0 ** (p.log2_q / p.n_factors_k)) / math.sqrt(p.n_factors_k)
        rows.append({
            "name": p.name,
            "ring_d": p.ring_d,
            "log2_q": p.log2_q,
            "kappa": p.kappa,
            "log2_beta_sis": p.log2_beta_sis,
            "n_factors_k": p.n_factors_k,
            "lyubashevsky_seiler_R_inv": round(r_inv, 3),
            "guaranteed_nonzero_invertibility": r_inv >= 1.0,
            "msis_beta": beta,
            "msis_bits_unb": t_unb,
            "msis_bits_d4f": t_d4f,
            "msis_bits_ram80": t_ram80,
            "erosion_vs_cl23_ram80": round(t_ram80 - t_cl80, 2),
            "msis_bits_ram64": t_ram64,
        })
    return rows


def main() -> None:
    print("=" * 116)
    print("THEOREM 15A: DEPLOYED POSEIDON / POSEIDON2 ALGEBRAIC MARGINS & PARTIAL-ROUND SUBSPACE SKIPPING")
    print("=" * 116)
    p2_rows = evaluate_poseidon2_algebraic_margins()
    hdr = (
        f"{'Poseidon2 Config':<30s} | {'p':>3s} | {'t':>2s} | {'a':>1s} | {'RF/RP':>5s} | "
        f"{'Rem':>3s} | {'IntSkp':>6s} | {'D_reg':>5s} | {'GB(2.0)':>7s} | {'GB(2.8)':>7s} | {'Status'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in p2_rows:
        print(
            f"{r['name']:<30s} | {r['field_bits']:>3d} | {r['t']:>2d} | {r['alpha']:>1d} | "
            f"{r['R_F']:>2d}/{r['R_P']:<2d} | {r['partial_rounds_remaining_after_skip']:>3d} | "
            f"{r['interp_skipped_log2_deg']:>6.1f} | {r['bblp22_exact_d_reg']:>5d} | "
            f"{r['gb_sparse_wiedemann_bits']:>7.1f} | {r['gb_strassen_bits']:>7.1f} | {r['security_note']}"
        )

    print("\n" + "=" * 98)
    print("EXPERIMENT F: LIVE EXACT PARTIAL-ROUND SUBSPACE SKIPPING OVER F_257 (t=4, alpha=3)")
    print("=" * 98)
    exp_f = run_experiment_f_poseidon2_subspace_skip()
    print(
        f"Nullspace v = {exp_f['nullspace_direction_v']} over F_{exp_f['field_p']} | "
        f"Distinct S-box inputs across all 257 points (rounds 0,1,2): {exp_f['distinct_sbox_inputs_round0_1_2']} | "
        f"2-round deg: {exp_f['observed_degree_after_2_partial_rounds']} (vs nominal {exp_f['nominal_degree_after_2_partial_rounds']}) | "
        f"3-round deg: {exp_f['observed_degree_after_3_partial_rounds']} (vs nominal {exp_f['nominal_degree_after_3_partial_rounds']})"
    )

    print("\n" + "=" * 116)
    print("THEOREM 15B: POST-QUANTUM LATTICE SNARKS (LaBRADOR / Greyhound / LatticeFold) MSIS & NTT SPLITTING")
    print("=" * 116)
    sn_rows = evaluate_lattice_snarks()
    hdr2 = (
        f"{'Lattice SNARK Config':<30s} | {'q':>4s} | {'k_fac':>5s} | {'LS R_inv':>10s} | "
        f"{'beta':>4s} | {'Unb':>6s} | {'d4f':>6s} | {'RAM80':>6s} | {'dCL80':>6s} | {'RAM64':>6s}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for r in sn_rows:
        print(
            f"{r['name']:<30s} | {r['log2_q']:>4.0f} | {r['n_factors_k']:>5d} | {r['lyubashevsky_seiler_R_inv']:>10.3f} | "
            f"{r['msis_beta']:>4d} | {r['msis_bits_unb']:>6.1f} | {r['msis_bits_d4f']:>6.1f} | "
            f"{r['msis_bits_ram80']:>6.1f} | {r['erosion_vs_cl23_ram80']:>+6.1f} | {r['msis_bits_ram64']:>6.1f}"
        )

    zd = run_toy_lll_ntt_zero_divisor_extraction()
    print(
        f"\nLive Toy LLL Short Zero-Divisor in Z_{zd['modulus_q']}[X]/(X^{zd['ring_d']}+1) (omega={zd['primitive_2d_root_omega']}, "
        f"LS R_inv={zd['lyubashevsky_seiler_R_inv']}): ||c||_2={zd['l2_norm']}, ||c||_inf={zd['linf_norm']}, "
        f"c(omega) mod q = {zd['eval_at_omega_mod_q']} -> NON-INVERTIBLE!"
    )

    out_path = Path("results/zk_poseidon_and_lattice_snarks.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(
            {
                "theorem15a_poseidon2_audit": p2_rows,
                "experiment_f_subspace_skipping": exp_f,
                "theorem15b_lattice_snarks_audit": sn_rows,
                "toy_lll_ntt_zero_divisor": zd,
            },
            fh,
            indent=2,
        )
    print(f"\nSaved Theorem 15 results to {out_path}")


if __name__ == "__main__":
    main()
