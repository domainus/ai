r"""Multi-Eigenspace Bipartite Wedge & Divided-Power Minor Cryptanalysis of SNOVA
over BOTH Characteristic 2 AND Odd Characteristic (including Symmetric-F Hardened SNOVA).

Core Structural Discovery / Formulation:
In SNOVA over R = Mat_{l x l}(F_q) with public symmetric S (irreducible charpoly of deg l):
1. Over F_{q^l}, Lambda_S = I_n (x) S splits V_{F_{q^l}} = E_0 (+) ... (+) E_{l-1}
   (each dim n = v + o), and the secret Oil space splits as
   O_{F_{q^l}} = O_0 (+) ... (+) O_{l-1} with dim(O_r) = o and O_r = Frob_q^r(O_0).
2. Each public matrix [P_i] = [T]^T [F_i] [T] decouples into l^2 blocks
   M_i^{(r,s)} = ([P_i])_{E_r, E_s} in E_r^* (x) E_s^* vanishing on O_r x O_s.
3. CRITICAL CONSEQUENCE FOR ODD-CHARACTERISTIC & SYMMETRIC SNOVA:
   - Even when char(F_q) = p > 2 AND [F_i] = [F_i]^T (so every diagonal alternating 2-form
     omega_i^{(r,r)} = M_i^{(r,r)} - (M_i^{(r,r)})^T == 0 identically, defeating naive
     char-2 wedge attacks!), every OFF-DIAGONAL block M_i^{(r,s)} (0 <= r < s < l) is a
     COMPLETELY GENERAL (NON-SYMMETRIC) n x n matrix in E_r^* (x) E_s^*!
   - It defines an EXACT bipartite alternating 2-form in E_r^* (x) E_s^* subset /\^2(E_r^* (+) E_s^*)
     in EVERY characteristic p >= 2!
   - Furthermore, for non-symmetric SNOVA (Round 1/2), BOTH M_i^{(r,s)} and (M_i^{(s,r)})^T
     are independent generators in E_r^* (x) E_s^* (2m generators instead of m!), AND
     omega_i^{(r,r)} = M_i^{(r,r)} - (M_i^{(r,r)})^T != 0 even in odd characteristic!
   - In char p, the k-th divided power / exterior minor /\^k M_i^{(r,s)} in /\^k E_r^* (x) /\^k E_s^*
     eliminates the nilpotency defect eta^{/\ p} = p! /\^p M == 0 mod p.
4. Exact Galois Descent Recovery:
   Once the multi-eigenspace Macaulay matrix M_SNOVA(d_0, ..., d_{l-1}) reaches maximal rank
   modulo /\\^{d_0} O_0 (x) ... (x) /\\^{d_{l-1}} O_{l-1}, the linear-form annihilator test
   on coordinate slot r (with d_r >= 1) recovers O_r^perp (hence O_r), Galois conjugacy
   recovers all O_0, ..., O_{l-1}, and base-field descent reconstructs O subset F_q^{nl}!
"""

from __future__ import annotations

from itertools import combinations, product
from math import comb
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .finite_field import FiniteField
from .schemes import SNOVAInstance
from .exterior_algebra import _merge_sorted_with_sign, alternating_2form_from_matrix, divided_power_2form


def bipartite_minor_form(
    field: FiniteField, M: np.ndarray, k: int
) -> Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int]:
    """Compute k x k minor form /\\^k M in /\\^k E_r^* (x) /\\^k E_s^* for (nrows x ncols) matrix M."""
    nrows, ncols = M.shape
    form: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {}
    if k == 1:
        for a in range(nrows):
            for b in range(ncols):
                val = int(M[a, b])
                if val != 0:
                    form[((a,), (b,))] = val
        return form
    for rows in combinations(range(nrows), k):
        for cols in combinations(range(ncols), k):
            sub = M[np.ix_(list(rows), list(cols))]
            val = field.det(sub)
            if val != 0:
                form[(rows, cols)] = val
    return form


def build_snova_multieigenspace_wedge_matrix(
    snova: SNOVAInstance,
    multideg: Tuple[int, ...],
    use_diagonal_skew: bool = True,
    use_offdiag_transpose: bool = True,
    include_bipartite_minors: Sequence[int] = (),
    include_diag_divided_powers: Sequence[int] = (),
    project_coords: Optional[Dict[int, Sequence[int]]] = None,
) -> Tuple[np.ndarray, List[Tuple[Tuple[int, ...], ...]], Dict[str, object]]:
    """Build exact multi-eigenspace wedge Macaulay matrix over GF(q^l) in multidegree
    multideg = (d_0, d_1, ..., d_{l-1}) inside
        /\\^{d_0} E_0^* (x) /\\^{d_1} E_1^* (x) ... (x) /\\^{d_{l-1}} E_{l-1}^*.

    Supports:
    - Unbalanced multidegrees (e.g. (d_0, d_1, 0, ...) or (o, o, 0, ...))
    - Unbalanced projection of coordinates via `project_coords` (restricting eigenspace r
      to a subset of coordinate indices of size n_r <= n, e.g. Bros et al. 2026/237).
    - Both char 2 and odd characteristic, both symmetric_F and non-symmetric_F!
    """
    l = snova.l
    if len(multideg) != l:
        raise ValueError(f"multideg must have length l={l}, got {multideg}")
    ext = snova.ext_field
    is_char2 = (ext.char == 2)
    decomp = snova.eigenspace_decomposition()
    P_blocks = decomp["P_blocks"]
    n_full = snova.n_blocks

    # Active coordinate indices per eigenspace (supports unbalanced projection!)
    coord_sets: List[List[int]] = []
    for r in range(l):
        if project_coords is not None and r in project_coords:
            coord_sets.append(list(project_coords[r]))
        else:
            coord_sets.append(list(range(n_full)))
    n_r = [len(cs) for cs in coord_sets]

    # Basis of column space: tuples (I_0, I_1, ..., I_{l-1}) with |I_r| = d_r
    slot_monoms = [list(combinations(range(n_r[r]), multideg[r])) for r in range(l)]
    col_monoms: List[Tuple[Tuple[int, ...], ...]] = list(product(*slot_monoms))
    col_index = {mon: idx for idx, mon in enumerate(col_monoms)}
    ncols = len(col_monoms)

    # Helper to restrict n_full x n_full block M^{(r,s)} to active coords
    def get_block(i: int, r: int, s: int) -> np.ndarray:
        M = P_blocks[(i, r, s)]
        return M[np.ix_(coord_sets[r], coord_sets[s])]

    # Collect generators as (kind, slots, deg_tuple, sparse_dict)
    # Every generator acts on 1 slot (diagonal) or 2 slots (off-diagonal r < s).
    rows_list: List[np.ndarray] = []
    gen_counts = {"diag_2forms": 0, "diag_div": 0, "offdiag_11": 0, "offdiag_minors": 0}

    # 1. Diagonal alternating 2-forms omega_i^{(r,r)} in /\^2 E_r^*:
    #    - Non-symmetric M_rr: B_rr = M_rr - M_rr^T is strictly alternating (0 diagonal) in ALL char!
    #    - Char-2 alternating M_rr (symmetric with 0 diagonal, i.e., polar form in char 2):
    #      M_rr - M_rr^T == 0 trivially, so use B_rr = M_rr directly!
    #    - Odd-char symmetric M_rr: M_rr - M_rr^T == 0 identically (NO alternating diagonal 2-form!).
    if use_diagonal_skew:
        for r in range(l):
            if multideg[r] < 2:
                continue
            for i in range(snova.m):
                M_rr = get_block(i, r, r)
                if is_char2 and np.array_equal(M_rr, M_rr.T) and np.all(np.diag(M_rr) == 0):
                    B_rr = M_rr
                else:
                    B_rr = ext.sub_arr(M_rr, M_rr.T)
                if not np.any(B_rr):
                    continue
                gform = alternating_2form_from_matrix(ext, B_rr)
                if not gform:
                    continue
                gen_counts["diag_2forms"] += 1
                # Multiply by all monomials of multideg with d_r -> d_r - 2
                mul_slots = [
                    list(combinations(range(n_r[t]), multideg[t] - (2 if t == r else 0)))
                    for t in range(l)
                ]
                for mult in product(*mul_slots):
                    row = ext.zeros(ncols)
                    for gmon, coeff in gform.items():
                        merged = _merge_sorted_with_sign(gmon, mult[r])
                        if merged is None:
                            continue
                        new_r, sign = merged
                        target = mult[:r] + (new_r,) + mult[r + 1 :]
                        c_idx = col_index[target]
                        val = coeff if (is_char2 or sign == 1) else ext.neg(coeff)
                        row[c_idx] = ext.add(int(row[c_idx]), val)
                    rows_list.append(row)

                # Divided powers omega_i^{(k)} in /\^{2k} E_r^*
                for k in include_diag_divided_powers:
                    if multideg[r] < 2 * k:
                        continue
                    dform = divided_power_2form(ext, B_rr, k=k)
                    if not dform:
                        continue
                    gen_counts["diag_div"] += 1
                    mul_slots_k = [
                        list(combinations(range(n_r[t]), multideg[t] - (2 * k if t == r else 0)))
                        for t in range(l)
                    ]
                    for mult in product(*mul_slots_k):
                        row = ext.zeros(ncols)
                        for gmon, coeff in dform.items():
                            merged = _merge_sorted_with_sign(gmon, mult[r])
                            if merged is None:
                                continue
                            new_r, sign = merged
                            target = mult[:r] + (new_r,) + mult[r + 1 :]
                            c_idx = col_index[target]
                            val = coeff if (is_char2 or sign == 1) else ext.neg(coeff)
                            row[c_idx] = ext.add(int(row[c_idx]), val)
                        rows_list.append(row)

    # 2. Off-diagonal bipartite (1, 1)-forms M_i^{(r,s)} (and (M_i^{(s,r)})^T when distinct!)
    #    in E_r^* (x) E_s^* (works in EVERY characteristic, including symmetric odd-char SNOVA!)
    for r in range(l):
        for s in range(r + 1, l):
            if multideg[r] < 1 or multideg[s] < 1:
                continue
            mats_rs: List[np.ndarray] = []
            for i in range(snova.m):
                M_rs = get_block(i, r, s)
                if np.any(M_rs):
                    mats_rs.append(M_rs)
                if use_offdiag_transpose:
                    M_sr_T = get_block(i, s, r).T
                    # Only include if not identical to M_rs (e.g. symmetric_F has M_sr^T == M_rs)
                    if np.any(M_sr_T) and not np.array_equal(M_sr_T, M_rs):
                        mats_rs.append(M_sr_T)

            # Degree (1, 1) generators
            mul_slots_11 = [
                list(combinations(range(n_r[t]), multideg[t] - (1 if t in (r, s) else 0)))
                for t in range(l)
            ]
            for M_mat in mats_rs:
                bform = bipartite_minor_form(ext, M_mat, k=1)
                if not bform:
                    continue
                gen_counts["offdiag_11"] += 1
                for mult in product(*mul_slots_11):
                    row = ext.zeros(ncols)
                    for (ga, gb), coeff in bform.items():
                        m1 = _merge_sorted_with_sign(ga, mult[r])
                        if m1 is None:
                            continue
                        m2 = _merge_sorted_with_sign(gb, mult[s])
                        if m2 is None:
                            continue
                        new_r, sign1 = m1
                        new_s, sign2 = m2
                        # Sign from moving gb across mult[r] is uniform across all terms for fixed mult,
                        # so only sign1 * sign2 matters within the row!
                        sign = sign1 * sign2
                        target_l = list(mult)
                        target_l[r] = new_r
                        target_l[s] = new_s
                        c_idx = col_index[tuple(target_l)]
                        val = coeff if (is_char2 or sign == 1) else ext.neg(coeff)
                        row[c_idx] = ext.add(int(row[c_idx]), val)
                    rows_list.append(row)

                # Optional k x k bipartite minor / divided-power generators /\^k M_mat
                for k in include_bipartite_minors:
                    if multideg[r] < k or multideg[s] < k:
                        continue
                    kform = bipartite_minor_form(ext, M_mat, k=k)
                    if not kform:
                        continue
                    gen_counts["offdiag_minors"] += 1
                    mul_slots_kk = [
                        list(combinations(range(n_r[t]), multideg[t] - (k if t in (r, s) else 0)))
                        for t in range(l)
                    ]
                    for mult in product(*mul_slots_kk):
                        row = ext.zeros(ncols)
                        for (ga, gb), coeff in kform.items():
                            m1 = _merge_sorted_with_sign(ga, mult[r])
                            if m1 is None:
                                continue
                            m2 = _merge_sorted_with_sign(gb, mult[s])
                            if m2 is None:
                                continue
                            new_r, sign1 = m1
                            new_s, sign2 = m2
                            sign = sign1 * sign2
                            target_l = list(mult)
                            target_l[r] = new_r
                            target_l[s] = new_s
                            c_idx = col_index[tuple(target_l)]
                            val = coeff if (is_char2 or sign == 1) else ext.neg(coeff)
                            row[c_idx] = ext.add(int(row[c_idx]), val)
                        rows_list.append(row)

    M_mac = np.stack(rows_list, axis=0) if rows_list else ext.zeros((0, ncols))
    o_proj = [max(0, snova.o - (n_full - n_r[r])) for r in range(l)]
    meta = {
        "n_r": n_r,
        "o_proj": o_proj,
        "coord_sets": coord_sets,
        "gen_counts": gen_counts,
        "decomp": decomp,
        "expected_oil_kernel_dim": int(
            np.prod([comb(o_proj[r], multideg[r]) if multideg[r] <= o_proj[r] else 0 for r in range(l)])
        ),
    }
    return M_mac, col_monoms, meta


def lift_snova_oil_by_linear_polarization(
    snova: SNOVAInstance,
    O_0_partial: np.ndarray,
    decomp: Dict[str, object],
) -> np.ndarray:
    """Given ANY nonzero subspace O_0_partial subset O_0 (even dim == 1 from unbalanced projection!),
    use Galois conjugacy u_r = Frob_q^r(u_0) and linear polarization:
        u_r^T M_i^{(r, 0)} w == 0   and   w^T M_i^{(0, r)} u_r == 0   (for all i in [m], r in [l])
    to linearly recover the FULL o-dimensional eigenspace Oil subspace O_0 subset E_0 ~= F_{q^l}^n!
    """
    ext = snova.ext_field
    q = snova.field.q
    l = snova.l
    n = snova.n_blocks
    P_blocks = decomp["P_blocks"]

    eq_rows: List[np.ndarray] = []
    for u0 in O_0_partial:
        # Generate all l Galois conjugates u_r = Frob_q^r(u0) in O_r
        u_conj = []
        cur = u0.copy()
        for _r in range(l):
            u_conj.append(cur)
            cur = np.array([ext.pow(int(x), q) for x in cur], dtype=ext.dtype)
        for r in range(l):
            ur = u_conj[r]
            for i in range(snova.m):
                # Equation 1: (ur^T M_i^{(r, 0)}) @ w == 0
                row1 = ext.matvec(P_blocks[(i, r, 0)].T, ur)
                if np.any(row1):
                    eq_rows.append(row1)
                # Equation 2: (M_i^{(0, r)} ur)^T @ w == 0
                row2 = ext.matvec(P_blocks[(i, 0, r)], ur)
                if np.any(row2):
                    eq_rows.append(row2)
    if not eq_rows:
        return O_0_partial
    A_pol = np.stack(eq_rows, axis=0)
    return ext.nullspace(A_pol)


def extract_snova_oil_from_multieigenspace_kernel(
    snova: SNOVAInstance,
    multideg: Tuple[int, ...],
    kernel_basis: np.ndarray,
    col_monoms: List[Tuple[Tuple[int, ...], ...]],
    decomp: Dict[str, object],
    slot: int = 0,
    coord_sets: Optional[List[List[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract O_{slot} intersect W_{slot} from the kernel K of M_SNOVA(multideg),
    embed back into E_{slot} ~= F_{q^l}^n (supporting arbitrary unbalanced projections!),
    lift to the FULL o-dimensional O_0 via Galois-conjugate linear polarization whenever
    dim(O_{slot} intersect W_{slot}) < o, and perform Galois trace descent to reconstruct
    the FULL base-field SNOVA Oil subspace O subset F_q^{nl}!

    Returns (O_0_full_ext, O_base_field).
    """
    ext = snova.ext_field
    base = snova.field
    l = snova.l
    n_full = snova.n_blocks
    is_char2 = (ext.char == 2)
    if multideg[slot] < 1:
        raise ValueError(f"Extraction slot {slot} must have multideg[slot] >= 1")
    if kernel_basis.shape[0] == 0:
        return ext.zeros((0, n_full)), base.zeros((0, n_full * l))

    if coord_sets is None:
        coord_sets = [list(range(n_full)) for _ in range(l)]
    n_r = [len(cs) for cs in coord_sets]
    n_slot = n_r[slot]
    col_index = {mon: idx for idx, mon in enumerate(col_monoms)}

    # Linear-form annihilator test on projected eigenspace `slot`:
    # alpha in (O_{slot} cap W_{slot})^perp  <==>  <alpha /\\ mult, kappa> == 0
    prev_slots = [
        list(combinations(range(n_r[t]), multideg[t] - (1 if t == slot else 0)))
        for t in range(l)
    ]
    ann_rows: List[np.ndarray] = []
    for kappa in kernel_basis:
        for mult in product(*prev_slots):
            row = ext.zeros(n_slot)
            nonzero = False
            for j in range(n_slot):
                merged = _merge_sorted_with_sign((j,), mult[slot])
                if merged is None:
                    continue
                new_slot, sign = merged
                target = mult[:slot] + (new_slot,) + mult[slot + 1 :]
                val = int(kappa[col_index[target]])
                if val != 0:
                    row[j] = val if (is_char2 or sign == 1) else ext.neg(val)
                    nonzero = True
            if nonzero:
                ann_rows.append(row)

    if not ann_rows:
        return ext.eye(n_full), base.eye(n_full * l)

    A_ann = np.stack(ann_rows, axis=0)
    O_slot_perp = ext.nullspace(A_ann)
    O_slot_proj = ext.nullspace(O_slot_perp)  # shape (d_rec, n_slot)

    # Embed projected vectors back into full E_{slot} ~= F_{q^l}^{n_full} (zeros on dropped coords!)
    O_slot = ext.zeros((O_slot_proj.shape[0], n_full))
    for idx_local, idx_global in enumerate(coord_sets[slot]):
        O_slot[:, idx_global] = O_slot_proj[:, idx_local]

    # Shift to slot 0 via Galois conjugacy: O_0_partial = Frob_q^{l - slot}(O_slot)
    q = base.q
    shift = (l - slot) % l
    O_0 = O_slot.copy()
    for _ in range(shift):
        O_0 = np.array([[ext.pow(int(x), q) for x in row] for row in O_0], dtype=ext.dtype)

    # If unbalanced projection reduced dim(O_0) < o, lift to FULL o-dim O_0 via linear polarization!
    if 0 < O_0.shape[0] < snova.o:
        O_0_lifted = lift_snova_oil_by_linear_polarization(snova, O_0, decomp)
        if O_0_lifted.shape[0] == snova.o:
            O_0 = O_0_lifted

    # Reconstruct full base-field Oil space O subset F_q^{nl} via Galois trace descent!
    U_eig = decomp["U_eig"]
    u0 = U_eig[:, 0]
    inv_embed = {int(snova.embed[val]): val for val in range(q)}
    gen = ext.generator
    ext_basis = [ext.pow(gen, k) for k in range(l)]

    base_rows: List[np.ndarray] = []
    for w in O_0:
        for c in ext_basis:
            cw = ext.mul_scalar(w, c)
            v0 = ext.zeros(n_full * l)
            for a in range(n_full):
                v0[a * l : (a + 1) * l] = ext.mul_scalar(u0, int(cw[a]))
            tr = ext.zeros(n_full * l)
            cur = v0.copy()
            for _r in range(l):
                tr = ext.add_arr(tr, cur)
                cur = np.array([ext.pow(int(x), q) for x in cur], dtype=ext.dtype)
            base_vec = base.arr([inv_embed[int(x)] for x in tr])
            base_rows.append(base_vec)

    if not base_rows:
        return O_0, base.zeros((0, n_full * l))
    B_all = np.stack(base_rows, axis=0)
    R_b, pivs_b = base.rref(B_all)
    O_base = R_b[: len(pivs_b)].copy()
    return O_0, O_base


def theoretical_bipartite_snova_hilbert_series(
    n: int,
    m_bipartite: int,
    o: int,
    p: int,
    max_d0: int,
    max_d1: int,
    include_diag_m: int = 0,
    include_char2_minors: bool = False,
) -> Dict[Tuple[int, int], Dict[str, int]]:
    """Exact bivariate semi-regular Hilbert series H(t_0, t_1) for SNOVA's two-eigenspace
    bipartite wedge ideal inside /\\^* E_0^* (x) /\\^* E_1^*!

    Ambient space:
      H_amb(t_0, t_1) = (1 + t_0)^n * (1 + t_1)^n
    Oil quotient (exact lower bound on nullity in every bidegree (d_0, d_1)):
      H_oil(t_0, t_1) = (1 + t_0)^o * (1 + t_1)^o

    Generators:
    1. m_bipartite off-diagonal (1,1)-forms eta_i in E_0^* (x) E_1^*:
       - In characteristic p: eta_i^{/\\ p} = +- p! (/\\^p M_i) == 0 mod p!
         * If p == 2 and NOT include_char2_minors: nilpotency order 2 --> factor (1 - t_0 t_1)/(1 - t_0^2 t_1^2) = 1/(1 + t_0 t_1).
         * If p == 2 and include_char2_minors (adding /\\^2 M_i): nilpotency order 4 --> factor (1 - t_0 t_1)/(1 - t_0^4 t_1^4).
         * If p >= 3 (ODD CHARACTERISTIC!!): NO degree-(2,2) syzygy!! Nilpotency order is p,
           so factor is (1 - t_0 t_1) / (1 - (t_0 t_1)^p) = 1 - t_0 t_1 + (t_0 t_1)^p - ...!
    2. Optional include_diag_m diagonal alternating 2-forms in /\\^2 E_0^* and /\\^2 E_1^*:
       - Per-generator factor (1 - t_r^2) / (1 - t_r^{2*nilp_diag}) for r in {0, 1}.
         (In symmetric odd-char SNOVA, include_diag_m == 0!)
    """
    # Represent bivariate polynomial as 2D array of shape (max_d0 + 1, max_d1 + 1)
    def bivar_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        out = np.zeros((max_d0 + 1, max_d1 + 1), dtype=object)
        out[:] = 0
        for i in range(max_d0 + 1):
            for j in range(max_d1 + 1):
                aij = A[i, j]
                if aij == 0:
                    continue
                for u in range(max_d0 + 1 - i):
                    for v in range(max_d1 + 1 - j):
                        buv = B[u, v]
                        if buv != 0:
                            out[i + u, j + v] += aij * buv
        return out

    amb = np.zeros((max_d0 + 1, max_d1 + 1), dtype=object)
    oil = np.zeros((max_d0 + 1, max_d1 + 1), dtype=object)
    for d0 in range(max_d0 + 1):
        for d1 in range(max_d1 + 1):
            amb[d0, d1] = comb(n, d0) * comb(n, d1)
            oil[d0, d1] = (comb(o, d0) if d0 <= o else 0) * (comb(o, d1) if d1 <= o else 0)

    # Bipartite (1,1) generator factor: (1 - t0 t1) / (1 - (t0 t1)^nilp)
    nilp_bi = 4 if (p == 2 and include_char2_minors) else p
    fac_bi = np.zeros((max_d0 + 1, max_d1 + 1), dtype=object)
    fac_bi[:] = 0
    k = 0
    while k * nilp_bi <= min(max_d0, max_d1):
        d = k * nilp_bi
        fac_bi[d, d] += 1
        if d + 1 <= min(max_d0, max_d1):
            fac_bi[d + 1, d + 1] -= 1
        k += 1

    series = amb.copy()
    for _ in range(m_bipartite):
        series = bivar_mul(series, fac_bi)

    # Optional diagonal generators in E_0^* and E_1^*
    if include_diag_m > 0:
        nilp_diag = 4 if (p == 2 and include_char2_minors) else p
        for slot in (0, 1):
            fac_d = np.zeros((max_d0 + 1, max_d1 + 1), dtype=object)
            fac_d[:] = 0
            lim = max_d0 if slot == 0 else max_d1
            k = 0
            while 2 * k * nilp_diag <= lim:
                d = 2 * k * nilp_diag
                if slot == 0:
                    fac_d[d, 0] += 1
                    if d + 2 <= lim:
                        fac_d[d + 2, 0] -= 1
                else:
                    fac_d[0, d] += 1
                    if d + 2 <= lim:
                        fac_d[0, d + 2] -= 1
                k += 1
            for _ in range(include_diag_m):
                series = bivar_mul(series, fac_d)

    out: Dict[Tuple[int, int], Dict[str, int]] = {}
    for d0 in range(max_d0 + 1):
        for d1 in range(max_d1 + 1):
            raw = int(series[d0, d1])
            oil_d = int(oil[d0, d1])
            amb_d = int(amb[d0, d1])
            pred_null = max(raw, oil_d)
            out[(d0, d1)] = {
                "ambient_dim": amb_d,
                "oil_kernel_dim": oil_d,
                "raw_series_coeff": raw,
                "predicted_nullity": pred_null,
                "predicted_rank": amb_d - pred_null,
                "expected_exact_oil_recovery": (pred_null == oil_d and oil_d > 0 and (d0 >= 1 or d1 >= 1)),
            }
    return out
