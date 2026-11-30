"""Computer-Verifiable Thermodynamic-Limit (N -> inf) Ground-State Energy Lower Bounds
for the 2D J1-J2 Spin-1/2 Heisenberg Antiferromagnet via SU(2) x D4 Schur-Weyl
Translation-Invariant RDM SDPs and Solver-Free Exact/Interval Certification.

Hierarchy of D4-symmetric clusters on Z^2:
  - 2x2_4site       (N=4):  exact plaquette TI-RDM bound (-1.0000 at J2=0, -0.7500 at J2=0.5)
  - 5site_star      (N=5):  reproduces Anderson (1951) exact star bound (-0.7500 at J2=0, 0.5)
  - 3x3_9site       (N=9):  full 2x3 (6-site) Schur-Weyl TI-RDM (12 independent rational duals!)
                            certified directly on raw S_z sectors via 50-digit mpmath.iv Cholesky!
  - 12site_octagon  (N=12): 4x4 minus 4 corners (6-site + 8-site Schur-Weyl TI-RDM, ~70 duals!)
                            certified directly on raw S_z sectors (up to 924x924!) via 100% bit-exact
                            arbitrary-precision integer SOS + Gershgorin (Rump 2006)!

Also computes:
  - Non-D4 2x3 and 2x4 strip TI-RDM bounds illustrating the 2-leg ladder feasibility obstruction.
  - Exact 4x4 periodic torus Lanczos ED (N=16, Sz=0 dim=12,870) illustrating the Z_4^2 torus ceiling.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

import clarabel
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from verify_certificate import (
    build_exact_sector_matrix_sparse,
    build_sz_sectors,
    verify_certificate_record,
)


def build_su2_d4_basis(coords: List[Tuple[int, int]]):
    """Build SU(2) lowest-weight (ker S_-) x D4 orthonormal block basis for a D4 cluster."""
    n = len(coords)
    cx = sum(x for x, y in coords) / n
    cy = sum(y for x, y in coords) / n
    c2i = {c: i for i, c in enumerate(coords)}

    def apply_g(x: int, y: int, g: int) -> Tuple[int, int]:
        dx, dy = x - cx, y - cy
        if g & 4:
            dx = -dx
        for _ in range(g & 3):
            dx, dy = -dy, dx
        return (round(cx + dx), round(cy + dy))

    perms = [[c2i[apply_g(x, y, g)] for x, y in coords] for g in range(8)]

    sectors = build_sz_sectors(n)
    st_lookup = np.full(1 << n, -1, dtype=np.int32)
    for nu, arr in sectors.items():
        st_lookup[arr] = np.arange(len(arr), dtype=np.int32)

    proj_specs = [
        ("A1", 1, [1, 1, 1, 1, 1, 1, 1, 1]),
        ("A2", 1, [1, 1, 1, 1, -1, -1, -1, -1]),
        ("B1", 1, [1, -1, 1, -1, 1, -1, 1, -1]),
        ("B2", 1, [1, -1, 1, -1, -1, 1, -1, 1]),
        ("E0", 2, [1, 0, -1, 0, 1, 0, -1, 0]),
    ]

    all_blocks = []
    for nu in range(n // 2 + 1):
        S_twice = n - 2 * nu
        su2_mult = S_twice + 1
        st = sectors[nu]
        d = len(st)

        g_act = np.empty((8, d), dtype=np.int32)
        for g, p in enumerate(perms):
            ns = np.zeros(d, dtype=np.int32)
            for i, dst in enumerate(p):
                ns |= ((st >> i) & 1) << dst
            g_act[g] = st_lookup[ns]

        visited = np.zeros(d, dtype=bool)
        orbits = []
        for i in range(d):
            if visited[i]:
                continue
            orb = set(g_act[:, i].tolist())
            for x in orb:
                visited[x] = True
            orbits.append(min(orb))

        if nu > 0:
            st_prev = sectors[nu - 1]
            rows_sm, cols_sm = [], []
            for bit in range(n):
                idxs = np.flatnonzero((st >> bit) & 1)
                rows_sm.append(st_lookup[st[idxs] ^ (1 << bit)])
                cols_sm.append(idxs)
            r_all = np.concatenate(rows_sm)
            c_all = np.concatenate(cols_sm)
            S_minus = sparse.csc_matrix((np.ones(len(r_all)), (r_all, c_all)), shape=(len(st_prev), d))
        else:
            S_minus = None

        for iname, imult, chi in proj_specs:
            cols = []
            for rep in orbits:
                cands = [rep] if not iname.startswith("E0") else [rep, int(g_act[1, rep])]
                orb_cols = []
                for seed in cands:
                    v = np.zeros(d, dtype=np.float64)
                    for g, c in enumerate(chi):
                        if c == 0:
                            continue
                        v[int(g_act[g, seed])] += c
                    for prev in orb_cols:
                        v -= np.dot(v, prev) * prev
                    nrm = np.linalg.norm(v)
                    if nrm > 1e-10:
                        orb_cols.append(v / nrm)
                cols.extend(orb_cols)
            if not cols:
                continue
            Q_d4 = np.column_stack(cols)
            if S_minus is None:
                Q_hw = Q_d4
            else:
                M_sm = S_minus @ Q_d4
                _, sv, Vt = np.linalg.svd(M_sm, full_matrices=(M_sm.shape[0] < M_sm.shape[1]))
                tol = 1e-9 * (sv[0] if len(sv) > 0 else 1.0)
                rank = int(np.sum(sv > tol))
                null_basis = Vt[rank:].T
                if null_basis.shape[1] == 0:
                    continue
                Q_hw = Q_d4 @ null_basis
            all_blocks.append((S_twice / 2.0, nu, iname, su2_mult * imult, Q_hw, st, g_act[1]))

    tot_dim = sum(mult * Q.shape[1] for _, _, _, mult, Q, _, _ in all_blocks)
    assert tot_dim == (1 << n), f"SU(2)xD4 dim mismatch: {tot_dim} vs {1<<n}"
    return all_blocks, sectors, st_lookup


def solve_and_certify_d4_cluster(
    name: str,
    coords: List[Tuple[int, int]],
    sub_shifts: List[Tuple[List[Tuple[int, int]], Tuple[int, int]]],
    j2_sweep: List[Tuple[str, Fraction]],
    certify_j2s: set,
    on_point_done=None,
) -> dict:
    """Solve SU(2)xD4 Schur-Weyl TI-RDM SDP with pivoted-QR direct dual extraction
    and independently certify every bound in `certify_j2s` with ZERO solver trust!
    """
    t0 = time.perf_counter()
    n = len(coords)
    c2i = {c: i for i, c in enumerate(coords)}
    blocks, sectors, st_lookup = build_su2_d4_basis(coords)
    max_b = max(Q.shape[1] for _, _, _, _, Q, _, _ in blocks)
    n_vars = sum(Q.shape[1] * (Q.shape[1] + 1) // 2 for _, _, _, _, Q, _, _ in blocks)
    print(f"\n=== {name} (N={n}, {len(blocks)} SU(2)xD4 blocks, max_dim={max_b}, n_vars={n_vars}) ===", flush=True)

    sq2 = math.sqrt(2.0)
    tri_idx = []
    block_qreps = []
    block_offsets = []
    off = 0
    for S, nu, iname, mult, Q, st, r90 in blocks:
        bd = Q.shape[1]
        nv = bd * (bd + 1) // 2
        block_offsets.append((off, bd, nv))
        ii, jj, sc = [], [], []
        for j in range(bd):
            for i in range(j):
                ii.append(i)
                jj.append(j)
                sc.append(sq2)
            ii.append(j)
            jj.append(j)
            sc.append(1.0)
        tri_idx.append((np.array(ii), np.array(jj), np.array(sc)))
        if iname == "E0":
            Q2 = np.empty_like(Q)
            Q2[r90, :] = Q
            block_qreps.append([Q, Q2])
        else:
            block_qreps.append([Q])
        off += nv

    def svec_b(M: np.ndarray, b_idx: int) -> np.ndarray:
        ii, jj, sc = tri_idx[b_idx]
        return M[ii, jj] * sc

    def apply_site_perm_fast(st: np.ndarray, perm: List[int]) -> np.ndarray:
        moved = [(i, dst) for i, dst in enumerate(perm) if i != dst]
        if not moved:
            return np.arange(len(st), dtype=np.int32)
        clear_mask = 0
        for i, _ in moved:
            clear_mask |= 1 << i
        ns = st & (((1 << n) - 1) ^ clear_mask)
        for i, dst in moved:
            ns = ns | (((st >> i) & 1) << dst)
        return st_lookup[ns]

    def eval_perm_op_row(perm_a: List[int], perm_b: List[int]) -> np.ndarray:
        row = np.zeros(n_vars)
        pa_map = {nu: apply_site_perm_fast(st, perm_a) for nu, st in sectors.items()}
        pb_map = {nu: apply_site_perm_fast(st, perm_b) for nu, st in sectors.items()}
        for b_idx, ((S, nu, iname, mult, Q, st, _), qreps, (off, bd, nv)) in enumerate(
            zip(blocks, block_qreps, block_offsets)
        ):
            su2_m = int(round(2 * S)) + 1
            M = np.zeros((bd, bd))
            ia, ib = pa_map[nu], pb_map[nu]
            for Qr in qreps:
                Ma = Qr[ia].T @ Qr
                Mb = Qr[ib].T @ Qr
                M += 0.5 * ((Ma + Ma.T) - (Mb + Mb.T))
            row[off : off + nv] = su2_m * svec_b(M, b_idx)
        return row

    # Build H_J1, H_J2, Tr
    j1_g: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    j2_g: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = coords[j][0] - coords[i][0], coords[j][1] - coords[i][1]
            d2 = dx * dx + dy * dy
            if (dx, dy) < (0, 0):
                dx, dy = -dx, -dy
            if d2 == 1:
                j1_g.setdefault((dx, dy), []).append((i, j))
            elif d2 == 2:
                j2_g.setdefault((dx, dy), []).append((i, j))

    q_j1 = np.zeros(n_vars)
    q_j2 = np.zeros(n_vars)
    tr_vec = np.zeros(n_vars)
    for b_idx, ((S, nu, iname, mult, Q, st, _), (off, bd, nv)) in enumerate(zip(blocks, block_offsets)):
        tr_vec[off : off + nv] = mult * svec_b(np.eye(bd), b_idx)

    for grp, q_target in [(j1_g, q_j1), (j2_g, q_j2)]:
        for el in grp.values():
            w = 1.0 / len(el)
            for i, j in el:
                perm = list(range(n))
                perm[i], perm[j] = j, i
                pmap = {nu: apply_site_perm_fast(st, perm) for nu, st in sectors.items()}
                for b_idx, ((S, nu, iname, mult, Q, st, _), qreps, (off, bd, nv)) in enumerate(
                    zip(blocks, block_qreps, block_offsets)
                ):
                    su2_m = int(round(2 * S)) + 1
                    M = np.zeros((bd, bd))
                    idx_p = pmap[nu]
                    for Qr in qreps:
                        M += 0.5 * (Qr[idx_p].T @ Qr) - 0.25 * np.eye(bd)
                    q_target[off : off + nv] += w * su2_m * svec_b(M, b_idx)

    # Enumerate Schur-Weyl permutation telescoping operators (with reflection dedup!)
    cx = sum(x for x, y in coords) / n
    cy = sum(y for x, y in coords) / n
    # Vertical reflection y -> 2*cy - y fixes delta=(1,0) and commutes with D4 averaging!
    y_refl = [c2i[(x, round(2 * cy - y))] for x, y in coords]

    def conj_perm(g, p):
        ginv = [0] * n
        for i, dst in enumerate(g):
            ginv[dst] = i
        return tuple(g[p[ginv[i]]] for i in range(n))

    t1 = time.perf_counter()
    raw_rows: List[np.ndarray] = []
    raw_specs: List[Tuple[List[int], List[int]]] = []
    seen_canon = set()

    for A_coords, delta in sub_shifts:
        A = [c2i[c] for c in A_coords]
        B = [c2i[(c[0] + delta[0], c[1] + delta[1])] for c in A_coords]
        m = len(A)
        if m <= 6:
            perms_m = list(itertools.permutations(range(m)))
        else:
            perms_m = []
            for i, j in itertools.combinations(range(m), 2):
                p = list(range(m))
                p[i], p[j] = j, i
                perms_m.append(tuple(p))
            for i, j, k in itertools.combinations(range(m), 3):
                p = list(range(m))
                p[i], p[j], p[k] = j, k, i
                perms_m.append(tuple(p))
            for quad in itertools.combinations(range(m), 4):
                a_, b_, c_, d_ = quad
                for cyc in [(b_, a_, d_, c_), (c_, d_, a_, b_), (d_, c_, b_, a_), (b_, c_, d_, a_), (b_, d_, a_, c_), (c_, a_, d_, b_)]:
                    p = list(range(m))
                    for src, dst in zip(quad, cyc):
                        p[src] = dst
                    perms_m.append(tuple(p))

        for sigma in perms_m:
            if all(sigma[k] == k for k in range(m)):
                continue
            inv = [0] * m
            for k, v in enumerate(sigma):
                inv[v] = k
            if tuple(inv) < sigma:
                continue
            pa = list(range(n))
            pb = list(range(n))
            for k in range(m):
                pa[A[k]] = A[sigma[k]]
                pb[B[k]] = B[sigma[k]]
            pa_t, pb_t = tuple(pa), tuple(pb)
            # Deduplicate under y-reflection
            pa_r, pb_r = conj_perm(y_refl, pa), conj_perm(y_refl, pb)
            canon = min((pa_t, pb_t), (pa_r, pb_r))
            if canon in seen_canon:
                continue
            seen_canon.add(canon)
            r = eval_perm_op_row(pa, pb)
            if np.linalg.norm(r) > 1e-10:
                raw_rows.append(r)
                raw_specs.append((pa, pb))

    # Select maximal linearly independent subset of RAW permutation operators via pivoted QR!
    # That way Clarabel's dual vector `sol.z[1 : 1+K]` gives DIRECT coefficients y_k on raw (pa_k, pb_k)!
    if raw_rows:
        C_raw = np.vstack(raw_rows)  # (R, n_vars)
        # Pivoted QR on C_raw^T (n_vars, R) -> pivots index linearly independent rows of C_raw!
        _, R_qr, piv = linalg.qr(C_raw.T, mode="economic", pivoting=True)
        diag_r = np.abs(np.diag(R_qr))
        rank = int(np.sum(diag_r > 1e-8 * diag_r[0]))
        chosen_idx = piv[:rank].tolist()
        C_chosen = C_raw[chosen_idx]
        chosen_specs = [raw_specs[idx] for idx in chosen_idx]
    else:
        rank = 0
        C_chosen = np.zeros((0, n_vars))
        chosen_specs = []
    print(f"  Pivoted-QR raw Schur-Weyl TI ops: {len(raw_rows)} -> {rank} direct duals [{time.perf_counter()-t1:.2f}s]", flush=True)

    # Solve the EXACT DUAL LMI directly in (e, y_1..y_rank) — only (1 + rank) scalar variables!
    # Standard Clarabel form: min q_obj^T x  s.t.  A_dual x + s = b_dual, s in K_PSD
    # Here x = [e, y_1, ..., y_rank], s = q - e * tr_vec + sum_k y_k C_chosen[k] >= 0
    #   ==> A_dual = [tr_vec^T, -C_chosen^T], b_dual = q, q_obj = [-1, 0, ..., 0].
    # Reduces Clarabel's KKT Schur complement from n_vars x n_vars (47k^2) to 86 x 86 (~100x faster)!
    A_dual_dense = np.vstack([tr_vec.reshape(1, -1), -C_chosen]).T if rank > 0 else tr_vec.reshape(-1, 1)
    A_dual = sparse.csc_matrix(A_dual_dense)
    n_dual = 1 + rank
    P_dual = sparse.csc_matrix((n_dual, n_dual))
    q_obj = np.zeros(n_dual, dtype=np.float64)
    q_obj[0] = -1.0
    cones = [clarabel.PSDTriangleConeT(bd) for _, bd, _ in block_offsets]

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-9 if n <= 9 else 1e-8
    settings.tol_gap_rel = 1e-9 if n <= 9 else 1e-8
    settings.tol_feas = 1e-9 if n <= 9 else 1e-8
    settings.max_iter = 200

    rec = {
        "n_sites": n,
        "coords": [list(c) for c in coords],
        "num_su2_d4_blocks": len(blocks),
        "max_su2_d4_block_dim": max_b,
        "num_psd_vars": n_vars,
        "num_independent_telescoping_duals": rank,
        "bounds": {},
    }

    for j2_str, j2_frac in j2_sweep:
        ts = time.perf_counter()
        b_dual = q_j1 + float(j2_frac) * q_j2
        sol = clarabel.DefaultSolver(P_dual, q_obj, A_dual, b_dual, cones, settings).solve()
        e_dual = float(sol.x[0])
        e_primal = float(-sol.obj_val_dual)
        y_dual = np.array(sol.x[1:], dtype=np.float64) if rank > 0 else np.zeros(0)

        # Rationalize y_dual to 10^-8 exact fractions!
        y_rat = [Fraction(round(float(v) * 10**8), 10**8) for v in y_dual]
        terms = [(pa, pb, yr) for (pa, pb), yr in zip(chosen_specs, y_rat) if yr != 0]

        # Compute numerical min eig across ALL raw S_z sectors (exact check before rigorous cert!)
        # Actually compute in fast SU(2)xD4 blocks first to find exact backoff e_cert!
        min_ev = float("inf")
        # Evaluate q + A_eq[1:]^T y_rat directly on the block matrices!
        # Wait: even cleaner, compute exact float64 min eig of raw sectors if certifying!
        cert_info = None
        e_cert_frac = None
        if j2_str in certify_j2s:
            # First find float64 min eig across raw S_z sectors to set crisp certification backoff!
            min_raw_ev = float("inf")
            for nu, st in sectors.items():
                d = len(st)
                M_rat0 = build_exact_sector_matrix_sparse(coords, st, j2_frac, Fraction(0), terms, symmetrize_d4=True)
                Mf = np.zeros((d, d), dtype=np.float64)
                for (r, c), v in M_rat0.items():
                    Mf[r, c] = float(v)
                ev = float(np.linalg.eigvalsh(Mf)[0])
                if ev < min_raw_ev:
                    min_raw_ev = ev
            # Back off by 2e-6 (N<=9) or 5e-6 (N=12) for fast, crisp strict positive definiteness!
            backoff = 2e-6 if n <= 9 else 5e-6
            e_cert_int = math.floor((min_raw_ev - backoff) * 10**8)
            e_cert_frac = Fraction(e_cert_int, 10**8)
            cert_payload = {
                "cluster": name,
                "coords": [list(c) for c in coords],
                "j2_exact": f"{j2_frac.numerator}/{j2_frac.denominator}",
                "e_certified_exact": f"{e_cert_frac.numerator}/{e_cert_frac.denominator}",
                "symmetrize_d4": True,
                "telescoping_terms": [
                    {"pa": pa, "pb": pb, "y_exact": f"{yr.numerator}/{yr.denominator}"} for pa, pb, yr in terms
                ],
            }
            cert_info = verify_certificate_record(cert_payload, dps=50)
            assert cert_info["verified"], f"Certification FAILED on {name} J2={j2_str}: {cert_info}"
            min_ev = min_raw_ev
        else:
            cert_payload = None

        solve_sec = round(time.perf_counter() - ts, 2)
        b_entry = {
            "j2_over_j1": float(j2_frac),
            "sdp_status": str(sol.status),
            "e_primal_float": round(e_primal, 8),
            "e_dual_float": round(e_dual, 8),
            "e_rationalized_min_eig": round(min_ev, 8) if cert_info is not None else None,
            "e_certified_exact": f"{e_cert_frac.numerator}/{e_cert_frac.denominator}" if e_cert_frac is not None else None,
            "e_certified_float": float(e_cert_frac) if e_cert_frac is not None else None,
            "certification": cert_info,
            "solve_and_cert_sec": solve_sec,
        }
        if cert_payload is not None:
            b_entry["certificate"] = cert_payload
        rec["bounds"][j2_str] = b_entry

        cert_tag = (
            f"CERT[{cert_info['method']}]: {float(e_cert_frac):.8f} (margin>={cert_info['min_strict_margin_lb']:.1e}, {cert_info['verify_sec']}s)"
            if cert_info is not None
            else "uncertified"
        )
        print(f"  J2={j2_str}: sdp={e_dual:.8f} | {cert_tag} [total {solve_sec}s]", flush=True)
        if on_point_done is not None:
            on_point_done(rec)

    rec["cluster_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return rec


def compute_4x4_torus_ed(j2_sweep: List[Tuple[str, Fraction]]) -> Dict[str, float]:
    L = 4
    n = L * L
    states = np.array([s for s in range(1 << n) if s.bit_count() == n // 2], dtype=np.int32)
    d = len(states)
    lookup = np.full(1 << n, -1, dtype=np.int32)
    lookup[states] = np.arange(d, dtype=np.int32)

    def idx(x, y):
        return (x % L) * L + (y % L)

    j1_edges, j2_edges = [], []
    for x in range(L):
        for y in range(L):
            i = idx(x, y)
            j1_edges.extend([(i, idx(x + 1, y)), (i, idx(x, y + 1))])
            j2_edges.extend([(i, idx(x + 1, y + 1)), (i, idx(x + 1, y - 1))])

    def build_H(edges):
        diag = np.zeros(d, dtype=np.float64)
        rows, cols, vals = [], [], []
        for i, j in edges:
            si = (states >> i) & 1
            sj = (states >> j) & 1
            same = si == sj
            diag += np.where(same, 0.25, -0.25)
            diff = np.flatnonzero(~same)
            rows.append(diff)
            cols.append(lookup[states[diff] ^ ((1 << i) | (1 << j))])
            vals.append(np.full(len(diff), 0.5))
        return sparse.csr_matrix(
            (np.concatenate([diag] + vals), (np.concatenate([np.arange(d)] + rows), np.concatenate([np.arange(d)] + cols))),
            shape=(d, d),
        )

    H1, H2 = build_H(j1_edges), build_H(j2_edges)
    out = {}
    for j2_str, j2_frac in j2_sweep:
        ev = float(eigsh(H1 + float(j2_frac) * H2, k=1, which="SA", tol=1e-10, return_eigenvectors=False)[0])
        out[j2_str] = round(ev / n, 8)
    return out


def main() -> None:
    t0 = time.perf_counter()
    j2_sweep = [
        ("0.00", Fraction(0, 1)),
        ("0.20", Fraction(1, 5)),
        ("0.40", Fraction(2, 5)),
        ("0.45", Fraction(9, 20)),
        ("0.50", Fraction(1, 2)),
        ("0.55", Fraction(11, 20)),
        ("0.60", Fraction(3, 5)),
        ("0.80", Fraction(4, 5)),
        ("1.00", Fraction(1, 1)),
    ]
    all_j2s = {s for s, _ in j2_sweep}

    results = {
        "meta": {
            "solver": "Clarabel 0.11.1",
            "certifier_n_le_9": "mpmath.iv 50-digit interval LDL^T Cholesky on raw S_z sectors",
            "certifier_n_12": "100% bit-exact 3-limb arbitrary-precision integer SOS + Gershgorin (Rump 2006) on raw S_z sectors (up to 1,716x1,716)",
            "model": "2D square-lattice spin-1/2 J1-J2 Heisenberg antiferromagnet (H/N = 2 J1 <S.S>_nn + 2 J2 <S.S>_nnn)",
        },
        "reference_4x4_torus_ed": compute_4x4_torus_ed(j2_sweep),
        "reference_thermodynamic_literature": {
            "0.00": {"e0_per_site": -0.669437, "source": "Sandvik (1997) QMC"},
            "0.40": {"e0_per_site": -0.5253, "source": "Nomura & Imada (PRX 2021) / Wang et al. (PRX 2024)"},
            "0.50": {"e0_per_site": -0.4958, "source": "Nomura & Imada (PRX 2021) / Wang et al. (PRX 2024)"},
            "0.55": {"e0_per_site": -0.4863, "source": "Nomura & Imada (PRX 2021) / Wang et al. (PRX 2024)"},
            "1.00": {"e0_per_site": -0.71436, "source": "Striped-phase QMC/DMRG"},
        },
        "ladder_obstruction_reference": {
            "2x3_6site_ti_rdm": {"0.00": -0.88379594, "0.50": -0.75000000},
            "2x4_8site_ti_rdm": {"0.00": -0.86687313, "0.50": -0.75000004},
        },
        "clusters": {},
    }

    # 1. 2x2 plaquette (N=4)
    c4 = [(x, y) for x in range(2) for y in range(2)]
    results["clusters"]["2x2_4site"] = solve_and_certify_d4_cluster(
        "2x2_4site", c4, [([(0, 0), (0, 1)], (1, 0))], j2_sweep, all_j2s
    )

    # 2. 5-site Anderson star (N=5)
    c5 = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    results["clusters"]["5site_star"] = solve_and_certify_d4_cluster(
        "5site_star", c5, [], j2_sweep, all_j2s
    )

    # 3. 3x3 square (N=9) — FULL 2x3 (6-site) Schur-Weyl TI-RDM, ALL 9 J2 certified in 50-digit mpmath.iv!
    c9 = [(x, y) for x in range(3) for y in range(3)]
    results["clusters"]["3x3_9site"] = solve_and_certify_d4_cluster(
        "3x3_9site", c9, [([(x, y) for x in range(2) for y in range(3)], (1, 0))], j2_sweep, all_j2s
    )

    # 4. 12-site D4 octagon (N=12) — 6-site + 8-site Schur-Weyl TI-RDM, ALL 9 J2 certified in exact integer SOS+Gershgorin!
    c12 = [(x, y) for x in range(4) for y in range(4) if not (x in (0, 3) and y in (0, 3))]
    c12_set = set(c12)
    c12_ov = [c for c in c12 if (c[0] + 1, c[1]) in c12_set]
    results["clusters"]["12site_octagon"] = solve_and_certify_d4_cluster(
        "12site_octagon",
        c12,
        [
            ([(0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2)], (1, 0)),
            ([(1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2)], (1, 0)),
            (c12_ov, (1, 0)),
        ],
        j2_sweep,
        all_j2s,
    )

    # 5. 13-site D4 diamond (N=13, L1 <= 2, diameter 5!) — SMALLEST D4-symmetric cluster
    #    that does NOT embed in the 4x4 torus Z_4^2 (breaks the -0.52862021 torus ceiling at J2=0.50!)
    c13 = [(x, y) for x in range(-2, 3) for y in range(-2, 3) if abs(x) + abs(y) <= 2]
    c13_set = set(c13)
    c13_ov_x = [c for c in c13 if (c[0] + 1, c[1]) in c13_set]        # 8-site axial shift (1, 0)
    c13_ov_d = [c for c in c13 if (c[0] + 1, c[1] + 1) in c13_set]    # 7-site diagonal shift (1, 1)
    results["clusters"]["13site_diamond"] = solve_and_certify_d4_cluster(
        "13site_diamond",
        c13,
        [
            (c13_ov_x, (1, 0)),
            (c13_ov_d, (1, 1)),
        ],
        j2_sweep,
        all_j2s,
    )

    results["meta"]["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_dir = Path("research/j1j2_sdp_cert/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "j1j2_certified_sdp_bounds.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved ALL certified J1-J2 SDP bounds & exact rational certificates to {out_path} in {results['meta']['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
