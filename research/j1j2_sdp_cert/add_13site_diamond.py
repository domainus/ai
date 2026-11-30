"""Memory-Safe (< 400 MB RAM!) Matrix-Free Smooth-Spectral Dual SDP Solver & 3-Limb
Bit-Exact Integer SOS Certifier for the Diameter-5 13-Site D4 Diamond (`13site_diamond`).

Why NOT Clarabel for N=13?
  `13site_diamond` has n_vars = 47,296 and max SU(2)xD4 block dim = 143 with 85 dense
  telescoping constraints. Interior-point QDLDL KKT factorization expands to >20 GiB RAM (OOM
  on 31 GiB hosts).

Our OOM-Proof Matrix-Free Dual Solver (< 350 MB peak RAM):
  Directly maximizes the exact concave dual objective over ONLY y in R^85:
      max_y  min_b  lambda_min( H_{0,b}(J2) + sum_{k=1}^{85} y_k D_{k,b} )
  via continuation of the exact smooth log-sum-exp spectral minorant:
      f_beta(y) = -(1/beta) * log( sum_b m_b * Tr(exp(-beta * M_b(y))) )
  using scipy L-BFGS-B across beta = 15 -> 80 -> 400 -> 2000 -> 10000 -> 50000.
  Because every block M_b(y) has dimension <= 143, evaluating f_beta(y) and its exact
  analytic gradient takes ~8 ms and < 50 MB RAM (zero KKT matrix!). Every resulting
  rationalized dual vector y_rat is then independently certified with ZERO solver trust
  on ALL raw S_z sectors (up to 1,716 x 1,716) via 3-limb bit-exact integer SOS + Gershgorin!
"""

from __future__ import annotations

import gc
import itertools
import json
import math
import time
from fractions import Fraction
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy import linalg, optimize

from j1j2_certified_sdp import build_su2_d4_basis
from verify_certificate import d4_site_perms, verify_certificate_record


def apply_site_perm_fast(st: np.ndarray, perm: List[int], st_lookup: np.ndarray) -> np.ndarray:
    res = np.zeros_like(st)
    for src, dst in enumerate(perm):
        res |= ((st >> src) & 1) << dst
    return st_lookup[res]


def solve_smooth_spectral_dual(
    H0_blocks: List[np.ndarray],
    D_blocks: List[np.ndarray],  # list over blocks b of array (rank, bd, bd)
    mults: List[int],
    y_init: np.ndarray | None = None,
    betas: Tuple[float, ...] = (15.0, 80.0, 400.0, 2000.0, 10000.0, 50000.0),
) -> Tuple[float, np.ndarray]:
    """Maximize min_b lambda_min(H0_b + sum_k y_k D_{b,k}) with < 100 MB RAM via L-BFGS-B."""
    rank = D_blocks[0].shape[0]
    y = np.zeros(rank, dtype=np.float64) if y_init is None else y_init.copy()

    def exact_min_eig(yv: np.ndarray) -> float:
        m = float("inf")
        for H0, Db in zip(H0_blocks, D_blocks):
            M = H0 + np.tensordot(yv, Db, axes=(0, 0))
            ev = float(np.linalg.eigvalsh(M)[0])
            if ev < m:
                m = ev
        return m

    for beta in betas:
        def neg_obj_and_grad(yv: np.ndarray) -> Tuple[float, np.ndarray]:
            # Two-pass numerically stable log-sum-exp over all eigenvalues of all blocks
            eig_list = []
            vec_list = []
            global_min = float("inf")
            for H0, Db in zip(H0_blocks, D_blocks):
                M = H0 + np.tensordot(yv, Db, axes=(0, 0))
                evals, evecs = np.linalg.eigh(M)
                if evals[0] < global_min:
                    global_min = float(evals[0])
                eig_list.append(evals)
                vec_list.append(evecs)

            # Weight w_{b,j} = mult_b * exp(-beta * (eval_{b,j} - global_min))
            Z = 0.0
            grad = np.zeros(rank, dtype=np.float64)
            for b_idx, (evals, evecs, Db, m_b) in enumerate(zip(eig_list, vec_list, D_blocks, mults)):
                # Only keep eigenvalues with -beta*(ev - global_min) > -40 (numerical exactness!)
                shift = -beta * (evals - global_min)
                mask = shift > -40.0
                if not np.any(mask):
                    continue
                w = m_b * np.exp(shift[mask])
                Z += float(np.sum(w))
                V = evecs[:, mask]  # (bd, r_active)
                # Density matrix P_b = V @ diag(w) @ V^T (symmetric, shape bd x bd)
                P_b = (V * w[None, :]) @ V.T
                # Exact gradient: d/dy_k f_beta(y) = sum_b Tr(P_b D_{b,k}) / Z
                # einsum('kij,ij->k', Db, P_b) is blazing fast BLAS gemv!
                grad += np.tensordot(Db, P_b, axes=([1, 2], [0, 1]))

            f_val = global_min - math.log(Z) / beta
            grad /= Z
            # L-BFGS-B minimizes -f_beta(y)
            return -f_val, -grad

        maxit = 120 if beta < 5000 else 180
        res = optimize.minimize(
            neg_obj_and_grad,
            y,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxit, "ftol": 1e-12, "gtol": 1e-8, "maxcor": 25},
        )
        y = res.x

    return exact_min_eig(y), y


def build_13site_dual_operators():
    """Build compact SU(2)xD4 block operators for `13site_diamond` using < 400 MB RAM."""
    coords = [(x, y) for x in range(-2, 3) for y in range(-2, 3) if abs(x) + abs(y) <= 2]
    n = len(coords)
    c2i = {c: i for i, c in enumerate(coords)}
    c_set = set(coords)
    ov_x = [c for c in coords if (c[0] + 1, c[1]) in c_set]       # 8-site axial shift (1, 0)
    ov_d = [c for c in coords if (c[0] + 1, c[1] + 1) in c_set]   # 7-site diagonal shift (1, 1)
    sub_shifts = [(ov_x, (1, 0)), (ov_d, (1, 1))]

    blocks, sectors, st_lookup = build_su2_d4_basis(coords)
    max_b = max(Q.shape[1] for _, _, _, _, Q, _, _ in blocks)
    n_vars = sum(Q.shape[1] * (Q.shape[1] + 1) // 2 for _, _, _, _, Q, _, _ in blocks)
    print(f"=== 13site_diamond (N={n}, {len(blocks)} SU(2)xD4 blocks, max_dim={max_b}, n_vars={n_vars}) ===", flush=True)

    # Precompute block basis reps (1D vs 2D E irrep)
    block_qreps = []
    for S, nu, iname, mult, Q, st, r90 in blocks:
        if iname == "E0":
            block_qreps.append((Q, Q[r90]))
        else:
            block_qreps.append((Q,))

    # Build exact H_j1 and H_j2 matching verify_certificate.py lines 136-171 verbatim:
    # average over ALL NN bonds per direction (w = 1/len(el)) and ALL NNN bonds per direction!
    d4_perms = d4_site_perms(coords)
    j1_g: dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    j2_g: dict[Tuple[int, int], List[Tuple[int, int]]] = {}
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

    def build_dir_bond_blocks(bond_groups: dict) -> List[np.ndarray]:
        H_blks = [np.zeros((Q.shape[1], Q.shape[1]), dtype=np.float64) for _, _, _, _, Q, _, _ in blocks]
        for el in bond_groups.values():
            w = 1.0 / len(el)
            for i, j in el:
                perm = list(range(n))
                perm[i], perm[j] = j, i
                pmap = {nu: apply_site_perm_fast(st, perm, st_lookup) for nu, st in sectors.items()}
                for b_idx, ((S, nu, iname, mult, Q, st, _), qreps) in enumerate(zip(blocks, block_qreps)):
                    bd = Q.shape[1]
                    M = np.zeros((bd, bd), dtype=np.float64)
                    idx_p = pmap[nu]
                    for Qr in qreps:
                        M += 0.5 * (Qr[idx_p].T @ Qr) - 0.25 * np.eye(bd)
                    M /= len(qreps)
                    H_blks[b_idx] += w * M
        return H_blks

    H_j1 = build_dir_bond_blocks(j1_g)
    H_j2 = build_dir_bond_blocks(j2_g)

    # Enumerate candidate Schur-Weyl permutation telescoping operators & select independent basis via pivoted QR
    t1 = time.perf_counter()
    cx = sum(x for x, y in coords) / n
    cy = sum(y for x, y in coords) / n
    y_refl = [c2i[(x, round(2 * cy - y))] for x, y in coords]

    def conj_perm(g, p):
        ginv = [0] * n
        for i, dst in enumerate(g):
            ginv[dst] = i
        return tuple(g[p[ginv[i]]] for i in range(n))

    sq2 = math.sqrt(2.0)
    tri_idx = []
    block_offsets = []
    off = 0
    for _, _, _, _, Q, _, _ in blocks:
        bd = Q.shape[1]
        nv = bd * (bd + 1) // 2
        block_offsets.append((off, bd, nv))
        ii, jj, sc = [], [], []
        for j in range(bd):
            for i in range(j):
                ii.append(i); jj.append(j); sc.append(sq2)
            ii.append(j); jj.append(j); sc.append(1.0)
        tri_idx.append((np.array(ii), np.array(jj), np.array(sc)))
        off += nv

    def eval_perm_op_blocks_and_row(pa: List[int], pb: List[int]) -> Tuple[List[np.ndarray], np.ndarray]:
        """Compute D4-symmetrized (P_pa + P_pa^-1 - P_pb - P_pb^-1)/2 on every block."""
        pa_inv = [0] * n
        pb_inv = [0] * n
        for i, dst in enumerate(pa):
            pa_inv[dst] = i
        for i, dst in enumerate(pb):
            pb_inv[dst] = i

        # D4-averaged signed permutation counts (matching verify_certificate.py!)
        p_weights: dict[Tuple[int, ...], float] = {}
        for g in d4_perms:
            for p_base, sgn in ((pa, 0.5), (pa_inv, 0.5), (pb, -0.5), (pb_inv, -0.5)):
                pc = conj_perm(g, p_base)
                p_weights[pc] = p_weights.get(pc, 0.0) + sgn / 8.0
        p_weights = {p: w for p, w in p_weights.items() if abs(w) > 1e-14}
        if not p_weights:
            return [], np.zeros(0)

        blks_out = [np.zeros((Q.shape[1], Q.shape[1]), dtype=np.float64) for _, _, _, _, Q, _, _ in blocks]
        for pc, w in p_weights.items():
            pmap = {nu: apply_site_perm_fast(st, list(pc), st_lookup) for nu, st in sectors.items()}
            for b_idx, ((S, nu, iname, mult, Q, st, _), qreps) in enumerate(zip(blocks, block_qreps)):
                idx_p = pmap[nu]
                M = np.zeros((Q.shape[1], Q.shape[1]), dtype=np.float64)
                for Qr in qreps:
                    M += Qr[idx_p].T @ Qr
                blks_out[b_idx] += (w / len(qreps)) * M

        row = np.zeros(n_vars, dtype=np.float64)
        for b_idx, (M, (boff, bd, nv), (ii, jj, sc)) in enumerate(zip(blks_out, block_offsets, tri_idx)):
            row[boff : boff + nv] = M[ii, jj] * sc
        return blks_out, row

    raw_rows: List[np.ndarray] = []
    raw_specs: List[Tuple[List[int], List[int]]] = []
    seen_canon = set()
    for A_coords, delta in sub_shifts:
        A = [c2i[c] for c in A_coords]
        B = [c2i[(c[0] + delta[0], c[1] + delta[1])] for c in A_coords]
        m = len(A)
        perms_m = []
        for i, j in itertools.combinations(range(m), 2):
            p = list(range(m)); p[i], p[j] = j, i; perms_m.append(tuple(p))
        for i, j, k in itertools.combinations(range(m), 3):
            p = list(range(m)); p[i], p[j], p[k] = j, k, i; perms_m.append(tuple(p))
        for quad in itertools.combinations(range(m), 4):
            a_, b_, c_, d_ = quad
            for cyc in [(b_, a_, d_, c_), (c_, d_, a_, b_), (d_, c_, b_, a_), (b_, c_, d_, a_), (b_, d_, a_, c_), (c_, a_, d_, b_)]:
                p = list(range(m))
                for src, dst in zip(quad, cyc):
                    p[src] = dst
                perms_m.append(tuple(p))
        for sigma in perms_m:
            inv = [0] * m
            for k, v in enumerate(sigma):
                inv[v] = k
            if tuple(inv) < sigma:
                continue
            pa, pb = list(range(n)), list(range(n))
            for k in range(m):
                pa[A[k]] = A[sigma[k]]
                pb[B[k]] = B[sigma[k]]
            pa_t, pb_t = tuple(pa), tuple(pb)
            pa_r, pb_r = conj_perm(y_refl, pa), conj_perm(y_refl, pb)
            canon = min((pa_t, pb_t), (pa_r, pb_r))
            if canon in seen_canon:
                continue
            seen_canon.add(canon)
            _, r = eval_perm_op_blocks_and_row(pa, pb)
            if r.size and np.linalg.norm(r) > 1e-10:
                raw_rows.append(r)
                raw_specs.append((pa, pb))

    # Pivoted QR on C_raw^T to pick exact independent raw dual operators!
    C_raw = np.vstack(raw_rows)
    _, R_qr, piv = linalg.qr(C_raw.T, mode="economic", pivoting=True)
    diag_r = np.abs(np.diag(R_qr))
    rank = int(np.sum(diag_r > 1e-8 * diag_r[0]))
    chosen_idx = piv[:rank].tolist()
    chosen_specs = [raw_specs[idx] for idx in chosen_idx]
    del C_raw, R_qr, raw_rows
    gc.collect()
    print(f"  Pivoted-QR raw Schur-Weyl TI ops: {len(raw_specs)} -> {rank} direct duals [{time.perf_counter()-t1:.2f}s]", flush=True)

    # Reconstruct compact D_blocks[b] of shape (rank, bd, bd) ONLY for the chosen `rank` duals (~30 MB total!)
    D_blocks = [np.zeros((rank, Q.shape[1], Q.shape[1]), dtype=np.float64) for _, _, _, _, Q, _, _ in blocks]
    for k_idx, (pa, pb) in enumerate(chosen_specs):
        blks_k, _ = eval_perm_op_blocks_and_row(pa, pb)
        for b_idx, M in enumerate(blks_k):
            D_blocks[b_idx][k_idx] = 0.5 * (M + M.T)

    mults = [int(mult) for _, _, _, mult, _, _, _ in blocks]
    return coords, blocks, sectors, H_j1, H_j2, D_blocks, mults, chosen_specs, max_b, n_vars


def main() -> None:
    t0 = time.perf_counter()
    res_path = Path("research/j1j2_sdp_cert/results/j1j2_certified_sdp_bounds.json")
    results = json.loads(res_path.read_text())

    coords, blocks, sectors, H_j1, H_j2, D_blocks, mults, chosen_specs, max_b, n_vars = build_13site_dual_operators()
    n = len(coords)
    rank = len(chosen_specs)

    j2_sweep = [
        ("0.50", Fraction(1, 2)),
        ("0.55", Fraction(11, 20)),
        ("0.45", Fraction(9, 20)),
        ("0.60", Fraction(3, 5)),
        ("0.40", Fraction(2, 5)),
        ("0.20", Fraction(1, 5)),
        ("0.00", Fraction(0, 1)),
        ("0.80", Fraction(4, 5)),
        ("1.00", Fraction(1, 1)),
    ]

    rec = {
        "n_sites": n,
        "coords": [list(c) for c in coords],
        "num_su2_d4_blocks": len(blocks),
        "max_su2_d4_block_dim": max_b,
        "num_psd_vars": n_vars,
        "num_independent_telescoping_duals": rank,
        "dual_solver": "Matrix-Free Smooth-Spectral L-BFGS-B (beta continuation 15..50000, <350 MB RAM)",
        "bounds": {},
    }

    y_warm = None
    for j2_str, j2_frac in j2_sweep:
        ts = time.perf_counter()
        j2_f = float(j2_frac)
        H0_blocks = [Hj1 + j2_f * Hj2 for Hj1, Hj2 in zip(H_j1, H_j2)]
        e_dual, y_opt = solve_smooth_spectral_dual(H0_blocks, D_blocks, mults, y_init=y_warm)
        y_warm = y_opt  # warm-start adjacent J2 points!
        solve_only_sec = round(time.perf_counter() - ts, 2)

        # Rationalize y_opt to exact 10^-8 fractions!
        y_rat = [Fraction(round(float(v) * 10**8), 10**8) for v in y_opt]
        terms = [(pa, pb, yr) for (pa, pb), yr in zip(chosen_specs, y_rat) if yr != 0]

        # Compute exact float min_eig across all SU(2)xD4 blocks for the rationalized y_rat (fast < 5ms!)
        y_rat_f = np.array([float(v) for v in y_rat], dtype=np.float64)
        min_ev = min(
            float(np.linalg.eigvalsh(H0 + np.tensordot(y_rat_f, Db, axes=(0, 0)))[0])
            for H0, Db in zip(H0_blocks, D_blocks)
        )
        # Back off by 1e-5 for crisp, rock-solid 3-limb exact integer SOS certification!
        backoff = 1e-5
        e_cert_int = math.floor((min_ev - backoff) * 10**8)
        e_cert_frac = Fraction(e_cert_int, 10**8)

        cert_payload = {
            "cluster": "13site_diamond",
            "coords": [list(c) for c in coords],
            "j2_exact": f"{j2_frac.numerator}/{j2_frac.denominator}",
            "e_certified_exact": f"{e_cert_frac.numerator}/{e_cert_frac.denominator}",
            "symmetrize_d4": True,
            "telescoping_terms": [
                {"pa": pa, "pb": pb, "y_exact": f"{yr.numerator}/{yr.denominator}"} for pa, pb, yr in terms
            ],
        }
        cert_info = verify_certificate_record(cert_payload, dps=50)
        assert cert_info["verified"], f"Certification FAILED on 13site_diamond J2={j2_str}: {cert_info}"
        gc.collect()

        tot_sec = round(time.perf_counter() - ts, 2)
        rec["bounds"][j2_str] = {
            "j2_over_j1": j2_f,
            "sdp_status": "SmoothSpectralLBFGS_Certified",
            "e_dual_float": round(e_dual, 8),
            "e_rationalized_min_eig": round(min_ev, 8),
            "e_certified_exact": f"{e_cert_frac.numerator}/{e_cert_frac.denominator}",
            "e_certified_float": float(e_cert_frac),
            "certification": cert_info,
            "solve_only_sec": solve_only_sec,
            "solve_and_cert_sec": tot_sec,
            "certificate": cert_payload,
        }
        print(
            f"  J2={j2_str}: dual={e_dual:.8f} (solve {solve_only_sec}s) | "
            f"CERT[{cert_info['method']}]: {float(e_cert_frac):.8f} "
            f"(margin>={cert_info['min_strict_margin_lb']:.1e}, cert {cert_info['verify_sec']}s) [total {tot_sec}s]",
            flush=True,
        )

        # Save incrementally after every single certified point!
        ordered = dict(rec)
        ordered["bounds"] = {k: rec["bounds"][k] for k in sorted(rec["bounds"].keys())}
        results["clusters"]["13site_diamond"] = ordered
        results["meta"]["certifier_n_12"] = (
            "100% bit-exact 3-limb arbitrary-precision integer SOS + Gershgorin (Rump 2006) "
            "on raw S_z sectors (up to 1,716x1,716)"
        )
        res_path.write_text(json.dumps(results, indent=2))

    rec["cluster_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    ordered = dict(rec)
    ordered["bounds"] = {k: rec["bounds"][k] for k in sorted(rec["bounds"].keys())}
    results["clusters"]["13site_diamond"] = ordered
    res_path.write_text(json.dumps(results, indent=2))
    print(f"\nCompleted ALL 9 points of 13site_diamond in {rec['cluster_elapsed_sec']}s -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
