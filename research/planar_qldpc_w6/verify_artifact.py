#!/usr/bin/env python3
"""Standalone External Verification Oracle (Stage 4 Artifact).

Zero imports from `src/` or any search/construction pipeline.
Reads ONLY raw parity-check matrices (H_X, H_Z) and 2D open-lattice edge coordinates
from JSON files in `artifacts/codes/`, and independently certifies:
  1. Exact CSS commutativity: H_X @ H_Z^T == 0 (mod 2)
  2. Exact logical dimension: k = n - rank_GF2(H_X) - rank_GF2(H_Z)
  3. Exact stabilizer weight (2 <= w <= 6) and qubit connectivity
  4. Exact 2D open-boundary planar bounding box (no periodic wrap-around!)
  5. Exact minimum distance d = min(d_X, d_Z) via TWO independent exact solvers:
       - Oracle A: CryptoMiniSat 5 (native GF(2) Gauss-Jordan XOR-SAT)
       - Oracle B: PySAT CaDiCaL 1.9.5 (pure CNF CDCL SAT, Tseitin XOR + seqcounter)
     and optionally Oracle C: HiGHS (zero-gap Mixed-Integer Linear Programming, --with-milp).

Usage:
  python verify_artifact.py artifacts/codes/*.json
  python verify_artifact.py --with-milp artifacts/codes/<file>.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import highspy
import numpy as np
import pycryptosat
from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool
from pysat.solvers import Solver


def rref_gf2(mat: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    A = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    m, n = A.shape
    pivs: List[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        nz = np.flatnonzero(A[r:, c])
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            A[[r, p]] = A[[p, r]]
        for rr in np.flatnonzero(A[:, c]):
            if rr != r:
                A[rr] ^= A[r]
        pivs.append(c)
        r += 1
    return A, pivs


def nullspace_gf2(mat: np.ndarray) -> np.ndarray:
    R, pivs = rref_gf2(mat)
    n = R.shape[1]
    pset = set(pivs)
    free = [c for c in range(n) if c not in pset]
    B = np.zeros((len(free), n), dtype=np.uint8)
    for i, fc in enumerate(free):
        B[i, fc] = 1
        for r, pc in enumerate(pivs):
            if R[r, fc]:
                B[i, pc] = 1
    return B


def rowspace_complement_gf2(sub: np.ndarray, amb: np.ndarray) -> np.ndarray:
    n = amb.shape[1]
    R, pivs = rref_gf2(sub) if sub.shape[0] else (np.zeros((0, n), dtype=np.uint8), [])
    basis = [R[i].copy() for i in range(len(pivs))]
    pcols = list(pivs)
    out = []
    for row in amb:
        v = (row & 1).copy()
        for b, p in zip(basis, pcols):
            if v[p]:
                v ^= b
        nz = np.flatnonzero(v)
        if nz.size:
            basis.append(v)
            pcols.append(int(nz[0]))
            out.append((row & 1).copy())
    return np.vstack(out).astype(np.uint8) if out else np.zeros((0, n), dtype=np.uint8)


def invert_gf2(M: np.ndarray) -> np.ndarray:
    k = M.shape[0]
    aug = np.hstack([M & 1, np.eye(k, dtype=np.uint8)])
    R, pivs = rref_gf2(aug)
    if len(pivs) < k or pivs[k - 1] != k - 1:
        raise RuntimeError("Singular pairing matrix over GF(2)")
    return R[:k, k:].copy()


def canonical_logicals(hx: np.ndarray, hz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lx = rowspace_complement_gf2(hx, nullspace_gf2(hz))
    lz = rowspace_complement_gf2(hz, nullspace_gf2(hx))
    assert lx.shape[0] == lz.shape[0]
    pair = (lx.astype(np.int64) @ lz.T.astype(np.int64)) & 1
    invp = invert_gf2(pair.astype(np.uint8))
    lx_c = ((invp.astype(np.int64) @ lx.astype(np.int64)) & 1).astype(np.uint8)
    assert np.array_equal((lx_c.astype(np.int64) @ lz.T.astype(np.int64)) & 1, np.eye(lx.shape[0], dtype=np.int64))
    return lx_c, lz


def greedy_reduce_rows(L: np.ndarray, H: np.ndarray) -> np.ndarray:
    out = L.copy()
    for j in range(out.shape[0]):
        v = out[j].copy()
        w = int(v.sum())
        improved = True
        while improved:
            improved = False
            for h in H:
                c = v ^ h
                cw = int(c.sum())
                if cw < w:
                    v, w, improved = c, cw, True
        out[j] = v
    return out


def verify_witness(H_orth: np.ndarray, L_partner: np.ndarray, vec: np.ndarray, expected_w: int) -> None:
    v = vec & 1
    assert int(v.sum()) == expected_w, f"Witness weight {int(v.sum())} != {expected_w}"
    assert not np.any((H_orth.astype(np.int64) @ v.astype(np.int64)) & 1), "Witness violates stabilizer!"
    assert np.any((L_partner.astype(np.int64) @ v.astype(np.int64)) & 1), "Witness is trivial (commutes with all logicals)!"


def cms_has_logical_le(H_orth: np.ndarray, L_red: np.ndarray, bound: int, threads: int = 8) -> Tuple[bool, Optional[np.ndarray]]:
    m, n = H_orth.shape
    s = pycryptosat.Solver(threads=threads)
    pool = IDPool(start_from=n + 1)
    ev = list(range(1, n + 1))
    for i in range(m):
        supp = np.flatnonzero(H_orth[i])
        if supp.size:
            s.add_xor_clause([int(q) + 1 for q in supp], False)
    acts = []
    for j in range(L_red.shape[0]):
        supp = np.flatnonzero(L_red[j])
        aj = pool.id()
        s.add_xor_clause([int(q) + 1 for q in supp] + [aj], False)
        acts.append(aj)
    s.add_clause(acts)
    card = CardEnc.atmost(lits=ev, bound=bound, vpool=pool, encoding=EncType.seqcounter)
    s.add_clauses(card.clauses)
    sat, sol = s.solve()
    if not sat:
        return False, None
    vec = np.array([1 if sol[v] else 0 for v in ev], dtype=np.uint8)
    return True, vec


def _small_xor(cnf: CNF, lits: List[int], parity: int) -> None:
    m = len(lits)
    for mask in range(1 << m):
        if (bin(mask).count("1") & 1) != parity:
            cnf.append([(-lits[i] if ((mask >> i) & 1) else lits[i]) for i in range(m)])


def _xor_cnf(cnf: CNF, pool: IDPool, lits: List[int], parity: int) -> None:
    cur = list(lits)
    while len(cur) > 4:
        aux = pool.id()
        _small_xor(cnf, cur[:3] + [aux], 0)
        cur = [aux] + cur[3:]
    _small_xor(cnf, cur, parity)


def cadical_has_logical_le(H_orth: np.ndarray, L_red: np.ndarray, bound: int) -> Tuple[bool, Optional[np.ndarray]]:
    m, n = H_orth.shape
    cnf = CNF()
    pool = IDPool(start_from=n + 1)
    ev = list(range(1, n + 1))
    for i in range(m):
        supp = np.flatnonzero(H_orth[i])
        if supp.size:
            _xor_cnf(cnf, pool, [ev[int(q)] for q in supp], 0)
    acts = []
    for j in range(L_red.shape[0]):
        supp = np.flatnonzero(L_red[j])
        aj = pool.id()
        _xor_cnf(cnf, pool, [ev[int(q)] for q in supp] + [aj], 0)
        acts.append(aj)
    cnf.append(acts)
    card = CardEnc.atmost(lits=ev, bound=bound, vpool=pool, encoding=EncType.seqcounter)
    cnf.extend(card.clauses)
    with Solver(name="cadical195", bootstrap_with=cnf.clauses) as s:
        if not s.solve():
            return False, None
        mod = set(s.get_model())
        vec = np.array([1 if v in mod else 0 for v in ev], dtype=np.uint8)
        return True, vec


def highs_has_logical_le(H_orth: np.ndarray, L_red: np.ndarray, bound: int, threads: int = 4) -> Tuple[bool, Optional[np.ndarray]]:
    """Independent Oracle C: HiGHS MILP proves no logical of weight <= bound exists (or returns witness)."""
    m, n = H_orth.shape
    row_w = H_orth.sum(axis=1).astype(int)
    inf = highspy.kHighsInf
    for j in range(L_red.shape[0]):
        l_supp = np.flatnonzero(L_red[j])
        wl = int(l_supp.size)
        if wl == 0:
            continue
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", threads)
        h.setOptionValue("mip_rel_gap", 0.0)
        h.setOptionValue("mip_abs_gap", 1e-6)
        nv = n + m + 1
        lo = np.zeros(nv, dtype=np.float64)
        hi = np.ones(nv, dtype=np.float64)
        for i in range(m):
            hi[n + i] = float(row_w[i] // 2)
        hi[n + m] = float(max(0, (wl - 1) // 2))
        h.addVars(nv, lo, hi)
        for v in range(nv):
            h.changeColCost(v, 1.0 if v < n else 0.0)
            h.changeColIntegrality(v, highspy.HighsVarType.kInteger)
        for i in range(m):
            supp = np.flatnonzero(H_orth[i])
            if supp.size:
                h.addRow(0.0, 0.0, int(supp.size) + 1, list(map(int, supp)) + [n + i], [1.0] * int(supp.size) + [-2.0])
        h.addRow(1.0, 1.0, wl + 1, list(map(int, l_supp)) + [n + m], [1.0] * wl + [-2.0])
        h.addRow(-inf, float(bound), n, list(range(n)), [1.0] * n)
        h.run()
        st = h.getModelStatus()
        if st == highspy.HighsModelStatus.kOptimal:
            sol = h.getSolution().col_value
            vec = np.array([int(round(sol[q])) for q in range(n)], dtype=np.uint8)
            return True, vec
        elif st not in (highspy.HighsModelStatus.kInfeasible, highspy.HighsModelStatus.kUnboundedOrInfeasible):
            raise RuntimeError(f"HiGHS returned non-conclusive status: {st}")
    return False, None


def verify_one_file(path: Path, run_cadical: bool = True, run_milp: bool = False, threads: int = 8) -> bool:
    data = json.loads(path.read_text())
    n = int(data["n"])
    claimed_k = int(data["k"])
    claimed_d = int(data["d"])
    hx_rows = data["hx_rows"]
    hz_rows = data["hz_rows"]
    coords = data.get("qubit_coords")

    hx = np.zeros((len(hx_rows), n), dtype=np.uint8)
    for i, r in enumerate(hx_rows):
        hx[i, r] = 1
    hz = np.zeros((len(hz_rows), n), dtype=np.uint8)
    for i, r in enumerate(hz_rows):
        hz[i, r] = 1

    # 1. Exact CSS commutativity
    comm = (hx.astype(np.int64) @ hz.T.astype(np.int64)) & 1
    assert not np.any(comm), "FAIL: H_X @ H_Z^T != 0 (mod 2)"

    # 2. Exact k
    _, px = rref_gf2(hx)
    _, pz = rref_gf2(hz)
    k = n - len(px) - len(pz)
    assert k == claimed_k, f"FAIL: exact k={k} != claimed {claimed_k}"

    # 3. Exact weights and degrees
    wx = hx.sum(axis=1)
    wz = hz.sum(axis=1)
    assert int(wx.max()) <= 6 and int(wz.max()) <= 6, f"FAIL: weight > 6"
    assert int(wx.min()) >= 2 and int(wz.min()) >= 2, f"FAIL: weight-1 check present"
    assert int(hx.sum(axis=0).min()) >= 1 and int(hz.sum(axis=0).min()) >= 1, "FAIL: isolated qubit"

    # 4. Exact 2D planar open-boundary bounding box (no modulo wrap!)
    bbox = None
    if coords is not None:
        max_bx, max_by = 0, 0
        for H in (hx, hz):
            for row in H:
                idxs = np.flatnonzero(row)
                xs = [coords[q][1] for q in idxs]
                ys = [coords[q][2] for q in idxs]
                max_bx = max(max_bx, max(xs) - min(xs) + 1)
                max_by = max(max_by, max(ys) - min(ys) + 1)
        bbox = [max_bx, max_by]
        if data.get("bounding_box") is not None:
            assert bbox == data["bounding_box"], f"FAIL: bbox {bbox} != {data['bounding_box']}"

    lx, lz = canonical_logicals(hx, hz)
    lz_r = greedy_reduce_rows(lz, hz)
    lx_r = greedy_reduce_rows(lx, hx)

    # 5. Oracle A: CryptoMiniSat 5 exact proof of d = min(d_X, d_Z)
    t0 = time.perf_counter()
    sx_lo, _ = cms_has_logical_le(hz, lz_r, claimed_d - 1, threads=threads)
    assert not sx_lo, f"FAIL (CMS5): found X logical of weight <= {claimed_d - 1}"
    sz_lo, _ = cms_has_logical_le(hx, lx_r, claimed_d - 1, threads=threads)
    assert not sz_lo, f"FAIL (CMS5): found Z logical of weight <= {claimed_d - 1}"
    sx_at, wx_v = cms_has_logical_le(hz, lz_r, claimed_d, threads=threads)
    sz_at, wz_v = cms_has_logical_le(hx, lx_r, claimed_d, threads=threads)
    assert sx_at or sz_at, f"FAIL (CMS5): no logical of weight {claimed_d}"
    if sx_at:
        verify_witness(hz, lz, wx_v, claimed_d)
    if sz_at:
        verify_witness(hx, lx, wz_v, claimed_d)
    t_cms = time.perf_counter() - t0

    # 6. Oracle B: Independent PySAT CaDiCaL 1.9.5 pure CNF proof
    t_cad = None
    if run_cadical:
        t1 = time.perf_counter()
        cx_lo, _ = cadical_has_logical_le(hz, lz_r, claimed_d - 1)
        assert not cx_lo, f"FAIL (CaDiCaL): found X logical of weight <= {claimed_d - 1}"
        cz_lo, _ = cadical_has_logical_le(hx, lx_r, claimed_d - 1)
        assert not cz_lo, f"FAIL (CaDiCaL): found Z logical of weight <= {claimed_d - 1}"
        cx_at, cwx = cadical_has_logical_le(hz, lz_r, claimed_d)
        cz_at, cwz = cadical_has_logical_le(hx, lx_r, claimed_d)
        assert cx_at or cz_at, f"FAIL (CaDiCaL): no logical of weight {claimed_d}"
        if cx_at:
            verify_witness(hz, lz, cwx, claimed_d)
        if cz_at:
            verify_witness(hx, lx, cwz, claimed_d)
        t_cad = time.perf_counter() - t1

    # 7. Oracle C (optional): Independent HiGHS MILP proof (LP relaxation + branch-and-bound)
    t_milp = None
    if run_milp:
        t2 = time.perf_counter()
        mx_lo, _ = highs_has_logical_le(hz, lz_r, claimed_d - 1, threads=min(4, threads))
        assert not mx_lo, f"FAIL (HiGHS): found X logical of weight <= {claimed_d - 1}"
        mz_lo, _ = highs_has_logical_le(hx, lx_r, claimed_d - 1, threads=min(4, threads))
        assert not mz_lo, f"FAIL (HiGHS): found Z logical of weight <= {claimed_d - 1}"
        mx_at, mwx = highs_has_logical_le(hz, lz_r, claimed_d, threads=min(4, threads))
        mz_at, mwz = highs_has_logical_le(hx, lx_r, claimed_d, threads=min(4, threads))
        assert mx_at or mz_at, f"FAIL (HiGHS): no logical of weight {claimed_d}"
        if mx_at:
            verify_witness(hz, lz, mwx, claimed_d)
        if mz_at:
            verify_witness(hx, lx, mwz, claimed_d)
        t_milp = time.perf_counter() - t2

    kd2_n = k * (claimed_d ** 2) / n
    cad_str = f"CaDiCaL=PASS({t_cad:.2f}s)" if t_cad is not None else "CaDiCaL=skipped"
    milp_str = f" | HiGHS=PASS({t_milp:.2f}s)" if t_milp is not None else ""
    print(
        f"PASS | {path.name:<34} | [[{n:3d},{k:2d},{claimed_d:2d}]] | kd2/n={kd2_n:5.3f} | "
        f"w_max={max(int(wx.max()), int(wz.max()))} | box={bbox} | CMS5=PASS({t_cms:.2f}s) | {cad_str}{milp_str}"
    )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone external verifier for planar weight-6 CSS qLDPC codes.")
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--skip-cadical", action="store_true")
    ap.add_argument("--with-milp", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    all_ok = True
    for p in args.files:
        ok = verify_one_file(p, run_cadical=not args.skip_cadical, run_milp=args.with_milp, threads=args.threads)
        all_ok = all_ok and ok
    print(f"\nALL VERIFICATIONS PASSED: {all_ok}")


if __name__ == "__main__":
    main()
