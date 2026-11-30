"""Stage 3A/3B: Exhaustive Census & Fast Screening of General Weight-6 Planar Tile Codes.

Directly attacks Open Problem V.3 of Liang, Eberhardt, Chen (PRX Quantum 2025, arXiv:2504.08887)
and extends Steffan et al. (PRL 2025, arXiv:2504.09171):
  - Exhaustively enumerates canonical weight-6 tile polynomial pairs (f, g) inside
    3x3, 3x4, and 4x4 boxes, including BOTH:
      (a) General trinomials (|f|=3, |g|=3) — removing Liang et al.'s (1+x)/(1+y) restriction!
      (b) Asymmetric weight-6 splits (|f|=2, |g|=4 and |f|=4, |g|=2) — previously unexplored!
  - Uses compiled C++ bit-packed GF(2) rank & QDistRnd ONLY for fast heuristic screening.
  - Saves top Pareto-candidate families for exact SAT/MILP certification & hostile falsification.
"""

from __future__ import annotations

import ctypes
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.css_code import build_tile_code, gf2_rref

LIB_PATH = Path(__file__).resolve().parent.parent / "src" / "libfast_gf2.so"
_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(LIB_PATH))
        lib.fast_gf2_rank.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int]
        lib.fast_gf2_rank.restype = ctypes.c_int
        lib.fast_qdistrnd_ub.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        lib.fast_qdistrnd_ub.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def fast_rank(mat: np.ndarray) -> int:
    arr = np.ascontiguousarray(mat, dtype=np.uint8)
    m, n = arr.shape
    return int(_get_lib().fast_gf2_rank(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), m, n))


def fast_tile_n_k(
    Bx: int, By: int, Mx: int, My: int, f_terms: Sequence[Tuple[int, int]], g_terms: Sequence[Tuple[int, int]]
) -> Tuple[int, int]:
    """Ultra-fast exact (n, k) of a pruned tile code using C++ bit-packed GF(2) rank."""
    Lx = Mx + Bx - 1
    Ly = My + By - 1
    n_raw = 2 * Lx * Ly
    z_h = [(Bx - 1 - i, By - 1 - j) for (i, j) in g_terms]
    z_v = [(Bx - 1 - i, By - 1 - j) for (i, j) in f_terms]

    # Build sparse rows quickly
    hx_list = []
    for v in range(-(By - 1), My + By - 1):
        for u in range(0, Mx):
            idxs = []
            for i, j in f_terms:
                ex, ey = u + i, v + j
                if 0 <= ex < Lx and 0 <= ey < Ly:
                    idxs.append(ey * Lx + ex)
            for i, j in g_terms:
                ex, ey = u + i, v + j
                if 0 <= ex < Lx and 0 <= ey < Ly:
                    idxs.append(Lx * Ly + ey * Lx + ex)
            if idxs:
                hx_list.append(idxs)

    hz_list = []
    for v in range(0, My):
        for u in range(-(Bx - 1), Mx + Bx - 1):
            idxs = []
            for i, j in z_h:
                ex, ey = u + i, v + j
                if 0 <= ex < Lx and 0 <= ey < Ly:
                    idxs.append(ey * Lx + ex)
            for i, j in z_v:
                ex, ey = u + i, v + j
                if 0 <= ex < Lx and 0 <= ey < Ly:
                    idxs.append(Lx * Ly + ey * Lx + ex)
            if idxs:
                hz_list.append(idxs)

    hx = np.zeros((len(hx_list), n_raw), dtype=np.uint8)
    for r_i, idxs in enumerate(hx_list):
        hx[r_i, idxs] = 1
    hz = np.zeros((len(hz_list), n_raw), dtype=np.uint8)
    for r_i, idxs in enumerate(hz_list):
        hz[r_i, idxs] = 1

    # Prune qubits unsupported in X or Z (Steffan et al. Step 4)
    keep = np.ones(n_raw, dtype=bool)
    while True:
        sx = hx[:, keep].sum(axis=0) > 0
        sz = hz[:, keep].sum(axis=0) > 0
        valid = sx & sz
        if np.all(valid):
            break
        act = np.flatnonzero(keep)
        keep[act[~valid]] = False
        hx = hx[hx[:, keep].sum(axis=1) > 0]
        hz = hz[hz[:, keep].sum(axis=1) > 0]

    hx = hx[:, keep]
    hz = hz[:, keep]
    n = int(hx.shape[1])
    if n == 0:
        return 0, 0
    rx = fast_rank(hx)
    rz = fast_rank(hz)
    return n, n - rx - rz


def fast_distance_ub_cpp(code, trials: int = 120, seed: int = 42) -> Tuple[int, int, int]:
    """Fast heuristic distance UPPER bound using compiled C++ QDistRnd."""
    if code.k <= 0:
        return 0, 0, 0
    lx, lz = code.logical_operators()
    lib = _get_lib()

    def _one(H_self: np.ndarray, L_self: np.ndarray, s: int) -> int:
        H_rref, pivs = gf2_rref(H_self)
        H_ind = np.ascontiguousarray(H_rref[: len(pivs)], dtype=np.uint8)
        L_c = np.ascontiguousarray(L_self, dtype=np.uint8)
        return int(
            lib.fast_qdistrnd_ub(
                H_ind.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                H_ind.shape[0],
                L_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                L_c.shape[0],
                H_ind.shape[1],
                trials,
                s,
            )
        )

    ub_x = _one(code.hx, lx, seed)
    ub_z = _one(code.hz, lz, seed + 10007)
    return min(ub_x, ub_z), ub_x, ub_z


def canonical_tile_key(
    Bx: int, By: int, f_terms: Tuple[Tuple[int, int], ...], g_terms: Tuple[Tuple[int, int], ...]
):
    """Canonical key under exact 2D box symmetries + X<->Z tile duality."""
    variants = []

    def _transforms(pts, bx, by):
        res = [
            tuple(sorted(pts)),
            tuple(sorted((bx - 1 - x, y) for x, y in pts)),
            tuple(sorted((x, by - 1 - y) for x, y in pts)),
            tuple(sorted((bx - 1 - x, by - 1 - y) for x, y in pts)),
        ]
        if bx == by:
            res += [
                tuple(sorted((y, x) for x, y in pts)),
                tuple(sorted((by - 1 - y, x) for x, y in pts)),
                tuple(sorted((y, bx - 1 - x) for x, y in pts)),
                tuple(sorted((by - 1 - y, bx - 1 - x) for x, y in pts)),
            ]
        return res

    tf = _transforms(f_terms, Bx, By)
    tg = _transforms(g_terms, Bx, By)
    for a, b in zip(tf, tg):
        variants.append((a, b))
        # X <-> Z duality: Z-tile has horizontal = antipode(g), vertical = antipode(f)
        ag = tuple(sorted((Bx - 1 - x, By - 1 - y) for x, y in b))
        af = tuple(sorted((Bx - 1 - x, By - 1 - y) for x, y in a))
        variants.append((ag, af))
    return min(variants)


def enumerate_canonical_tiles(Bx: int, By: int, wf: int, wg: int) -> List[Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]]:
    """Enumerate all canonical (f, g) with |f|=wf, |g|=wg whose joint support tightly fills Bx x By."""
    cells = [(x, y) for x in range(Bx) for y in range(By)]
    f_all = list(itertools.combinations(cells, wf))
    g_all = list(itertools.combinations(cells, wg))

    seen = set()
    unique = []
    # Quick bounding-box bitmask per polynomial
    def _span(pts):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return min(xs), max(xs), min(ys), max(ys)

    f_spans = [_span(p) for p in f_all]
    g_spans = [_span(p) for p in g_all]

    for fi, f in enumerate(f_all):
        fx0, fx1, fy0, fy1 = f_spans[fi]
        # Avoid degenerate 1D collinear-only f on same row/col? Keep all non-trivial, check box fill!
        for gi, g in enumerate(g_all):
            gx0, gx1, gy0, gy1 = g_spans[gi]
            # Must tightly fill the Bx x By box (otherwise it belongs to a strictly smaller box)
            if min(fx0, gx0) > 0 or max(fx1, gx1) < Bx - 1:
                continue
            if min(fy0, gy0) > 0 or max(fy1, gy1) < By - 1:
                continue
            key = canonical_tile_key(Bx, By, f, g)
            if key not in seen:
                seen.add(key)
                unique.append((f, g))
    return unique


def _eval_batch_k(args):
    Bx, By, probe_Mx, probe_My, min_k, batch = args
    hits = []
    for f, g in batch:
        n, k = fast_tile_n_k(Bx, By, probe_Mx, probe_My, f, g)
        if k >= min_k and n > 0:
            # Verify k is stable (doesn't grow linearly with L, which would indicate decoupled 1D chains!)
            _, k2 = fast_tile_n_k(Bx, By, probe_Mx + 2, probe_My + 1, f, g)
            if k2 == k:
                hits.append((f, g, k, n))
    return hits


def _eval_batch_dist(args):
    Bx, By, grids, trials, batch = args
    out = []
    for f, g, k in batch:
        best_score = 0.0
        best_entry = None
        all_entries = []
        for Mx, My in grids:
            code = build_tile_code(Bx, By, Mx, My, f, g, prune=True)
            if code.k != k or code.max_check_weight > 6 or code.n == 0:
                continue
            # Also reject single-qubit checks
            if np.any(code.hx.sum(axis=1) <= 1) or np.any(code.hz.sum(axis=1) <= 1):
                continue
            d_ub, dx_ub, dz_ub = fast_distance_ub_cpp(code, trials=trials, seed=42)
            score = k * (d_ub ** 2) / code.n
            entry = {
                "Bx": Bx,
                "By": By,
                "Mx": Mx,
                "My": My,
                "n": code.n,
                "k": code.k,
                "d_ub": d_ub,
                "dx_ub": dx_ub,
                "dz_ub": dz_ub,
                "kd2_n_ub": round(score, 4),
                "max_w": code.max_check_weight,
                "max_deg": code.max_qubit_degree,
                "bbox": list(code.max_bounding_box()),
                "f": [list(t) for t in f],
                "g": [list(t) for t in g],
            }
            all_entries.append(entry)
            if score > best_score:
                best_score = score
                best_entry = entry
        if best_entry is not None:
            out.append((best_score, best_entry, all_entries))
    return out


def run_box_census(
    Bx: int,
    By: int,
    splits: List[Tuple[int, int]],
    probe_Mx: int,
    probe_My: int,
    min_k: int,
    eval_grids: List[Tuple[int, int]],
    top_for_dist: int = 800,
    trials: int = 100,
    workers: int = 12,
):
    t0 = time.perf_counter()
    all_tiles = []
    seen_global = set()
    for wf, wg in splits:
        ts = enumerate_canonical_tiles(Bx, By, wf, wg)
        for f, g in ts:
            key = canonical_tile_key(Bx, By, f, g)
            if key not in seen_global:
                seen_global.add(key)
                all_tiles.append((f, g))
    t1 = time.perf_counter()
    print(f"[{Bx}x{By} splits={splits}] {len(all_tiles)} unique canonical tiles enumerated in {t1-t0:.2f}s")

    # Stage 1: Exact k + topological-order stability filter (k constant as L grows)
    chunk_size = max(1, (len(all_tiles) + workers * 4 - 1) // (workers * 4))
    batches = [
        (Bx, By, probe_Mx, probe_My, min_k, all_tiles[i : i + chunk_size])
        for i in range(0, len(all_tiles), chunk_size)
    ]
    k_hits = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_eval_batch_k, batches):
            k_hits.extend(res)

    t2 = time.perf_counter()
    k_hist: Dict[int, int] = {}
    for _, _, k, _ in k_hits:
        k_hist[k] = k_hist.get(k, 0) + 1
    print(
        f"[{Bx}x{By}] {len(k_hits)} stable topological tiles with k>={min_k} in {t2-t1:.2f}s | k-hist: {dict(sorted(k_hist.items()))}"
    )

    # Sort by highest k first (and keep up to top_for_dist per k-band so we cover all k values!)
    by_k: Dict[int, List] = {}
    for item in k_hits:
        by_k.setdefault(item[2], []).append((item[0], item[1], item[2]))
    selected = []
    for k_val in sorted(by_k.keys(), reverse=True):
        pool_k = by_k[k_val]
        # Take all if <= top_for_dist // 3, else sample uniformly across pool
        cap = max(150, top_for_dist // max(1, len(by_k)))
        if len(pool_k) <= cap:
            selected.extend(pool_k)
        else:
            step = len(pool_k) / cap
            selected.extend([pool_k[int(i * step)] for i in range(cap)])

    print(f"[{Bx}x{By}] Screening {len(selected)} tiles across {len(eval_grids)} grids (trials={trials})...")
    chunk2 = max(1, (len(selected) + workers * 4 - 1) // (workers * 4))
    batches2 = [
        (Bx, By, eval_grids, trials, selected[i : i + chunk2])
        for i in range(0, len(selected), chunk2)
    ]
    scored = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_eval_batch_dist, batches2):
            scored.extend(res)

    scored.sort(key=lambda x: x[0], reverse=True)
    t3 = time.perf_counter()
    print(f"[{Bx}x{By}] Distance screening done in {t3-t2:.2f}s. Top 12 ungrafted candidates (heuristic d_ub):")
    for sc, best_e, _ in scored[:12]:
        print(
            f"   [[{best_e['n']:3d}, {best_e['k']:2d}, <={best_e['d_ub']:2d}]] "
            f"(dx<={best_e['dx_ub']:2d}, dz<={best_e['dz_ub']:2d}) "
            f"kd2/n<={best_e['kd2_n_ub']:.2f} | box={best_e['bbox']} M={best_e['Mx']}x{best_e['My']} "
            f"| f={best_e['f']} g={best_e['g']}"
        )
    return scored


def main() -> None:
    workers = min(12, os.cpu_count() or 8)
    all_top = {}

    # 1. Exhaustive 3x4 box (both 3+3 general trinomials and 2+4 / 4+2 asymmetric splits!)
    s34 = run_box_census(
        Bx=3,
        By=4,
        splits=[(3, 3), (2, 4), (4, 2)],
        probe_Mx=5,
        probe_My=6,
        min_k=7,
        eval_grids=[(6, 8), (7, 9), (8, 10), (9, 11)],
        top_for_dist=1600,
        trials=80,
        workers=workers,
    )
    all_top["3x4"] = [best_e for _, best_e, _ in s34[:40]]

    # 2. Exhaustive 4x4 box (both 3+3 general trinomials and 2+4 asymmetric splits!)
    s44 = run_box_census(
        Bx=4,
        By=4,
        splits=[(3, 3), (2, 4)],
        probe_Mx=6,
        probe_My=6,
        min_k=9,
        eval_grids=[(6, 6), (7, 7), (8, 8), (9, 9), (10, 10)],
        top_for_dist=2000,
        trials=80,
        workers=workers,
    )
    all_top["4x4"] = [best_e for _, best_e, _ in s44[:60]]

    out_path = Path("results/stage3_screen_candidates.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_top, indent=2))
    print(f"\nSaved top screened candidates to {out_path}")


if __name__ == "__main__":
    main()
