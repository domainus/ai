"""Exact GF(2) CSS quantum code construction and canonical logical-operator extraction.

Implements:
1. Exact GF(2) linear algebra (rank, kernel, row-space membership, symplectic logical basis).
2. Bivariate Bicycle (BB) torus codes (Bravyi et al., Nature 2024).
3. Planar 2D open-boundary Tile Codes (Steffan et al., PRL 2025; Liang et al., PRX Quantum 2025)
   over arbitrary B_x x B_y bounding boxes and M_x x M_y bulk grids, with exact edge coordinates
   for strict geometric-locality auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np


def gf2_rref(mat: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Return (RREF matrix over GF(2), list of pivot column indices)."""
    A = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    if A.ndim != 2:
        raise ValueError("Expected 2D matrix")
    m, n = A.shape
    pivots: List[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        # Find pivot in rows [row..m-1]
        nz = np.flatnonzero(A[row:, col])
        if nz.size == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        # Eliminate all other 1s in this column
        elim = np.flatnonzero(A[:, col])
        for r in elim:
            if r != row:
                A[r] ^= A[row]
        pivots.append(col)
        row += 1
    return A, pivots


def gf2_rank(mat: np.ndarray) -> int:
    """Exact rank over GF(2)."""
    _, pivots = gf2_rref(mat)
    return len(pivots)


def gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Return a basis for the right nullspace {v : mat @ v = 0 (mod 2)} as rows."""
    A, pivots = gf2_rref(mat)
    n = A.shape[1]
    piv_set = set(pivots)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis = np.zeros((len(free_cols), n), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for r, pc in enumerate(pivots):
            if A[r, fc]:
                basis[idx, pc] = 1
    return basis


def gf2_rowspace_complement(subspace: np.ndarray, ambient: np.ndarray) -> np.ndarray:
    """Return rows from `ambient` that extend `subspace` to span(subspace U ambient)."""
    n = ambient.shape[1]
    if subspace.shape[0] == 0:
        R_sub = np.zeros((0, n), dtype=np.uint8)
        piv_sub: List[int] = []
    else:
        R_sub, piv_sub = gf2_rref(subspace)
        R_sub = R_sub[: len(piv_sub)]

    basis_rows = [R_sub[i].copy() for i in range(len(piv_sub))]
    pivots = list(piv_sub)
    chosen = []

    for row in ambient:
        v = (row & 1).copy()
        for b, p in zip(basis_rows, pivots):
            if v[p]:
                v ^= b
        nz = np.flatnonzero(v)
        if nz.size > 0:
            p = int(nz[0])
            # Reduce existing basis rows not strictly needed for membership check,
            # just keep triangularized order in (basis_rows, pivots).
            basis_rows.append(v)
            pivots.append(p)
            chosen.append((row & 1).copy())
    if not chosen:
        return np.zeros((0, n), dtype=np.uint8)
    return np.vstack(chosen).astype(np.uint8)


def gf2_invert(mat: np.ndarray) -> np.ndarray:
    """Invert a square invertible matrix over GF(2)."""
    M = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    k = M.shape[0]
    aug = np.hstack([M, np.eye(k, dtype=np.uint8)])
    R, pivots = gf2_rref(aug)
    if len(pivots) < k or pivots[k - 1] != k - 1:
        raise ValueError("Matrix is singular over GF(2)")
    return R[:k, k:].copy()


@dataclass
class CSSCode:
    """Exact CSS quantum error-correcting code (H_X, H_Z) over GF(2)."""

    hx: np.ndarray
    hz: np.ndarray
    name: str = ""
    # Optional geometric metadata: list of (orient, x, y) for each physical qubit
    # orient: 0 = horizontal edge anchored at (x, y), 1 = vertical edge anchored at (x, y)
    qubit_coords: Optional[List[Tuple[int, int, int]]] = None
    # Optional metadata dict
    meta: Optional[dict] = None

    def __post_init__(self) -> None:
        self.hx = (np.asarray(self.hx, dtype=np.uint8) & 1).copy()
        self.hz = (np.asarray(self.hz, dtype=np.uint8) & 1).copy()
        if self.hx.ndim != 2 or self.hz.ndim != 2:
            raise ValueError("H_X and H_Z must be 2D arrays")
        if self.hx.shape[1] != self.hz.shape[1]:
            raise ValueError("H_X and H_Z must have the same number of columns n")
        comm = (self.hx.astype(np.int64) @ self.hz.T.astype(np.int64)) & 1
        if np.any(comm):
            raise ValueError("CSS commutativity violated: H_X @ H_Z^T != 0 (mod 2)")

    @property
    def n(self) -> int:
        return int(self.hx.shape[1])

    @property
    def rx(self) -> int:
        return gf2_rank(self.hx)

    @property
    def rz(self) -> int:
        return gf2_rank(self.hz)

    @property
    def k(self) -> int:
        return self.n - self.rx - self.rz

    @property
    def max_check_weight(self) -> int:
        wx = int(self.hx.sum(axis=1).max()) if self.hx.shape[0] else 0
        wz = int(self.hz.sum(axis=1).max()) if self.hz.shape[0] else 0
        return max(wx, wz)

    @property
    def max_qubit_degree(self) -> int:
        deg = self.hx.sum(axis=0) + self.hz.sum(axis=0)
        return int(deg.max()) if deg.size else 0

    def logical_operators(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute canonical symplectic logical bases (L_X, L_Z) with L_X @ L_Z^T = I_k (mod 2)."""
        ker_hz = gf2_nullspace(self.hz)
        lx = gf2_rowspace_complement(self.hx, ker_hz)
        ker_hx = gf2_nullspace(self.hx)
        lz = gf2_rowspace_complement(self.hz, ker_hx)
        k = lx.shape[0]
        assert lz.shape[0] == k, f"Logical count mismatch: {k} vs {lz.shape[0]}"
        if k == 0:
            return lx, lz
        pair = (lx.astype(np.int64) @ lz.T.astype(np.int64)) & 1
        inv_pair = gf2_invert(pair.astype(np.uint8))
        lx_canon = ((inv_pair.astype(np.int64) @ lx.astype(np.int64)) & 1).astype(np.uint8)
        # Sanity check
        check = (lx_canon.astype(np.int64) @ lz.T.astype(np.int64)) & 1
        assert np.array_equal(check, np.eye(k, dtype=np.int64))
        assert not np.any((lx_canon.astype(np.int64) @ self.hz.T.astype(np.int64)) & 1)
        assert not np.any((lz.astype(np.int64) @ self.hx.T.astype(np.int64)) & 1)
        return lx_canon, lz

    def max_bounding_box(self) -> Tuple[int, int]:
        """If qubit_coords are set, return (max_span_x, max_span_y) across all checks.

        Span is defined as (max_x - min_x + 1, max_y - min_y + 1) over the edge anchor grid,
        matching the B_x x B_y tile box convention of Steffan et al. (PRL 2025).
        """
        if self.qubit_coords is None:
            raise ValueError("No qubit coordinates attached")
        max_bx, max_by = 0, 0
        for H in (self.hx, self.hz):
            for row in H:
                idxs = np.flatnonzero(row)
                if idxs.size == 0:
                    continue
                xs = [self.qubit_coords[i][1] for i in idxs]
                ys = [self.qubit_coords[i][2] for i in idxs]
                max_bx = max(max_bx, max(xs) - min(xs) + 1)
                max_by = max(max_by, max(ys) - min(ys) + 1)
        return max_bx, max_by


def _shift_matrix(l: int, m: int, dx: int, dy: int) -> np.ndarray:
    """Permutation matrix for x^dx y^dy on Z_l x Z_m."""
    N = l * m
    M = np.zeros((N, N), dtype=np.uint8)
    for ix in range(l):
        for iy in range(m):
            row = ix * m + iy
            col = ((ix + dx) % l) * m + ((iy + dy) % m)
            M[row, col] = 1
    return M


def build_bb_torus_code(
    l: int,
    m: int,
    A_terms: Sequence[Tuple[int, int]],
    B_terms: Sequence[Tuple[int, int]],
    name: str = "",
) -> CSSCode:
    """Build Bravyi et al. (Nature 2024) Bivariate Bicycle code on l x m torus.

    H_X = [A | B],  H_Z = [B^T | A^T],  n = 2 l m.
    Each term (a, b) represents x^a y^b.
    """
    N = l * m
    A = np.zeros((N, N), dtype=np.uint8)
    for dx, dy in A_terms:
        A ^= _shift_matrix(l, m, dx, dy)
    B = np.zeros((N, N), dtype=np.uint8)
    for dx, dy in B_terms:
        B ^= _shift_matrix(l, m, dx, dy)
    hx = np.hstack([A, B])
    hz = np.hstack([B.T, A.T])
    return CSSCode(
        hx=hx,
        hz=hz,
        name=name or f"BB_{l}x{m}",
        meta={"type": "bb_torus", "l": l, "m": m, "A_terms": list(A_terms), "B_terms": list(B_terms)},
    )


def build_tile_code(
    Bx: int,
    By: int,
    Mx: int,
    My: int,
    f_terms: Sequence[Tuple[int, int]],
    g_terms: Sequence[Tuple[int, int]],
    prune: bool = True,
    prune_single_qubit_checks: bool = False,
    name: str = "",
) -> CSSCode:
    """Build a 2D planar open-boundary Tile Code (Steffan et al., PRL 2025).

    Local structure inside a B_x x B_y box:
      - X-tile at anchor (u, v):
          horizontal edges at (u + i, v + j) for (i, j) in f_terms
          vertical   edges at (u + i, v + j) for (i, j) in g_terms
      - Z-tile at anchor (u, v) via condition (T2) (antipode inside box):
          horizontal edges at (u + B_x - 1 - i, v + B_y - 1 - j) for (i, j) in g_terms
          vertical   edges at (u + B_x - 1 - i, v + B_y - 1 - j) for (i, j) in f_terms

    Global open-boundary layout on edge grid [0..Lx-1] x [0..Ly-1] with:
      Lx = Mx + Bx - 1,  Ly = My + By - 1,  n_raw = 2 * Lx * Ly.
      - X-tiles placed at u in [0, Mx - 1], v in [-(By - 1), My + By - 2]
      - Z-tiles placed at u in [-(Bx - 1), Mx + Bx - 2], v in [0, My - 1]
    Truncated to edges inside [0..Lx-1] x [0..Ly-1].

    By the Tile Code theorem, every X-tile / Z-tile overlap lies completely inside
    [0..Lx-1] x [0..Ly-1], so H_X @ H_Z^T = 0 (mod 2) holds identically for ALL (f_terms, g_terms).
    """
    for i, j in list(f_terms) + list(g_terms):
        if not (0 <= i < Bx and 0 <= j < By):
            raise ValueError(f"Term {(i, j)} out of {Bx}x{By} box")

    Lx = Mx + Bx - 1
    Ly = My + By - 1

    # Edge indexing: horizontal edges (0, x, y), then vertical edges (1, x, y)
    edge_to_idx = {}
    coords: List[Tuple[int, int, int]] = []
    for orient in (0, 1):
        for y in range(Ly):
            for x in range(Lx):
                edge_to_idx[(orient, x, y)] = len(coords)
                coords.append((orient, x, y))
    n_raw = len(coords)

    # Z-tile relative offsets from (T2)
    z_h_terms = [(Bx - 1 - i, By - 1 - j) for (i, j) in g_terms]
    z_v_terms = [(Bx - 1 - i, By - 1 - j) for (i, j) in f_terms]

    hx_rows = []
    for v in range(-(By - 1), My + By - 1):
        for u in range(0, Mx):
            row = np.zeros(n_raw, dtype=np.uint8)
            for i, j in f_terms:
                ex, ey = u + i, v + j
                if 0 <= ex < Lx and 0 <= ey < Ly:
                    row[edge_to_idx[(0, ex, ey)]] ^= 1
            for i, j in g_terms:
                ex, ey = u + i, v + j
                if 0 <= ex < Lx and 0 <= ey < Ly:
                    row[edge_to_idx[(1, ex, ey)]] ^= 1
            if np.any(row):
                hx_rows.append(row)

    hz_rows = []
    for v in range(0, My):
        for u in range(-(Bx - 1), Mx + Bx - 1):
            row = np.zeros(n_raw, dtype=np.uint8)
            for i, j in z_h_terms:
                ex, ey = u + i, v + j
                if 0 <= ex < Lx and 0 <= ey < Ly:
                    row[edge_to_idx[(0, ex, ey)]] ^= 1
            for i, j in z_v_terms:
                ex, ey = u + i, v + j
                if 0 <= ex < Lx and 0 <= ey < Ly:
                    row[edge_to_idx[(1, ex, ey)]] ^= 1
            if np.any(row):
                hz_rows.append(row)

    hx = np.vstack(hx_rows) if hx_rows else np.zeros((0, n_raw), dtype=np.uint8)
    hz = np.vstack(hz_rows) if hz_rows else np.zeros((0, n_raw), dtype=np.uint8)

    if prune:
        # Step 4 of Steffan et al. (PRL 2025): remove qubits unsupported in X or unsupported in Z,
        # and remove any empty checks (iterated to fixed point).
        keep = np.ones(n_raw, dtype=bool)
        while True:
            cur_hx = hx[:, keep]
            cur_hz = hz[:, keep]
            # Drop empty rows
            hx = hx[cur_hx.sum(axis=1) > 0]
            hz = hz[cur_hz.sum(axis=1) > 0]
            cur_hx = hx[:, keep]
            cur_hz = hz[:, keep]

            supp_x = cur_hx.sum(axis=0) > 0
            supp_z = cur_hz.sum(axis=0) > 0
            valid = supp_x & supp_z

            if prune_single_qubit_checks:
                # Also disentangle single-qubit stabilizer checks (Liang et al. Step 4)
                w1_x = np.flatnonzero(cur_hx.sum(axis=1) == 1)
                w1_z = np.flatnonzero(cur_hz.sum(axis=1) == 1)
                if w1_x.size > 0:
                    q_drop = np.unique(np.where(cur_hx[w1_x])[1])
                    valid[q_drop] = False
                if w1_z.size > 0:
                    q_drop = np.unique(np.where(cur_hz[w1_z])[1])
                    valid[q_drop] = False

            if np.all(valid):
                break
            active_indices = np.flatnonzero(keep)
            keep[active_indices[~valid]] = False

        hx = hx[:, keep]
        hz = hz[:, keep]
        hx = hx[hx.sum(axis=1) > 0]
        hz = hz[hz.sum(axis=1) > 0]
        coords = [c for c, flag in zip(coords, keep) if flag]

    return CSSCode(
        hx=hx,
        hz=hz,
        name=name or f"Tile_{Bx}x{By}_{Mx}x{My}",
        qubit_coords=coords,
        meta={
            "type": "tile_code",
            "Bx": Bx,
            "By": By,
            "Mx": Mx,
            "My": My,
            "Lx": Lx,
            "Ly": Ly,
            "f_terms": [list(t) for t in f_terms],
            "g_terms": [list(t) for t in g_terms],
            "pruned": prune,
            "pruned_w1": prune_single_qubit_checks,
        },
    )
