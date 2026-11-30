"""Locality- and weight-preserving Lattice Grafting for planar open-boundary CSS codes.

Implements Liang, Eberhardt, Chen (PRX Quantum 2025, Sec. III.5):
  - Given a qubit q and Pauli type O in {X, Z} where q participates in r checks S_1, ..., S_r
    of type O, remove q from the code and replace [S_1, ..., S_r] by [S_1 S_2, ..., S_{r-1} S_r].
  - Strictly preserves CSS commutativity H_X H_Z^T = 0 (mod 2) by algebra.
  - Enforces strict user-specified constraints at EVERY single step:
      * max_check_weight <= w_max (default 6)
      * max_bounding_box <= (Bx_max, By_max) (exact 2D planar locality!)
      * exact k unchanged
      * no single-qubit stabilizers (optional)
      * exact distance d >= d_target (fast screening during search, followed by exact SAT/MILP certification!)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from src.css_code import CSSCode
from src.distance import (
    estimate_distance_fast,
    exact_distance_cryptominisat,
    _check_distance_le_cms,
    reduce_logicals_mod_stabilizers,
)
from scripts.stage3_search_planar_w6 import fast_distance_ub_cpp


def try_graft_step(
    code: CSSCode,
    qubit: int,
    pauli_type: str,
    max_weight: int = 6,
    max_bbox: Optional[Tuple[int, int]] = None,
    allow_r2: bool = False,
) -> Optional[CSSCode]:
    """Attempt to remove `qubit` by grafting checks of `pauli_type` ('X' or 'Z').

    Returns a new CSSCode with n-1 qubits if all structural constraints (k preserved,
    weight <= max_weight, bounding box <= max_bbox) hold, else None.
    Does NOT check distance (caller checks distance).
    """
    n = code.n
    H_sel = code.hx if pauli_type == "X" else code.hz
    H_oth = code.hz if pauli_type == "X" else code.hx

    inc = np.flatnonzero(H_sel[:, qubit])
    r = int(inc.size)
    if r == 0:
        return None
    if r > 1 and not allow_r2:
        return None
    if r > 2:
        return None

    keep_cols = np.ones(n, dtype=bool)
    keep_cols[qubit] = False

    # Build new H_sel without qubit
    keep_rows = np.ones(H_sel.shape[0], dtype=bool)
    keep_rows[inc] = False
    new_sel_rows = [H_sel[i, keep_cols] for i in np.flatnonzero(keep_rows)]
    if r == 2:
        merged = (H_sel[inc[0]] ^ H_sel[inc[1]])[keep_cols]
        if int(merged.sum()) > max_weight:
            return None
        if np.any(merged):
            new_sel_rows.append(merged)

    new_sel = np.vstack(new_sel_rows) if new_sel_rows else np.zeros((0, n - 1), dtype=np.uint8)
    new_oth = H_oth[:, keep_cols]
    # Drop empty rows
    new_sel = new_sel[new_sel.sum(axis=1) > 0]
    new_oth = new_oth[new_oth.sum(axis=1) > 0]

    # Check weight constraint
    if (new_sel.shape[0] and int(new_sel.sum(axis=1).max()) > max_weight) or (
        new_oth.shape[0] and int(new_oth.sum(axis=1).max()) > max_weight
    ):
        return None

    new_coords = (
        [c for idx, c in enumerate(code.qubit_coords) if idx != qubit]
        if code.qubit_coords is not None
        else None
    )

    hx_new, hz_new = (new_sel, new_oth) if pauli_type == "X" else (new_oth, new_sel)
    try:
        cand = CSSCode(
            hx=hx_new,
            hz=hz_new,
            name=f"{code.name}_g",
            qubit_coords=new_coords,
            meta=dict(code.meta) if code.meta else {},
        )
    except ValueError:
        return None

    if cand.k != code.k:
        return None

    # Disallow isolated qubits (must be touched by >=1 X and >=1 Z check)
    if np.any(cand.hx.sum(axis=0) == 0) or np.any(cand.hz.sum(axis=0) == 0):
        return None

    # Disallow single-qubit stabilizers (which trivially disentangle qubits)
    if np.any(cand.hx.sum(axis=1) <= 1) or np.any(cand.hz.sum(axis=1) <= 1):
        return None

    if max_bbox is not None and cand.qubit_coords is not None:
        bx, by = cand.max_bounding_box()
        if bx > max_bbox[0] or by > max_bbox[1]:
            return None

    return cand


def _check_distance_ge_exact(code: CSSCode, d_target: int, threads: int = 4) -> bool:
    """Exact CryptoMiniSat5 proof that BOTH d_X >= d_target and d_Z >= d_target."""
    lx, lz = code.logical_operators()
    lz_red = reduce_logicals_mod_stabilizers(lz, code.hz, trials=10)
    sat_x, _ = _check_distance_le_cms(code.hz, lz_red, d_target - 1, threads=threads)
    if sat_x:
        return False
    lx_red = reduce_logicals_mod_stabilizers(lx, code.hx, trials=10)
    sat_z, _ = _check_distance_le_cms(code.hx, lx_red, d_target - 1, threads=threads)
    return not sat_z


def graft_code_randomized(
    code: CSSCode,
    d_target: int,
    max_weight: int = 6,
    max_bbox: Optional[Tuple[int, int]] = None,
    allow_r2: bool = False,
    fast_trials: int = 40,
    seed: int = 0,
    exact_check_every_step: bool = False,
    threads: int = 4,
) -> CSSCode:
    """One randomized greedy pass of lattice grafting preserving (k, d >= d_target, w <= max_weight, bbox).

    By default uses fast QDistRnd screening per step and exact CryptoMiniSat5 verification on every
    candidate move when `exact_check_every_step=True` (or rolls back at the end if exact distance dropped).
    """
    rng = np.random.default_rng(seed)
    cur = code
    history = [cur]

    while True:
        # Collect all candidate (qubit, pauli_type) with r=1 (and optionally r=2)
        moves: List[Tuple[int, int, str]] = []
        deg_x = cur.hx.sum(axis=0)
        deg_z = cur.hz.sum(axis=0)
        for q in range(cur.n):
            if deg_x[q] == 1:
                moves.append((1, q, "X"))
            elif allow_r2 and deg_x[q] == 2:
                moves.append((2, q, "X"))
            if deg_z[q] == 1:
                moves.append((1, q, "Z"))
            elif allow_r2 and deg_z[q] == 2:
                moves.append((2, q, "Z"))

        if not moves:
            break

        # Prioritize r=1 moves first (randomized order within each r)
        r1_moves = [m for m in moves if m[0] == 1]
        r2_moves = [m for m in moves if m[0] == 2]
        rng.shuffle(r1_moves)
        rng.shuffle(r2_moves)
        ordered = r1_moves + r2_moves

        accepted = False
        for _, q, ptype in ordered:
            cand = try_graft_step(
                cur, q, ptype, max_weight=max_weight, max_bbox=max_bbox, allow_r2=allow_r2
            )
            if cand is None:
                continue
            # Fast C++ upper-bound screen: if fast heuristic already finds logical < d_target, reject immediately!
            d_ub, _, _ = fast_distance_ub_cpp(cand, trials=fast_trials, seed=int(rng.integers(1 << 30)))
            if d_ub < d_target:
                continue
            if exact_check_every_step:
                if not _check_distance_ge_exact(cand, d_target, threads=threads):
                    continue
            cur = cand
            history.append(cur)
            accepted = True
            break

        if not accepted:
            break

    if not exact_check_every_step:
        # Binary-search / roll back to deepest history state that passes EXACT d >= d_target!
        lo, hi = 0, len(history) - 1
        best_idx = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if mid == 0:
                lo = 1
                continue
            if _check_distance_ge_exact(history[mid], d_target, threads=threads):
                best_idx = mid
                lo = mid + 1
            else:
                hi = mid - 1
        cur = history[best_idx]

    return cur
