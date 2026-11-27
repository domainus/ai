"""GF(2) linear algebra engine: Structured Gaussian Elimination & bit-packed solver."""

from __future__ import annotations

from typing import Iterator


def prune_singletons(masks: list[int]) -> list[int]:
    """Iteratively prune rows containing singleton (weight-1) columns.

    Returns the indices (into `masks`) of surviving rows in ascending order.
    Rows with mask == 0 are preserved since they represent immediate dependencies.
    """
    active = list(range(len(masks)))
    while active:
        seen_once = 0
        seen_twice = 0
        for idx in active:
            m = masks[idx]
            seen_twice |= seen_once & m
            seen_once ^= m
        singletons = seen_once & ~seen_twice
        if singletons == 0:
            break
        active = [idx for idx in active if (masks[idx] & singletons) == 0]
    return active


def _extract_indices(comb: int, active: list[int]) -> list[int]:
    out: list[int] = []
    c = comb
    while c:
        lsb = c & -c
        out.append(active[lsb.bit_length() - 1])
        c ^= lsb
    return out


def solve_gf2_nullspace(masks: list[int], use_sge: bool = True) -> Iterator[list[int]]:
    """Stream nullspace dependency lists (original indices into `masks`) over GF(2).

    Each yielded list `dep` satisfies XOR(masks[i] for i in dep) == 0.
    """
    if not masks:
        return

    active = prune_singletons(masks) if use_sge else list(range(len(masks)))
    if not active:
        return

    # Process sparser rows first to minimize fill-in in pivot rows.
    active.sort(key=lambda idx: masks[idx].bit_count())

    pivots: dict[int, tuple[int, int]] = {}
    for k, orig_idx in enumerate(active):
        row = masks[orig_idx]
        comb = 1 << k
        while row:
            pb = row.bit_length() - 1
            piv = pivots.get(pb)
            if piv is None:
                pivots[pb] = (row, comb)
                break
            row ^= piv[0]
            comb ^= piv[1]
        else:
            yield _extract_indices(comb, active)
