"""Generic k-variable Coppersmith shift-polytope LP prover, Schur Gram search & root extractors."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Any, Callable, Iterable

import mpmath
import numpy as np
import scipy.optimize as opt
from scipy.sparse import csc_matrix
import sympy

from research.factoring.coppersmith import find_small_integer_roots
from research.factoring.native_lll import bkz_gmp_c, lll_gmp_c
from research.factoring.native_resultant import NATIVE_RESULTANT_AVAILABLE, resultant_y_c

_MERSENNE_61 = (1 << 61) - 1


@dataclass(frozen=True)
class ShiftCandidate:
    """Candidate shift polynomial anchored at a leading monomial."""

    lead: tuple[int, ...]
    support: tuple[tuple[int, ...], ...]
    fixed_cost: float
    delta_coeff: float
    meta: Any = None


def int_pow_frac(base: int, exp: float) -> int:
    """Compute overflow-safe integer approximation ceil(base ** exp)."""
    if exp <= 0.0:
        return 1
    log2_val = exp * math.log2(max(2, int(base)))
    i_exp = int(log2_val)
    frac = log2_val - i_exp
    top = int(math.ceil((2.0 ** frac) * (1 << 40)))
    if i_exp >= 40:
        return max(2, top << (i_exp - 40))
    return max(2, (top + (1 << (40 - i_exp)) - 1) >> (40 - i_exp))


def poly_mul_mv(
    p1: dict[tuple[int, ...], int],
    p2: dict[tuple[int, ...], int],
) -> dict[tuple[int, ...], int]:
    """Multiply two sparse k-variable integer polynomials."""
    out: dict[tuple[int, ...], int] = {}
    for k1, c1 in p1.items():
        if c1 == 0:
            continue
        for k2, c2 in p2.items():
            if c2 == 0:
                continue
            key = tuple(a + b for a, b in zip(k1, k2))
            out[key] = out.get(key, 0) + c1 * c2
    return {k: v for k, v in out.items() if v != 0}


def poly_pow_mv(
    poly: dict[tuple[int, ...], int],
    exp: int,
    n_vars: int | None = None,
) -> dict[tuple[int, ...], int]:
    """Raise a sparse k-variable integer polynomial to integer power `exp >= 0`."""
    if n_vars is None:
        first = next(iter(poly), ())
        n_vars = len(first)
    zero_key = (0,) * n_vars
    res: dict[tuple[int, ...], int] = {zero_key: 1}
    base = {k: v for k, v in poly.items() if v != 0}
    e = int(exp)
    while e > 0:
        if e & 1:
            res = poly_mul_mv(res, base)
        e >>= 1
        if e > 0:
            base = poly_mul_mv(base, base)
    return res


def unimodular_tril_prereduce(basis: list[list[int]]) -> list[list[int]]:
    """Exact unimodular size-reduction for lower-triangular integer bases."""
    dim = len(basis)
    mat = [row[:] for row in basis]
    for i in range(1, dim):
        ri = mat[i]
        for j in range(i - 1, -1, -1):
            diag = mat[j][j]
            if diag == 0:
                continue
            val = ri[j]
            if val == 0:
                continue
            d_abs = abs(diag)
            q_abs = (2 * abs(val) + d_abs) // (2 * d_abs)
            if q_abs == 0:
                continue
            q = q_abs if (val > 0) == (diag > 0) else -q_abs
            rj = mat[j]
            for col in range(j + 1):
                if rj[col]:
                    ri[col] -= q * rj[col]
    return mat


def prepare_and_reduce_basis(
    basis: list[list[int]],
    delta: float = 0.99,
    use_bkz: bool = False,
    beta: int = 12,
    prec_bits: int | None = None,
) -> dict[str, Any]:
    """Unimodularly pre-reduce, norm-sort ascending, and reduce via C99+GMP LLL/BKZ."""
    t0 = time.perf_counter()
    pre = unimodular_tril_prereduce(basis)
    pre_ms = (time.perf_counter() - t0) * 1000.0
    sorted_rows = sorted(pre, key=lambda r: max((abs(v).bit_length() for v in r if v), default=0))
    t1 = time.perf_counter()
    if use_bkz:
        red = bkz_gmp_c(sorted_rows, beta=beta, delta=delta, prec_bits=prec_bits)
    else:
        red = lll_gmp_c(sorted_rows, delta=delta, prec_bits=prec_bits)
    lll_ms = (time.perf_counter() - t1) * 1000.0
    return {
        "reduced": red,
        "prereduce_ms": pre_ms,
        "lll_ms": lll_ms,
    }


def verify_polytope_closure(
    active_shifts: Iterable[ShiftCandidate],
    active_nodes: set[tuple[int, ...]],
) -> bool:
    """Verify every dependency monomial in every selected shift belongs to `active_nodes`."""
    for shift in active_shifts:
        if shift.lead not in active_nodes:
            return False
        for dep in shift.support:
            if dep not in active_nodes:
                return False
    return True


def _normalize_shifts(
    nodes: list[tuple[int, ...]],
    shifts: list[ShiftCandidate],
) -> tuple[bool, list[ShiftCandidate]]:
    """Check whether there is at most one shift per node (enables compact LP)."""
    seen: set[tuple[int, ...]] = set()
    one_to_one = True
    by_lead: dict[tuple[int, ...], ShiftCandidate] = {}
    for s in shifts:
        if s.lead in seen:
            one_to_one = False
        seen.add(s.lead)
        by_lead[s.lead] = s
    if one_to_one and len(by_lead) == len(nodes):
        return True, [by_lead[v] for v in nodes]
    return False, shifts


class _CompiledMVLP:
    """Pre-built sparse HiGHS LP representation parameterized only by `delta`."""

    def __init__(self, nodes: list[tuple[int, ...]], shifts: list[ShiftCandidate], log_w: float) -> None:
        self.nodes = list(nodes)
        self.shifts = list(shifts)
        self.log_w = float(log_w)
        self.node_idx = {v: i for i, v in enumerate(self.nodes)}
        self.n_nodes = len(self.nodes)
        self.compact, ordered = _normalize_shifts(self.nodes, self.shifts)

        if self.compact:
            self.ordered_shifts = ordered
            self.n_vars = self.n_nodes
            self.ub_rows: list[int] = []
            self.ub_cols: list[int] = []
            self.ub_vals: list[float] = []
            self.b_ub: list[float] = []
            row = 0
            for i in range(self.n_nodes):
                self.ub_rows.append(row)
                self.ub_cols.append(i)
                self.ub_vals.append(-1.0)
            self.b_ub.append(-1.0)
            row += 1
            for i, sh in enumerate(self.ordered_shifts):
                for dep in sh.support:
                    if dep == sh.lead:
                        continue
                    if dep in self.node_idx:
                        self.ub_rows.append(row)
                        self.ub_cols.append(i)
                        self.ub_vals.append(1.0)
                        self.ub_rows.append(row)
                        self.ub_cols.append(self.node_idx[dep])
                        self.ub_vals.append(-1.0)
                        self.b_ub.append(0.0)
                        row += 1
                    else:
                        self.ub_rows.append(row)
                        self.ub_cols.append(i)
                        self.ub_vals.append(1.0)
                        self.b_ub.append(0.0)
                        row += 1
            self.A_ub = csc_matrix((self.ub_vals, (self.ub_rows, self.ub_cols)), shape=(row, self.n_vars))
            self.b_ub_arr = np.array(self.b_ub, dtype=float)
            self.A_eq = None
            self.b_eq_arr = None
            self.bounds: Any = (0.0, 1.0)
            self.delta_coeffs = np.array([s.delta_coeff for s in self.ordered_shifts], dtype=float)
            self.fixed_costs = np.array([s.fixed_cost - self.log_w for s in self.ordered_shifts], dtype=float)
        else:
            # Variables: u_0..u_{n_nodes-1}, followed by w_0..w_{n_shifts-1}
            n_shifts = len(self.shifts)
            self.n_vars = self.n_nodes + n_shifts
            ub_rows, ub_cols, ub_vals, b_ub = [], [], [], []
            row = 0
            for i in range(self.n_nodes):
                ub_rows.append(row)
                ub_cols.append(i)
                ub_vals.append(-1.0)
            b_ub.append(-1.0)
            row += 1

            # Equality: sum_{lead(s)=v} w_s - u_v == 0
            eq_rows, eq_cols, eq_vals = [], [], []
            for i in range(self.n_nodes):
                eq_rows.append(i)
                eq_cols.append(i)
                eq_vals.append(-1.0)
            upper_bounds = [1.0] * self.n_vars
            # Group shifts by (lead, dep) for TIGHT aggregated support constraints:
            #   sum_{lead(s)=v, dep in supp(s)} w_s <= u_{dep}
            agg_pairs: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = {}
            for s_idx, sh in enumerate(self.shifts):
                if sh.lead not in self.node_idx:
                    upper_bounds[self.n_nodes + s_idx] = 0.0
                    continue
                v_idx = self.node_idx[sh.lead]
                eq_rows.append(v_idx)
                eq_cols.append(self.n_nodes + s_idx)
                eq_vals.append(1.0)
                missing_dep = False
                for dep in sh.support:
                    if dep == sh.lead:
                        continue
                    if dep not in self.node_idx:
                        missing_dep = True
                        break
                    agg_pairs.setdefault((sh.lead, dep), []).append(s_idx)
                if missing_dep:
                    upper_bounds[self.n_nodes + s_idx] = 0.0

            for (_, dep), s_indices in agg_pairs.items():
                dep_idx = self.node_idx[dep]
                for s_idx in s_indices:
                    ub_rows.append(row)
                    ub_cols.append(self.n_nodes + s_idx)
                    ub_vals.append(1.0)
                ub_rows.append(row)
                ub_cols.append(dep_idx)
                ub_vals.append(-1.0)
                b_ub.append(0.0)
                row += 1

            self.A_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(row, self.n_vars))
            self.b_ub_arr = np.array(b_ub, dtype=float)
            self.A_eq = csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(self.n_nodes, self.n_vars))
            self.b_eq_arr = np.zeros(self.n_nodes, dtype=float)
            self.bounds = [(0.0, ub) for ub in upper_bounds]
            self.delta_coeffs = np.concatenate(
                [np.zeros(self.n_nodes), np.array([s.delta_coeff for s in self.shifts], dtype=float)]
            )
            self.fixed_costs = np.concatenate(
                [np.zeros(self.n_nodes), np.array([s.fixed_cost - self.log_w for s in self.shifts], dtype=float)]
            )

    def solve(self, delta: float) -> dict[str, Any]:
        c = self.delta_coeffs * float(delta) + self.fixed_costs
        res = opt.linprog(
            c,
            A_ub=self.A_ub,
            b_ub=self.b_ub_arr,
            A_eq=self.A_eq,
            b_eq=self.b_eq_arr,
            bounds=self.bounds,
            method="highs",
        )
        if not res.success or res.x is None:
            return {"feasible": False, "dim": 0, "active_nodes": [], "active_shifts": [], "discrete_slack": -1.0}

        x = res.x
        u_vals = x[: self.n_nodes]
        max_u = float(np.max(u_vals)) if self.n_nodes else 0.0
        thresh = max(1e-7, 1e-4 * max_u)
        active_indices = [i for i in range(self.n_nodes) if u_vals[i] > thresh]
        active_nodes = [self.nodes[i] for i in active_indices]
        active_set = set(active_nodes)

        if self.compact:
            active_shifts = [self.ordered_shifts[i] for i in active_indices]
        else:
            w_vals = x[self.n_nodes :]
            best_for_node: dict[tuple[int, ...], tuple[float, float, ShiftCandidate]] = {}
            for s_idx, sh in enumerate(self.shifts):
                if sh.lead in active_set and all(dep in active_set for dep in sh.support):
                    cost_s = sh.delta_coeff * float(delta) + sh.fixed_cost
                    key = (float(w_vals[s_idx]), -cost_s)
                    prev = best_for_node.get(sh.lead)
                    if prev is None or key > (prev[0], prev[1]):
                        best_for_node[sh.lead] = (key[0], key[1], sh)
            active_shifts = [best_for_node[v][2] for v in active_nodes if v in best_for_node]

        closed = len(active_shifts) == len(active_nodes) and verify_polytope_closure(active_shifts, active_set)
        if active_shifts:
            mean_diag = sum(s.delta_coeff * float(delta) + s.fixed_cost for s in active_shifts) / len(active_shifts)
            discrete_slack = self.log_w - mean_diag
        else:
            discrete_slack = -1.0

        lp_feasible = bool(res.fun < -1e-9)
        discrete_feasible = bool(lp_feasible and closed and discrete_slack > 1e-9 and len(active_shifts) > 0)
        return {
            "feasible": lp_feasible and discrete_feasible,
            "lp_fun": float(res.fun),
            "discrete_slack": float(discrete_slack),
            "closed": closed,
            "dim": len(active_shifts),
            "active_nodes": active_nodes,
            "active_shifts": active_shifts,
        }


def solve_mv_polytope_lp(
    nodes: list[tuple[int, ...]],
    shifts: list[ShiftCandidate],
    delta: float,
    log_w: float,
) -> dict[str, Any]:
    """Solve the tight aggregated multi-modulus shift-polytope LP at fixed `delta`."""
    return _CompiledMVLP(nodes, shifts, log_w).solve(delta)


def solve_mv_polytope_lp_unaggregated_naive(
    nodes: list[tuple[int, ...]],
    shifts: list[ShiftCandidate],
    delta: float,
    log_w: float,
) -> dict[str, Any]:
    """Reference buggy per-shift LP (`w_s <= u_{dep}`) kept ONLY for tightness audits.

    Because each candidate shift `s` with `lead(s) = v` constrains `w_s <= u_{dep}`
    independently instead of aggregating `sum_{lead=v, dep in supp(s)} w_s <= u_{dep}`,
    the solver splits `u_v` evenly across multiple shifts using distinct support monomials.
    """
    node_idx = {v: i for i, v in enumerate(nodes)}
    n_nodes = len(nodes)
    n_shifts = len(shifts)
    n_vars = n_nodes + n_shifts
    ub_rows, ub_cols, ub_vals, b_ub = [], [], [], []
    row = 0
    for i in range(n_nodes):
        ub_rows.append(row)
        ub_cols.append(i)
        ub_vals.append(-1.0)
    b_ub.append(-1.0)
    row += 1

    eq_rows, eq_cols, eq_vals = [], [], []
    for i in range(n_nodes):
        eq_rows.append(i)
        eq_cols.append(i)
        eq_vals.append(-1.0)
    upper_bounds = [1.0] * n_vars

    for s_idx, sh in enumerate(shifts):
        if sh.lead not in node_idx:
            upper_bounds[n_nodes + s_idx] = 0.0
            continue
        eq_rows.append(node_idx[sh.lead])
        eq_cols.append(n_nodes + s_idx)
        eq_vals.append(1.0)
        missing = False
        for dep in sh.support:
            if dep == sh.lead:
                continue
            if dep not in node_idx:
                missing = True
                break
            ub_rows.append(row)
            ub_cols.append(n_nodes + s_idx)
            ub_vals.append(1.0)
            ub_rows.append(row)
            ub_cols.append(node_idx[dep])
            ub_vals.append(-1.0)
            b_ub.append(0.0)
            row += 1
        if missing:
            upper_bounds[n_nodes + s_idx] = 0.0

    A_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(row, n_vars))
    A_eq = csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(n_nodes, n_vars))
    c = np.concatenate([
        np.zeros(n_nodes),
        np.array([s.delta_coeff * float(delta) + s.fixed_cost - float(log_w) for s in shifts], dtype=float),
    ])
    res = opt.linprog(
        c,
        A_ub=A_ub,
        b_ub=np.array(b_ub, dtype=float),
        A_eq=A_eq,
        b_eq=np.zeros(n_nodes, dtype=float),
        bounds=[(0.0, ub) for ub in upper_bounds],
        method="highs",
    )
    if not res.success or res.x is None:
        return {"feasible": False, "lp_fun": 0.0, "has_fractional_split": False}
    w_vals = res.x[n_nodes:]
    u_vals = res.x[:n_nodes]
    active_per_node: dict[int, int] = {}
    for s_idx, sh in enumerate(shifts):
        if w_vals[s_idx] > 1e-6 and sh.lead in node_idx:
            vi = node_idx[sh.lead]
            active_per_node[vi] = active_per_node.get(vi, 0) + 1
    has_split = any(cnt > 1 and u_vals[vi] > 1e-6 for vi, cnt in active_per_node.items())
    return {
        "feasible": bool(res.fun < -1e-9),
        "lp_fun": float(res.fun),
        "has_fractional_split": has_split,
        "split_node_count": sum(1 for cnt in active_per_node.values() if cnt > 1),
    }


def find_max_delta_mv_lp(
    nodes: list[tuple[int, ...]],
    shifts: list[ShiftCandidate],
    log_w: float,
    lo: float = 0.0,
    hi: float = 0.85,
    iters: int = 28,
) -> dict[str, Any]:
    """Binary-search maximum feasible `delta` for a multivariate Coppersmith shift pool."""
    compiled = _CompiledMVLP(nodes, shifts, log_w)
    cur_lo = float(lo)
    cur_hi = float(hi)
    for _ in range(iters):
        mid = 0.5 * (cur_lo + cur_hi)
        if compiled.solve(mid)["feasible"]:
            cur_lo = mid
        else:
            cur_hi = mid

    probe = max(0.0, cur_lo - 1e-4)
    sol = compiled.solve(probe)
    while not sol["feasible"] and probe > 1e-4:
        probe = max(0.0, probe - 5e-4)
        sol = compiled.solve(probe)

    return {
        "delta_max": float(cur_lo),
        "probe_delta": float(probe),
        "dim": int(sol["dim"]),
        "discrete_slack": float(sol["discrete_slack"]),
        "closed": bool(sol.get("closed", False)),
        "active_nodes": sol["active_nodes"],
        "active_shifts": sol["active_shifts"],
    }


def evaluate_subset_gram_slack(
    rows: list[list[int]],
    indices: list[int],
    target_log2_w: float,
    n_bits: int,
) -> dict[str, Any]:
    """Compute exact arbitrary-precision Gram-Schmidt log2 volume and slack for any row subset."""
    if not indices:
        return {"n_rows": 0, "n_cols": 0, "asym_slack": -1e9, "finite_slack": -1e9, "log2_vol": 0.0}
    sub_rows = [rows[i] for i in indices]
    active_cols = sorted({c for r in sub_rows for c, v in enumerate(r) if v != 0})
    r_cnt = len(sub_rows)
    max_span = max(
        (
            max((abs(v).bit_length() for v in r if v), default=0)
            - min((abs(v).bit_length() for v in r if v), default=0)
        )
        for r in sub_rows
    )
    prec = max(2048, 2 * max_span + 32 * r_cnt + 512)
    tol_exp = -(prec - 128)
    with mpmath.workprec(prec):
        zero = mpmath.mpf(0)
        n_c = len(active_cols)
        vecs = [[mpmath.mpf(r[c]) for c in active_cols] for r in sub_rows]
        G = [[zero] * r_cnt for _ in range(r_cnt)]
        for i in range(r_cnt):
            for j in range(i, r_cnt):
                val = mpmath.fdot(vecs[i], vecs[j])
                G[i][j] = val
                G[j][i] = val
        D = [zero] * r_cnt
        L = [[zero] * r_cnt for _ in range(r_cnt)]
        l2_vol = 0.0
        for a in range(r_cnt):
            s_diag = G[a][a]
            for c in range(a):
                s_diag -= (L[a][c] ** 2) * D[c]
            if s_diag <= zero or float(mpmath.log(s_diag / max(G[a][a], mpmath.mpf(1)), 2)) < tol_exp:
                return {
                    "n_rows": r_cnt,
                    "n_cols": n_c,
                    "asym_slack": -1e9,
                    "finite_slack": -1e9,
                    "log2_vol": float("inf"),
                }
            D[a] = s_diag
            L[a][a] = mpmath.mpf(1)
            l2_vol += 0.5 * float(mpmath.log(s_diag, 2))
            for b in range(a + 1, r_cnt):
                s_off = G[b][a]
                for c in range(a):
                    s_off -= L[b][c] * L[a][c] * D[c]
                L[b][a] = s_off / s_diag
    asym_slack = (float(target_log2_w) - (l2_vol / r_cnt)) / max(1, n_bits)
    hermite_pen = (0.032 * r_cnt + 0.5 * math.log2(max(r_cnt, 2))) / max(1, n_bits)
    return {
        "n_rows": r_cnt,
        "n_cols": len(active_cols),
        "is_square": r_cnt == len(active_cols),
        "asym_slack": float(asym_slack),
        "finite_slack": float(asym_slack - hermite_pen),
        "log2_vol": float(l2_vol),
    }


def mv_schur_gram_search(
    rows: list[list[int]],
    core_indices: list[int],
    cand_indices: list[int],
    target_log2_w: float,
    n_bits: int,
    n_steps: int = 160,
    seed: int = 42,
    init_cand_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Optimize arbitrary (possibly non-triangular) shift subset over a core using exact LDL^T Gram volume."""
    n_core = len(core_indices)
    n_cand = len(cand_indices)
    max_span = max(
        (
            max((abs(v).bit_length() for v in r if v), default=0)
            - min((abs(v).bit_length() for v in r if v), default=0)
        )
        for r in rows
    )
    prec = max(2048, 2 * max_span + 32 * len(rows) + 512)
    tol_exp = -(prec - 128)

    with mpmath.workprec(prec):
        zero = mpmath.mpf(0)
        ortho_core: list[list[Any]] = []
        ns_core: list[Any] = []
        l2_vol_core = 0.0
        for ci in core_indices:
            v = [mpmath.mpf(val) for val in rows[ci]]
            for j in range(len(ortho_core)):
                mu = mpmath.fdot(v, ortho_core[j]) / ns_core[j]
                if mu != zero:
                    oj = ortho_core[j]
                    v = [vc - mu * oc for vc, oc in zip(v, oj)]
            ns = mpmath.fdot(v, v)
            ortho_core.append(v)
            ns_core.append(ns)
            l2_vol_core += 0.5 * float(mpmath.log(ns, 2))

        cand_perp: list[list[Any]] = []
        for yi in cand_indices:
            v = [mpmath.mpf(val) for val in rows[yi]]
            for j in range(n_core):
                mu = mpmath.fdot(v, ortho_core[j]) / ns_core[j]
                if mu != zero:
                    oj = ortho_core[j]
                    v = [vc - mu * oc for vc, oc in zip(v, oj)]
            cand_perp.append(v)

        G_cand = [[zero] * n_cand for _ in range(n_cand)]
        for i in range(n_cand):
            for j in range(i, n_cand):
                val = mpmath.fdot(cand_perp[i], cand_perp[j])
                G_cand[i][j] = val
                G_cand[j][i] = val

        def _score_sub(sub: list[int]) -> tuple[float, float, float]:
            k_c = len(sub)
            r_cnt = n_core + k_c
            if r_cnt == 0:
                return -1e9, -1e9, float("inf")
            l2_c = 0.0
            if k_c > 0:
                D = [zero] * k_c
                L = [[zero] * k_c for _ in range(k_c)]
                for a in range(k_c):
                    ia = sub[a]
                    s_diag = G_cand[ia][ia]
                    for c in range(a):
                        s_diag -= (L[a][c] ** 2) * D[c]
                    if s_diag <= zero or float(mpmath.log(s_diag / max(G_cand[ia][ia], mpmath.mpf(1)), 2)) < tol_exp:
                        return -1e9, -1e9, float("inf")
                    D[a] = s_diag
                    L[a][a] = mpmath.mpf(1)
                    l2_c += 0.5 * float(mpmath.log(s_diag, 2))
                    for b in range(a + 1, k_c):
                        ib = sub[b]
                        s_off = G_cand[ib][ia]
                        for c in range(a):
                            s_off -= L[b][c] * L[a][c] * D[c]
                        L[b][a] = s_off / s_diag
            l2_vol = l2_vol_core + l2_c
            asym_norm = (float(target_log2_w) - (l2_vol / r_cnt)) / max(1, n_bits)
            hermite_pen = (0.032 * r_cnt + 0.5 * math.log2(max(r_cnt, 2))) / max(1, n_bits)
            return asym_norm - hermite_pen, asym_norm, l2_vol

        cur_sub: list[int] = []
        cur_score, _, _ = _score_sub(cur_sub)
        rem = list(range(n_cand))
        while rem:
            best_next = None
            best_sc = cur_score
            for yi in rem:
                sc, _, _ = _score_sub(cur_sub + [yi])
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_next = yi
            if best_next is None:
                break
            cur_sub.append(best_next)
            rem.remove(best_next)
            cur_score = best_sc

        if init_cand_indices is not None:
            cand_pos_map = {idx: pos for pos, idx in enumerate(cand_indices)}
            init_pos_list = sorted(cand_pos_map[idx] for idx in init_cand_indices if idx in cand_pos_map)
            init_score, _, _ = _score_sub(init_pos_list)
            if init_score > cur_score:
                cur_sub = init_pos_list
                cur_score = init_score

        rng = random.Random(seed)
        best_sub = list(cur_sub)
        best_score = cur_score
        cur_set = set(cur_sub)
        all_pos = list(range(n_cand))

        for step in range(n_steps):
            if not all_pos:
                break
            cand_set = set(cur_set)
            if rng.random() < 0.75:
                pick = rng.choice(all_pos)
                if pick in cand_set:
                    cand_set.remove(pick)
                else:
                    cand_set.add(pick)
            else:
                in_s = list(cand_set)
                out_s = [p for p in all_pos if p not in cand_set]
                if in_s and out_s:
                    cand_set.remove(rng.choice(in_s))
                    cand_set.add(rng.choice(out_s))
            cand_list = sorted(cand_set)
            sc, _, _ = _score_sub(cand_list)
            temp = 0.008 * max(0.02, 1.0 - step / max(1, n_steps))
            if sc > cur_score or (sc > -1e6 and rng.random() < math.exp((sc - cur_score) / temp)):
                cur_set = cand_set
                cur_score = sc
                if sc > best_score + 1e-7:
                    best_score = sc
                    best_sub = cand_list

        best_finite, best_asym, best_vol = _score_sub(best_sub)

    chosen_pool = core_indices + [cand_indices[p] for p in best_sub]
    active_cols = {c for r_idx in chosen_pool for c, v in enumerate(rows[r_idx]) if v != 0}
    return {
        "n_rows": len(chosen_pool),
        "n_cols": len(active_cols),
        "is_square": len(chosen_pool) == len(active_cols),
        "gram_finite_slack": float(best_finite),
        "gram_asym_slack": float(best_asym),
        "gram_log2_vol": float(best_vol),
        "kept_cand_indices": [cand_indices[p] for p in best_sub],
    }


def _poly_gcd_mod_p(a: list[int], b: list[int], prime: int) -> list[int]:
    """Univariate Euclidean GCD in GF(prime)[t] for ascending coeff lists."""
    def trim(p: list[int]) -> list[int]:
        out = [c % prime for c in p]
        while out and out[-1] == 0:
            out.pop()
        return out

    pa = trim(a)
    pb = trim(b)
    while pb:
        inv_lead = pow(pb[-1], -1, prime)
        deg_b = len(pb) - 1
        while len(pa) >= len(pb) and pa:
            factor = (pa[-1] * inv_lead) % prime
            shift = len(pa) - 1 - deg_b
            for k in range(deg_b + 1):
                pa[k + shift] = (pa[k + shift] - factor * pb[k]) % prime
            pa = trim(pa)
        pa, pb = pb, pa
    return pa


def is_poly_pair_independent_mod_p(
    p1: dict[tuple[int, ...], int],
    p2: dict[tuple[int, ...], int],
    var_count: int = 2,
    prime: int = _MERSENNE_61,
) -> bool:
    """Fast modular algebraic-independence filter (trivial univariate slice GCD check mod P)."""
    if not p1 or not p2:
        return False
    rng = random.Random(17)
    if var_count == 2:
        max_b = max((b for (_, b) in p1), default=0)
        max_b2 = max((b for (_, b) in p2), default=0)
        if max_b == 0 and max_b2 == 0:
            return False
        for _ in range(3):
            x0 = rng.randrange(2, prime - 1)
            f1 = [0] * (max_b + 1)
            for (a, b), c in p1.items():
                f1[b] = (f1[b] + c * pow(x0, a, prime)) % prime
            f2 = [0] * (max_b2 + 1)
            for (a, b), c in p2.items():
                f2[b] = (f2[b] + c * pow(x0, a, prime)) % prime
            g = _poly_gcd_mod_p(f1, f2, prime)
            if len(g) <= 1:
                return True
        return False

    # var_count == 3: evaluate at random (x0, y0) and check GCD degree in last variable z
    max_c1 = max((c for (_, _, c) in p1), default=0)
    max_c2 = max((c for (_, _, c) in p2), default=0)
    if max_c1 == 0 and max_c2 == 0:
        return False
    for _ in range(3):
        x0 = rng.randrange(2, prime - 1)
        y0 = rng.randrange(2, prime - 1)
        f1 = [0] * (max_c1 + 1)
        for (a, b, c), val in p1.items():
            f1[c] = (f1[c] + val * pow(x0, a, prime) * pow(y0, b, prime)) % prime
        f2 = [0] * (max_c2 + 1)
        for (a, b, c), val in p2.items():
            f2[c] = (f2[c] + val * pow(x0, a, prime) * pow(y0, b, prime)) % prime
        g = _poly_gcd_mod_p(f1, f2, prime)
        if len(g) <= 1:
            return True
    return False


def _resultant_bivar(p1: dict[tuple[int, int], int], p2: dict[tuple[int, int], int]) -> list[int]:
    """Compute univariate integer resultant eliminating the second variable."""
    if NATIVE_RESULTANT_AVAILABLE:
        return resultant_y_c(p1, p2)
    x_sym, y_sym = sympy.symbols("x y")
    e1 = sum(int(c) * (x_sym ** a) * (y_sym ** b) for (a, b), c in p1.items() if c)
    e2 = sum(int(c) * (x_sym ** a) * (y_sym ** b) for (a, b), c in p2.items() if c)
    res_expr = sympy.resultant(e1, e2, y_sym)
    poly_x = sympy.Poly(res_expr, x_sym, domain="ZZ")
    return [int(c) for c in reversed(poly_x.all_coeffs())]


def extract_bivar_root_c99(
    red_basis: list[list[int]],
    active_monoms: list[tuple[int, int]],
    scale_x: int,
    scale_y: int,
    bound_x: int,
    validator_fn: Callable[[int], Any],
    max_polys: int = 6,
) -> dict[str, Any]:
    """Extract target root x from reduced bivariate Coppersmith vectors via C99 CRT resultant."""
    x_pows: list[int] = [1]
    y_pows: list[int] = [1]
    max_a = max((a for a, _ in active_monoms), default=0)
    max_b = max((b for _, b in active_monoms), default=0)
    for _ in range(max_a):
        x_pows.append(x_pows[-1] * scale_x)
    for _ in range(max_b):
        y_pows.append(y_pows[-1] * scale_y)

    polys: list[dict[tuple[int, int], int]] = []
    for rvec in red_basis[:max_polys]:
        poly: dict[tuple[int, int], int] = {}
        for j, (a, b) in enumerate(active_monoms):
            if rvec[j] != 0:
                coeff = rvec[j] // (x_pows[a] * y_pows[b])
                if coeff != 0:
                    poly[(a, b)] = coeff
        if poly:
            polys.append(poly)

    t_res_total = 0.0
    t_root_total = 0.0
    # Fast univariate pass first in case LLL isolated a pure-x polynomial
    for idx_p, po in enumerate(polys):
        if max((b for (_, b) in po), default=0) == 0:
            max_deg = max(a for (a, _) in po)
            coeffs = [po.get((d, 0), 0) for d in range(max_deg + 1)]
            t0 = time.perf_counter()
            roots = find_small_integer_roots(coeffs, bound_x)
            t_root_total += (time.perf_counter() - t0) * 1000.0
            for cand in roots:
                for sign_c in (cand, -cand):
                    if sign_c > 0:
                        ver = validator_fn(sign_c)
                        if ver is not None:
                            return {
                                "found": True,
                                "root_x": int(sign_c),
                                "verified": ver,
                                "res_ms": 0.0,
                                "roots_ms": t_root_total,
                                "res_deg": max_deg,
                                "pair_used": (idx_p,),
                            }

    pairs = sorted(
        ((i, j) for i in range(len(polys)) for j in range(i + 1, len(polys))),
        key=lambda ij: (ij[0] + ij[1], ij[1]),
    )
    for i, j in pairs:
        if not is_poly_pair_independent_mod_p(polys[i], polys[j], var_count=2):
            continue
        t0 = time.perf_counter()
        res_poly = _resultant_bivar(polys[i], polys[j])
        t1 = time.perf_counter()
        t_res_total += (t1 - t0) * 1000.0
        if len(res_poly) <= 1:
            continue
        t2 = time.perf_counter()
        roots = find_small_integer_roots(res_poly, bound_x)
        t3 = time.perf_counter()
        t_root_total += (t3 - t2) * 1000.0
        for cand in roots:
            for sign_c in (cand, -cand):
                if sign_c > 0:
                    ver = validator_fn(sign_c)
                    if ver is not None:
                        return {
                            "found": True,
                            "root_x": int(sign_c),
                            "verified": ver,
                            "res_ms": t_res_total,
                            "roots_ms": t_root_total,
                            "res_deg": len(res_poly) - 1,
                            "pair_used": (i, j),
                        }

    return {
        "found": False,
        "root_x": None,
        "verified": None,
        "res_ms": t_res_total,
        "roots_ms": t_root_total,
        "res_deg": 0,
        "pair_used": None,
    }


def _sympy_eliminate_z(
    p1: dict[tuple[int, int, int], int],
    p2: dict[tuple[int, int, int], int],
) -> dict[tuple[int, int], int] | None:
    """Eliminate 3rd variable `z` between two trivariate polynomials, returning ZZ[x, y]."""
    max_z1 = max((c for (_, _, c) in p1), default=0)
    max_z2 = max((c for (_, _, c) in p2), default=0)
    if max_z1 == 0 or max_z2 == 0 or max_z1 + max_z2 > 14:
        return None
    x_s, y_s, z_s = sympy.symbols("x y z")
    e1 = sum(int(val) * (x_s ** a) * (y_s ** b) * (z_s ** c) for (a, b, c), val in p1.items() if val)
    e2 = sum(int(val) * (x_s ** a) * (y_s ** b) * (z_s ** c) for (a, b, c), val in p2.items() if val)
    res = sympy.resultant(e1, e2, z_s)
    if res == 0:
        return None
    poly_xy = sympy.Poly(res, x_s, y_s, domain="ZZ")
    return {(int(da), int(db)): int(coeff) for (da, db), coeff in poly_xy.terms() if int(coeff) != 0}


def extract_trivar_roots_c99(
    red_basis: list[list[int]],
    active_monoms: list[tuple[int, int, int]],
    scales_xyz: tuple[int, int, int],
    bound_x: int,
    bound_z: int,
    validator_x_fn: Callable[[int], Any],
    validator_z_fn: Callable[[int], Any] | None = None,
    max_polys: int = 8,
) -> dict[str, Any]:
    """Extract small roots from reduced 3-variable `(x, y, z)` Coppersmith vectors."""
    sx, sy, sz = scales_xyz
    max_a = max((a for a, _, _ in active_monoms), default=0)
    max_b = max((b for _, b, _ in active_monoms), default=0)
    max_c = max((c for _, _, c in active_monoms), default=0)
    xp = [1]
    yp = [1]
    zp = [1]
    for _ in range(max_a):
        xp.append(xp[-1] * sx)
    for _ in range(max_b):
        yp.append(yp[-1] * sy)
    for _ in range(max_c):
        zp.append(zp[-1] * sz)

    polys: list[dict[tuple[int, int, int], int]] = []
    for rvec in red_basis[:max_polys]:
        poly: dict[tuple[int, int, int], int] = {}
        for j, (a, b, c) in enumerate(active_monoms):
            if rvec[j] != 0:
                coeff = rvec[j] // (xp[a] * yp[b] * zp[c])
                if coeff != 0:
                    poly[(a, b, c)] = coeff
        if poly:
            polys.append(poly)

    t_res_total = 0.0
    t_root_total = 0.0

    # Fast path 1: univariate in x or z
    for idx_p, po in enumerate(polys):
        if max((b for (_, b, _) in po), default=0) == 0 and max((c for (_, _, c) in po), default=0) == 0:
            deg = max(a for (a, _, _) in po)
            coeffs = [po.get((d, 0, 0), 0) for d in range(deg + 1)]
            t0 = time.perf_counter()
            roots = find_small_integer_roots(coeffs, bound_x)
            t_root_total += (time.perf_counter() - t0) * 1000.0
            for cand in roots:
                for sc in (cand, -cand):
                    if sc > 0:
                        ver = validator_x_fn(sc)
                        if ver is not None:
                            return {"found": True, "mode": "1d_x", "verified": ver, "res_ms": 0.0, "roots_ms": t_root_total}
        if validator_z_fn is not None and max((a for (a, _, _) in po), default=0) == 0 and max((b for (_, b, _) in po), default=0) == 0:
            deg = max(c for (_, _, c) in po)
            coeffs = [po.get((0, 0, d), 0) for d in range(deg + 1)]
            t0 = time.perf_counter()
            roots = find_small_integer_roots(coeffs, bound_z)
            t_root_total += (time.perf_counter() - t0) * 1000.0
            for cand in roots:
                ver = validator_z_fn(cand)
                if ver is not None:
                    return {"found": True, "mode": "1d_z", "verified": ver, "res_ms": 0.0, "roots_ms": t_root_total}

    # Fast path 2: bivariate slices (b == 0 -> (x, z), or c == 0 -> (x, y))
    xz_polys = [{(a, c): v for (a, b, c), v in po.items()} for po in polys if all(b == 0 for (_, b, _) in po)]
    for i in range(len(xz_polys)):
        for j in range(i + 1, len(xz_polys)):
            if not is_poly_pair_independent_mod_p(xz_polys[i], xz_polys[j], var_count=2):
                continue
            t0 = time.perf_counter()
            res_x = _resultant_bivar(xz_polys[i], xz_polys[j])
            t1 = time.perf_counter()
            t_res_total += (t1 - t0) * 1000.0
            t2 = time.perf_counter()
            roots = find_small_integer_roots(res_x, bound_x)
            t_root_total += (time.perf_counter() - t2) * 1000.0
            for cand in roots:
                for sc in (cand, -cand):
                    if sc > 0:
                        ver = validator_x_fn(sc)
                        if ver is not None:
                            return {"found": True, "mode": "2d_xz", "verified": ver, "res_ms": t_res_total, "roots_ms": t_root_total}

    xy_polys = [{(a, b): v for (a, b, c), v in po.items()} for po in polys if all(c == 0 for (_, _, c) in po)]
    for i in range(len(xy_polys)):
        for j in range(i + 1, len(xy_polys)):
            if not is_poly_pair_independent_mod_p(xy_polys[i], xy_polys[j], var_count=2):
                continue
            t0 = time.perf_counter()
            res_x = _resultant_bivar(xy_polys[i], xy_polys[j])
            t1 = time.perf_counter()
            t_res_total += (t1 - t0) * 1000.0
            t2 = time.perf_counter()
            roots = find_small_integer_roots(res_x, bound_x)
            t_root_total += (time.perf_counter() - t2) * 1000.0
            for cand in roots:
                for sc in (cand, -cand):
                    if sc > 0:
                        ver = validator_x_fn(sc)
                        if ver is not None:
                            return {"found": True, "mode": "2d_xy", "verified": ver, "res_ms": t_res_total, "roots_ms": t_root_total}

    # General 3D path: eliminate z (or y) across triples and use C99 CRT resultant on (x, y)
    for i in range(min(len(polys), 5)):
        for j in range(i + 1, min(len(polys), 6)):
            if not is_poly_pair_independent_mod_p(polys[i], polys[j], var_count=3):
                continue
            t0 = time.perf_counter()
            r1 = _sympy_eliminate_z(polys[i], polys[j])
            t_res_total += (time.perf_counter() - t0) * 1000.0
            if not r1:
                continue
            for k in range(j + 1, min(len(polys), 7)):
                if not is_poly_pair_independent_mod_p(polys[i], polys[k], var_count=3):
                    continue
                t1 = time.perf_counter()
                r2 = _sympy_eliminate_z(polys[i], polys[k])
                t_res_total += (time.perf_counter() - t1) * 1000.0
                if not r2 or not is_poly_pair_independent_mod_p(r1, r2, var_count=2):
                    continue
                t2 = time.perf_counter()
                res_x = _resultant_bivar(r1, r2)
                t_res_total += (time.perf_counter() - t2) * 1000.0
                t3 = time.perf_counter()
                roots = find_small_integer_roots(res_x, bound_x)
                t_root_total += (time.perf_counter() - t3) * 1000.0
                for cand in roots:
                    for sc in (cand, -cand):
                        if sc > 0:
                            ver = validator_x_fn(sc)
                            if ver is not None:
                                return {"found": True, "mode": "3d_res", "verified": ver, "res_ms": t_res_total, "roots_ms": t_root_total}

    return {"found": False, "mode": "none", "verified": None, "res_ms": t_res_total, "roots_ms": t_root_total}
