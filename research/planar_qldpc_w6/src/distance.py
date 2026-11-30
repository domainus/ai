"""Exact and heuristic CSS quantum code distance solvers.

Strictly separates:
1. Heuristic upper-bound screening (`estimate_distance_fast`) for high-throughput search.
2. Exact Oracle #1 (`exact_distance_highs`): zero-gap MILP proof via HiGHS.
3. Exact Oracle #2 (`exact_distance_pysat` / `verify_exact_distance_pysat`):
   independent CDCL SAT proof via PySAT (CaDiCaL195) with exact sequential-counter
   cardinality constraints and Tseitin XOR decomposition.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import highspy
import numpy as np
import pycryptosat
from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool
from pysat.solvers import Solver

from src.css_code import CSSCode, gf2_rref


@dataclass
class ExactDistanceResult:
    d: int
    dx: int
    dz: int
    proven_exact: bool
    solver: str
    elapsed_sec: float
    witness_x: Optional[np.ndarray] = None
    witness_z: Optional[np.ndarray] = None
    details: Optional[dict] = None


def verify_logical_witness(
    H_orth: np.ndarray, L_partner: np.ndarray, vec: np.ndarray
) -> Tuple[bool, int]:
    """Independently check that `vec` commutes with H_orth and anticommutes with >=1 row of L_partner."""
    v = np.asarray(vec, dtype=np.uint8) & 1
    syn = (H_orth.astype(np.int64) @ v.astype(np.int64)) & 1
    if np.any(syn):
        return False, -1
    anti = (L_partner.astype(np.int64) @ v.astype(np.int64)) & 1
    if not np.any(anti):
        return False, -1
    return True, int(v.sum())


def reduce_logicals_mod_stabilizers(
    L_rows: np.ndarray,
    H_same: np.ndarray,
    trials: int = 25,
    seed: int = 123,
) -> np.ndarray:
    """Reduce each row l of L_rows modulo rowspace(H_same) to shrink its Hamming weight.

    Exact algebraic invariant:
      For any e in ker(H_same) and any s in rowspace(H_same),
      (l ^ s) . e == l . e (mod 2) identically.
    Therefore replacing L_rows by reduced representatives leaves the exact feasible set
    {e : H_same e = 0, L_rows e != 0} 100% unchanged while dramatically tightening MILP/SAT.
    """
    k, n = L_rows.shape
    if k == 0 or H_same.shape[0] == 0:
        return L_rows.copy()

    # Keep linearly independent rows of H_same
    H_rref, pivs = gf2_rref(H_same)
    H_ind = H_rref[: len(pivs)]
    r = H_ind.shape[0]
    best = L_rows.copy()
    best_w = best.sum(axis=1).astype(int)

    # First pass: greedy single-row stabilizer reductions using original sparse rows of H_same
    for j in range(k):
        v = best[j].copy()
        w = int(v.sum())
        improved = True
        while improved:
            improved = False
            for hrow in H_same:
                cand = v ^ hrow
                cw = int(cand.sum())
                if cw < w:
                    v = cand
                    w = cw
                    improved = True
        best[j] = v
        best_w[j] = w

    # Second pass: randomized RREF column-permutation reduction (QDistRnd style)
    rng = np.random.default_rng(seed)
    stacked_base = np.vstack([H_ind, best])
    for _ in range(trials):
        perm = rng.permutation(n)
        inv_perm = np.argsort(perm)
        M = stacked_base[:, perm].copy()
        row = 0
        for col in range(n):
            if row >= r:
                break
            nz = np.flatnonzero(M[row:r, col])
            if nz.size == 0:
                continue
            piv = row + int(nz[0])
            if piv != row:
                M[[row, piv]] = M[[piv, row]]
            elim = np.flatnonzero(M[:, col])
            for rr in elim:
                if rr != row:
                    M[rr] ^= M[row]
            row += 1
        # Unpermute reduced logical rows; row r+j is strictly best[j] + (something in rowspace(H_ind))
        for j in range(k):
            cand = M[r + j, inv_perm]
            cw = int(cand.sum())
            if cw < best_w[j]:
                best[j] = cand.copy()
                best_w[j] = cw
        stacked_base[r:] = best

    # Final greedy sparse polish
    for j in range(k):
        v = best[j].copy()
        w = int(v.sum())
        improved = True
        while improved:
            improved = False
            for hrow in H_same:
                cand = v ^ hrow
                cw = int(cand.sum())
                if cw < w:
                    v = cand
                    w = cw
                    improved = True
        best[j] = v
        best_w[j] = w

    return best


def estimate_distance_fast(
    code: CSSCode,
    trials: int = 80,
    seed: int = 42,
    return_witnesses: bool = False,
):
    """Fast randomized information-set (QDistRnd-style) UPPER bound on (d, d_X, d_Z).

    Purely heuristic UPPER bound (never claims exactness!).
    """
    if code.k == 0:
        if return_witnesses:
            return 0, 0, 0, None, None
        return 0, 0, 0
    rng = np.random.default_rng(seed)
    lx, lz = code.logical_operators()

    def _ub_one(H_self: np.ndarray, L_self: np.ndarray) -> Tuple[int, np.ndarray]:
        n = H_self.shape[1]
        ws = L_self.sum(axis=1)
        best_idx = int(np.argmin(ws))
        best_w = int(ws[best_idx])
        best_v = L_self[best_idx].copy()

        H_rref, pivs = gf2_rref(H_self)
        H_ind = H_rref[: len(pivs)]
        r = H_ind.shape[0]
        k = L_self.shape[0]
        stacked = np.vstack([H_ind, L_self])
        for _ in range(trials):
            perm = rng.permutation(n)
            inv_perm = np.argsort(perm)
            M = stacked[:, perm].copy()
            row = 0
            for col in range(n):
                if row >= r:
                    break
                nz = np.flatnonzero(M[row:r, col])
                if nz.size == 0:
                    continue
                piv = row + int(nz[0])
                if piv != row:
                    M[[row, piv]] = M[[piv, row]]
                elim = np.flatnonzero(M[:, col])
                for rr in elim:
                    if rr != row:
                        M[rr] ^= M[row]
                row += 1
            L_red = M[r:]
            row_ws = L_red.sum(axis=1)
            jmin = int(np.argmin(row_ws))
            if int(row_ws[jmin]) < best_w:
                best_w = int(row_ws[jmin])
                best_v = L_red[jmin, inv_perm].copy()
            if k >= 2:
                for a in range(k):
                    for b in range(a + 1, k):
                        v2 = L_red[a] ^ L_red[b]
                        w2 = int(v2.sum())
                        if w2 < best_w:
                            best_w = w2
                            best_v = v2[inv_perm].copy()
            if best_w <= 2:
                break
        return best_w, best_v

    ub_x, vx = _ub_one(code.hx, lx)
    ub_z, vz = _ub_one(code.hz, lz)
    if return_witnesses:
        return min(ub_x, ub_z), ub_x, ub_z, vx, vz
    return min(ub_x, ub_z), ub_x, ub_z


def _solve_one_logical_milp_highs(
    H_orth: np.ndarray,
    l_partner_row: np.ndarray,
    upper_bound: Optional[int] = None,
    time_limit: float = 60.0,
    threads: int = 1,
) -> Tuple[str, Optional[int], Optional[np.ndarray]]:
    """Solve min sum(e) s.t. H_orth e = 0 (mod 2), l_partner_row . e = 1 (mod 2), e in {0,1}^n."""
    m, n = H_orth.shape
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 1e-6)
    h.setOptionValue("mip_feasibility_tolerance", 1e-8)

    inf = highspy.kHighsInf

    num_vars = n + m + 1
    row_weights = H_orth.sum(axis=1).astype(int)
    l_supp = np.flatnonzero(l_partner_row)
    w_l = int(l_supp.size)
    if w_l == 0:
        return "INFEASIBLE", None, None

    col_cost = np.zeros(num_vars, dtype=np.float64)
    col_cost[:n] = 1.0
    col_lower = np.zeros(num_vars, dtype=np.float64)
    col_upper = np.ones(num_vars, dtype=np.float64)
    for i in range(m):
        col_upper[n + i] = float(row_weights[i] // 2)
    col_upper[n + m] = float(max(0, (w_l - 1) // 2))

    h.addVars(num_vars, col_lower, col_upper)
    for v in range(num_vars):
        h.changeColCost(v, float(col_cost[v]))
        h.changeColIntegrality(v, highspy.HighsVarType.kInteger)

    for i in range(m):
        supp = np.flatnonzero(H_orth[i])
        if supp.size == 0:
            continue
        idxs = list(map(int, supp)) + [n + i]
        vals = [1.0] * len(supp) + [-2.0]
        h.addRow(0.0, 0.0, len(idxs), idxs, vals)

    idxs_l = list(map(int, l_supp)) + [n + m]
    vals_l = [1.0] * w_l + [-2.0]
    h.addRow(1.0, 1.0, len(idxs_l), idxs_l, vals_l)

    if upper_bound is not None:
        h.addRow(-inf, float(upper_bound), n, list(range(n)), [1.0] * n)

    h.run()
    status = h.getModelStatus()
    if status == highspy.HighsModelStatus.kOptimal:
        sol = h.getSolution().col_value
        e = np.array([int(round(sol[q])) for q in range(n)], dtype=np.uint8)
        ok, wt = verify_logical_witness(H_orth, l_partner_row.reshape(1, -1), e)
        if not ok:
            raise RuntimeError("HiGHS returned solution failing exact GF(2) verification!")
        return "OPTIMAL", wt, e
    elif status in (
        highspy.HighsModelStatus.kInfeasible,
        highspy.HighsModelStatus.kUnboundedOrInfeasible,
    ):
        return "INFEASIBLE", None, None
    else:
        return "TIMEOUT", None, None


def _exact_type_distance_highs(
    H_orth: np.ndarray,
    L_partner: np.ndarray,
    seed_vec: Optional[np.ndarray] = None,
    time_limit_per_logical: float = 120.0,
    threads: int = 4,
) -> Tuple[int, bool, np.ndarray]:
    """Compute exact min weight of v in ker(H_orth) \\ im(H_self) via HiGHS across all k logicals."""
    # Reduce L_partner modulo rowspace(H_orth) for exact equivalence with low-weight constraints
    L_red = reduce_logicals_mod_stabilizers(L_partner, H_orth, trials=20)
    best_vec: Optional[np.ndarray] = None
    best_w: Optional[int] = None
    if seed_vec is not None:
        ok, wt = verify_logical_witness(H_orth, L_red, seed_vec)
        if ok:
            best_vec = seed_vec.copy()
            best_w = wt

    proven = True
    order = np.argsort(L_red.sum(axis=1))
    for j in order:
        cutoff = (best_w - 1) if (best_w is not None and best_vec is not None) else None
        if cutoff is not None and cutoff <= 0:
            break
        status, wt, vec = _solve_one_logical_milp_highs(
            H_orth,
            L_red[j],
            upper_bound=cutoff,
            time_limit=time_limit_per_logical,
            threads=threads,
        )
        if status == "OPTIMAL" and wt is not None and vec is not None:
            if best_w is None or wt < best_w or best_vec is None:
                best_w = wt
                best_vec = vec
        elif status == "INFEASIBLE":
            continue
        else:
            proven = False

    assert best_w is not None and best_vec is not None
    return best_w, proven, best_vec


def exact_distance_highs(
    code: CSSCode,
    time_limit_per_logical: float = 120.0,
    threads: int = 4,
    seed_trials: int = 60,
) -> ExactDistanceResult:
    """Exact CSS distance (d_X, d_Z, d = min(d_X, d_Z)) using HiGHS MILP (Oracle #1)."""
    t0 = time.perf_counter()
    if code.k == 0:
        return ExactDistanceResult(0, 0, 0, True, "HiGHS-MILP", time.perf_counter() - t0)

    lx, lz = code.logical_operators()
    _, _, _, vx0, vz0 = estimate_distance_fast(code, trials=seed_trials, return_witnesses=True)

    dx, px, wx = _exact_type_distance_highs(
        code.hz, lz, seed_vec=vx0, time_limit_per_logical=time_limit_per_logical, threads=threads
    )
    dz, pz, wz = _exact_type_distance_highs(
        code.hx, lx, seed_vec=vz0, time_limit_per_logical=time_limit_per_logical, threads=threads
    )

    elapsed = time.perf_counter() - t0
    return ExactDistanceResult(
        d=min(dx, dz),
        dx=dx,
        dz=dz,
        proven_exact=(px and pz),
        solver="HiGHS-MILP",
        elapsed_sec=elapsed,
        witness_x=wx,
        witness_z=wz,
    )


def _add_small_xor_clauses(cnf: CNF, lits: List[int], target_parity: int) -> None:
    m = len(lits)
    for mask in range(1 << m):
        parity = bin(mask).count("1") & 1
        if parity != target_parity:
            clause = [(-lits[i] if ((mask >> i) & 1) else lits[i]) for i in range(m)]
            cnf.append(clause)


def _add_xor_clauses(cnf: CNF, pool: IDPool, lits: List[int], target_parity: int) -> None:
    cur = list(lits)
    if len(cur) == 0:
        if target_parity == 1:
            cnf.append([])
        return
    while len(cur) > 4:
        chunk = cur[:3]
        aux = pool.id()
        _add_small_xor_clauses(cnf, chunk + [aux], 0)
        cur = [aux] + cur[3:]
    _add_small_xor_clauses(cnf, cur, target_parity)


def _check_distance_le_pysat(
    H_orth: np.ndarray,
    L_partner_red: np.ndarray,
    bound: int,
    solver_name: str = "cadical195",
) -> Tuple[bool, Optional[np.ndarray]]:
    """Exact SAT query: exists e in {0,1}^n with H_orth e = 0, L_partner e != 0, wt(e) <= bound?"""
    m, n = H_orth.shape
    k = L_partner_red.shape[0]
    cnf = CNF()
    pool = IDPool(start_from=n + 1)
    e_vars = list(range(1, n + 1))

    for i in range(m):
        supp = np.flatnonzero(H_orth[i])
        if supp.size > 0:
            _add_xor_clauses(cnf, pool, [e_vars[int(q)] for q in supp], 0)

    act_vars = []
    for j in range(k):
        supp = np.flatnonzero(L_partner_red[j])
        if supp.size == 0:
            continue
        aj = pool.id()
        _add_xor_clauses(cnf, pool, [e_vars[int(q)] for q in supp] + [aj], 0)
        act_vars.append(aj)
    cnf.append(act_vars)

    if bound < n:
        card = CardEnc.atmost(lits=e_vars, bound=bound, vpool=pool, encoding=EncType.seqcounter)
        cnf.extend(card.clauses)

    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        sat = s.solve()
        if not sat:
            return False, None
        model = set(s.get_model())
        vec = np.array([1 if v in model else 0 for v in e_vars], dtype=np.uint8)
        ok, wt = verify_logical_witness(H_orth, L_partner_red, vec)
        if not ok or wt > bound:
            raise RuntimeError("PySAT returned invalid witness!")
        return True, vec


def verify_exact_distance_pysat(
    code: CSSCode,
    claimed_dx: int,
    claimed_dz: int,
    solver_name: str = "cadical195",
) -> ExactDistanceResult:
    """Independent Oracle #2 (PySAT/CaDiCaL195): prove exact d_X == claimed_dx and d_Z == claimed_dz."""
    t0 = time.perf_counter()
    lx, lz = code.logical_operators()
    lz_red = reduce_logicals_mod_stabilizers(lz, code.hz, trials=15)
    lx_red = reduce_logicals_mod_stabilizers(lx, code.hx, trials=15)

    sat_below_x, w_below_x = _check_distance_le_pysat(code.hz, lz_red, claimed_dx - 1, solver_name=solver_name)
    if sat_below_x:
        actual_dx = int(w_below_x.sum())
        return ExactDistanceResult(
            d=min(actual_dx, claimed_dz),
            dx=actual_dx,
            dz=claimed_dz,
            proven_exact=False,
            solver=f"PySAT-{solver_name}",
            elapsed_sec=time.perf_counter() - t0,
            witness_x=w_below_x,
            details={"discrepancy": f"Found weight-{actual_dx} X logical < claimed {claimed_dx}"},
        )
    sat_at_x, wx = _check_distance_le_pysat(code.hz, lz_red, claimed_dx, solver_name=solver_name)
    if not sat_at_x:
        return ExactDistanceResult(
            d=min(claimed_dx, claimed_dz),
            dx=claimed_dx,
            dz=claimed_dz,
            proven_exact=False,
            solver=f"PySAT-{solver_name}",
            elapsed_sec=time.perf_counter() - t0,
            details={"discrepancy": f"No weight-{claimed_dx} X logical exists"},
        )

    sat_below_z, w_below_z = _check_distance_le_pysat(code.hx, lx_red, claimed_dz - 1, solver_name=solver_name)
    if sat_below_z:
        actual_dz = int(w_below_z.sum())
        return ExactDistanceResult(
            d=min(claimed_dx, actual_dz),
            dx=claimed_dx,
            dz=actual_dz,
            proven_exact=False,
            solver=f"PySAT-{solver_name}",
            elapsed_sec=time.perf_counter() - t0,
            witness_x=wx,
            witness_z=w_below_z,
            details={"discrepancy": f"Found weight-{actual_dz} Z logical < claimed {claimed_dz}"},
        )
    sat_at_z, wz = _check_distance_le_pysat(code.hx, lx_red, claimed_dz, solver_name=solver_name)
    if not sat_at_z:
        return ExactDistanceResult(
            d=min(claimed_dx, claimed_dz),
            dx=claimed_dx,
            dz=claimed_dz,
            proven_exact=False,
            solver=f"PySAT-{solver_name}",
            elapsed_sec=time.perf_counter() - t0,
            witness_x=wx,
            details={"discrepancy": f"No weight-{claimed_dz} Z logical exists"},
        )

    return ExactDistanceResult(
        d=min(claimed_dx, claimed_dz),
        dx=claimed_dx,
        dz=claimed_dz,
        proven_exact=True,
        solver=f"PySAT-{solver_name}",
        elapsed_sec=time.perf_counter() - t0,
        witness_x=wx,
        witness_z=wz,
    )


def _check_distance_le_cms(
    H_orth: np.ndarray,
    L_partner_red: np.ndarray,
    bound: int,
    threads: int = 4,
    extra_clauses: Optional[List[List[int]]] = None,
) -> Tuple[bool, Optional[np.ndarray]]:
    """Exact native-XOR SAT query using CryptoMiniSat 5 (on-the-fly GF(2) Gauss-Jordan)."""
    m, n = H_orth.shape
    k = L_partner_red.shape[0]
    if bound <= 0:
        return False, None

    s = pycryptosat.Solver(threads=threads)
    pool = IDPool(start_from=n + 1)
    e_vars = list(range(1, n + 1))

    # Native GF(2) parity checks: XOR(supp(H_orth[i])) == 0
    for i in range(m):
        supp = np.flatnonzero(H_orth[i])
        if supp.size > 0:
            s.add_xor_clause([int(q) + 1 for q in supp], False)

    # Nontrivial logical condition: OR_j (XOR(supp(L_partner_red[j])) == 1)
    act_vars = []
    for j in range(k):
        supp = np.flatnonzero(L_partner_red[j])
        if supp.size == 0:
            continue
        aj = pool.id()
        s.add_xor_clause([int(q) + 1 for q in supp] + [aj], False)
        act_vars.append(aj)
    s.add_clause(act_vars)

    if extra_clauses:
        for cl in extra_clauses:
            s.add_clause(cl)

    # Exact cardinality constraint sum(e_vars) <= bound
    if bound < n:
        card = CardEnc.atmost(lits=e_vars, bound=bound, vpool=pool, encoding=EncType.seqcounter)
        s.add_clauses(card.clauses)

    sat, solution = s.solve()
    if not sat:
        return False, None
    vec = np.array([1 if solution[v] else 0 for v in e_vars], dtype=np.uint8)
    ok, wt = verify_logical_witness(H_orth, L_partner_red, vec)
    if not ok or wt > bound:
        raise RuntimeError("CryptoMiniSat returned invalid witness!")
    return True, vec


def exact_distance_cryptominisat(
    code: CSSCode,
    threads: int = 4,
    seed_trials: int = 80,
    extra_clauses: Optional[List[List[int]]] = None,
    min_distance_only: bool = False,
) -> ExactDistanceResult:
    """Exact CSS distance via CryptoMiniSat 5 native XOR-SAT (Oracle #3).

    If `min_distance_only=True`:
      Solves the side with smaller heuristic upper bound FIRST to exactness d_1, then
      checks the other side ONLY up to `d_1 - 1` (proving either d_2 >= d_1 so exact d = d_1,
      or finding exact d_2 < d_1). Still 100% mathematically exact for d = min(d_X, d_Z),
      while avoiding exponential blowup when one side has much larger distance (e.g. d_X=12, d_Z=17).
    """
    t0 = time.perf_counter()
    if code.k == 0:
        return ExactDistanceResult(0, 0, 0, True, "CryptoMiniSat5-XOR", time.perf_counter() - t0)

    lx, lz = code.logical_operators()
    _, ub_x, ub_z, vx0, vz0 = estimate_distance_fast(code, trials=seed_trials, return_witnesses=True)
    lz_red = reduce_logicals_mod_stabilizers(lz, code.hz, trials=15)
    lx_red = reduce_logicals_mod_stabilizers(lx, code.hx, trials=15)

    def _prove_one(
        H_orth: np.ndarray, L_red: np.ndarray, cur_w: int, cur_v: np.ndarray, cap: Optional[int] = None
    ) -> Tuple[int, np.ndarray, bool]:
        """If cap is None, prove exact distance. If cap is int, prove either exact < cap+1 or >= cap+1."""
        ok, w_check = verify_logical_witness(H_orth, L_red, cur_v)
        assert ok and w_check == cur_w
        if cap is not None and cur_w > cap:
            # First test whether any logical exists with weight <= cap
            sat, vec = _check_distance_le_cms(
                H_orth, L_red, cap, threads=threads, extra_clauses=extra_clauses
            )
            if not sat:
                # Proven d_side >= cap + 1 (exact lower bound!)
                return cap + 1, cur_v, False
            assert vec is not None
            cur_v = vec
            cur_w = int(vec.sum())
        while cur_w > 1:
            sat, vec = _check_distance_le_cms(
                H_orth, L_red, cur_w - 1, threads=threads, extra_clauses=extra_clauses
            )
            if not sat:
                return cur_w, cur_v, True
            assert vec is not None
            cur_v = vec
            cur_w = int(vec.sum())
        return cur_w, cur_v, True

    if not min_distance_only:
        dx, wx, _ = _prove_one(code.hz, lz_red, ub_x, vx0, cap=None)
        dz, wz, _ = _prove_one(code.hx, lx_red, ub_z, vz0, cap=None)
        details = {"dx_exact": True, "dz_exact": True}
    else:
        if ub_x <= ub_z:
            dx, wx, _ = _prove_one(code.hz, lz_red, ub_x, vx0, cap=None)
            dz, wz, dz_ex = _prove_one(code.hx, lx_red, ub_z, vz0, cap=dx - 1)
            details = {"dx_exact": True, "dz_exact": dz_ex, "dz_lb_if_inexact": dz}
        else:
            dz, wz, _ = _prove_one(code.hx, lx_red, ub_z, vz0, cap=None)
            dx, wx, dx_ex = _prove_one(code.hz, lz_red, ub_x, vx0, cap=dz - 1)
            details = {"dx_exact": dx_ex, "dz_exact": True, "dx_lb_if_inexact": dx}

    return ExactDistanceResult(
        d=min(dx, dz),
        dx=dx,
        dz=dz,
        proven_exact=True,
        solver="CryptoMiniSat5-XOR",
        elapsed_sec=time.perf_counter() - t0,
        witness_x=wx,
        witness_z=wz,
        details=details,
    )


def verify_exact_min_distance_pysat(
    code: CSSCode,
    claimed_d: int,
    solver_name: str = "cadical195",
) -> ExactDistanceResult:
    """Independent Oracle #2 (PySAT/CaDiCaL195): prove exact d = min(d_X, d_Z) == claimed_d.

    Proves:
      1. UNSAT for weight <= claimed_d - 1 on X logicals (=> d_X >= claimed_d)
      2. UNSAT for weight <= claimed_d - 1 on Z logicals (=> d_Z >= claimed_d)
      3. SAT witness of exact weight == claimed_d on X or Z (=> min(d_X, d_Z) <= claimed_d)
    """
    t0 = time.perf_counter()
    lx, lz = code.logical_operators()
    lz_red = reduce_logicals_mod_stabilizers(lz, code.hz, trials=15)
    lx_red = reduce_logicals_mod_stabilizers(lx, code.hx, trials=15)

    sat_bx, w_bx = _check_distance_le_pysat(code.hz, lz_red, claimed_d - 1, solver_name=solver_name)
    if sat_bx:
        return ExactDistanceResult(
            d=int(w_bx.sum()),
            dx=int(w_bx.sum()),
            dz=claimed_d,
            proven_exact=False,
            solver=f"PySAT-{solver_name}",
            elapsed_sec=time.perf_counter() - t0,
            witness_x=w_bx,
            details={"discrepancy": f"Found weight-{int(w_bx.sum())} X logical < {claimed_d}"},
        )

    sat_bz, w_bz = _check_distance_le_pysat(code.hx, lx_red, claimed_d - 1, solver_name=solver_name)
    if sat_bz:
        return ExactDistanceResult(
            d=int(w_bz.sum()),
            dx=claimed_d,
            dz=int(w_bz.sum()),
            proven_exact=False,
            solver=f"PySAT-{solver_name}",
            elapsed_sec=time.perf_counter() - t0,
            witness_z=w_bz,
            details={"discrepancy": f"Found weight-{int(w_bz.sum())} Z logical < {claimed_d}"},
        )

    sat_ax, wx = _check_distance_le_pysat(code.hz, lz_red, claimed_d, solver_name=solver_name)
    sat_az, wz = _check_distance_le_pysat(code.hx, lx_red, claimed_d, solver_name=solver_name)
    if not (sat_ax or sat_az):
        return ExactDistanceResult(
            d=claimed_d,
            dx=claimed_d,
            dz=claimed_d,
            proven_exact=False,
            solver=f"PySAT-{solver_name}",
            elapsed_sec=time.perf_counter() - t0,
            details={"discrepancy": f"No logical of weight {claimed_d} exists (true d > {claimed_d})"},
        )

    return ExactDistanceResult(
        d=claimed_d,
        dx=claimed_d if sat_ax else claimed_d + 1,
        dz=claimed_d if sat_az else claimed_d + 1,
        proven_exact=True,
        solver=f"PySAT-{solver_name}",
        elapsed_sec=time.perf_counter() - t0,
        witness_x=wx,
        witness_z=wz,
        details={"witness_on_X": sat_ax, "witness_on_Z": sat_az},
    )

