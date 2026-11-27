"""APEX-SIQS: Parameterized Self-Initializing Quadratic Sieve with 2LP Cycle Graph & L1 C Sieve."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from research.factoring.linalg_gf2 import solve_gf2_nullspace
from research.factoring.math_utils import (
    FactorResult,
    factor_complete,
    is_probable_prime,
    legendre_symbol,
    sieve_primes,
    tonelli_shanks,
)
from research.factoring.native_sieve import NATIVE_SIEVE_AVAILABLE, sieve_blocked_c


@dataclass(frozen=True)
class ApexSIQSConfig:
    """Tunable configuration for APEX-SIQS ablation and hill-climbing."""

    backend: str = "numpy"  # "numpy" | "native"
    use_multiplier: bool = True
    ks_max_k: int = 83
    ks_prime_bound: int = 120
    ks_pen: float = 0.50
    ks_w2: float = 1.00
    fb_scale: float = 0.08
    fb_exp: float = 0.50
    sieve_scale: float = 25.0
    sieve_exp: float = 0.40
    small_prime_skip: int = 31
    num_segments: int = 8
    threshold_fudge: float = -1.5
    a_prime_band: float = 0.25
    min_a_prime: int = 47
    use_1lp: bool = True
    lp1_mult: float = 30.0
    use_2lp: bool = True
    lp2_mult: float = 400.0
    lp2_rho_steps: int = 160
    use_sge: bool = True
    oversampling: int = 8
    vectorized_td: bool = True
    block_size: int = 16384


APEX_V0_CONFIG = ApexSIQSConfig(
    backend="numpy",
    use_multiplier=False,
    small_prime_skip=3,
    num_segments=1,
    use_1lp=False,
    use_2lp=False,
    use_sge=False,
    vectorized_td=False,
)

APEX_PY_DEFAULT_CONFIG = ApexSIQSConfig(backend="numpy")
APEX_NATIVE_DEFAULT_CONFIG = ApexSIQSConfig(backend="native")


@dataclass
class RelationPayload:
    """Algebraic relation X^2 ≡ (-1)^sign * prod(FB[j]^e_j) * y_extra^2 * u * v (mod m)."""

    x_mod: int
    mask: int
    pairs: tuple[tuple[int, int], ...]
    y_extra: int
    u: int
    v: int


class LargePrimeGraph:
    """Rooted spanning-forest LCA cycle-graph engine for unified 1LP + 2LP resolution."""

    def __init__(self, m: int) -> None:
        self.m = m
        self.dsu_parent: dict[int, int] = {1: 1}
        self.comp_size: dict[int, int] = {1: 1}
        self.tree_root: dict[int, int] = {1: 1}
        self.tree_parent: dict[int, tuple[int, int]] = {}  # node -> (parent_node, edge_id)
        self.edges: list[RelationPayload] = []
        self.n_1lp_edges = 0
        self.n_2lp_edges = 0

    def _find(self, x: int) -> int:
        p = self.dsu_parent.get(x)
        if p is None:
            self.dsu_parent[x] = x
            self.comp_size[x] = 1
            self.tree_root[x] = x
            return x
        while p != self.dsu_parent[p]:
            self.dsu_parent[p] = self.dsu_parent[self.dsu_parent[p]]
            p = self.dsu_parent[p]
        root = p
        while x != root:
            nxt = self.dsu_parent[x]
            self.dsu_parent[x] = root
            x = nxt
        return root

    def _reroot_and_attach(self, reroot_node: int, attach_into: int, eid: int) -> None:
        """Reverse parent pointers only along the spine reroot_node -> old_root and attach."""
        spine: list[tuple[int, int, int]] = []
        cur = reroot_node
        while True:
            tp = self.tree_parent.get(cur)
            if tp is None:
                break
            p_node, p_eid = tp
            spine.append((cur, p_node, p_eid))
            cur = p_node
        for child, parent, p_eid in spine:
            self.tree_parent[parent] = (child, p_eid)
        self.tree_parent[reroot_node] = (attach_into, eid)

    def _find_cycle(self, u: int, v: int) -> tuple[list[int], list[int]]:
        """Extract unique simple path (edge_ids, vertices) between u and v in O(tree_depth)."""
        if u == 1:
            edge_ids: list[int] = []
            vertices: list[int] = [1]
            cur = v
            while cur != 1:
                p_node, p_eid = self.tree_parent[cur]
                vertices.append(cur)
                edge_ids.append(p_eid)
                cur = p_node
            return edge_ids, vertices

        anc_u: list[int] = [u]
        edges_u: list[int] = []
        pos_u: dict[int, int] = {u: 0}
        cur = u
        while True:
            tp = self.tree_parent.get(cur)
            if tp is None:
                break
            p_node, p_eid = tp
            edges_u.append(p_eid)
            cur = p_node
            pos_u[cur] = len(anc_u)
            anc_u.append(cur)

        anc_v: list[int] = []
        edges_v: list[int] = []
        cur = v
        while cur not in pos_u:
            p_node, p_eid = self.tree_parent[cur]
            anc_v.append(cur)
            edges_v.append(p_eid)
            cur = p_node

        lca_idx = pos_u[cur]
        return edges_u[:lca_idx] + edges_v, anc_u[: lca_idx + 1] + anc_v

    def add_partial(self, rel: RelationPayload) -> tuple[RelationPayload | None, bool]:
        """Insert a partial relation (u, v); emit a full RelationPayload if a cycle closes.

        Returns (full_rel_or_None, was_2lp_cycle).
        """
        u, v = rel.u, rel.v
        if u > v:
            u, v = v, u
        is_2lp = u > 1 and v > 1
        if u > 1:
            self.n_2lp_edges += 1
        else:
            self.n_1lp_edges += 1

        if u == v:
            full = RelationPayload(
                x_mod=rel.x_mod,
                mask=rel.mask,
                pairs=rel.pairs,
                y_extra=(rel.y_extra * u) % self.m,
                u=1,
                v=1,
            )
            return full, is_2lp

        ru = self._find(u)
        rv = self._find(v)
        if ru != rv:
            eid = len(self.edges)
            self.edges.append(rel)
            if self.tree_root[ru] == 1:
                self._reroot_and_attach(v, u, eid)
                self.dsu_parent[rv] = ru
                self.comp_size[ru] += self.comp_size[rv]
            elif self.tree_root[rv] == 1:
                self._reroot_and_attach(u, v, eid)
                self.dsu_parent[ru] = rv
                self.comp_size[rv] += self.comp_size[ru]
            elif self.comp_size[ru] >= self.comp_size[rv]:
                self._reroot_and_attach(v, u, eid)
                self.dsu_parent[rv] = ru
                self.comp_size[ru] += self.comp_size[rv]
            else:
                self._reroot_and_attach(u, v, eid)
                self.dsu_parent[ru] = rv
                self.comp_size[rv] += self.comp_size[ru]
            return None, False

        edge_ids, vertices = self._find_cycle(u, v)
        cycle_edges = [self.edges[eid] for eid in edge_ids]
        cycle_edges.append(rel)

        x_comb = 1
        mask_comb = 0
        y_comb = 1
        exp_acc: dict[int, int] = {}
        any_2lp = is_2lp
        for er in cycle_edges:
            if er.u > 1:
                any_2lp = True
            x_comb = (x_comb * er.x_mod) % self.m
            mask_comb ^= er.mask
            if er.y_extra != 1:
                y_comb = (y_comb * er.y_extra) % self.m
            for fb_i, cnt in er.pairs:
                exp_acc[fb_i] = exp_acc.get(fb_i, 0) + cnt

        for w in vertices:
            if w > 1:
                y_comb = (y_comb * w) % self.m

        full = RelationPayload(
            x_mod=x_comb,
            mask=mask_comb,
            pairs=tuple(sorted(exp_acc.items())),
            y_extra=y_comb,
            u=1,
            v=1,
        )
        return full, any_2lp


def choose_multiplier(
    m: int,
    max_k: int = 83,
    prime_bound: int = 120,
    pen: float = 0.50,
    w2: float = 1.00,
) -> tuple[int, int | None]:
    """Select an odd squarefree Knuth-Schroeppel multiplier k, or return (k, factor) if found."""
    primes = sieve_primes(max(max_k, prime_bound))
    odd_primes = [p for p in primes if 3 <= p <= prime_bound]
    small_sq = [p * p for p in primes if 3 <= p and p * p <= max_k]
    ln2 = math.log(2.0)

    best_k = 1
    best_score = -1e18

    for k in range(1, max_k + 1, 2):
        # Squarefree check
        sq_free = True
        for sp in small_sq:
            if k % sp == 0:
                sq_free = False
                break
        if not sq_free:
            continue

        if k > 1:
            g = math.gcd(k, m)
            if 1 < g < m:
                return k, g
            if g == m:
                continue

        km = k * m
        score = -pen * math.log(k)
        mod8 = km & 7
        if mod8 == 1:
            score += w2 * 2.0 * ln2
        elif mod8 == 5:
            score += w2 * ln2
        else:
            score += w2 * 0.5 * ln2

        for p in odd_primes:
            if km % p == 0:
                score += math.log(p) / p
            elif legendre_symbol(km, p) == 1:
                score += 2.0 * math.log(p) / (p - 1)

        if score > best_score:
            best_score = score
            best_k = k

    return best_k, None


def _fast_brent_split(n: int, max_steps: int) -> int | None:
    """Fast bounded Brent Pollard-Rho to split 2LP cofactors."""
    if (n & 1) == 0:
        return 2
    for c in (1, 3, 5):
        y = c + 1
        r = 1
        q = 1
        g = 1
        x = y
        ys = y
        steps = 0
        while g == 1 and steps < max_steps:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1 and steps < max_steps:
                ys = y
                lim = min(32, r - k, max_steps - steps)
                for _ in range(lim):
                    y = (y * y + c) % n
                    diff = x - y
                    if diff < 0:
                        diff = -diff
                    q = (q * diff) % n
                steps += lim
                g = math.gcd(q, n)
                k += lim
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                diff = x - ys
                if diff < 0:
                    diff = -diff
                g = math.gcd(diff, n)
                if g > 1:
                    break
        if 1 < g < n:
            return g
    return None


def _build_factor_base(
    nk: int, m: int, k: int, target_size: int
) -> tuple[list[int], list[int], int | None]:
    """Build factor base FB[0..target_size-1] and Tonelli-Shanks roots for nk = k * m."""
    fb: list[int] = [2]
    roots: list[int] = [1]
    if target_size <= 1:
        return fb, roots, None

    # Estimate upper prime bound via prime number theorem * 2.5 (since ~half are QR)
    est_bound = max(250, int(target_size * max(8.0, 2.6 * math.log(max(target_size, 10)))))
    lo_idx = 1  # skip 2
    while len(fb) < target_size:
        primes = sieve_primes(est_bound)
        for p in primes[lo_idx:]:
            if m % p == 0:
                return fb, roots, p
            if k % p == 0:
                fb.append(p)
                roots.append(0)
            elif legendre_symbol(nk, p) == 1:
                fb.append(p)
                roots.append(tonelli_shanks(nk, p))
            if len(fb) >= target_size:
                break
        lo_idx = len(primes)
        est_bound *= 2
    return fb, roots, None


def _choose_a_primes(
    fb: list[int],
    k: int,
    a_target: int,
    min_a_prime: int,
    band: float,
    seen_a: set[tuple[int, ...]],
) -> tuple[list[int], list[int]] | None:
    """Select s distinct odd FB primes (not dividing k) whose product approximates a_target.

    Returns (chosen_primes, fb_indices) or None if exhausted.
    """
    eligible: list[tuple[int, int]] = [
        (i, p) for i, p in enumerate(fb) if p >= min_a_prime and (k % p) != 0
    ]
    if not eligible:
        eligible = [(i, p) for i, p in enumerate(fb) if p >= 5 and (k % p) != 0]
    if not eligible:
        return None

    # Determine s so ideal prime q ≈ a_target**(1/s) sits comfortably inside eligible primes
    e_primes = [p for _, p in eligible]
    max_e = e_primes[-1]
    min_e = e_primes[0]

    if a_target <= min_e * min_e or len(eligible) < 3:
        # Single-prime fallback for small inputs
        best_pair = min(eligible, key=lambda ip: abs(ip[1] - a_target))
        if (best_pair[1],) not in seen_a:
            return [best_pair[1]], [best_pair[0]]
        for idx, p in eligible:
            if (p,) not in seen_a:
                return [p], [idx]
        return None

    best_s = 2
    best_dist = 1e18
    for s_cand in range(2, min(8, len(eligible)) + 1):
        ideal_q = a_target ** (1.0 / s_cand)
        if min_e <= ideal_q <= max_e:
            # Prefer ideal_q near 250..1200 for good Gray-code poly yield & low overhead
            pref = 600.0
            dist = abs(math.log(max(ideal_q, 2.0) / pref))
            if dist < best_dist:
                best_dist = dist
                best_s = s_cand
    if best_dist > 1e17:
        # Choose s bringing ideal_q closest to range [min_e, max_e]
        best_s = 2
        for s_cand in range(2, min(8, len(eligible)) + 1):
            ideal_q = a_target ** (1.0 / s_cand)
            if ideal_q <= max_e:
                best_s = s_cand
                break
        else:
            best_s = min(7, len(eligible) - 1)

    ideal_q = max(float(min_e), min(float(max_e), a_target ** (1.0 / best_s)))

    # Try progressively wider bands around ideal_q to find an unseen combination
    for mult_band in (band, band * 2.0, band * 4.0, 10.0):
        lo_q = ideal_q * max(0.25, 1.0 - mult_band)
        hi_q = ideal_q * (1.0 + mult_band)
        pool = [(i, p) for i, p in eligible if lo_q <= p <= hi_q]
        if len(pool) < best_s:
            pool = eligible

        # Deterministic scan across small combinations near pool center
        n_pool = len(pool)
        center = min(range(n_pool), key=lambda idx: abs(pool[idx][1] - ideal_q))
        # Generate candidate starting offsets around center
        offsets = sorted(range(n_pool - best_s + 1), key=lambda idx: abs(idx + best_s // 2 - center))
        for start in offsets[:32]:
            # Take s-1 primes from start, stride 1..3, and match last prime to a_target
            for stride in (1, 2):
                chosen_idx = []
                chosen_p = []
                pos = start
                prod_prev = 1
                used = set()
                ok = True
                for _ in range(best_s - 1):
                    while pos < n_pool and pos in used:
                        pos += 1
                    if pos >= n_pool:
                        ok = False
                        break
                    used.add(pos)
                    chosen_idx.append(pool[pos][0])
                    chosen_p.append(pool[pos][1])
                    prod_prev *= pool[pos][1]
                    pos += stride
                if not ok:
                    continue
                rem_target = max(min_e, a_target / prod_prev)
                # Pick closest unused eligible prime to rem_target
                used_fb = set(chosen_idx)
                # Search eligible around rem_target via binary search
                lo, hi = 0, len(eligible) - 1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if eligible[mid][1] < rem_target:
                        lo = mid + 1
                    else:
                        hi = mid
                for delta_off in range(len(eligible)):
                    for sign in (0, 1, -1) if delta_off == 0 else (1, -1):
                        cand_pos = lo + sign * delta_off
                        if 0 <= cand_pos < len(eligible):
                            fi, fp = eligible[cand_pos]
                            if fi not in used_fb:
                                key = tuple(sorted(chosen_p + [fp]))
                                if key not in seen_a:
                                    return chosen_p + [fp], chosen_idx + [fi]
                                # Try next offset if seen
                                break
    return None


def _build_polynomial_batch(
    nk: int,
    a_primes: list[int],
    a_fb_indices: list[int],
    fb: list[int],
    fb_roots: list[int],
    sieve_fb_indices: np.ndarray,
    sieve_primes_32: np.ndarray,
    sieve_roots_32: np.ndarray,
    M: int,
) -> dict[str, Any]:
    """Compute a, B[0..s-1], initial roots s1/s2, and Gray-code delta arrays."""
    s = len(a_primes)
    a = 1
    for q in a_primes:
        a *= q

    B: list[int] = []
    for q, fb_idx in zip(a_primes, a_fb_indices):
        t_q = fb_roots[fb_idx]
        a_over_q = a // q
        gamma = (t_q * pow(a_over_q, -1, q)) % q
        if gamma > (q >> 1):
            gamma = q - gamma
        B.append(a_over_q * gamma)

    b0 = sum(B)
    # Build sieve-array excluding any prime dividing a (if any slipped into sieve_fb_indices)
    a_set = set(a_fb_indices)
    keep_mask = np.array([int(fi) not in a_set for fi in sieve_fb_indices], dtype=bool)
    p_arr = sieve_primes_32[keep_mask]
    t_arr = sieve_roots_32[keep_mask]
    fi_arr = sieve_fb_indices[keep_mask]

    n_s = len(p_arr)
    a_inv = np.empty(n_s, dtype=np.int64)
    p_list = p_arr.tolist()
    for idx, p in enumerate(p_list):
        a_inv[idx] = pow(a % p, -1, p)

    p_64 = p_arr.astype(np.int64)
    t_64 = t_arr.astype(np.int64)
    b0_mod = np.array([b0 % p for p in p_list], dtype=np.int64)
    m_mod = np.array([M % p for p in p_list], dtype=np.int64)

    s1 = ((t_64 - b0_mod) * a_inv + m_mod) % p_64
    s2 = ((-t_64 - b0_mod) * a_inv + m_mod) % p_64

    deltas = np.empty((max(0, s - 1), n_s), dtype=np.int32)
    for v in range(max(0, s - 1)):
        two_bv_mod = np.array([(2 * B[v]) % p for p in p_list], dtype=np.int64)
        deltas[v] = ((two_bv_mod * a_inv) % p_64).astype(np.int32)

    return {
        "a": a,
        "a_primes": a_primes,
        "a_fb_indices": a_fb_indices,
        "B": B,
        "b0": b0,
        "s": s,
        "sieve_fb_indices": fi_arr,
        "primes": p_arr,
        "neg_s1": None,
        "s1": s1.astype(np.int32),
        "s2": s2.astype(np.int32),
        "deltas": deltas,
        "keep_mask": keep_mask,
    }


def _split_apex_siqs(
    m: int,
    timeout_s: float,
    cfg: ApexSIQSConfig,
) -> tuple[int | None, dict[str, Any], bool]:
    t_start = time.perf_counter()
    deadline = t_start + timeout_s
    t_setup_start = t_start

    # 1. Parameterized Knuth-Schroeppel multiplier
    k = 1
    if cfg.use_multiplier:
        k, early_fac = choose_multiplier(
            m,
            max_k=cfg.ks_max_k,
            prime_bound=cfg.ks_prime_bound,
            pen=cfg.ks_pen,
            w2=cfg.ks_w2,
        )
        if early_fac is not None:
            return early_fac, {"t_setup": time.perf_counter() - t_setup_start, "k": k}, False

    nk = k * m
    bits = nk.bit_length()
    ln_nk = math.log(nk)
    ln_ln_nk = math.log(max(ln_nk, 2.0))
    L_val = math.sqrt(ln_nk * ln_ln_nk)

    # 2. Factor base & sieve interval M sizing
    fb_target = int(round(cfg.fb_scale * math.exp(cfg.fb_exp * L_val)))
    fb_target = max(24, min(30000, fb_target))
    if bits <= 48:
        fb_target = max(fb_target, 32)

    fb, fb_roots, direct_p = _build_factor_base(nk, m, k, fb_target)
    if direct_p is not None:
        return direct_p, {"t_setup": time.perf_counter() - t_setup_start, "k": k}, False

    fb_size = len(fb)
    B_bound = fb[-1]
    num_segments = max(1, cfg.num_segments)
    M_raw = int(round(cfg.sieve_scale * math.exp(cfg.sieve_exp * L_val)))
    M_raw = max(2048, min(262144, M_raw))
    align = max(64, num_segments)
    M = ((M_raw + align - 1) // align) * align
    sieve_len = 2 * M
    seg_len = sieve_len // num_segments

    # Split FB into skipped small primes (< small_prime_skip) and sieved odd primes
    skip_cut = max(3, cfg.small_prime_skip)
    small_fb_indices: list[int] = []
    sieve_fb_idx_list: list[int] = []
    small_skip_bits = 1.0  # expected 2-adic contribution for p=2
    for i in range(1, fb_size):
        p = fb[i]
        if p < skip_cut:
            small_fb_indices.append(i)
            mult = 1.0 if (k % p == 0) else 2.0
            small_skip_bits += mult * math.log2(p) / (p - 1)
        else:
            sieve_fb_idx_list.append(i)

    if not sieve_fb_idx_list:
        # Ensure at least largest primes are sieved if fb is tiny
        sieve_fb_idx_list = list(range(1, fb_size))
        small_fb_indices = []
        small_skip_bits = 1.0

    all_sieve_fi = np.array(sieve_fb_idx_list, dtype=np.int32)
    all_sieve_primes = np.array([fb[i] for i in sieve_fb_idx_list], dtype=np.int32)
    all_sieve_roots = np.array([fb_roots[i] for i in sieve_fb_idx_list], dtype=np.int32)
    log_scale = 8
    all_sieve_logp = np.round(np.log2(all_sieve_primes) * log_scale).astype(np.uint16)

    # Large-prime bounds and threshold fudge
    lp1_bound = min(int(B_bound * cfg.lp1_mult), B_bound * B_bound - 1) if cfg.use_1lp else B_bound
    if cfg.use_1lp and cfg.lp1_mult >= B_bound:
        lp1_bound = int(B_bound * cfg.lp1_mult)
    b_sq = B_bound * B_bound
    if cfg.use_2lp and cfg.use_1lp:
        lp2_bound = min(lp1_bound * lp1_bound, int(b_sq * cfg.lp2_mult))
    else:
        lp2_bound = lp1_bound

    if cfg.use_2lp and cfg.use_1lp:
        lp_fudge = math.log2(max(lp1_bound, B_bound)) + 1.5
    elif cfg.use_1lp:
        lp_fudge = math.log2(max(lp1_bound, B_bound))
    else:
        lp_fudge = math.log2(B_bound) + 1.0
    total_fudge_bits = small_skip_bits + lp_fudge + cfg.threshold_fudge

    target_full_rels = fb_size + 1 + cfg.oversampling
    full_relations: list[RelationPayload] = []
    seen_x: set[int] = set()
    seen_a: set[tuple[int, ...]] = set()
    lp_graph = LargePrimeGraph(m) if (cfg.use_1lp or cfg.use_2lp) else None

    use_native = cfg.backend == "native" and NATIVE_SIEVE_AVAILABLE
    sieve_buf = None if use_native else np.empty(sieve_len, dtype=np.uint16)
    out_c_buf = np.empty(sieve_len, dtype=np.int32) if use_native else None
    seg_thresh_arr = np.empty(num_segments, dtype=np.uint16)

    t_setup = time.perf_counter() - t_setup_start
    t_sieve = 0.0
    t_trial_div = 0.0
    t_2lp_split = 0.0
    t_linalg = 0.0
    n_a_polys = 0
    n_polys = 0
    n_survivors = 0
    n_full_direct = 0
    n_1lp_cycles = 0
    n_2lp_cycles = 0

    a_target = max(cfg.min_a_prime, math.isqrt(2 * nk) // M)

    def _collect_relations(stop_at: int) -> bool:
        nonlocal t_setup, t_sieve, t_trial_div, t_2lp_split
        nonlocal n_a_polys, n_polys, n_survivors, n_full_direct, n_1lp_cycles, n_2lp_cycles

        while len(full_relations) < stop_at:
            if time.perf_counter() >= deadline:
                return True

            t0 = time.perf_counter()
            chosen = _choose_a_primes(fb, k, a_target, cfg.min_a_prime, cfg.a_prime_band, seen_a)
            if chosen is None:
                return False
            a_primes, a_fb_idx = chosen
            seen_a.add(tuple(sorted(a_primes)))
            n_a_polys += 1

            batch = _build_polynomial_batch(
                nk=nk,
                a_primes=a_primes,
                a_fb_indices=a_fb_idx,
                fb=fb,
                fb_roots=fb_roots,
                sieve_fb_indices=all_sieve_fi,
                sieve_primes_32=all_sieve_primes,
                sieve_roots_32=all_sieve_roots,
                M=M,
            )
            a_val = batch["a"]
            B_vec = batch["B"]
            b_val = batch["b0"]
            s_cnt = batch["s"]
            sieve_fi = batch["sieve_fb_indices"]
            primes_32 = batch["primes"]
            s1_32 = batch["s1"]
            s2_32 = batch["s2"]
            deltas = batch["deltas"]
            logp_arr = all_sieve_logp[batch["keep_mask"]]
            n_sieve_p = len(primes_32)
            primes_list = primes_32.tolist()
            sieve_fi_list = sieve_fi.tolist()
            a_pairs = [(fi, 1) for fi in a_fb_idx]
            a_mask_base = 0
            for fi in a_fb_idx:
                a_mask_base ^= 1 << (fi + 1)
            t_setup += time.perf_counter() - t0

            num_gray = 1 << max(0, s_cnt - 1)
            gray_prev = 0

            for j in range(num_gray):
                if time.perf_counter() >= deadline:
                    return True
                if j > 0:
                    t0_g = time.perf_counter()
                    gray_curr = j ^ (j >> 1)
                    diff_bit = gray_prev ^ gray_curr
                    v = diff_bit.bit_length() - 1
                    dv = deltas[v]
                    if (gray_curr >> v) & 1:
                        b_val -= 2 * B_vec[v]
                        s1_32 += dv
                        np.subtract(s1_32, primes_32, out=s1_32, where=(s1_32 >= primes_32))
                        s2_32 += dv
                        np.subtract(s2_32, primes_32, out=s2_32, where=(s2_32 >= primes_32))
                    else:
                        b_val += 2 * B_vec[v]
                        s1_32 -= dv
                        np.add(s1_32, primes_32, out=s1_32, where=(s1_32 < 0))
                        s2_32 -= dv
                        np.add(s2_32, primes_32, out=s2_32, where=(s2_32 < 0))
                    gray_prev = gray_curr
                    t_setup += time.perf_counter() - t0_g

                c_val = (b_val * b_val - nk) // a_val
                two_b = 2 * b_val
                n_polys += 1

                # Compute per-segment root-aware thresholds
                t_sv0 = time.perf_counter()
                for seg in range(num_segments):
                    seg_start = seg * seg_len
                    seg_end = sieve_len if seg == num_segments - 1 else (seg + 1) * seg_len
                    x_lo = seg_start - M
                    x_hi = seg_end - 1 - M
                    x_mid = (x_lo + x_hi) >> 1
                    q_lo = abs((a_val * x_lo + two_b) * x_lo + c_val)
                    q_mid = abs((a_val * x_mid + two_b) * x_mid + c_val)
                    q_hi = abs((a_val * x_hi + two_b) * x_hi + c_val)
                    q_max = max(q_lo, q_mid, q_hi, 2)
                    th = int(round((math.log2(q_max) - total_fudge_bits) * log_scale))
                    seg_thresh_arr[seg] = max(0, min(65535, th))

                if use_native:
                    cands = sieve_blocked_c(
                        sieve_len=sieve_len,
                        block_size=cfg.block_size,
                        primes=primes_32,
                        s1=s1_32,
                        s2=s2_32,
                        logp=logp_arr,
                        seg_thresh=seg_thresh_arr,
                        out_buf=out_c_buf,
                    )
                else:
                    assert sieve_buf is not None
                    sieve_buf.fill(0)
                    s1_l = s1_32.tolist()
                    s2_l = s2_32.tolist()
                    lp_l = logp_arr.tolist()
                    for idx_p in range(n_sieve_p):
                        p = primes_list[idx_p]
                        r1 = s1_l[idx_p]
                        r2 = s2_l[idx_p]
                        lp = lp_l[idx_p]
                        sieve_buf[r1::p] += lp
                        if r2 != r1:
                            sieve_buf[r2::p] += lp
                    if num_segments == 1:
                        cands = np.flatnonzero(sieve_buf >= int(seg_thresh_arr[0])).astype(np.int32)
                    else:
                        parts = []
                        for seg in range(num_segments):
                            lo = seg * seg_len
                            hi = sieve_len if seg == num_segments - 1 else (seg + 1) * seg_len
                            th = int(seg_thresh_arr[seg])
                            parts.append(lo + np.flatnonzero(sieve_buf[lo:hi] >= th))
                        cands = np.concatenate(parts).astype(np.int32)

                t_sieve += time.perf_counter() - t_sv0
                n_cands = int(cands.shape[0])
                if n_cands == 0:
                    continue
                n_survivors += n_cands

                # Vectorized 32-bit root-residue matching for trial division
                t_td0 = time.perf_counter()
                cand_list = cands.tolist()
                if cfg.vectorized_td and n_sieve_p > 0:
                    s1_row = s1_32[None, :]
                    s2_row = s2_32[None, :]
                    p_row = primes_32[None, :]
                    cand_col = cands[:, None]
                    # Process in chunks of 256 survivors to stay cache-friendly with 1 modulo/prime
                    rows_cols: list[list[int]] = [[] for _ in range(n_cands)]
                    for start_c in range(0, n_cands, 256):
                        end_c = min(n_cands, start_c + 256)
                        cm = cand_col[start_c:end_c] % p_row
                        h = (cm == s1_row) | (cm == s2_row)
                        nz_r, nz_c = np.nonzero(h)
                        for rr, cc_idx in zip(nz_r.tolist(), nz_c.tolist()):
                            rows_cols[start_c + rr].append(cc_idx)
                else:
                    s1_l = s1_32.tolist()
                    s2_l = s2_32.tolist()
                    rows_cols = []
                    for c_off in cand_list:
                        cols = []
                        for idx_p in range(n_sieve_p):
                            p = primes_list[idx_p]
                            xm = c_off % p
                            if xm == s1_l[idx_p] or xm == s2_l[idx_p]:
                                cols.append(idx_p)
                        rows_cols.append(cols)

                for c_idx, c_off in enumerate(cand_list):
                    x = c_off - M
                    X = (a_val * x + b_val) % m
                    x_key = min(X, m - X)
                    if x_key in seen_x:
                        continue

                    val = (a_val * x + two_b) * x + c_val
                    if val == 0:
                        continue

                    mask = a_mask_base
                    if val < 0:
                        mask |= 1
                        rem = -val
                    else:
                        rem = val

                    exp_map: dict[int, int] = dict(a_pairs)

                    # Extract power of 2 in O(1)
                    tz = (rem & -rem).bit_length() - 1
                    if tz:
                        rem >>= tz
                        exp_map[0] = tz
                        if tz & 1:
                            mask ^= 2

                    # Divide skipped small primes
                    for fi in small_fb_indices:
                        p = fb[fi]
                        if rem % p == 0:
                            cnt = 0
                            while rem % p == 0:
                                rem //= p
                                cnt += 1
                            exp_map[fi] = exp_map.get(fi, 0) + cnt
                            if cnt & 1:
                                mask ^= 1 << (fi + 1)
                            if rem == 1:
                                break

                    # Divide a-primes (if they divide Q(x) additionally)
                    if rem > 1:
                        for fi in a_fb_idx:
                            p = fb[fi]
                            if rem % p == 0:
                                cnt = 0
                                while rem % p == 0:
                                    rem //= p
                                    cnt += 1
                                exp_map[fi] = exp_map.get(fi, 0) + cnt
                                if cnt & 1:
                                    mask ^= 1 << (fi + 1)
                                if rem == 1:
                                    break

                    # Divide only matched sieved primes
                    if rem > 1:
                        for p_col in rows_cols[c_idx]:
                            p = primes_list[p_col]
                            if rem % p == 0:
                                fi = sieve_fi_list[p_col]
                                cnt = 0
                                while rem % p == 0:
                                    rem //= p
                                    cnt += 1
                                exp_map[fi] = exp_map.get(fi, 0) + cnt
                                if cnt & 1:
                                    mask ^= 1 << (fi + 1)
                                if rem == 1:
                                    break

                    if rem == 1:
                        seen_x.add(x_key)
                        full_relations.append(
                            RelationPayload(
                                x_mod=X,
                                mask=mask,
                                pairs=tuple(sorted(exp_map.items())),
                                y_extra=1,
                                u=1,
                                v=1,
                            )
                        )
                        n_full_direct += 1
                        if len(full_relations) >= stop_at:
                            t_trial_div += time.perf_counter() - t_td0
                            return False
                        continue

                    if lp_graph is None or rem > lp2_bound:
                        continue

                    # 1LP check
                    if rem <= lp1_bound:
                        if rem < b_sq or is_probable_prime(rem):
                            seen_x.add(x_key)
                            partial = RelationPayload(
                                x_mod=X,
                                mask=mask,
                                pairs=tuple(sorted(exp_map.items())),
                                y_extra=1,
                                u=1,
                                v=rem,
                            )
                            emitted, was_2lp = lp_graph.add_partial(partial)
                            if emitted is not None:
                                full_relations.append(emitted)
                                if was_2lp:
                                    n_2lp_cycles += 1
                                else:
                                    n_1lp_cycles += 1
                                if len(full_relations) >= stop_at:
                                    t_trial_div += time.perf_counter() - t_td0
                                    return False
                        continue

                    # 2LP check (rem in (lp1_bound, lp2_bound])
                    if cfg.use_2lp and rem >= b_sq:
                        # Fast composite gate via Fermat base-2 check
                        if pow(2, rem - 1, rem) == 1 and is_probable_prime(rem):
                            continue
                        t_2lp0 = time.perf_counter()
                        split_q = _fast_brent_split(rem, cfg.lp2_rho_steps)
                        t_2lp_split += time.perf_counter() - t_2lp0
                        if split_q is not None:
                            q1 = split_q
                            q2 = rem // split_q
                            if q1 > q2:
                                q1, q2 = q2, q1
                            if (
                                1 < q1 <= lp1_bound
                                and 1 < q2 <= lp1_bound
                                and (q1 < b_sq or is_probable_prime(q1))
                                and (q2 < b_sq or is_probable_prime(q2))
                            ):
                                seen_x.add(x_key)
                                partial = RelationPayload(
                                    x_mod=X,
                                    mask=mask,
                                    pairs=tuple(sorted(exp_map.items())),
                                    y_extra=1,
                                    u=q1,
                                    v=q2,
                                )
                                emitted, _ = lp_graph.add_partial(partial)
                                if emitted is not None:
                                    full_relations.append(emitted)
                                    n_2lp_cycles += 1
                                    if len(full_relations) >= stop_at:
                                        t_trial_div += time.perf_counter() - t_td0
                                        return False

                t_trial_div += time.perf_counter() - t_td0

        return False

    def _build_stats() -> dict[str, Any]:
        return {
            "backend": "native" if use_native else "numpy",
            "k": k,
            "fb_size": fb_size,
            "sieve_M": M,
            "t_setup": t_setup,
            "t_sieve": t_sieve,
            "t_trial_div": t_trial_div,
            "t_2lp_split": t_2lp_split,
            "t_linalg": t_linalg,
            "n_a_polys": n_a_polys,
            "n_polys": n_polys,
            "n_survivors": n_survivors,
            "n_full_direct": n_full_direct,
            "n_1lp_cycles": n_1lp_cycles,
            "n_2lp_cycles": n_2lp_cycles,
            "n_total_rels": len(full_relations),
        }

    goal = target_full_rels
    while True:
        timed_out = _collect_relations(goal)
        if timed_out:
            return None, _build_stats(), True
        if len(full_relations) < goal and not full_relations:
            return None, _build_stats(), False

        t_la0 = time.perf_counter()
        masks = [r.mask for r in full_relations]
        for dep in solve_gf2_nullspace(masks, use_sge=cfg.use_sge):
            if time.perf_counter() >= deadline:
                t_linalg += time.perf_counter() - t_la0
                return None, _build_stats(), True
            x_prod = 1
            y_prod = 1
            exp_sums: dict[int, int] = {}
            for r_idx in dep:
                rel = full_relations[r_idx]
                x_prod = (x_prod * rel.x_mod) % m
                if rel.y_extra != 1:
                    y_prod = (y_prod * rel.y_extra) % m
                for fi, cnt in rel.pairs:
                    exp_sums[fi] = exp_sums.get(fi, 0) + cnt
            for fi, total_e in exp_sums.items():
                if total_e:
                    y_prod = (y_prod * pow(fb[fi], total_e >> 1, m)) % m
            g = math.gcd(x_prod - y_prod, m)
            if 1 < g < m:
                t_linalg += time.perf_counter() - t_la0
                return g, _build_stats(), False
            g = math.gcd(x_prod + y_prod, m)
            if 1 < g < m:
                t_linalg += time.perf_counter() - t_la0
                return g, _build_stats(), False

        t_linalg += time.perf_counter() - t_la0
        # Need a few more relations if all dependencies yielded trivial gcd
        goal = len(full_relations) + 8


def apex_siqs_solve(
    n: int,
    timeout_s: float = 30.0,
    config: ApexSIQSConfig | None = None,
    algorithm_name: str | None = None,
) -> FactorResult:
    """Factor `n` completely using APEX-SIQS with the given configuration."""
    cfg = config or APEX_PY_DEFAULT_CONFIG
    algo = algorithm_name or f"apex_siqs_{cfg.backend}"
    res = factor_complete(
        n,
        lambda m, rem_t: _split_apex_siqs(m, rem_t, cfg),
        timeout_s=timeout_s,
        algorithm=algo,
    )
    res.stats["config"] = asdict(cfg)
    return res


def apex_siqs_v0(n: int, timeout_s: float = 30.0) -> FactorResult:
    """Unoptimized SIQS ablation baseline (no KS mult, no 1LP/2LP, flat thresh, no SGE)."""
    return apex_siqs_solve(n, timeout_s=timeout_s, config=APEX_V0_CONFIG, algorithm_name="apex_siqs_v0")


def apex_siqs_py(
    n: int, timeout_s: float = 30.0, config: ApexSIQSConfig | None = None
) -> FactorResult:
    """Pure Python + NumPy APEX-SIQS."""
    cfg = config if config is not None else APEX_PY_DEFAULT_CONFIG
    if cfg.backend != "numpy":
        cfg = ApexSIQSConfig(**{**asdict(cfg), "backend": "numpy"})
    return apex_siqs_solve(n, timeout_s=timeout_s, config=cfg, algorithm_name="apex_siqs_py")


def apex_siqs_native(
    n: int, timeout_s: float = 30.0, config: ApexSIQSConfig | None = None
) -> FactorResult:
    """APEX-SIQS with L1-cache-blocked C99 sieve backend."""
    cfg = config if config is not None else APEX_NATIVE_DEFAULT_CONFIG
    if cfg.backend != "native":
        cfg = ApexSIQSConfig(**{**asdict(cfg), "backend": "native"})
    return apex_siqs_solve(n, timeout_s=timeout_s, config=cfg, algorithm_name="apex_siqs_native")
