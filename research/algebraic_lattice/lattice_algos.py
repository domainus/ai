"""Exact Gram-matrix LLL, Schnorr-Euchner SVP, short-vector enumeration,
and Ducas alternating primal/dual block reduction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from typing import List, Tuple

import numpy as np


def gram_to_float(G: np.ndarray) -> np.ndarray:
    """Convert exact object/int Gram matrix to float64 safely."""
    n = G.shape[0]
    out = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            out[i, j] = float(G[i, j])
    return out


def ldl_gram(G_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Gram-Schmidt (mu, B) directly from symmetric positive-definite Gram matrix G.

    Returns (mu, B) such that G = mu^T @ diag(B) @ mu where mu is upper unitriangular:
        b_j = b_j^* + sum_{i < j} mu[i, j] b_i^*
        B[i] = ||b_i^*||^2.
    """
    n = G_f.shape[0]
    mu = np.eye(n, dtype=np.float64)
    B = np.zeros(n, dtype=np.float64)
    for j in range(n):
        if j > 0:
            # Solve lower-triangular system for col j using already computed mu[:j, :j] and B[:j]
            for i in range(j):
                if i == 0:
                    mu[0, j] = G_f[0, j] / B[0]
                else:
                    s = G_f[i, j] - float(np.dot(mu[:i, i] * B[:i], mu[:i, j]))
                    mu[i, j] = s / B[i]
            s = G_f[j, j] - float(np.dot(mu[:j, j] ** 2, B[:j]))
        else:
            s = G_f[0, 0]
        B[j] = max(s, 1e-15)
    return mu, B


def lll_gram(
    G_in: np.ndarray, delta: float = 0.99, max_swaps: int = 200_000
) -> Tuple[np.ndarray, np.ndarray]:
    """Gram-matrix LLL reduction maintaining exact integer unimodular transform U.

    Works on either dtype=object (arbitrary precision int) or int64/float64 Gram matrices.
    Returns (G_red, U) where G_red = U^T @ G_in @ U and det(U) = +/- 1.
    """
    n = G_in.shape[0]
    is_exact = G_in.dtype == object or np.issubdtype(G_in.dtype, np.integer)
    if is_exact:
        U = np.eye(n, dtype=object)
    else:
        U = np.eye(n, dtype=np.int64)

    if n <= 1:
        G_ret = (
            np.array([[int(G_in[i, j]) for j in range(n)] for i in range(n)], dtype=object)
            if is_exact
            else G_in.astype(np.float64).copy()
        )
        return G_ret, U

    G_f = gram_to_float(G_in)
    # Normalize scale to avoid float64 overflow on large unreduced Gram matrices
    scale = float(np.max(np.abs(G_f)))
    if scale > 1e100 or scale < 1e-100:
        G_f = G_f / scale
    else:
        scale = 1.0
    mu, B = ldl_gram(G_f)

    def size_reduce(k: int, j: int) -> None:
        q = int(round(mu[j, k]))
        if q == 0:
            return
        if is_exact:
            U[:, k] = U[:, k] - q * U[:, j]
        else:
            U[:, k] -= q * U[:, j]
        G_f[:, k] -= q * G_f[:, j]
        G_f[k, :] -= q * G_f[j, :]
        mu[: j + 1, k] -= q * mu[: j + 1, j]

    k = 1
    swaps = 0
    while k < n and swaps < max_swaps:
        for j in range(k - 1, -1, -1):
            if abs(mu[j, k]) > 0.5:
                size_reduce(k, j)
        if B[k] >= (delta - mu[k - 1, k] ** 2) * B[k - 1]:
            k += 1
        else:
            U[:, [k - 1, k]] = U[:, [k, k - 1]]
            G_f[:, [k - 1, k]] = G_f[:, [k, k - 1]]
            G_f[[k - 1, k], :] = G_f[[k, k - 1], :]
            # Fast local Givens-like Gram-Schmidt update for swap of k-1 and k
            mu_old = mu[k - 1, k]
            B_new_prev = B[k] + (mu_old ** 2) * B[k - 1]
            if B_new_prev <= 1e-15:
                mu, B = ldl_gram(G_f)
            else:
                mu[k - 1, k] = mu_old * B[k - 1] / B_new_prev
                B[k] = B[k - 1] * B[k] / B_new_prev
                B[k - 1] = B_new_prev
                if k - 1 > 0:
                    tmp = mu[: k - 1, k - 1].copy()
                    mu[: k - 1, k - 1] = mu[: k - 1, k]
                    mu[: k - 1, k] = tmp
                if k + 1 < n:
                    t1 = mu[k - 1, k + 1 :].copy()
                    t2 = mu[k, k + 1 :].copy()
                    mu[k - 1, k + 1 :] = t2 + mu[k - 1, k] * (t1 - mu_old * t2)
                    mu[k, k + 1 :] = t1 - mu_old * t2
            k = max(k - 1, 1)
            swaps += 1

    if is_exact:
        G_exact = np.array([[int(G_in[i, j]) for j in range(n)] for i in range(n)], dtype=object)
        return U.T @ G_exact @ U, U
    return G_f * scale, U


def exact_svp_gram(
    G_in: np.ndarray,
    use_lll: bool = True,
    max_nodes: int = 2_000_000,
) -> Tuple[np.ndarray, float]:
    """Solve exact SVP on a lattice specified by its Gram matrix G_in.

    Uses LLL preprocessing followed by Schnorr-Euchner depth-first enumeration.
    Returns (coord_vec, norm_sq) in the original basis of G_in.
    """
    n = G_in.shape[0]
    if n == 0:
        raise ValueError("Empty Gram matrix")
    if n == 1:
        return np.array([1], dtype=object), float(G_in[0, 0])

    if use_lll:
        G_red, U = lll_gram(G_in, delta=0.99)
    else:
        G_red = G_in
        U = np.eye(n, dtype=object)

    G_f = gram_to_float(G_red)
    mu, B = ldl_gram(G_f)

    # Initial upper bound from shortest reduced basis vector
    best_idx = int(np.argmin(np.diag(G_f)))
    best_norm_sq = float(G_f[best_idx, best_idx])
    best_x = np.zeros(n, dtype=np.int64)
    best_x[best_idx] = 1

    # Schnorr-Euchner iterative enumeration over x in Z^n \ {0}
    # Squared norm of sum_i x_i b_i = sum_{i=0}^{n-1} B[i] * (x_i + sum_{j>i} mu[i,j] x_j)^2
    eps = 1e-9
    rho = np.zeros(n + 1, dtype=np.float64)
    x = np.zeros(n, dtype=np.int64)
    c = np.zeros(n, dtype=np.float64)
    step = np.zeros(n, dtype=np.int64)
    # Track last nonzero index for symmetry breaking (first nonzero from top > 0)
    k = 0
    x[0] = 1
    last_nonzero = 0
    nodes = 0

    # Clean recursive Schnorr-Euchner (very fast for n <= 40)
    best = [best_norm_sq, best_x.copy()]

    def dfs(level: int, partial_norm: float, nonzero_above: bool) -> None:
        nonlocal nodes
        if nodes >= max_nodes:
            return
        nodes += 1

        center = 0.0
        for j in range(level + 1, n):
            if x[j] != 0:
                center -= mu[level, j] * x[j]

        if not nonzero_above and level == 0:
            # Avoid zero vector and symmetry x <-> -x: only x[0] >= 1
            val = 1
            while True:
                diff = val - center
                new_norm = partial_norm + B[0] * diff * diff
                if new_norm >= best[0] * (1.0 - eps):
                    break
                x[0] = val
                best[0] = new_norm
                best[1] = x.copy()
                val += 1
            x[0] = 0
            return

        r0 = int(round(center))
        # Generate integer candidates in Schnorr-Euchner zigzag order around center
        if not nonzero_above:
            # First nonzero from top: force x[level] >= 0 (0 stays not-nonzero, >=1 sets nonzero)
            # First try 0 (if level > 0)
            if level > 0:
                diff0 = -center  # center is 0 here since all x[j]=0 for j>level
                x[level] = 0
                dfs(level - 1, partial_norm, False)
            val = 1
            while True:
                new_norm = partial_norm + B[level] * (val * val)
                if new_norm >= best[0] * (1.0 - eps):
                    break
                x[level] = val
                if level == 0:
                    best[0] = new_norm
                    best[1] = x.copy()
                else:
                    dfs(level - 1, new_norm, True)
                val += 1
            x[level] = 0
            return

        # General case: nonzero_above is True, search zigzag around center
        # Determine initial direction toward center
        d_sign = 1 if center >= r0 else -1
        delta_k = 0
        while True:
            val = r0 + delta_k
            diff = val - center
            new_norm = partial_norm + B[level] * diff * diff
            if new_norm >= best[0] * (1.0 - eps):
                break
            x[level] = val
            if level == 0:
                best[0] = new_norm
                best[1] = x.copy()
            else:
                dfs(level - 1, new_norm, True)
            # Next zigzag offset: 0, +s, -s, +2s, -2s, ...
            if delta_k == 0:
                delta_k = d_sign
            elif (delta_k > 0 and d_sign > 0) or (delta_k < 0 and d_sign < 0):
                delta_k = -delta_k
            else:
                delta_k = -delta_k + d_sign
        x[level] = 0

    dfs(n - 1, 0.0, False)

    # Map back to original coordinates
    x_best_obj = np.array([int(v) for v in best[1]], dtype=object)
    orig_vec = U @ x_best_obj
    # Compute exact norm in original basis
    is_exact = G_in.dtype == object or np.issubdtype(G_in.dtype, np.integer)
    if is_exact:
        exact_nsq = int(orig_vec @ G_in @ orig_vec)
        return orig_vec, float(exact_nsq)
    else:
        orig_f = np.array([float(v) for v in orig_vec], dtype=np.float64)
        return orig_vec, float(orig_f @ G_in @ orig_f)


def enumerate_short_vectors_gram(
    G_in: np.ndarray,
    bound_sq: float,
    max_vectors: int = 5000,
) -> List[Tuple[np.ndarray, float]]:
    """Enumerate all nonzero lattice vectors (up to sign) with v^T G_in v <= bound_sq."""
    n = G_in.shape[0]
    G_red, U = lll_gram(G_in, delta=0.99)
    G_f = gram_to_float(G_red)
    mu, B = ldl_gram(G_f)

    x = np.zeros(n, dtype=np.int64)
    results: List[Tuple[np.ndarray, float]] = []
    tol = bound_sq * (1.0 + 1e-7) + 1e-9

    def dfs(level: int, partial_norm: float, nonzero_above: bool) -> None:
        if len(results) >= max_vectors:
            return
        center = 0.0
        for j in range(level + 1, n):
            if x[j] != 0:
                center -= mu[level, j] * x[j]

        if not nonzero_above:
            if level > 0:
                x[level] = 0
                dfs(level - 1, partial_norm, False)
            val = 1
            while True:
                new_norm = partial_norm + B[level] * (val * val)
                if new_norm > tol:
                    break
                x[level] = val
                if level == 0:
                    x_obj = np.array([int(v) for v in x], dtype=object)
                    orig = U @ x_obj
                    results.append((orig, new_norm))
                    if len(results) >= max_vectors:
                        break
                else:
                    dfs(level - 1, new_norm, True)
                val += 1
            x[level] = 0
            return

        r0 = int(round(center))
        d_sign = 1 if center >= r0 else -1
        delta_k = 0
        while True:
            val = r0 + delta_k
            diff = val - center
            new_norm = partial_norm + B[level] * diff * diff
            if new_norm > tol:
                break
            x[level] = val
            if level == 0:
                x_obj = np.array([int(v) for v in x], dtype=object)
                orig = U @ x_obj
                results.append((orig, new_norm))
                if len(results) >= max_vectors:
                    break
            else:
                dfs(level - 1, new_norm, True)
            if delta_k == 0:
                delta_k = d_sign
            elif (delta_k > 0 and d_sign > 0) or (delta_k < 0 and d_sign < 0):
                delta_k = -delta_k
            else:
                delta_k = -delta_k + d_sign
        x[level] = 0

    dfs(n - 1, 0.0, False)
    # Recompute exact norms
    is_exact = G_in.dtype == object or np.issubdtype(G_in.dtype, np.integer)
    cleaned = []
    for v, _ in results:
        if is_exact:
            nsq = float(int(v @ G_in @ v))
        else:
            vf = np.array([float(z) for z in v], dtype=np.float64)
            nsq = float(vf @ G_in @ vf)
        if nsq <= bound_sq + 1e-7:
            cleaned.append((v, nsq))
    cleaned.sort(key=lambda item: item[1])
    return cleaned


def _egcd(a: int, b: int) -> Tuple[int, int, int]:
    """Extended Euclidean algorithm returning (g, x, y) with a*x + b*y = g >= 0."""
    if b == 0:
        return (a, 1, 0) if a >= 0 else (-a, -1, 0)
    g, x1, y1 = _egcd(b, a % b)
    return g, y1, x1 - (a // b) * y1


def unimodular_extend_col(vec: np.ndarray) -> np.ndarray:
    """Given a primitive integer vector c in Z^d, return d x d unimodular W with W[:, 0] = c."""
    d = len(vec)
    c = [int(v) for v in vec]
    g = 0
    for v in c:
        g = gcd(g, abs(v))
    if g == 0:
        raise ValueError("Zero vector cannot be extended to unimodular matrix")
    if g > 1:
        c = [v // g for v in c]

    # Build unimodular M such that M @ c = [1, 0, ..., 0]^T, then W = M^{-1}
    # Maintain both M (left ops) and W = M^{-1} (right inverse ops)
    W = np.eye(d, dtype=object)
    cur = list(c)
    # Pairwise Euclidean reduction from bottom to top into index 0
    for i in range(d - 1, 0, -1):
        if cur[i] == 0:
            continue
        if cur[i - 1] == 0:
            cur[i - 1], cur[i] = cur[i], 0
            # Swap cols i-1 and i in W (inverse of swapping rows in M)
            W[:, [i - 1, i]] = W[:, [i, i - 1]]
            continue
        g_pair, x, y = _egcd(cur[i - 1], cur[i])
        # Row op on cur:
        # [x, y; -cur[i]/g, cur[i-1]/g] @ [cur[i-1]; cur[i]] = [g_pair; 0]
        # Inverse op on cols [i-1, i] of W is right-multiply by
        # [cur[i-1]/g, -y; cur[i]/g, x]
        a = cur[i - 1] // g_pair
        b = cur[i] // g_pair
        col_prev = W[:, i - 1].copy()
        col_curr = W[:, i].copy()
        W[:, i - 1] = a * col_prev + b * col_curr
        W[:, i] = -y * col_prev + x * col_curr
        cur[i - 1] = g_pair
        cur[i] = 0

    if cur[0] < 0:
        W[:, 0] = -W[:, 0]
    # Verify W[:, 0] == c
    assert all(int(W[i, 0]) == c[i] for i in range(d))
    return W


def unimodular_hyperplane_basis(dual_vec: np.ndarray) -> np.ndarray:
    """Given primitive dual vector d in Z^m, return unimodular V (m x m) such that
    the first m-1 columns of V form a Z-basis of {x in Z^m : d^T x = 0}.
    """
    m = len(dual_vec)
    d = [int(v) for v in dual_vec]
    g = 0
    for v in d:
        g = gcd(g, abs(v))
    if g == 0:
        raise ValueError("Zero dual vector")
    if g > 1:
        d = [v // g for v in d]

    # Find unimodular V such that d^T @ V = [0, ..., 0, 1]
    V = np.eye(m, dtype=object)
    cur = list(d)
    # Reduce cur[0..m-2] into cur[m-1] using column ops on V
    for i in range(0, m - 1):
        if cur[i] == 0:
            continue
        if cur[i + 1] == 0:
            cur[i + 1], cur[i] = cur[i], 0
            V[:, [i, i + 1]] = V[:, [i + 1, i]]
            continue
        g_pair, x, y = _egcd(cur[i], cur[i + 1])
        # Want [cur[i], cur[i+1]] @ [a, x; b, y] = [0, g_pair]
        # Set a = -cur[i+1]/g, b = cur[i]/g -> det = a*y - b*x = -(cur[i+1]*y + cur[i]*x)/g = -1
        # Wait: det = -1 is unimodular!
        a = -cur[i + 1] // g_pair
        b = cur[i] // g_pair
        col_i = V[:, i].copy()
        col_next = V[:, i + 1].copy()
        V[:, i] = a * col_i + b * col_next
        V[:, i + 1] = x * col_i + y * col_next
        cur[i] = 0
        cur[i + 1] = g_pair

    if cur[m - 1] < 0:
        V[:, m - 1] = -V[:, m - 1]
    # Verify d^T @ V[:, j] == 0 for j < m-1 and == 1 for j == m-1
    for j in range(m - 1):
        assert sum(d[r] * int(V[r, j]) for r in range(m)) == 0
    assert sum(d[r] * int(V[r, m - 1]) for r in range(m)) == 1
    return V


@dataclass
class DucasTrace:
    """Audit log of Ducas alternating primal/dual block reduction."""

    dimension: int
    prefix_k: int
    tail_beta: int
    max_svp_dim: int
    iterations: int
    found_vector: np.ndarray
    found_norm_sq: float
    det_sq_history: List[float] = field(default_factory=list)
    contraction_ratios: List[float] = field(default_factory=list)
    svp_calls: int = 0


def ducas_block_reduction(
    G_in: np.ndarray,
    k: int,
    target_norm_sq: float,
    max_iters: int = 100,
    initial_lll: bool = True,
) -> DucasTrace:
    """Alternating primal-tail / dual-prefix block reduction (Ducas 2023 & Theorem 1).

    Given a lattice Gram matrix G_in of rank N and split index k (1 <= k < N):
    - Step 1: Primal SVP on projected suffix pi_{k+1}(L) of dimension beta = N - k.
    - Step 2: Dual SVP on prefix Lambda_{k+1} of dimension k + 1.
    - Maximum SVP oracle dimension = max(N - k, k + 1).
    Stops as soon as a vector with norm_sq <= target_norm_sq * (1 + 1e-7) is found
    in Lambda_k (via prefix SVP of dimension k).
    """
    N = G_in.shape[0]
    beta = N - k
    max_svp_dim = max(beta, k + 1)

    is_exact = G_in.dtype == object or np.issubdtype(G_in.dtype, np.integer)
    if is_exact:
        G_orig = np.array([[int(G_in[i, j]) for j in range(N)] for i in range(N)], dtype=object)
    else:
        G_orig = G_in.astype(np.float64).copy()

    if initial_lll:
        G_cur, U = lll_gram(G_orig, delta=0.99)
    else:
        G_cur = G_orig.copy()
        U = np.eye(N, dtype=object)

    det_history: List[float] = []
    ratios: List[float] = []
    svp_calls = 0

    def prefix_det_sq(G_mat: np.ndarray) -> float:
        Gf = gram_to_float(G_mat[:k, :k])
        sign, logdet = np.linalg.slogdet(Gf)
        return float(np.exp(logdet))

    det_prev = prefix_det_sq(G_cur)
    det_history.append(det_prev)

    tol = target_norm_sq * (1.0 + 1e-6) + 1e-9

    # Check if prefix already contains target vector
    G_pref = G_cur[:k, :k]
    c_pref, nsq_pref = exact_svp_gram(G_pref)
    svp_calls += 1
    if nsq_pref <= tol:
        v_found = U[:, :k] @ c_pref
        return DucasTrace(
            dimension=N,
            prefix_k=k,
            tail_beta=beta,
            max_svp_dim=max_svp_dim,
            iterations=0,
            found_vector=v_found,
            found_norm_sq=nsq_pref,
            det_sq_history=det_history,
            contraction_ratios=ratios,
            svp_calls=svp_calls,
        )

    for it in range(1, max_iters + 1):
        # LLL-reduce prefix Lambda_k and suffix independently to keep numbers small
        _, U_p = lll_gram(G_cur[:k, :k], delta=0.99)
        U[:, :k] = U[:, :k] @ U_p
        G_cur = U.T @ G_orig @ U

        # Step 1: Primal SVP on Schur complement pi_{k+1}(L) (dimension beta = N - k)
        G_f = gram_to_float(G_cur)
        G11 = G_f[:k, :k]
        G12 = G_f[:k, k:]
        G22 = G_f[k:, k:]
        G_proj = G22 - G12.T @ np.linalg.solve(G11, G12)
        G_proj = 0.5 * (G_proj + G_proj.T)

        c_tail, _ = exact_svp_gram(G_proj)
        svp_calls += 1
        W_tail = unimodular_extend_col(c_tail)
        U[:, k:] = U[:, k:] @ W_tail
        G_cur = U.T @ G_orig @ U

        # Step 2: Dual SVP on prefix Lambda_{k+1} (dimension k + 1)
        G_k1_f = gram_to_float(G_cur[: k + 1, : k + 1])
        G_dual = np.linalg.inv(G_k1_f)
        G_dual = 0.5 * (G_dual + G_dual.T)

        d_dual, _ = exact_svp_gram(G_dual)
        svp_calls += 1
        V_pref = unimodular_hyperplane_basis(d_dual)
        U[:, : k + 1] = U[:, : k + 1] @ V_pref
        G_cur = U.T @ G_orig @ U

        det_new = prefix_det_sq(G_cur)
        det_history.append(det_new)
        ratios.append(det_new / det_prev if det_prev > 0 else 1.0)
        det_prev = det_new

        # Check prefix Lambda_k for target vector via exact SVP (dim k <= max_svp_dim)
        c_pref, nsq_pref = exact_svp_gram(G_cur[:k, :k])
        svp_calls += 1
        if nsq_pref <= tol:
            v_found = U[:, :k] @ c_pref
            return DucasTrace(
                dimension=N,
                prefix_k=k,
                tail_beta=beta,
                max_svp_dim=max_svp_dim,
                iterations=it,
                found_vector=v_found,
                found_norm_sq=nsq_pref,
                det_sq_history=det_history,
                contraction_ratios=ratios,
                svp_calls=svp_calls,
            )

    # Return best found in prefix if max_iters reached
    c_pref, nsq_pref = exact_svp_gram(G_cur[:k, :k])
    v_found = U[:, :k] @ c_pref
    return DucasTrace(
        dimension=N,
        prefix_k=k,
        tail_beta=beta,
        max_svp_dim=max_svp_dim,
        iterations=max_iters,
        found_vector=v_found,
        found_norm_sq=nsq_pref,
        det_sq_history=det_history,
        contraction_ratios=ratios,
        svp_calls=svp_calls,
    )
