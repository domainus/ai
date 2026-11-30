"""Theorem 2 (Exact Gauge-Orbit Barrier for Linear Cocycle Reductions) and
Higher-Order Automorphism / Subfield Trace-Norm Descent Analysis (Objective 2b).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import sympy as sp
from scipy.linalg import expm, qr

from research.algebraic_lattice.cyclotomic import CyclotomicRing, get_ring


# --- Random compact-group Haar samplers ---

def sample_haar_U(d: int, rng: np.random.Generator) -> np.ndarray:
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = qr(Z)
    diag = np.diag(R)
    Q = Q * (diag / np.abs(diag))
    return Q


def sample_haar_SU(d: int, rng: np.random.Generator) -> np.ndarray:
    U = sample_haar_U(d, rng)
    det = np.linalg.det(U)
    return U / (det ** (1.0 / d))


def sample_haar_USp(g: int, rng: np.random.Generator) -> np.ndarray:
    """Sample from USp(2g) = Sp(2g, C) cap U(2g) via Lie algebra usp(2g) exponentials."""
    A = rng.normal(size=(g, g)) + 1j * rng.normal(size=(g, g))
    A = 0.5 * (A - A.conj().T)
    B = rng.normal(size=(g, g)) + 1j * rng.normal(size=(g, g))
    B = 0.5 * (B + B.T)
    X = np.block([[A, B], [-B.conj(), A.conj()]])
    return expm(X)


def sample_haar_SO(d: int, rng: np.random.Generator) -> np.ndarray:
    Z = rng.normal(size=(d, d))
    Q, R = qr(Z)
    diag = np.sign(np.diag(R))
    diag[diag == 0] = 1.0
    Q = Q * diag
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def sample_haar_O(d: int, rng: np.random.Generator) -> np.ndarray:
    Q = sample_haar_SO(d, rng)
    if rng.random() < 0.5:
        Q[:, 0] = -Q[:, 0]
    return Q


def _real_span_dim(samples: List[np.ndarray], tol: float = 1e-7) -> int:
    """Compute exact real linear span dimension of a list of complex/real tensors."""
    rows = [np.concatenate([s.real.ravel(), s.imag.ravel()]) for s in samples]
    M = np.asarray(rows, dtype=np.float64)
    sv = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(sv > tol))


@dataclass(frozen=True)
class GaugeBarrierSpec:
    """Specification of a Module-LIP group, field type, and Galois automorphism."""

    name: str
    group: str  # "SL", "GL", "Sp"
    rank_d: int
    field_type: str  # "CM" or "totally_real"
    tau_order: int
    hits_conj: bool  # True if sigma_{-1} in <tau> (only meaningful for CM, even tau_order)
    orbit_field_dim: int  # Real field degree of one Galois orbit of places
    theoretical_orbit_dim: int  # Exact real dim of span_R(O_tau) on one orbit
    total_rank_ratio: sp.Rational  # dim(span_R(O_tau)) / (d * n); < 1 means strict dimension reduction!


def theoretical_gauge_barrier_table() -> List[GaugeBarrierSpec]:
    """Complete classification table of Theorem 2 (Gauge-Orbit Dimension Barrier)."""
    return [
        # --- Strictly reducing regimes (ratio < 1) ---
        GaugeBarrierSpec("SL_2 (CM), ord=2, tau!=conj [HAWK]", "SL", 2, "CM", 2, False, 4, 4, sp.Rational(1, 2)),
        GaugeBarrierSpec("SL_2 (CM), tau=conj [Prime m=p!]", "SL", 2, "CM", 2, True, 2, 3, sp.Rational(3, 4)),
        GaugeBarrierSpec("SL_2 (Totally Real), ord=2 [Cascade!]", "SL", 2, "totally_real", 2, False, 2, 2, sp.Rational(1, 2)),
        # --- Exact break-even / non-reducing regimes (ratio >= 1) ---
        GaugeBarrierSpec("GL_2 (CM), ord=2, tau!=conj", "GL", 2, "CM", 2, False, 4, 8, sp.Rational(1, 1)),
        GaugeBarrierSpec("GL_2 (CM), tau=conj", "GL", 2, "CM", 2, True, 2, 6, sp.Rational(3, 2)),
        GaugeBarrierSpec("SL_3 (CM), ord=2, tau!=conj", "SL", 3, "CM", 2, False, 4, 18, sp.Rational(3, 2)),
        GaugeBarrierSpec("SL_3 (CM), tau=conj", "SL", 3, "CM", 2, True, 2, 12, sp.Rational(2, 1)),
        GaugeBarrierSpec("Sp_4 (CM), ord=2, tau!=conj", "Sp", 4, "CM", 2, False, 4, 16, sp.Rational(1, 1)),
        GaugeBarrierSpec("Sp_4 (CM), tau=conj", "Sp", 4, "CM", 2, True, 2, 10, sp.Rational(5, 4)),
        GaugeBarrierSpec("Sp_6 (CM), ord=2, tau!=conj", "Sp", 6, "CM", 2, False, 4, 36, sp.Rational(3, 2)),
        GaugeBarrierSpec("GL_2 (Totally Real), ord=2", "GL", 2, "totally_real", 2, False, 2, 4, sp.Rational(1, 1)),
        GaugeBarrierSpec("SL_3 (Totally Real), ord=2", "SL", 3, "totally_real", 2, False, 2, 9, sp.Rational(3, 2)),
        # --- Higher-order automorphisms (ord >= 3): ALWAYS ratio >= 1 ---
        GaugeBarrierSpec("SL_2 (CM), ord=3 (no conj)", "SL", 2, "CM", 3, False, 6, 12, sp.Rational(1, 1)),
        GaugeBarrierSpec("SL_2 (CM), ord=4 (hits conj)", "SL", 2, "CM", 4, True, 4, 8, sp.Rational(1, 1)),
        GaugeBarrierSpec("SL_2 (CM), ord=4 (no conj)", "SL", 2, "CM", 4, False, 8, 16, sp.Rational(1, 1)),
        GaugeBarrierSpec("SL_2 (CM), ord=5 (no conj)", "SL", 2, "CM", 5, False, 10, 20, sp.Rational(1, 1)),
        GaugeBarrierSpec("SL_2 (CM), ord=6 (hits conj)", "SL", 2, "CM", 6, True, 6, 12, sp.Rational(1, 1)),
        GaugeBarrierSpec("SL_2 (Totally Real), ord=3", "SL", 2, "totally_real", 3, False, 3, 6, sp.Rational(1, 1)),
    ]


def _get_sampler(spec: GaugeBarrierSpec, rng: np.random.Generator) -> Callable[[], np.ndarray]:
    d = spec.rank_d
    if spec.field_type == "CM":
        if spec.group == "SL":
            return lambda: sample_haar_SU(d, rng)
        if spec.group == "GL":
            return lambda: sample_haar_U(d, rng)
        if spec.group == "Sp":
            assert d % 2 == 0
            return lambda: sample_haar_USp(d // 2, rng)
    else:
        if spec.group == "SL":
            return lambda: sample_haar_SO(d, rng)
        if spec.group == "GL":
            return lambda: sample_haar_O(d, rng)
    raise ValueError(f"Unsupported spec: {spec}")


def measure_gauge_orbit_dim(
    spec: GaugeBarrierSpec,
    num_samples: int = 400,
    seed: int = 2026,
) -> int:
    """Empirically measure dim_R(span_R(O_tau)) on one Galois place-orbit."""
    rng = np.random.default_rng(seed)
    gen = _get_sampler(spec, rng)
    r = spec.tau_order
    samples: List[np.ndarray] = []

    for _ in range(num_samples):
        if spec.field_type == "CM" and spec.hits_conj:
            assert r % 2 == 0
            m_half = r // 2
            us = [gen() for _ in range(m_half)]
            ys = [np.linalg.inv(us[i]) @ us[i + 1] for i in range(m_half - 1)] + [
                np.linalg.inv(us[m_half - 1]) @ us[0].conj()
            ]
        else:
            us = [gen() for _ in range(r)]
            ys = [np.linalg.inv(us[i]) @ us[(i + 1) % r] for i in range(r)]
        samples.append(np.stack(ys))

    return _real_span_dim(samples)


def verify_klein4_multi_involution_barrier(
    num_samples: int = 500,
    seed: int = 2026,
) -> Dict[str, int]:
    """Verify the Multi-Involution (Klein-4) Simultaneous Linear Cocycle Barrier (Objective 2a).

    Tests BOTH types of Klein-4 subgroups in Gal(K_m/Q) for SL_2:
    1. Type I (tau_1 * tau_2 = sigma_{-1}, e.g. m = p*q):
       Acts on a pair of complex places (4 real field dims) via (U_1, U_2) in SU_2^2.
       - span(U_{tau_1}) = 4 (= n globally)
       - span(U_{tau_2}) = 4 (= n globally)
       - span(U_{tau_1}, U_{tau_2}) = 8 (= 2n globally)
       - span(U_{tau_1} + U_{tau_2}) = 8 (= 2n globally; NO cancellation below n!)
    2. Type II (tau_1, tau_2, tau_1*tau_2 all != sigma_{-1}, e.g. m = 8p or m = 24):
       Acts on 4 complex places (8 real field dims) via (U_0, U_1, U_2, U_3) in SU_2^4.
       - span(U_{tau_1}) = 8 (= n globally)
       - span(U_{tau_1}, U_{tau_2}) = 16 (= 2n globally)
       - span(U_{tau_1}, U_{tau_2}, U_{tau_1 tau_2}) = 24 (= 3n globally)
       - span(U_{tau_1} + U_{tau_2}) = 16 (= 2n globally; NEVER 4 = n/2!)
    3. Order-3 quadratic linearization check (Y_0 Y_1 = Y_2^* on a 3-cycle, 6 field dims):
       - Linear span of (Y_0, Y_1, Y_2) = 12 (= 2n globally)
       - Linearized quadratic span of (Y_0 x Y_1, Y_2) = 16 (at Y_0 x Y_1) + 4 = 20? Wait:
         Y_0 x Y_1 spans H tensor H (dim 16) and Y_2 = (Y_0 Y_1)^* is a linear projection of
         Y_0 x Y_1 (multiplication map H x H -> H), so span(Y_0 x Y_1, Y_2) = 16 > 12!
    """
    rng = np.random.default_rng(seed)

    # Type I: tau_1 * tau_2 = sigma_{-1}
    t1_u1, t1_u2, t1_joint, t1_sum = [], [], [], []
    for _ in range(num_samples):
        U1 = sample_haar_SU(2, rng)
        U2 = sample_haar_SU(2, rng)
        Y_tau1 = np.stack([np.linalg.inv(U1) @ U2, np.linalg.inv(U2) @ U1])
        Y_tau2 = np.stack([np.linalg.inv(U1) @ U2.conj(), np.linalg.inv(U2) @ U1.conj()])
        t1_u1.append(Y_tau1)
        t1_u2.append(Y_tau2)
        t1_joint.append(np.stack([Y_tau1, Y_tau2]))
        t1_sum.append(Y_tau1 + Y_tau2)

    # Type II: V_4 with sigma_{-1} not in V_4 -> 4 places indexed by (0,0), (1,0), (0,1), (1,1)
    t2_u1, t2_joint2, t2_joint3, t2_sum = [], [], [], []
    for _ in range(num_samples):
        U00 = sample_haar_SU(2, rng)
        U10 = sample_haar_SU(2, rng)
        U01 = sample_haar_SU(2, rng)
        U11 = sample_haar_SU(2, rng)
        Y1 = np.stack([
            np.linalg.inv(U00) @ U10, np.linalg.inv(U10) @ U00,
            np.linalg.inv(U01) @ U11, np.linalg.inv(U11) @ U01,
        ])
        Y2 = np.stack([
            np.linalg.inv(U00) @ U01, np.linalg.inv(U10) @ U11,
            np.linalg.inv(U01) @ U00, np.linalg.inv(U11) @ U10,
        ])
        Y3 = np.stack([
            np.linalg.inv(U00) @ U11, np.linalg.inv(U10) @ U01,
            np.linalg.inv(U01) @ U10, np.linalg.inv(U11) @ U00,
        ])
        t2_u1.append(Y1)
        t2_joint2.append(np.stack([Y1, Y2]))
        t2_joint3.append(np.stack([Y1, Y2, Y3]))
        t2_sum.append(Y1 + Y2)

    # Order-3 quadratic linearization (Y_0 tensor Y_1, Y_2) on a single 3-cycle
    ord3_lin, ord3_quad = [], []
    for _ in range(num_samples):
        U0 = sample_haar_SU(2, rng)
        U1 = sample_haar_SU(2, rng)
        U2 = sample_haar_SU(2, rng)
        Y0 = np.linalg.inv(U0) @ U1
        Y1 = np.linalg.inv(U1) @ U2
        Y2 = np.linalg.inv(U2) @ U0
        ord3_lin.append(np.stack([Y0, Y1, Y2]))
        ord3_quad.append(np.concatenate([np.kron(Y0, Y1).ravel(), Y2.ravel()]))

    return {
        "type1_tau1_dim": _real_span_dim(t1_u1),
        "type1_tau2_dim": _real_span_dim(t1_u2),
        "type1_joint_dim": _real_span_dim(t1_joint),
        "type1_sum_dim": _real_span_dim(t1_sum),
        "type2_tau1_dim": _real_span_dim(t2_u1),
        "type2_joint2_dim": _real_span_dim(t2_joint2),
        "type2_joint3_dim": _real_span_dim(t2_joint3),
        "type2_sum_dim": _real_span_dim(t2_sum),
        "ord3_linear_dim": _real_span_dim(ord3_lin),
        "ord3_quadratic_linearization_dim": _real_span_dim(ord3_quad),
    }


def analyze_module_lip_trace_and_norm_obstruction(
    m: int,
    tau_k: int,
    seed: int = 2026,
    steps: int = 2,
) -> Dict[str, object]:
    """Verify exact obstructions to trace and norm subfield descent on Module-LIP
    for a higher-order automorphism tau (e.g. order 3 in m = 7, 9, 13, 19).

    1. Relative trace Q_tr = sum_{i=0}^{r-1} tau^i(Q) satisfies:
       - Minkowski determinant inequality: det(Q_tr) >= r^2 in every real embedding
         (with strict inequality unless Q is already tau-invariant!), destroying unimodularity.
    2. Non-commutative relative norm prod_{i=0}^{r-1} tau^i(Q) is NOT Hermitian for generic B.
    """
    ring = get_ring(m)
    r = ring.galois_order(tau_k)
    tau = ring.galois_matrix(tau_k)
    rng = np.random.default_rng(seed)
    B = ring.random_sl2(rng, steps=steps, coeff_bound=1, sparse=min(ring.n, 3))
    Q = ring.public_gram(B)

    # Compute Q_tr = sum_{i=0}^{r-1} tau^i(Q) and Q_prod = prod_{i=0}^{r-1} tau^i(Q)
    Q_cur = Q
    Q_tr = [[ring.zero(), ring.zero()], [ring.zero(), ring.zero()]]
    Q_prod = ring.mat_eye()
    for _ in range(r):
        for i in range(2):
            for j in range(2):
                Q_tr[i][j] = Q_tr[i][j] + Q_cur[i][j]
        Q_prod = ring.mat_mul(Q_prod, Q_cur)
        Q_cur = ring.mat_gal(Q_cur, tau)

    # Evaluate det(Q_tr) across all canonical embeddings (must be real and >= r^2!)
    det_Q_tr = ring.mat_det(Q_tr)
    det_f = np.array([float(int(c)) for c in det_Q_tr], dtype=np.float64)
    det_embeds = (ring.canonical_matrix @ det_f).real
    min_det = float(np.min(det_embeds))
    max_det = float(np.max(det_embeds))

    # Check whether Q_prod is Hermitian (Q_prod == Q_prod^*)
    Q_prod_star = ring.mat_star(Q_prod)
    is_hermitian = all(
        np.array_equal(Q_prod[i][j], Q_prod_star[i][j]) for i in range(2) for j in range(2)
    )

    return {
        "m": m,
        "n": ring.n,
        "tau_k": tau_k,
        "order_r": r,
        "minkowski_lower_bound": r * r,
        "min_det_Q_tr_embedding": min_det,
        "max_det_Q_tr_embedding": max_det,
        "strictly_violates_unimodularity": min_det > r * r - 1e-9,
        "Q_prod_is_hermitian": is_hermitian,
    }


def verify_ntru_order_r_norm_descent(
    m: int,
    tau_k: int,
    q_mod: int,
    seed: int = 2026,
) -> Dict[str, object]:
    """Positive contrast: verify exact multiplicative relative-norm identity
    N_{K/L}(f) * N_{K/L}(h) == N_{K/L}(g) (mod q) for scalar NTRU over cyclic
    extensions K_m / L of arbitrary prime order r (e.g. r = 3 for m = 9, 13, 19).

    Also computes the exact norm inflation ratio ||N_{K/L}(f)||_2 / ||f||_2^r
    governing the Albrecht-Bai-Ducas overstretched NTRU threshold.
    """
    ring = get_ring(m)
    n = ring.n
    r = ring.galois_order(tau_k)
    tau = ring.galois_matrix(tau_k)
    rng = np.random.default_rng(seed)

    def rel_norm(a: np.ndarray) -> np.ndarray:
        res = ring.one()
        cur = a.copy()
        for _ in range(r):
            res = ring.mul(res, cur)
            cur = tau @ cur
        return res

    def ring_inv_mod_q(a: np.ndarray, q: int) -> np.ndarray | None:
        M = ring.mul_matrix(a)
        M_mod = sp.Matrix([[int(M[i, j]) % q for j in range(n)] for i in range(n)])
        try:
            M_inv = M_mod.inv_mod(q)
        except ValueError:
            return None
        return np.array([int(M_inv[i, 0]) % q for i in range(n)], dtype=object)

    # Sample invertible short f, g in O_m
    f = None
    f_inv = None
    for _ in range(50):
        cand = np.array([int(z) for z in rng.integers(-1, 2, size=n)], dtype=object)
        cand[0] = int(cand[0]) + 2  # bias toward invertibility
        inv = ring_inv_mod_q(cand, q_mod)
        if inv is not None:
            f = cand
            f_inv = inv
            break
    assert f is not None and f_inv is not None
    g = np.array([int(z) for z in rng.integers(-1, 2, size=n)], dtype=object)

    # Public NTRU key h = g * f^{-1} mod q
    h = np.array([int(c) % q_mod for c in ring.mul(g, f_inv)], dtype=object)

    # Relative norms down to fixed subfield L = K_m^{<tau>}
    Nf = rel_norm(f)
    Ng = rel_norm(g)
    # Relative norm of h mod q
    Nh = ring.one()
    cur_h = h.copy()
    for _ in range(r):
        Nh = np.array([int(c) % q_mod for c in ring.mul(Nh, cur_h)], dtype=object)
        cur_h = np.array([int(c) % q_mod for c in (tau @ cur_h)], dtype=object)

    # Verify Nf, Ng, Nh are ALL fixed by tau!
    assert np.array_equal(tau @ Nf, Nf)
    assert np.array_equal(tau @ Ng, Ng)
    assert np.array_equal(
        np.array([int(c) % q_mod for c in (tau @ Nh)], dtype=object), Nh
    )

    # Verify exact subfield NTRU equation: Nf * Nh == Ng (mod q)!
    lhs = np.array([int(c) % q_mod for c in ring.mul(Nf, Nh)], dtype=object)
    rhs = np.array([int(c) % q_mod for c in Ng], dtype=object)
    assert np.array_equal(lhs, rhs)

    # Measure canonical L2 norm growth
    def can_norm(a: np.ndarray) -> float:
        af = np.array([float(int(c)) for c in a], dtype=np.float64)
        return float(np.linalg.norm(ring.canonical_matrix @ af)) / np.sqrt(n)

    f_can = can_norm(f)
    Nf_can = can_norm(Nf)
    return {
        "m": m,
        "n": n,
        "order_r": r,
        "subfield_degree": n // r,
        "q_mod": q_mod,
        "subfield_ntru_identity_holds": True,
        "f_can_rms": f_can,
        "Nf_can_rms": Nf_can,
        "norm_growth_exponent": float(np.log(Nf_can) / np.log(max(f_can, 1.0001))),
    }
