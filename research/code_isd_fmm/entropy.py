"""Entropy, inverse entropy, multinomial entropy, and Krawtchouk utilities."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln


def h2(x: float) -> float:
    """Binary Shannon entropy H_2(x) in bits, safe at boundaries."""
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))


def h2_inv(y: float) -> float:
    """Inverse binary entropy H_2^{-1}(y) in [0, 0.5] for y in [0, 1]."""
    if y <= 0.0:
        return 0.0
    if y >= 1.0:
        return 0.5
    return float(brentq(lambda x: h2(x) - y, 1e-15, 0.5, xtol=1e-14, rtol=1e-14))


def h_multi(probs: Sequence[float]) -> float:
    """Multinomial Shannon entropy H(p_1, ..., p_k) in bits."""
    total = 0.0
    s = 0.0
    for p in probs:
        if p < -1e-12:
            raise ValueError(f"Negative probability in h_multi: {p}")
        if p > 0.0:
            total -= p * math.log2(p)
            s += p
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"Probabilities must sum to 1, got {s}")
    return total


def log2_binom_asymp(n_frac: float, k_frac: float) -> float:
    """Asymptotic exponent (1/n) log_2 binom(n_frac * n, k_frac * n)."""
    if n_frac <= 0.0:
        return 0.0
    if k_frac < -1e-12 or k_frac > n_frac + 1e-12:
        return -math.inf
    r = min(max(k_frac / n_frac, 0.0), 1.0)
    return n_frac * h2(r)


def log2_trinom_asymp(n_frac: float, k1_frac: float, k2_frac: float) -> float:
    """Asymptotic exponent (1/n) log_2 trinom(n_frac*n; k1*n, k2*n, (n_frac-k1-k2)*n)."""
    if n_frac <= 0.0:
        return 0.0
    k3_frac = n_frac - k1_frac - k2_frac
    if k1_frac < -1e-12 or k2_frac < -1e-12 or k3_frac < -1e-12:
        return -math.inf
    p1 = max(k1_frac / n_frac, 0.0)
    p2 = max(k2_frac / n_frac, 0.0)
    p3 = max(k3_frac / n_frac, 0.0)
    s = p1 + p2 + p3
    if s <= 0.0:
        return 0.0
    return n_frac * h_multi([p1 / s, p2 / s, p3 / s])


def log2_binom_exact(n: int, k: int) -> float:
    """Exact log_2(binom(n, k)) via log-gamma."""
    if k < 0 or k > n:
        return -math.inf
    return float((gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)) / math.log(2.0))


def normalized_krawtchouk_exact(d: int, t: int, w: int) -> float:
    """Exact normalized Krawtchouk polynomial K_t(w; d) / binom(d, t).

    Equals E_{|S|=t}[chi_S(z)] for a vector z in {+1, -1}^d with w entries = -1.
    Computed via the three-term recurrence for numerical stability.
    """
    if t == 0:
        return 1.0
    if t > d or t < 0:
        return 0.0
    # Normalized recurrence:
    # (k+1) K_{k+1}(w) = (d - 2w) K_k(w) - (d - k + 1) K_{k-1}(w)
    # Letting q_k = K_k(w) / binom(d, k), since binom(d, k+1)/binom(d, k) = (d-k)/(k+1):
    # (d - k) q_{k+1} = (d - 2w) q_k - k q_{k-1}
    q_prev = 1.0
    q_curr = (d - 2.0 * w) / d
    if t == 1:
        return q_curr
    for k in range(1, t):
        q_next = ((d - 2.0 * w) * q_curr - k * q_prev) / (d - k)
        q_prev, q_curr = q_curr, q_next
    return float(q_curr)


def krawtchouk_asymptotic_log2_decay(gamma: float, theta: float) -> float:
    """Asymptotic exponent -(1/d) log_2 |K_{theta*d}(gamma*d; d) / binom(d, theta*d)|.

    In the non-oscillatory regime (before the first Krawtchouk root, i.e.,
    theta < (1 - 2*sqrt(gamma*(1-gamma))) / 2), K_t(w; d) > 0 and has an exact
    saddle-point exponent. Compares directly against the i.i.d. noise bound
    theta * log_2(1 / (1 - 2*gamma)).

    Returns (exact_saddle_decay, iid_rho_decay).
    """
    rho = 1.0 - 2.0 * gamma
    if rho <= 0.0 or theta <= 0.0:
        return (0.0, 0.0)
    iid_decay = theta * math.log2(1.0 / rho)
    # Exact generating function: [z^t] (1-z)^w (1+z)^{d-w}
    # Saddle point equation for z in (0, 1):
    # -gamma * z / (1 - z) + (1 - gamma) * z / (1 + z) = theta
    # <=> z * ((1 - 2*gamma) - z) / (1 - z^2) = theta
    # <=> (1 - theta) z^2 - (1 - 2*gamma) z + theta = 0  (Wait: check sign!)
    # Let's check:
    # (1-gamma)*z*(1-z) - gamma*z*(1+z) = theta*(1 - z^2)
    # z - z^2 - gamma*z + gamma*z^2 - gamma*z - gamma*z^2 = theta - theta*z^2
    # (1 - 2*gamma) z - z^2 = theta - theta*z^2
    # (1 - theta) z^2 - rho z + theta = 0
    disc = rho * rho - 4.0 * theta * (1.0 - theta)
    if disc < 0.0:
        # Oscillatory regime: |K_t / binom(d,t)| decays as 2^{-(H(theta) - ...)/2}
        # Exact envelope in oscillatory region: |K_t(w;d)| <= 2^{d/2} * sqrt(binom(d,t)/binom(d,w))
        # Normalized: |K_t / binom(d,t)| ~ 2^{(1 - H(theta) - H(gamma))/2 * d}
        osc_decay = 0.5 * (H_sum := h2(theta) + h2(gamma) - 1.0)
        return (max(osc_decay, 0.0), iid_decay)
    # Smallest positive root z in (0, 1):
    z = (rho - math.sqrt(disc)) / (2.0 * (1.0 - theta))
    # Value of (1/d) log_2 K_t(w; d) at saddle point:
    # gamma*log2(1-z) + (1-gamma)*log2(1+z) - theta*log2(z)
    log2_K = (
        gamma * math.log2(1.0 - z)
        + (1.0 - gamma) * math.log2(1.0 + z)
        - theta * math.log2(z)
    )
    # Normalized: log2(K_t / binom(d, t)) = log2_K - H(theta)
    saddle_decay = h2(theta) - log2_K
    return (float(saddle_decay), float(iid_decay))


def gv_distance(rate: float) -> float:
    """Gilbert-Varshamov relative distance delta_GV(R) = H_2^{-1}(1 - R)."""
    return h2_inv(1.0 - rate)
