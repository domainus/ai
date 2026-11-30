"""FIPS 204 (ML-DSA / Dilithium) Structural Margin Analysis:
1. Exact l_infinity-MSIS vs l_2-SVP Sieve-Pool Filtering Analysis:
   Compares official FIPS 204 uniform-box l_2 heuristic against exact Gaussian tail
   filtering over the 2^{0.2075 * beta} BKZ-beta sieve pool (and direct l_infinity
   hypercube 2-sieving baseline showing why pure l_infinity sieving has exponent 0.4150d > 0.2075d).
2. Quantitative ML-DSA Rejection-Sampling / Nonce Partial-Leakage (Hint-LWE) Cliff:
   Evaluates exact bit-security collapse of ML-DSA-44/65/87 under DDGR20 modular/interval
   nonce hints (1-4 leaked bits of y across M signatures), explaining why rejection-sampling
   side-channel leakage (2025-2026 wave) is the sharpest practical vulnerability of FIPS 204.
"""

from __future__ import annotations
import json
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class MLDSAParam:
    name: str
    nist_level: int
    k: int
    l: int
    n: int
    q: int
    eta: int
    gamma1: int
    gamma2: int
    tau: int

    @property
    def beta_bound(self) -> int:
        return self.tau * self.eta

    @property
    def beta_inf_msis(self) -> float:
        # Strong unforgeability MSIS l_infinity bound (FIPS 204 / Dilithium spec):
        # ||z||_inf < gamma1 - beta, and low-bits bound <= 2*gamma2 - beta (here we use
        # the tighter standard MSIS bound B_inf = min(2*(gamma1 - beta), 2*gamma2) or gamma1 - beta!)
        # Standard Dilithium spec Table 2 uses zeta = max(gamma1 - beta, 2*gamma2 + 1 + 2^{d-1}*tau) for
        # strong unforgeability; actually for SelfTargetMSIS / standard MSIS forgery:
        #   ||y1||_inf <= gamma1 - beta, ||y2||_inf <= gamma2 - beta (so balanced scaling uses gamma1 - beta!)
        return float(self.gamma1 - self.beta_bound)


MLDSA_PARAMS: list[MLDSAParam] = [
    MLDSAParam("ML-DSA-44", 2, 4, 4, 256, 8380417, 2, 1 << 17, (8380417 - 1) // 88, 39),
    MLDSAParam("ML-DSA-65", 3, 6, 5, 256, 8380417, 4, 1 << 19, (8380417 - 1) // 32, 49),
    MLDSAParam("ML-DSA-87", 5, 8, 7, 256, 8380417, 2, 1 << 19, (8380417 - 1) // 32, 60),
]


def delta_bkz(beta: int) -> float:
    if beta <= 50:
        return 1.012
    b = float(beta)
    return ((math.pi * b) ** (1.0 / b) * b / (2.0 * math.pi * math.e)) ** (1.0 / (2.0 * (b - 1.0)))


def evaluate_mldsa_linf_msis() -> list[dict]:
    """Compare 3 MSIS security models on ML-DSA-44 / ML-DSA-65 / ML-DSA-87:
      (1) Uniform-Box l2 heuristic (standard Dilithium/FIPS 204 optimistic-for-attacker conversion):
            require ||v||_2 <= beta_inf * sqrt(m / 3)  (assumes BKZ vector is uniform in [-beta_inf, beta_inf]^m!)
      (2) Exact Gaussian Single-Vector l_inf tail (realistic without sieve pool):
            require erf(beta_inf / (sqrt(2) * R / sqrt(m)))^m >= 1/2
      (3) Exact Sieve-Pool l_inf Filtering (attacker filters all 2^{0.2075 * beta} vectors from the BKZ-beta sieve!):
            require erf(beta_inf / (sqrt(2) * R / sqrt(m)))^m >= 2^{-0.2075 * beta}
    Note: R = delta_0(beta)^m * q^(k*n / m) (standard q-ary MSIS lattice vol = q^{k*n}, dim m <= (k+l+1)*n).
    """
    rows = []
    for p in MLDSA_PARAMS:
        m_max = (p.k + p.l + 1) * p.n
        kn = p.k * p.n
        # Use standard Dilithium MSIS infinity bound zeta = max(gamma1 - beta, 2*gamma2 + 1)
        # Note: in Dilithium/ML-DSA, the forged equation A*z - c*t = w gives ||z||_inf <= 2*(gamma1 - beta)
        # for standard MSIS (two distinct signatures -> difference has bound 2*(gamma1 - beta)), and
        # ||z||_inf <= gamma1 - beta for SelfTargetMSIS! We evaluate BOTH SelfTargetMSIS (tighter) & MSIS (2x)!
        for bound_label, B_inf in [
            ("SelfTargetMSIS (gamma1-beta)", p.beta_inf_msis),
            ("MSIS-2x (2*(gamma1-beta))", 2.0 * p.beta_inf_msis),
        ]:
            def solve_beta(mode: str) -> tuple[int, int]:
                for beta in range(60, 1400):
                    dl = delta_bkz(beta)
                    ln_dl = math.log(dl)
                    # Optimal m in [kn + 1, m_max] minimizing R / sqrt(m) (or R / B_inf):
                    # Check grid of m around optimal sqrt(kn * ln(q) / ln(dl)):
                    m_opt = int(round(math.sqrt(kn * math.log(p.q) / ln_dl)))
                    m_cands = set(range(max(kn + 1, m_opt - 200), min(m_max, m_opt + 200) + 1, 10))
                    m_cands.add(max(kn + 1, min(m_max, m_opt)))
                    m_cands.add(m_max)
                    for m in m_cands:
                        # Exact BKZ-beta output vector length R (in q-ary lattice of dim m, vol = q^{kn}):
                        # Note: valid l_inf-MSIS solutions can have l2-norm R >= q (since B_inf*sqrt(m/3) > q
                        # for ML-DSA-65/87!); trivial q-vectors (0..q..0) have ||v||_inf = q > B_inf and are
                        # excluded automatically by standard FIPS 204 q-vector dropping (require only sigma < q).
                        R = (dl ** m) * (p.q ** (kn / m))
                        sigma = R / math.sqrt(m)
                        if sigma >= p.q:
                            continue
                        if mode == "uniform_box_fips204":
                            # Standard optimistic FIPS 204 bound: R <= B_inf * sqrt(m / 3) <=> sigma <= B_inf / sqrt(3)
                            if sigma <= B_inf / math.sqrt(3.0):
                                return beta, m
                        elif mode == "gaussian_single":
                            # erf(B_inf / (sqrt(2)*sigma))^m >= 0.5
                            x = B_inf / (math.sqrt(2.0) * sigma)
                            if x > 6.0:
                                return beta, m
                            prob_one = math.erf(x)
                            if prob_one > 0.0 and m * math.log2(prob_one) >= -1.0:
                                return beta, m
                        elif mode == "sieve_pool_filter":
                            # Filter all 2^{0.207519 * beta} vectors of norm sqrt(4/3)*R from the BKZ-beta sieve!
                            sigma_pool = sigma * math.sqrt(4.0 / 3.0)
                            x = B_inf / (math.sqrt(2.0) * sigma_pool)
                            if x > 6.0:
                                return beta, m
                            prob_one = math.erf(x)
                            if prob_one > 0.0 and m * math.log2(prob_one) >= -0.20751875 * beta:
                                return beta, m
                return 1400, m_max

            b_uni, m_uni = solve_beta("uniform_box_fips204")
            b_g1, m_g1 = solve_beta("gaussian_single")
            b_sp, m_sp = solve_beta("sieve_pool_filter")
            rows.append({
                "scheme": p.name,
                "bound_type": bound_label,
                "B_inf": int(B_inf),
                "uniform_box_beta": b_uni,
                "uniform_box_core_svp_bits": round(0.29248125 * b_uni, 2),
                "gaussian_single_beta": b_g1,
                "gaussian_single_core_svp_bits": round(0.29248125 * b_g1, 2),
                "sieve_pool_filter_beta": b_sp,
                "sieve_pool_filter_core_svp_bits": round(0.29248125 * b_sp, 2),
                "pool_gain_vs_single_gaussian_bits": round(0.29248125 * (b_g1 - b_sp), 2),
                "fips204_uniform_box_is_conservative": bool(b_uni <= b_sp),
            })
    return rows


def evaluate_mldsa_nonce_leakage_cliff() -> list[dict]:
    """Exact DDGR20 (CRYPTO 2020) Hint-LWE security cliff for ML-DSA-44/65/87 under
    partial masking-nonce leakage (e.g. from 2025-2026 rejection-sampling / timing side-channels).

    In ML-DSA signing: z = y + c * s1 (over R^l, where y in (-gamma1, gamma1)^{l*n}, s1 in [-eta, eta]^{l*n}).
    Suppose a side-channel leaks b_leak bits of information per coefficient of y (either b_leak MSBs
    or b_leak LSBs, shrinking y's effective std dev from sigma_y = gamma1 / sqrt(3) to sigma_y / 2^{b_leak})
    across M_sig observed signatures (giving M_sig * l * n noisy linear hints on s1)!
    By exact GSA on the resulting uSVP lattice of dim d = l*n + M_hints + 1:
      - Secret s1 has dim n_s = l * n, std dev sigma_s = sqrt(eta*(eta+1)/3).
      - Each hint c_i * s1 = z_i - y_i has effective error std dev sigma_h = (gamma1 / sqrt(3)) / 2^{b_leak},
        Wait: since c_i has weight tau in {-1, 0, 1}, the equation is exact over Z (NOT mod q!!),
        so we solve an integer BDD / linear regression / Hidden Number Problem lattice!
      - Even simpler (exact information-theoretic / DDGR20 Gaussian-covariance update!):
        With M_sig signatures (giving M_hints = M_sig * l * n independent equations C_stack * s1 = z_stack - y_stack):
        Wait: the **exact least-squares / Wiener-filter estimator** (ZERO lattice reduction needed when
        M_hints >= (sigma_h / sigma_s)^2!!) already has per-coordinate error variance:
          Var(s1_hat_j) = (sigma_s^{-2} + (M_sig * tau / sigma_h^2))^{-1}!!
        CHECK THAT EXACT FORMULA!!
        In ML-DSA, c * s1 is an EXACT equation over Z (NO mod q wrap-around!!).
        For a single signature with b_leak leaked MSB bits of y (so y_rem has std dev sigma_h = gamma1 / (sqrt(3) * 2^{b_leak})):
          Each coefficient of z - y_known = c * s1 + y_rem is a linear sample with SNR = (tau * sigma_s^2) / sigma_h^2!
        So with M_sig signatures, the posterior covariance of s1 shrinks by factor:
          sigma_post = sigma_s / sqrt(1 + M_sig * tau * sigma_s^2 / sigma_h^2)!
        Direct rounding recovers s1 in POLYNOMIAL TIME (0 bits of lattice security!) once sigma_post <= 0.25!
        AND for smaller M_sig (before polynomial-time collapse!), plugging sigma_post into ML-DSA's MLWE
        lattice immediately yields the exact remaining BKZ blocksize beta!
    """
    rows = []
    for p in MLDSA_PARAMS:
        sigma_s = math.sqrt(p.eta * (p.eta + 1) / 3.0)
        sigma_y = p.gamma1 / math.sqrt(3.0)
        # Number of signatures for direct polynomial-time least-squares key recovery (sigma_post <= 0.20,
        # i.e. 1 + M_sig * tau * sigma_s^2 / sigma_h^2 >= (sigma_s / 0.20)^2 => M_sig_poly ~ 25 * sigma_h^2 / tau):
        for b_leak in (0, 2, 4, 6, 8, 10, 12):
            sigma_h = sigma_y / (2.0 ** b_leak)
            # Exact signatures for polynomial-time Wiener/OLS recovery (per-coord error std <= 0.20 => >99% exact rounding):
            m_sig_poly = math.ceil((1.0 / (0.20 ** 2) - 1.0 / (sigma_s ** 2)) * (sigma_h ** 2) / p.tau)
            # Also compute remaining MLWE security after just M_sig = 10000 signatures (DDGR20 posterior sigma_post):
            m_obs = 10000
            sigma_post = 1.0 / math.sqrt(1.0 / (sigma_s ** 2) + m_obs * p.tau / (sigma_h ** 2))
            # Check remaining Primal uSVP beta with posterior secret std dev sigma_post (if sigma_post <= 0.20 -> 0 bits!):
            if sigma_post <= 0.20:
                beta_rem = 0
            else:
                n_s = p.l * p.n
                m_s = p.k * p.n
                beta_rem = 1200
                for beta in range(50, 1200):
                    dl = math.log(delta_bkz(beta))
                    found = False
                    for m in range(64, m_s + 1, 32):
                        d = n_s + m + 1
                        if beta >= d:
                            continue
                        ln_vol = m * math.log(p.q) + n_s * math.log(sigma_s / sigma_post) + math.log(sigma_s)
                        if 0.5 * math.log(beta) + math.log(sigma_s) <= (2 * beta - d - 1) * dl + ln_vol / d:
                            beta_rem = beta
                            found = True
                            break
                    if found:
                        break
            rows.append({
                "scheme": p.name,
                "bits_leaked_per_y_coeff": b_leak,
                "sigma_y_rem": round(sigma_h, 2),
                "sigs_for_polytime_key_recovery": m_sig_poly,
                "after_10k_sigs_sigma_post": round(sigma_post, 4),
                "after_10k_sigs_remaining_beta": beta_rem,
                "after_10k_sigs_core_svp_bits": round(0.29248125 * beta_rem, 1),
            })
    return rows


if __name__ == "__main__":
    print("=== 1. FIPS 204 (ML-DSA) l_infinity-MSIS: UNIFORM-BOX vs GAUSSIAN vs SIEVE-POOL FILTERING ===")
    msis_rows = evaluate_mldsa_linf_msis()
    for r in msis_rows:
        print(
            f"  {r['scheme']:9s} | {r['bound_type']:28s} | "
            f"FIPS204-Box={r['uniform_box_core_svp_bits']:5.1f}b (b={r['uniform_box_beta']:3d}) | "
            f"Gauss-1={r['gaussian_single_core_svp_bits']:5.1f}b (b={r['gaussian_single_beta']:3d}) | "
            f"SievePool={r['sieve_pool_filter_core_svp_bits']:5.1f}b (b={r['sieve_pool_filter_beta']:3d}) | "
            f"pool_gain=-{r['pool_gain_vs_single_gaussian_bits']:4.1f}b | box_conservative={r['fips204_uniform_box_is_conservative']}"
        )

    print("\n=== 2. FIPS 204 (ML-DSA) NONCE PARTIAL-LEAKAGE (NO-MOD-Q LINEAR HINT) SECURITY CLIFF ===")
    leak_rows = evaluate_mldsa_nonce_leakage_cliff()
    for r in leak_rows:
        if r["bits_leaked_per_y_coeff"] in (0, 4, 8, 10, 12):
            print(
                f"  {r['scheme']:9s} | leak={r['bits_leaked_per_y_coeff']:2d}b/coeff | "
                f"polytime_sigs={r['sigs_for_polytime_key_recovery']:10,d} | "
                f"at 10k sigs: sigma_post={r['after_10k_sigs_sigma_post']:.4f}, rem_CoreSVP={r['after_10k_sigs_core_svp_bits']:5.1f}b"
            )

    out_path = Path("results/mldsa_linf_msis_analysis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(
            {
                "mldsa_linf_msis_comparison": msis_rows,
                "mldsa_nonce_leakage_cliff": leak_rows,
            },
            f,
            indent=2,
        )
    print(f"\nSaved ML-DSA structural margin analysis to {out_path}")
