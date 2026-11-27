"""Re-opening Schnorr (2021) SVP factoring on RTX 5080 GPU + C99/GMP BKZ."""

from __future__ import annotations

import math
import random
import statistics
import time
from typing import Any

import mpmath
import numpy as np
import torch

from research.factoring.linalg_gf2 import solve_gf2_nullspace
from research.factoring.lll_bigint import bkz_reduce_fast, lll_reduce_fast
from research.factoring.math_utils import sieve_primes, verify_factorization


def get_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_schnorr_lattice(
    n: int,
    primes: list[int],
    weights: list[int],
    log_prec_bits: float = 28.0,
    use_bkz_beta: int = 0,
    bkz_tours: int = 3,
) -> dict[str, Any]:
    """Construct and LLL/BKZ-reduce the d x (d + 1) prime-log Schnorr lattice."""
    d = len(primes)
    if len(weights) != d:
        raise ValueError(f"Expected {d} weights, got {len(weights)}")

    int_weights = [max(1, int(w)) for w in weights]
    prec_mp = max(96, int(math.ceil(log_prec_bits)) + 48)
    with mpmath.workprec(prec_mp):
        scale = mpmath.ldexp(mpmath.mpf(1), int(round(log_prec_bits)))
        log_primes = [int(mpmath.nint(scale * mpmath.log(mpmath.mpf(p)))) for p in primes]
        log_n = int(mpmath.nint(scale * mpmath.log(mpmath.mpf(n))))

    basis: list[list[int]] = []
    for i in range(d):
        row = [0] * (d + 1)
        row[i] = int_weights[i]
        row[d] = log_primes[i]
        basis.append(row)

    target = [0] * d + [log_n]

    t0 = time.perf_counter()
    if use_bkz_beta >= 4:
        b_red = bkz_reduce_fast(basis, beta=use_bkz_beta, max_tours=bkz_tours, delta=0.99)
    else:
        b_red = lll_reduce_fast(basis, delta=0.99)
    reduce_ms = (time.perf_counter() - t0) * 1000.0

    U_mat = [
        [b_red[r][j] // int_weights[j] for j in range(d)]
        for r in range(d)
    ]
    return {
        "d": d,
        "primes": list(primes),
        "weights": int_weights,
        "log_prec_bits": float(log_prec_bits),
        "basis_reduced": b_red,
        "U": U_mat,
        "target": target,
        "reduce_ms": reduce_ms,
    }


def _factor_smooth_or_1lp(
    rem_in: int,
    fb: list[int],
    lp_bound: int,
) -> tuple[int, int, list[int], int]:
    """Trial divide rem_in over factor base fb; return (status, lp, exps, div_mask_2357).

    status: 0 = not smooth, 1 = B-smooth, 2 = 1-LP smooth.
    """
    rem = rem_in
    fb_size = len(fb)
    exps = [0] * fb_size

    div_mask = 0
    tz = (rem & -rem).bit_length() - 1
    if tz:
        rem >>= tz
        exps[0] = tz
        div_mask |= 1

    for idx in range(1, fb_size):
        p = fb[idx]
        if p * p > rem:
            if rem > 1 and rem <= fb[-1]:
                # Exact prime inside fb via binary search
                lo, hi = idx, fb_size - 1
                while lo <= hi:
                    mid = (lo + hi) >> 1
                    pm = fb[mid]
                    if pm == rem:
                        exps[mid] += 1
                        if mid == 1:
                            div_mask |= 2
                        elif mid == 2:
                            div_mask |= 4
                        elif mid == 3:
                            div_mask |= 8
                        rem = 1
                        break
                    if pm < rem:
                        lo = mid + 1
                    else:
                        hi = mid - 1
            break
        if rem % p == 0:
            if idx == 1:
                div_mask |= 2
            elif idx == 2:
                div_mask |= 4
            elif idx == 3:
                div_mask |= 8
            cnt = 1
            rem //= p
            while rem % p == 0:
                rem //= p
                cnt += 1
            exps[idx] = cnt
            if rem == 1:
                break

    if rem == 1:
        return 1, 1, exps, div_mask
    if rem <= lp_bound:
        # Check remaining primes in small range already excluded -> rem is prime <= fb[-1]^2
        return 2, rem, exps, div_mask
    return 0, rem, exps, div_mask


def gpu_klein_sample_schnorr(
    n: int,
    primes: list[int],
    fb: list[int],
    weights: list[int],
    log_prec_bits: float = 28.0,
    n_samples: int = 8192,
    sigma_rel: float = 0.65,
    use_bkz_beta: int = 0,
    bkz_tours: int = 3,
    seed: int = 42,
    lattice_cache: dict[str, Any] | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Run vectorized Klein randomized-Babai CVP sampling on RTX 5080 GPU and audit smoothness."""
    t_total0 = time.perf_counter()
    if lattice_cache is None:
        lat = build_schnorr_lattice(
            n, primes, weights, log_prec_bits=log_prec_bits,
            use_bkz_beta=use_bkz_beta, bkz_tours=bkz_tours,
        )
    else:
        lat = lattice_cache

    d = lat["d"]
    b_red = lat["basis_reduced"]
    target = lat["target"]
    U_mat = lat["U"]

    max_b_bits = max((abs(x).bit_length() for row in b_red for x in row), default=0)
    max_t_bits = max((abs(x).bit_length() for x in target), default=0)
    sh = max(0, max(max_b_bits, max_t_bits) - 45)

    B_f_list = [[float(x >> sh) if sh > 0 else float(x) for x in row] for row in b_red]
    t_f_list = [float(x >> sh) if sh > 0 else float(x) for x in target]

    t_gpu0 = time.perf_counter()
    device = get_torch_device()
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & 0x7FFFFFFF)

    B_t = torch.tensor(B_f_list, dtype=torch.float64, device=device)  # d x (d+1)
    t_t = torch.tensor(t_f_list, dtype=torch.float64, device=device)  # d+1
    U_t = torch.tensor(U_mat, dtype=torch.float64, device=device)     # d x d

    Q, R = torch.linalg.qr(B_t.T, mode="reduced")  # Q: (d+1) x d, R: d x d
    r_diag = torch.diag(R)
    signs = torch.where(r_diag < 0, -1.0, 1.0)
    Q = Q * signs.unsqueeze(0)
    R = R * signs.unsqueeze(1)
    r_diag = torch.diag(R).clamp_min(1e-12)

    y_vec = t_t @ Q  # (d,)
    med_r = torch.median(r_diag)
    step_sigma = torch.clamp(sigma_rel * (med_r / r_diag), min=0.25, max=2.0)

    c_mat = torch.zeros((n_samples, d), dtype=torch.float64, device=device)
    noise_all = torch.randn((n_samples, d), dtype=torch.float64, device=device, generator=gen)
    # Row 0: pure deterministic nearest-plane Babai (zero noise)
    noise_all[0, :] = 0.0
    # Mix a tighter batch for the first quarter
    quarter = max(1, n_samples // 4)
    if quarter > 1:
        noise_all[1:quarter, :] *= 0.45

    for i in range(d - 1, -1, -1):
        if i < d - 1:
            proj_tail = c_mat[:, i + 1 :] @ R[i, i + 1 :]
        else:
            proj_tail = 0.0
        center = (y_vec[i] - proj_tail) / R[i, i]
        c_mat[:, i] = torch.round(center + step_sigma[i] * noise_all[:, i])

    c_round = torch.round(c_mat)
    E_gpu = torch.round(c_round @ U_t).to(torch.int64)  # (n_samples, d)

    # Compute predicted residue bit-length r_log2_est directly on GPU
    log_p_t = torch.tensor([math.log(p) for p in primes], dtype=torch.float64, device=device)
    E_f = E_gpu.to(torch.float64)
    u_log = torch.clamp(E_f, min=0.0) @ log_p_t
    v_log = torch.clamp(-E_f, min=0.0) @ log_p_t
    ln_n = math.log(n)
    max_uv = torch.maximum(u_log, v_log + ln_n)
    diff_log = torch.abs(u_log - v_log - ln_n)
    r_log2_est = (max_uv + torch.log(-torch.expm1(-diff_log.clamp_min(1e-15)))) / math.log(2.0)

    n_bits = n.bit_length()
    max_uv_bits = 2.2 * n_bits + 12.0
    max_uv_nat = max_uv_bits * math.log(2.0)
    nonzero_mask = torch.any(E_gpu != 0, dim=1)
    valid_gpu = nonzero_mask & (max_uv <= max_uv_nat)
    E_valid = E_gpu[valid_gpu]
    est_valid = r_log2_est[valid_gpu]

    if top_k is not None and E_valid.shape[0] > top_k * 2:
        order = torch.argsort(est_valid)
        E_sorted = E_valid[order[: min(int(order.shape[0]), top_k * 3)]]
        E_np = E_sorted.detach().cpu().numpy()
    elif top_k is not None and E_valid.shape[0] > 0:
        order = torch.argsort(est_valid)
        E_np = E_valid[order].detach().cpu().numpy()
    else:
        E_np = E_valid.detach().cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0

    seen_vecs: set[bytes] = set()
    unique_rows: list[np.ndarray] = []
    for row in E_np:
        b_key = row.tobytes()
        if b_key not in seen_vecs:
            seen_vecs.add(b_key)
            unique_rows.append(row)
            if top_k is not None and len(unique_rows) >= top_k:
                break

    fb_idx_map = {p: idx for idx, p in enumerate(fb)}
    lat_fb_indices = [fb_idx_map[p] for p in primes]
    fb_size = len(fb)
    lp_bound = min(fb[-1] * fb[-1], 1 << 28)

    p_pows: list[dict[int, int]] = [{} for _ in range(d)]
    for j, p in enumerate(primes):
        p_pows[j][0] = 1
        p_pows[j][1] = p

    def _pow_p(j: int, exp_val: int) -> int:
        cache = p_pows[j]
        res = cache.get(exp_val)
        if res is None:
            res = pow(primes[j], exp_val)
            cache[exp_val] = res
        return res

    r_bit_lengths: list[int] = []
    div2_cnt = 0
    div3_cnt = 0
    div5_cnt = 0
    div7_cnt = 0
    smooth_cnt = 0
    lp1_cnt = 0
    relations: list[dict[str, Any]] = []
    direct_factor: int | None = None
    tested = 0

    for row in unique_rows:
        u_val = 1
        v_val = 1
        u_exps = [0] * fb_size
        skip = False
        for j in range(d):
            ej = int(row[j])
            if ej > 0:
                u_val *= _pow_p(j, ej)
                u_exps[lat_fb_indices[j]] += ej
            elif ej < 0:
                v_val *= _pow_p(j, -ej)
        if u_val == 1 and v_val == 1:
            continue
        if u_val.bit_length() > max_uv_bits or v_val.bit_length() > max_uv_bits:
            continue

        diff = u_val - v_val * n
        if diff == 0:
            g = math.gcd(u_val, n)
            if 1 < g < n:
                direct_factor = g
                break
            continue

        tested += 1
        sign_neg = 1 if diff < 0 else 0
        rem = -diff if diff < 0 else diff
        r_bit_lengths.append(rem.bit_length())

        status, lp, rem_exps, div_mask = _factor_smooth_or_1lp(rem, fb, lp_bound)
        if div_mask & 1:
            div2_cnt += 1
        if div_mask & 2:
            div3_cnt += 1
        if div_mask & 4:
            div5_cnt += 1
        if div_mask & 8:
            div7_cnt += 1

        if status in (1, 2):
            full_exps = [ue + re for ue, re in zip(u_exps, rem_exps)]
            if status == 1:
                smooth_cnt += 1
            else:
                lp1_cnt += 1
            relations.append(
                {
                    "r_mod": rem % n,
                    "sign_neg": sign_neg,
                    "exps": full_exps,
                    "lp": lp,
                }
            )

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    if r_bit_lengths:
        sorted_bits = sorted(r_bit_lengths)
        min_bits = float(sorted_bits[0])
        p10_bits = float(sorted_bits[max(0, len(sorted_bits) // 10)])
        med_bits = float(statistics.median(sorted_bits))
        mean_bits = sum(sorted_bits) / len(sorted_bits)
    else:
        min_bits = p10_bits = med_bits = mean_bits = 0.0
    denom = max(1, tested)
    return {
        "device": str(device),
        "n_samples": n_samples,
        "unique_candidates": tested,
        "reduce_ms": lat["reduce_ms"],
        "gpu_ms": gpu_ms,
        "total_ms": total_ms,
        "min_r_bits": min_bits,
        "p10_r_bits": p10_bits,
        "median_r_bits": med_bits,
        "mean_r_bits": mean_bits,
        "r_bit_lengths": r_bit_lengths,
        "smooth_count": smooth_cnt,
        "lp1_count": lp1_cnt,
        "smooth_rate": smooth_cnt / denom,
        "smooth_plus_lp_rate": (smooth_cnt + lp1_cnt) / denom,
        "div2_rate": div2_cnt / denom,
        "div3_rate": div3_cnt / denom,
        "div5_rate": div5_cnt / denom,
        "div7_rate": div7_cnt / denom,
        "relations": relations,
        "direct_factor": direct_factor,
    }


def evolve_schnorr_weights(
    train_semiprimes: list[int],
    d: int = 20,
    fb_size: int = 160,
    n_gens: int = 12,
    pop_size: int = 10,
    n_samples: int = 8192,
    top_k: int = 1024,
    use_bkz_beta: int = 8,
    seed: int = 100,
) -> dict[str, Any]:
    """Unconstrained GPU ES optimizing prime-log weights + precision to maximize yield."""
    t0 = time.perf_counter()
    fb = sieve_primes(fb_size * 10)[:fb_size]
    primes = fb[:d]
    rng = np.random.default_rng(seed)

    # Parameter vector theta = [log_w_0 .. log_w_{d-1}, log_prec_bits]
    mu_vec = np.zeros(d + 1, dtype=np.float64)
    mu_vec[d] = 24.0
    mu_parents = 3
    history: list[dict[str, Any]] = []

    def _eval_theta(theta: np.ndarray, eval_seed: int) -> float:
        log_w = np.clip(theta[:d], -2.5, 6.0)
        weights = [max(1, int(round(64.0 * math.exp(float(lw))))) for lw in log_w]
        prec = float(np.clip(theta[d], 16.0, 32.0))
        scores: list[float] = []
        for idx, n in enumerate(train_semiprimes):
            res = gpu_klein_sample_schnorr(
                n,
                primes,
                fb,
                weights,
                log_prec_bits=prec,
                n_samples=n_samples,
                sigma_rel=0.45,
                use_bkz_beta=use_bkz_beta,
                bkz_tours=2,
                seed=eval_seed + idx,
                top_k=top_k,
            )
            denom = max(1, res["unique_candidates"])
            fit = (res["smooth_count"] + 0.25 * res["lp1_count"]) / denom
            scores.append(fit)
        return float(sum(scores) / len(scores))

    baseline_fit = _eval_theta(mu_vec, seed)
    best_theta = mu_vec.copy()
    best_fit = baseline_fit

    for gen_i in range(n_gens):
        step_w = 0.90 * max(0.25, 1.0 - gen_i / max(1, n_gens))
        step_p = 1.8 * max(0.3, 1.0 - gen_i / max(1, n_gens))
        cands: list[tuple[float, np.ndarray]] = [(best_fit, best_theta.copy())]
        for p_k in range(pop_size - 1):
            cand = mu_vec.copy()
            cand[:d] += rng.normal(0.0, step_w, size=d)
            cand[d] += rng.normal(0.0, step_p)
            cand[:d] = np.clip(cand[:d], -2.5, 6.0)
            cand[d] = np.clip(cand[d], 16.0, 32.0)
            fit = _eval_theta(cand, seed + (gen_i + 1) * 100 + p_k * 7)
            cands.append((fit, cand))

        cands.sort(key=lambda x: x[0], reverse=True)
        if cands[0][0] > best_fit:
            best_fit = cands[0][0]
            best_theta = cands[0][1].copy()
        elites = np.stack([cands[k][1] for k in range(min(mu_parents, len(cands)))], axis=0)
        mu_vec = np.mean(elites, axis=0)
        mean_fit = float(sum(f for f, _ in cands) / len(cands))
        history.append({"gen": gen_i, "best_fit": best_fit, "mean_fit": mean_fit})

    learned_weights = [
        max(1, int(round(64.0 * math.exp(float(lw))))) for lw in np.clip(best_theta[:d], -2.5, 6.0)
    ]
    med_tail_w = statistics.median(learned_weights[4:]) if d > 4 else statistics.median(learned_weights)
    return {
        "primes": primes,
        "baseline_fitness": baseline_fit,
        "best_fitness": best_fit,
        "learned_weights": learned_weights,
        "learned_prec_bits": float(np.clip(best_theta[d], 16.0, 32.0)),
        "small_prime_ratios": {
            str(primes[i]): round(learned_weights[i] / max(1.0, med_tail_w), 2)
            for i in range(min(6, d))
        },
        "history": history,
        "elapsed_s": time.perf_counter() - t0,
    }


def _random_matched_audit(
    bit_lengths: list[int],
    fb: list[int],
    seed: int,
    even_only: bool = False,
) -> dict[str, Any]:
    rng = random.Random(seed)
    lp_bound = min(fb[-1] * fb[-1], 1 << 28)
    smooth_cnt = 0
    lp1_cnt = 0
    div2 = div3 = div5 = div7 = 0
    for bl in bit_lengths:
        if bl <= 2:
            val = 2 if even_only else 3
        else:
            top = 1 << (bl - 1)
            val = top | rng.getrandbits(bl - 1)
            if even_only:
                val &= ~1
        st, _, _, mask = _factor_smooth_or_1lp(val, fb, lp_bound)
        if mask & 1:
            div2 += 1
        if mask & 2:
            div3 += 1
        if mask & 4:
            div5 += 1
        if mask & 8:
            div7 += 1
        if st == 1:
            smooth_cnt += 1
        elif st == 2:
            lp1_cnt += 1
    tot = max(1, len(bit_lengths))
    return {
        "count": len(bit_lengths),
        "smooth_rate": smooth_cnt / tot,
        "smooth_plus_lp_rate": (smooth_cnt + lp1_cnt) / tot,
        "div2_rate": div2 / tot,
        "div3_rate": div3 / tot,
        "div5_rate": div5 / tot,
        "div7_rate": div7 / tot,
    }


def _dickman_rho_approx(u: float) -> float:
    """Quick smooth Dickman rho(u) approximation for baseline context."""
    if u <= 1.0:
        return 1.0
    if u <= 2.0:
        return 1.0 - math.log(u)
    # Tight standard asymptotic u^(-u) style estimate for u > 2
    return math.exp(-u * (math.log(u) + math.log(math.log(u)) - 1.0))


def audit_smoothness_bias(
    semiprimes: list[int],
    d: int = 20,
    fb_size: int = 160,
    n_samples: int = 16384,
    top_k: int | None = 2048,
    evolved_weights: list[int] | None = None,
    evolved_prec: float | None = None,
    bkz_beta: int = 10,
    seed: int = 777,
) -> dict[str, Any]:
    """Compare empirical smoothness & divisibility bias across lattice strategies vs random."""
    fb = sieve_primes(fb_size * 10)[:fb_size]

    def _ln_weights(ps: list[int]) -> list[int]:
        return [max(16, int(round(32.0 * math.log(p)))) for p in ps]

    configs: list[tuple[str, list[int], list[int], float, int]] = [
        ("canonical_uniform", fb[:d], [64] * d, 24.0, 0),
        ("canonical_ln_w", fb[:d], _ln_weights(fb[:d]), 24.0, bkz_beta),
        ("parity_skip_2", fb[1 : 1 + d], _ln_weights(fb[1 : 1 + d]), 24.0, bkz_beta),
        ("parity_skip_2357", fb[4 : 4 + d], _ln_weights(fb[4 : 4 + d]), 24.0, bkz_beta),
    ]
    if evolved_weights is not None and len(evolved_weights) == d:
        configs.append(
            ("gpu_evolved", fb[:d], evolved_weights, float(evolved_prec or 24.0), bkz_beta)
        )

    out: dict[str, Any] = {"fb_size": fb_size, "B": fb[-1], "d": d, "methods": {}}
    for name, primes, weights, prec, beta in configs:
        all_bits: list[int] = []
        tot_tested = 0
        tot_smooth = 0
        tot_lp1 = 0
        d2 = d3 = d5 = d7 = 0
        tot_ms = 0.0

        for idx, n in enumerate(semiprimes):
            res = gpu_klein_sample_schnorr(
                n,
                primes,
                fb,
                weights,
                log_prec_bits=prec,
                n_samples=n_samples,
                sigma_rel=0.45,
                use_bkz_beta=beta,
                bkz_tours=2,
                seed=seed + idx * 13,
                top_k=top_k,
            )
            ct = res["unique_candidates"]
            tot_tested += ct
            tot_smooth += res["smooth_count"]
            tot_lp1 += res["lp1_count"]
            d2 += round(res["div2_rate"] * ct)
            d3 += round(res["div3_rate"] * ct)
            d5 += round(res["div5_rate"] * ct)
            d7 += round(res["div7_rate"] * ct)
            if res["r_bit_lengths"]:
                all_bits.extend(res["r_bit_lengths"])
            tot_ms += res["total_ms"]

        rand_gen = _random_matched_audit(all_bits, fb, seed=seed + hash(name) % 10000, even_only=False)
        rand_even = _random_matched_audit(all_bits, fb, seed=seed + 1 + hash(name) % 10000, even_only=True)

        smooth_rate = tot_smooth / max(1, tot_tested)
        spl_rate = (tot_smooth + tot_lp1) / max(1, tot_tested)
        sorted_b = sorted(all_bits)
        min_r = float(sorted_b[0]) if sorted_b else 0.0
        p10_r = float(sorted_b[max(0, len(sorted_b) // 10)]) if sorted_b else 0.0
        med_r = float(statistics.median(sorted_b)) if sorted_b else 0.0
        u_dickman = med_r / max(1.0, math.log2(fb[-1]))

        out["methods"][name] = {
            "unique_candidates": tot_tested,
            "smooth_count": tot_smooth,
            "lp1_count": tot_lp1,
            "smooth_rate": smooth_rate,
            "smooth_plus_lp_rate": spl_rate,
            "min_r_bits": min_r,
            "p10_r_bits": p10_r,
            "median_r_bits": med_r,
            "div2_rate": d2 / max(1, tot_tested),
            "div3_rate": d3 / max(1, tot_tested),
            "div5_rate": d5 / max(1, tot_tested),
            "div7_rate": d7 / max(1, tot_tested),
            "random_matched_smooth_rate": rand_gen["smooth_rate"],
            "random_matched_even_smooth_rate": rand_even["smooth_rate"],
            "smooth_bias_vs_random": (
                smooth_rate / rand_gen["smooth_rate"] if rand_gen["smooth_rate"] > 0 else float("inf")
            ),
            "smooth_bias_vs_even_random": (
                smooth_rate / rand_even["smooth_rate"] if rand_even["smooth_rate"] > 0 else float("inf")
            ),
            "dickman_rho": _dickman_rho_approx(u_dickman),
            "avg_ms_per_n": tot_ms / max(1, len(semiprimes)),
        }
    return out


def _try_gf2_solve(
    n: int,
    full_rels: list[tuple[int, int, list[int], int]],
    fb: list[int],
    deadline: float,
) -> int | None:
    if len(full_rels) < 4:
        return None
    masks = [r[1] for r in full_rels]
    fb_size = len(fb)
    for dep in solve_gf2_nullspace(masks, use_sge=True):
        if time.perf_counter() >= deadline:
            break
        Y_prod = 1
        X_prod = 1
        exps_sum = [0] * fb_size
        for idx in dep:
            r_mod, _, r_exps, lp_p = full_rels[idx]
            Y_prod = (Y_prod * r_mod) % n
            if lp_p != 1:
                X_prod = (X_prod * lp_p) % n
            for j, c in enumerate(r_exps):
                if c:
                    exps_sum[j] += c
        for j, e_cnt in enumerate(exps_sum):
            if e_cnt:
                X_prod = (X_prod * pow(fb[j], e_cnt >> 1, n)) % n
        for g in (math.gcd(X_prod - Y_prod, n), math.gcd(X_prod + Y_prod, n)):
            if 1 < g < n and verify_factorization(n, {g: 1, n // g: 1}):
                return min(g, n // g)
    return None


def schnorr_v2_factor(
    n: int,
    mode: str = "parity_bkz",
    beta: int = 8,
    timeout_s: float = 15.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Factor odd composite N via Parity-Shielded BKZ + GPU Klein CVP + GF(2) nullspace."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    if n < 2:
        raise ValueError("n must be >= 2")
    if (n & 1) == 0:
        return {"solved": True, "factor": 2, "elapsed_ms": 0.0}

    ln_n = math.log(n)
    bits = n.bit_length()
    l_exp = math.sqrt(ln_n * max(1.0, math.log(ln_n)))
    fb_size = max(80, min(600, int(round(1.6 * math.exp(0.55 * l_exp)))))
    fb = sieve_primes(fb_size * 15)[:fb_size]
    d = min(24, max(14, bits // 3 + 2))
    p_start = 4 if "parity" in mode else 0
    pool_hi = min(fb_size, p_start + max(d + 8, 3 * d))

    target_rels = fb_size + 12
    full_rels: list[tuple[int, int, list[int], int]] = []  # (r_mod, mask, exps, lp_prod)
    partials: dict[int, list[tuple[int, list[int], int]]] = {}
    seen_keys: set[tuple[int, int]] = set()
    rng = random.Random(seed)
    round_idx = 0
    total_cands = 0
    base_weights = [max(16, int(round(32.0 * math.log(p)))) for p in fb[:pool_hi]]

    def _add_full_rel(r_mod: int, sign_neg: int, exps: list[int], lp_prod: int = 1) -> None:
        key = (r_mod, sign_neg)
        if key in seen_keys:
            return
        seen_keys.add(key)
        mask = sign_neg
        for j, cnt in enumerate(exps):
            if cnt & 1:
                mask |= 1 << (j + 1)
        full_rels.append((r_mod, mask, exps, lp_prod))

    while len(full_rels) < target_rels and time.perf_counter() < deadline:
        if round_idx == 0:
            idx_list = list(range(p_start, p_start + d))
            primes = [fb[i] for i in idx_list]
            weights = [base_weights[i] for i in idx_list]
        else:
            idx_list = sorted(rng.sample(range(p_start, pool_hi), d))
            primes = [fb[i] for i in idx_list]
            weights = [max(8, int(round(base_weights[i] * (0.75 + 0.60 * rng.random())))) for i in idx_list]

        bkz_b = beta if (beta >= 4 and round_idx == 0) else 0
        res = gpu_klein_sample_schnorr(
            n,
            primes,
            fb,
            weights,
            log_prec_bits=22.0 + (round_idx % 4) * 1.5,
            n_samples=16384,
            sigma_rel=0.45,
            use_bkz_beta=bkz_b,
            bkz_tours=2,
            seed=seed + round_idx * 37,
            top_k=1024,
        )
        total_cands += res["unique_candidates"]

        if res["direct_factor"] is not None:
            g = res["direct_factor"]
            if verify_factorization(n, {g: 1, n // g: 1}):
                return {
                    "solved": True,
                    "factor": min(g, n // g),
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    "rounds": round_idx + 1,
                    "candidates_tested": total_cands,
                    "relations": len(full_rels),
                }

        for rel in res["relations"]:
            lp = rel["lp"]
            if lp == 1:
                _add_full_rel(rel["r_mod"], rel["sign_neg"], rel["exps"], 1)
            else:
                bucket = partials.setdefault(lp, [])
                if bucket:
                    r0, e0, s0 = bucket[0]
                    comb_exps = [a + b for a, b in zip(e0, rel["exps"])]
                    comb_y = (r0 * rel["r_mod"]) % n
                    _add_full_rel(comb_y, s0 ^ rel["sign_neg"], comb_exps, lp)
                else:
                    bucket.append((rel["r_mod"], rel["exps"], rel["sign_neg"]))
        round_idx += 1

        if round_idx % 4 == 0 and len(full_rels) >= fb_size // 2:
            fac = _try_gf2_solve(n, full_rels, fb, deadline)
            if fac is not None:
                return {
                    "solved": True,
                    "factor": fac,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    "rounds": round_idx,
                    "candidates_tested": total_cands,
                    "relations": len(full_rels),
                }

    fac = _try_gf2_solve(n, full_rels, fb, deadline)
    if fac is not None:
        return {
            "solved": True,
            "factor": fac,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "rounds": round_idx,
            "candidates_tested": total_cands,
            "relations": len(full_rels),
        }

    return {
        "solved": False,
        "factor": None,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "rounds": round_idx,
        "candidates_tested": total_cands,
        "relations": len(full_rels),
    }
