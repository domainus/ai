"""Benchmark runner for SIQS Turbo v2, Native GNFS Improvements, and Ways Around GNFS."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

from research.factoring.around_gnfs_lab import (
    run_bkz20_schnorr_audit,
    run_class_group_harvesting_benchmark,
    run_ways_around_gnfs_comparison,
)
from research.factoring.classical_titans_lab import _make_primitive, falsify_scaling_claim
from research.factoring.gf2_lanczos import benchmark_gf2_lanczos_vs_dense
from research.factoring.gnfs_engine import (
    gnfs_factor,
    montgomery_two_quadratics_evolved,
    run_gnfs_improvements_showdown,
    run_montgomery_vs_cubic_poly_comparison,
    test_alg_sqrt_standalone_c,
)
from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization
from research.factoring.moonshot_nonsmooth_lab import gnfs_root_sieve_evolved_poly
from research.factoring.siqs_turbo import run_siqs_turbo_v2_record_ladder

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_gnfs_and_beyond.json"


def _load_existing() -> dict[str, Any]:
    if RESULTS_PATH.exists():
        try:
            return json.loads(RESULTS_PATH.read_text())
        except Exception:
            return {}
    return {}


def _run_alg_sqrt_verification() -> list[dict[str, Any]]:
    """Verify exact C99 Hensel p-adic square root on 96b, 128b, and 160b deg-2 & deg-3 polys."""
    rows: list[dict[str, Any]] = []
    base_pairs = [(17, 3), (-29, 5), (43, 7), (-61, 11), (89, 13), (-103, 17)]
    pairs = base_pairs * 2

    for bits in (96, 128, 160):
        n, _, _ = generate_balanced_semiprime(bits, random.Random(9400 + bits))
        cases = (
            ("deg2_montgomery", montgomery_two_quadratics_evolved(n, n_primes=60)),
            ("deg3_evolved", gnfs_root_sieve_evolved_poly(n, degree=3)),
        )
        for kind, pdict in cases:
            f = _make_primitive(pdict["f"])
            m = int(pdict["m"])
            d = len(f) - 1
            cd = f[-1]
            fh = [pow(cd, d - 1 - j) * f[j] for j in range(d)] + [1]
            m_hat = (cd * m) % n
            df_hat = sum(j * fh[j] * pow(m_hat, j - 1, n) for j in range(1, d + 1)) % n
            exp_sq = pow(df_hat, 2, n)
            for a, b in base_pairs:
                exp_sq = (exp_sq * pow((cd * a - b * m_hat) % n, 2, n)) % n

            t0 = time.perf_counter()
            s_val = test_alg_sqrt_standalone_c(n, f, m, pairs, b_alg_hint=2000)
            ms = (time.perf_counter() - t0) * 1000.0
            verified = s_val is not None and ((s_val * s_val) % n == exp_sq)
            if not verified:
                raise RuntimeError(f"Standalone Hensel sqrt verification failed on {bits}b {kind}")
            rows.append({
                "bits": bits,
                "kind": kind,
                "verified": verified,
                "elapsed_ms": round(ms, 3),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GNFS, SIQS v2, and Ways Around GNFS benchmarks.")
    parser.add_argument("--only", choices=["all", "siqs", "gnfs", "around"], default="all")
    args = parser.parse_args()

    out = _load_existing() if args.only != "all" else {}
    out["meta"] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_count": os.cpu_count(),
        "description": "APEX-SIQS Turbo v2 (Block Lanczos + 2LP), C99 GNFS 5-mode Showdown, and Ways Around GNFS",
    }

    if args.only in ("all", "siqs"):
        print("[Track 1 1/2] C99 Sparse SGE + Montgomery Block Lanczos vs Dense Gauss...", flush=True)
        t0 = time.perf_counter()
        lanczos = benchmark_gf2_lanczos_vs_dense(sizes=(1000, 2500, 5000, 10000, 20000, 35000))
        print(f"              Done in {time.perf_counter() - t0:.2f}s", flush=True)

        print("[Track 1 2/2] APEX-SIQS Turbo v2 Record Ladder (120b -> 264b)...", flush=True)
        t0 = time.perf_counter()
        rec_v2 = run_siqs_turbo_v2_record_ladder(
            bits_specs=(
                (120, 2, 10.0),
                (144, 2, 15.0),
                (176, 2, 20.0),
                (192, 2, 25.0),
                (208, 2, 35.0),
                (224, 1, 45.0),
                (240, 1, 60.0),
                (256, 1, 80.0),
                (264, 1, 95.0),
            )
        )
        print(
            f"              Done in {time.perf_counter() - t0:.2f}s "
            f"(highest={rec_v2['highest_bits_cracked']}b, verdict={rec_v2['falsifier']['verdict']})",
            flush=True,
        )
        out["track1_siqs_v2"] = {
            "lanczos_vs_dense": lanczos,
            "record_ladder_v2": rec_v2,
        }

    if args.only in ("all", "gnfs"):
        print("[Track 2 1/3] Standalone C99 Hensel Algebraic Sqrt Verification (96b..160b)...", flush=True)
        t0 = time.perf_counter()
        sqrt_rows = _run_alg_sqrt_verification()
        print(f"              Verified {len(sqrt_rows)}/6 cases in {time.perf_counter() - t0:.2f}s", flush=True)

        print("[Track 2 2/3] Montgomery (2,2) vs Cubic Base-m & RootSieve Poly Norm Comparison...", flush=True)
        t0 = time.perf_counter()
        poly_cmp = run_montgomery_vs_cubic_poly_comparison(bits_list=(128, 160, 192, 224, 256), n_seeds=3)
        print(f"              Done in {time.perf_counter() - t0:.2f}s", flush=True)

        print("[Track 2 3/3] End-to-End C99 GNFS 5-Mode Showdown (80b..144b + 160b Montgomery)...", flush=True)
        t0 = time.perf_counter()
        showdown = run_gnfs_improvements_showdown(
            bits_list=(80, 96, 112, 128, 144),
            modes=("base_m_line", "evolved_13_sq_1lp", "evolved_13_sq_2lp", "montgomery_22_sq", "mnfs_v2"),
            n_seeds=1,
            seed_base=9201,
            timeout_s=15.0,
        )
        n_160, _, _ = generate_balanced_semiprime(160, random.Random(1000 + 160))
        r_160 = gnfs_factor(n_160, mode="montgomery_22_sq", timeout_s=40.0)
        ok_160 = r_160.solved and verify_factorization(n_160, r_160.factors)
        ms_160 = r_160.elapsed_s * 1000.0 if ok_160 else 40000.0
        st_160 = r_160.stats
        m_rows = showdown["modes"]["montgomery_22_sq"]
        m_rows.append({
            "bits": 160,
            "solved": 1 if ok_160 else 0,
            "n_seeds": 1,
            "solve_rate": 1.0 if ok_160 else 0.0,
            "median_ms": round(ms_160, 2),
            "n_rels": int(st_160.get("n_rels", 0)),
            "t_sieve_ms": float(st_160.get("t_sieve_ms", 0.0)),
            "t_linalg_ms": float(st_160.get("t_linalg_ms", 0.0)),
            "t_sqrt_ms": float(st_160.get("t_sqrt_ms", 0.0)),
        })
        showdown["falsifiers"]["montgomery_22_sq"] = falsify_scaling_claim(
            [int(r["bits"]) for r in m_rows],
            [float(r["median_ms"]) for r in m_rows],
            solve_rates=[float(r["solve_rate"]) for r in m_rows],
            name="montgomery_22_sq",
            work_unit="ms",
        )
        print(
            f"              Done in {time.perf_counter() - t0:.2f}s (160b montgomery_22_sq ok={ok_160}, {ms_160:.1f}ms)",
            flush=True,
        )
        out["track2_gnfs_improvements"] = {
            "alg_sqrt_verification": sqrt_rows,
            "poly_comparison": poly_cmp,
            "end_to_end_showdown": showdown,
        }

    if args.only in ("all", "around"):
        print("[Track 3 1/3] Upgraded C99 BKZ-20 Schnorr Prime-Power Lattice CVP Audit...", flush=True)
        t0 = time.perf_counter()
        bkz = run_bkz20_schnorr_audit(bits_list=(32, 40, 48, 56, 64, 72), n_samples=8192)
        print(
            f"              Done in {time.perf_counter() - t0:.2f}s (32b control solved={bkz['positive_control_solved']})",
            flush=True,
        )

        print("[Track 3 2/3] End-to-End Class-Group L[1/2] Relation Harvesting (32b -> 88b)...", flush=True)
        t0 = time.perf_counter()
        cg = run_class_group_harvesting_benchmark(
            bits_list=(32, 40, 48, 56, 64, 72, 80, 88), n_seeds=2, timeout_s=15.0
        )
        print(
            f"              Done in {time.perf_counter() - t0:.2f}s (highest={cg['highest_bits_cracked']}b)",
            flush=True,
        )

        print("[Track 3 3/3] Ways Around GNFS Synthesis...", flush=True)
        rec_v2_ref = out.get("track1_siqs_v2", {}).get("record_ladder_v2")
        showdown_ref = out.get("track2_gnfs_improvements", {}).get("end_to_end_showdown")
        synth = run_ways_around_gnfs_comparison(bkz, cg, rec_v2_ref, showdown_ref)
        out["track3_around_gnfs"] = {
            "bkz20_schnorr": bkz,
            "class_group_harvesting": cg,
            "synthesis_comparison": synth,
        }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
