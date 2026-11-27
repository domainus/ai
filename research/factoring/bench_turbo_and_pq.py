"""Benchmark runner for Option B (APEX-SIQS Turbo C99+OpenMP) & Option C (Quantum + Post-Quantum Lab)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from research.factoring.pq_quantum_lab import (
    lwe_lll_vs_bkz_scaling_ladder,
    ml_kem_vs_rsa_security_table,
    quantum_factoring_resource_comparison,
    regev_sample_vs_bkz_audit,
    run_pq_lwe_auditor_campaign,
)
from research.factoring.siqs_turbo import (
    run_siqs_turbo_head_to_head,
    run_siqs_turbo_record_ladder,
    run_siqs_turbo_thread_scaling,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_turbo_and_pq.json"


def _load_existing() -> dict[str, Any]:
    if RESULTS_PATH.exists():
        try:
            return json.loads(RESULTS_PATH.read_text())
        except Exception:
            return {}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Option B (SIQS Turbo) & Option C (Quantum/PQ) benchmarks.")
    parser.add_argument("--only", choices=["all", "turbo", "pq"], default="all")
    args = parser.parse_args()

    out = _load_existing() if args.only != "all" else {}
    out["meta"] = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    if args.only in ("all", "turbo"):
        print("[Option B 1/3] APEX-SIQS Turbo vs v1 Native vs SymPy Head-to-Head...", flush=True)
        t0 = time.perf_counter()
        h2h = run_siqs_turbo_head_to_head()
        print(f"               Done in {time.perf_counter() - t0:.2f}s", flush=True)

        print("[Option B 2/3] APEX-SIQS Turbo Record Ladder (96b -> 224b)...", flush=True)
        t0 = time.perf_counter()
        rec = run_siqs_turbo_record_ladder()
        print(
            f"               Done in {time.perf_counter() - t0:.2f}s "
            f"(highest={rec['highest_bits_cracked']}b, verdict={rec['falsifier']['verdict']})",
            flush=True,
        )

        print("[Option B 3/3] APEX-SIQS Turbo Thread Scaling (176b, 1T -> 16T)...", flush=True)
        t0 = time.perf_counter()
        thr = run_siqs_turbo_thread_scaling(bits=176, threads_list=(1, 2, 4, 8, 16), seed=9801)
        print(f"               Done in {time.perf_counter() - t0:.2f}s (max_speedup={thr['max_speedup']}x)", flush=True)

        out["option_b_siqs_turbo"] = {
            "head_to_head": h2h,
            "record_ladder": rec,
            "thread_scaling": thr,
        }

    if args.only in ("all", "pq"):
        print("[Option C 1/5] Quantum Resource Comparison (Shor vs Regev vs RV24)...", flush=True)
        q_res = quantum_factoring_resource_comparison()

        print("[Option C 2/5] Regev Tight-Sample vs BKZ-20 Audit...", flush=True)
        t0 = time.perf_counter()
        reg_b = regev_sample_vs_bkz_audit()
        print(f"               Done in {time.perf_counter() - t0:.2f}s", flush=True)

        print("[Option C 3/5] ML-KEM Core-SVP Security vs RSA Table...", flush=True)
        mlkem = ml_kem_vs_rsa_security_table()

        print("[Option C 4/5] LWE Dimension Cliff & LLL vs BKZ-20 Separation...", flush=True)
        t0 = time.perf_counter()
        lwe_scale = lwe_lll_vs_bkz_scaling_ladder()
        print(f"               Done in {time.perf_counter() - t0:.2f}s", flush=True)

        print("[Option C 5/5] Unified Post-Quantum (Kyber/LWE) Security Auditor (7 Scenarios)...", flush=True)
        t0 = time.perf_counter()
        pq_aud = run_pq_lwe_auditor_campaign()
        print(f"               Done in {time.perf_counter() - t0:.2f}s", flush=True)

        out["option_c_quantum_pq"] = {
            "quantum_resources": q_res,
            "regev_bkz_audit": reg_b,
            "ml_kem_vs_rsa_security": mlkem,
            "lwe_lll_vs_bkz_scaling": lwe_scale,
            "pq_lwe_auditor": pq_aud,
        }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"Wrote {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
