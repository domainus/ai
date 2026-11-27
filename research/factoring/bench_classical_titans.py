"""Benchmark runner for Classical Titans Scaling Falsifier & Algebraic Smoothness Lab."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from research.factoring.classical_titans_lab import (
    run_dickman_and_siqs_wall,
    run_gnfs_poly_selection_campaign,
    run_titans_scaling_suite,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_classical_titans.json"


def _load_existing() -> dict[str, Any]:
    if RESULTS_PATH.exists():
        try:
            return json.loads(RESULTS_PATH.read_text())
        except Exception:
            return {}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Classical Titans & Algebraic Smoothness campaigns.")
    parser.add_argument("--only", choices=["all", "exp1", "exp2", "exp3"], default="all")
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=12.0)
    args = parser.parse_args()

    out = _load_existing() if args.only != "all" else {}
    out["meta"] = {
        "n_seeds": args.n_seeds,
        "timeout_s": args.timeout,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if args.only in ("all", "exp1"):
        print("[1/3] Running Classical Titans Scaling & Falsifier Suite...", flush=True)
        t0 = time.perf_counter()
        out["exp1_titans_scaling"] = run_titans_scaling_suite(
            n_seeds=args.n_seeds, timeout_s=args.timeout
        )
        print(f"      Done in {time.perf_counter() - t0:.2f}s", flush=True)

    if args.only in ("all", "exp2"):
        print("[2/3] Running Dickman Smoothness Wall & SIQS Benchmark...", flush=True)
        t0 = time.perf_counter()
        out["exp2_dickman_siqs_wall"] = run_dickman_and_siqs_wall(n_seeds=args.n_seeds)
        print(f"      Done in {time.perf_counter() - t0:.2f}s", flush=True)

    if args.only in ("all", "exp3"):
        print("[3/3] Running GNFS Polynomial Selection & Algebraic Smoothness Lab...", flush=True)
        t0 = time.perf_counter()
        out["exp3_gnfs_poly_smoothness"] = run_gnfs_poly_selection_campaign(
            n_seeds=args.n_seeds
        )
        print(f"      Done in {time.perf_counter() - t0:.2f}s", flush=True)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"Wrote {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()