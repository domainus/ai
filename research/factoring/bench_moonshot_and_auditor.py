"""Benchmark runner for Track A (Moonshot Non-Smoothness + Evolved GNFS) & Track B (2048b Auditor)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from research.factoring.moonshot_nonsmooth_lab import (
    class_group_non_smooth_probe,
    ec_torsion_residue_probe,
    quadratic_norm_lattice_probe,
    run_evolved_gnfs_benchmark,
)
from research.factoring.rsa_auditor_2048 import run_rsa_2048_auditor_campaign

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_moonshot_and_auditor.json"


def _load_existing() -> dict[str, Any]:
    if RESULTS_PATH.exists():
        try:
            return json.loads(RESULTS_PATH.read_text())
        except Exception:
            return {}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track A & Track B factoring benchmarks.")
    parser.add_argument("--only", choices=["all", "trackA", "trackB"], default="all")
    parser.add_argument("--n-seeds-a", type=int, default=5)
    parser.add_argument("--n-seeds-b", type=int, default=3)
    args = parser.parse_args()

    out = _load_existing() if args.only != "all" else {}
    out["meta"] = {
        "n_seeds_a": args.n_seeds_a,
        "n_seeds_b": args.n_seeds_b,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if args.only in ("all", "trackA"):
        print("[Track A 1/4] Class Group Non-Smoothness Probe...", flush=True)
        t0 = time.perf_counter()
        cg = class_group_non_smooth_probe()
        print(f"              Done in {time.perf_counter() - t0:.2f}s (leak={cg['leak_detected']})", flush=True)

        print("[Track A 2/4] EC Torsion & Jacobi Residue Probe...", flush=True)
        t0 = time.perf_counter()
        ec = ec_torsion_residue_probe()
        print(f"              Done in {time.perf_counter() - t0:.2f}s (leak={ec['leak_detected']})", flush=True)

        print("[Track A 3/4] Quadratic Norm 2048b Positive Control & Exp Search...", flush=True)
        t0 = time.perf_counter()
        qn = quadratic_norm_lattice_probe()
        print(f"              Done in {time.perf_counter() - t0:.2f}s (2048b={qn['pos_control_2048b_solved']}/5)", flush=True)

        print("[Track A 4/4] Root-Sieved Evolved GNFS vs Kleinjung+Rot & Base-m...", flush=True)
        t0 = time.perf_counter()
        gn = run_evolved_gnfs_benchmark(n_seeds=args.n_seeds_a)
        print(f"              Done in {time.perf_counter() - t0:.2f}s", flush=True)

        out["track_a_moonshot"] = {
            "class_group_probe": cg,
            "ec_torsion_probe": ec,
            "quadratic_norm_probe": qn,
            "evolved_gnfs": gn,
        }

    if args.only in ("all", "trackB"):
        print("[Track B 1/1] Running Unified 2048-bit Real-World RSA Auditor (10 Scenarios)...", flush=True)
        t0 = time.perf_counter()
        out["track_b_auditor_2048"] = run_rsa_2048_auditor_campaign(n_seeds=args.n_seeds_b)
        print(f"              Done in {time.perf_counter() - t0:.2f}s", flush=True)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"Wrote {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
