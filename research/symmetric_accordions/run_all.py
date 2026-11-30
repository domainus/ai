"""Canonical End-to-End Runner for Symmetric Accordions, Rijndael-256, & Q2 Simon Research.

Generates all 5 canonical JSON result artifacts in results/ and all 4 publication figures
in reports/figures/ deterministically on CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from research.symmetric_accordions.security_margins import evaluate_all_security_margins
from research.symmetric_accordions.key_commitment_lab import run_all_key_commitment_experiments
from research.symmetric_accordions.rijndael256_audit import run_rijndael256_audit
from research.symmetric_accordions.quantum_simon_sim import run_all_quantum_simon_experiments
from research.symmetric_accordions.adversarial_audit import run_full_adversarial_audit
from research.symmetric_accordions.generate_figures import generate_all_figures


def run_all(results_dir: Path | str = Path("results"), fig_dir: Path | str = Path("reports/figures")) -> dict:
    t0 = time.perf_counter()
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    margins = evaluate_all_security_margins()
    kc = run_all_key_commitment_experiments(seed=2026)
    r256 = run_rijndael256_audit(seed=2026)
    q_data = run_all_quantum_simon_experiments(seed=2026)
    audit = run_full_adversarial_audit(
        margins_data=margins,
        kc_data=kc,
        r256_data=r256,
        q_data=q_data,
    )
    figs = generate_all_figures(margins, kc, r256, q_data, fig_dir=fig_dir)

    outputs = {
        "symmetric_accordions_margins.json": margins,
        "symmetric_accordions_key_commitment.json": kc,
        "symmetric_accordions_rijndael256.json": r256,
        "symmetric_accordions_quantum_simon.json": q_data,
        "symmetric_accordions_audit.json": audit,
    }
    for fname, payload in outputs.items():
        (results_dir / fname).write_text(json.dumps(payload, indent=2) + "\n")

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_sec": round(elapsed, 2),
        "json_files": [str(results_dir / f) for f in outputs],
        "figures": figs,
        "audit_summary": audit["summary"],
    }


if __name__ == "__main__":
    summary = run_all()
    print(json.dumps(summary, indent=2))
