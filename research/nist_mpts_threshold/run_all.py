"""Master CPU runner for the NIST IR 8214C (Jan 2026) Multi-Party Threshold
Signatures (MPTS) cryptanalysis research suite.

Runs all 4 research modules deterministically on CPU, persists canonical JSON
results under `results/`, verifies all SymPy proofs & adversarial self-audits,
and generates all publication figures under `reports/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from research.nist_mpts_threshold.dkls23_cggmp21_audit import run_all_dkls23_cggmp21_audits
from research.nist_mpts_threshold.generate_figures import generate_all_figures
from research.nist_mpts_threshold.hnp_lattice_ecdsa import run_all_hnp_experiments
from research.nist_mpts_threshold.ros_wagner_schnorr import run_all_schnorr_experiments
from research.nist_mpts_threshold.symbolic_and_audit import run_symbolic_and_audit_suite


def main() -> None:
    t0 = time.perf_counter()
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Running ROS / Wagner k-tree / FROST2 / FROST2+ / MuSig2 experiments...")
    ros_data = run_all_schnorr_experiments()
    (results_dir / "nist_mpts_ros_frost_musig2.json").write_text(json.dumps(ros_data, indent=2))

    print("[2/5] Running DKLs23 (Segev 2026/929) & CGGMP21 Paillier / BitForge audits...")
    dkls_data = run_all_dkls23_cggmp21_audits()
    (results_dir / "nist_mpts_dkls23_cggmp21.json").write_text(json.dumps(dkls_data, indent=2))

    print("[3/5] Running live CPU HNP / LLL / BKZ-20 / BDD-Predicate experiments...")
    hnp_data = run_all_hnp_experiments()
    (results_dir / "nist_mpts_hnp_lattice.json").write_text(json.dumps(hnp_data, indent=2))

    print("[4/5] Running SymPy symbolic proofs & 8 programmatic adversarial self-audits...")
    audit_data = run_symbolic_and_audit_suite(results_dir=results_dir)
    assert audit_data["all_symbolic_proofs_verified"], "SymPy symbolic verification failed!"
    assert audit_data["adversarial_self_audit"]["all_audits_passed"], "Adversarial self-audit failed!"

    print("[5/5] Generating 4 publication figures...")
    figs = generate_all_figures(results_dir=results_dir)
    for f in figs:
        print("  Saved:", f)

    print(f"Complete in {time.perf_counter() - t0:.2f}s — ALL proofs & audits PASSED!")


if __name__ == "__main__":
    main()
