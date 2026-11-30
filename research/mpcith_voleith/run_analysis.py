"""Deterministic CPU-only runner for NIST Round 3 MPCitH / VOLEitH cryptanalysis & fault verification.

Executes Objective 1 (exact Round 3 parameters, Classical & QROM MAXDEPTH=2^64 KZ forgery,
`-cipherpow` vs Keccak grinding trade-offs, U=2^30 correlated-GGM multi-user degradation)
and Objective 2 (live F_256 VOLEitH/SDitH/MQOM PIOP single-bit fault key recovery & 4-tier
countermeasure overhead benchmarks), writing verified JSON outputs to `results/mpcith_voleith/`.
"""

from __future__ import annotations

import json
from pathlib import Path

from .cryptanalysis import run_full_cryptanalysis_suite
from .params import FAEST_V3_PARAMS, MQOM_V21_PARAMS, MQOM_V3_PARAMS, SDITH_V3_PARAMS
from .toy_piop_fault import run_all_live_fault_experiments


def main() -> None:
    # 1. Verify exact signature sizes across all 60 official parameter sets
    sig_size_checks = {}
    for label, grp in [
        ("FAEST_v3.0", FAEST_V3_PARAMS),
        ("SDitH_v3.0", SDITH_V3_PARAMS),
        ("MQOM_v3.0", MQOM_V3_PARAMS),
        ("MQOM_v2.1", MQOM_V21_PARAMS),
    ]:
        ok_count = 0
        for name, p in grp.items():
            assert p.computed_sig_bytes() == p.sig_bytes, f"Mismatch on {name}"
            ok_count += 1
        sig_size_checks[label] = {"verified": ok_count, "total": len(grp)}

    # 2. Objective 1: Full Classical & QROM (MAXDEPTH=2^64) cryptanalysis
    obj1 = run_full_cryptanalysis_suite(maxdepth_log2=64.0)

    # 3. Objective 2: Live synthetic F_256 PIOP single-bit fault key recovery & countermeasures
    obj2 = run_all_live_fault_experiments()

    payload = {
        "signature_size_verification": sig_size_checks,
        "objective1_cryptanalysis": obj1,
        "objective2_live_fault_verification": obj2,
    }

    out_dir = Path(__file__).resolve().parents[2] / "results" / "mpcith_voleith"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "round3_cryptanalysis_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"[OK] Wrote verified results to {out_path}")
    print(f"[OK] Signature size formula checks: {sig_size_checks}")
    print(
        f"[OK] Live VOLEitH 2026/3064 recovery rate: {obj2['voleith_recovery_rate']*100:.1f}% "
        f"({len(obj2['voleith_2026_3064_runs'])} keys)"
    )
    print(
        f"[OK] Live MQOM 2026/3064 recovery rate:    {obj2['mqom_recovery_rate']*100:.1f}% "
        f"({len(obj2['mqom_2026_3064_runs'])} keys)"
    )
    s2 = obj2["sifa_2026_3019_tier2_bypass"]
    s3 = obj2["sifa_2026_3019_tier3_mitigated"]
    print(
        f"[OK] Live SIFA 2026/3019 vs Tier 2 (VAS):  bit_acc={s2['bit_accuracy']*100:.1f}%, "
        f"full_key_recovered={s2['full_key_recovered']} "
        f"(surv0={s2['mean_survival_true_bit0']}, surv1={s2['mean_survival_true_bit1']})"
    )
    print(
        f"[OK] Live SIFA 2026/3019 vs Tier 3 (Mask): bit_acc={s3['bit_accuracy']*100:.1f}%, "
        f"full_key_recovered={s3['full_key_recovered']} "
        f"(surv0={s3['mean_survival_true_bit0']}, surv1={s3['mean_survival_true_bit1']})"
    )
    print("[OK] Toy F_256 live countermeasure timings:")
    for tier, stats in obj2["countermeasure_overheads"]["toy_f256_live_timings"].items():
        print(f"     {tier:7s}: {stats['mean_ms']:.4f} ms ({stats['overhead_pct']:+.1f}%)")


if __name__ == "__main__":
    main()
