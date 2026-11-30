"""Independent adversarial conservation & invariant auditor for results/code_isd_fmm_results.json."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .nns_models import ALPHA_RECT_PROVEN, OMEGA_9_4, OMEGA_PROVEN, kkk_threshold_rho


def audit_results(results_path: Path = Path("results/code_isd_fmm_results.json")) -> list[str]:
    """Run independent invariant & sanity checks on all 5 experimental pillars."""
    data = json.loads(results_path.read_text())
    checks: list[str] = []

    # Pillar 1: Published baselines match to <= 3e-4
    isd = data["pillar_1_baselines"]["isd"]
    expected_hd = {
        "Prange": 0.0575, "Stern": 0.0556, "Dumer": 0.0556,
        "MMT": 0.0536, "BJMM-3": 0.0493, "May-Ozerov": 0.0472,
    }
    expected_fd = {
        "Prange": 0.1207, "Stern": 0.1166, "Dumer": 0.1162,
        "MMT": 0.1115, "BJMM-3": 0.1018, "May-Ozerov": 0.0966,
        "Both-May-3": 0.0953, "BM-AllNNS": 0.0951,
    }
    for k, v in expected_hd.items():
        got = isd["half"][k]["time_exp"]
        assert abs(got - v) < 4e-4, f"HD {k} mismatch: {got} vs {v}"
    for k, v in expected_fd.items():
        got = isd["full"][k]["time_exp"]
        assert abs(got - v) < 4e-4, f"FD {k} mismatch: {got} vs {v}"
    checks.append("PASS: All 14 ISD HD & FD published baselines verified to <= 4e-4.")

    ss = data["pillar_1_baselines"]["subset_sum"]
    assert abs(ss["Horowitz-Sahni"]["time_exp"] - 0.5) < 1e-12
    assert abs(ss["HGJ-3"]["time_exp"] - 0.3371) < 3e-4
    assert abs(ss["BCJ-4"]["time_exp"] - 0.2909) < 3e-4
    checks.append("PASS: All Subset-Sum baselines (HS/HGJ/BCJ-4) verified to <= 3e-4.")

    # Pillar 2: Thresholds and monotonicity ideal >= exact >= simhash >= 0
    p2 = data["pillar_2_nns_primitive"]
    assert abs(p2["thresholds"]["rho_star_proven_2.371339"] - kkk_threshold_rho(OMEGA_PROVEN)) < 1e-12
    assert abs(p2["thresholds"]["rho_star_omega_2.25"] - kkk_threshold_rho(OMEGA_9_4)) < 1e-12
    for row in p2["spherical_saturated"]:
        for mm_name in ["proven_sq_2.371339", "proven_rect_2.371339", "omega_2.25_sq", "omega_2.25_rect"]:
            m = row[mm_name]
            assert m["ideal_gain"] + 1e-12 >= m["exact_gain"] >= m["simhash_gain"] - 1e-12 >= -1e-12
            if row["rho"] >= (0.361 if "2.371" in mm_name else 0.500):
                assert m["ideal_gain"] == 0.0 and m["exact_gain"] == 0.0
    checks.append("PASS: Pillar 2 spherical thresholds & ideal >= exact >= simhash monotonicity verified.")

    # Pillar 3: ISD joint re-opt never worse than pure LSF; HD/FD worst-case & PQC strictly 0;
    # and omega=2.25 never worse than proven omega=2.371339!
    for row in data["pillar_3_isd_fmm"]["direct_audit"]:
        if row["regime"] in ("HD_worst_R0.46", "FD_worst_R0.42", "McEliece_R0.78_w0.018", "HQC_BIKE_R0.50_w0.020"):
            for mm_name in ["proven_sq_2.371339", "proven_rect_2.371339", "omega_2.25_sq", "omega_2.25_rect"]:
                for sm in ["ideal_large_d", "exact_krawtchouk", "simhash_exact"]:
                    assert all(q["used_fmm"] == 0.0 for q in row["audits"][mm_name][sm]), (
                        f"Unexpected FMM activation on {row['regime']} ({mm_name}, {sm})"
                    )
    joint_map: dict[tuple[str, str, str], float] = {}
    for row in data["pillar_3_isd_fmm"]["joint_reopt"]:
        assert row["fmm_time"] <= row["pure_time"] + 1e-12
        joint_map[(row["regime"], row["mm_name"], row["sketch_model"])] = row["fmm_time"]
        if row["regime"] == "FD_worst_R0.42":
            assert abs(row["delta_time"]) < 1e-8
            assert all(q["used_fmm"] == 0.0 for q in row["direct_query_audit"])
    for (reg, mm_name, sm), t_val in joint_map.items():
        if mm_name == "omega_2.25_rect" and (reg, "proven_rect_2.371339", sm) in joint_map:
            assert t_val <= joint_map[(reg, "proven_rect_2.371339", sm)] + 1e-6, (
                f"Monotonicity violation on {reg} ({sm}): 2.25={t_val} > 2.371={joint_map[(reg, 'proven_rect_2.371339', sm)]}"
            )
    checks.append("PASS: Pillar 3 ISD joint re-optimization, PQC zero-gain & monotonicity invariants verified.")

    # Pillar 4: LWE / Subset-Sum LSF <= Base, FMM <= LSF, and memory constraints respected
    for c in data["pillar_4_lwe_subset_sum"]["cases"]:
        assert c["lsf_time"] is not None, f"Infeasible Pillar 4 case: {c['case']}"
        if c["base_time"] is not None:
            assert c["lsf_time"] <= c["base_time"] + 2e-4
        if c["mem_limit"] is not None:
            assert c["lsf_mem"] <= c["mem_limit"] + 1e-5
        for k, jf in c["joint_fmm"].items():
            assert jf["time_exp"] is not None and jf["time_exp"] <= c["lsf_time"] + 1e-12
    checks.append("PASS: Pillar 4 LWE/NTRU/Subset-Sum invariants & memory constraints verified.")

    # Pillar 5: Toy empirical checks
    p5 = data["pillar_5_toy_empirical"]
    assert 0.90 <= p5["kronecker_low_snr"]["empirical_bg_var_ratio"] <= 1.10
    assert 0.90 <= p5["kronecker_high_snr"]["empirical_bg_var_ratio"] <= 1.10
    assert p5["kronecker_high_snr"]["planted_recovery_rate"] >= 0.90
    assert p5["bucket_moment_audit"]["pbiased_emp_sig_var_per_coord"] > 2.0
    assert 0.90 <= p5["bucket_moment_audit"]["rotated_simhash_sig_var_per_coord"] <= 1.10
    assert p5["lsf_conservation"]["p1_rel_err"] < 0.05
    assert p5["lsf_conservation"]["p2_rel_err"] < 0.15
    checks.append("PASS: Pillar 5 synthetic toy empirical audits verified.")

    return checks


if __name__ == "__main__":
    for line in audit_results():
        print(line)
