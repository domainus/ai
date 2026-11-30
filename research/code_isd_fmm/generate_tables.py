"""Generate exact Markdown tables from results/code_isd_fmm_results.json (zero manual transcription)."""

from __future__ import annotations

import json
from pathlib import Path


def format_sci(val: float) -> str:
    if val is None:
        return "—"
    if abs(val) < 1e-15:
        return "0"
    if abs(val) >= 1e-4:
        return f"{val:+.6f}"
    return f"{val:+.2e}"


def main() -> None:
    p = Path("results/code_isd_fmm_results.json")
    data = json.loads(p.read_text())

    print("## Pillar 1: ISD Baselines")
    p1 = data["pillar_1_baselines"]["isd"]
    print("| Algorithm | Half-Dist $T$ | Half-Dist $M$ | $R_{\\text{HD}}$ | Full-Dist $T$ | Full-Dist $M$ | $R_{\\text{FD}}$ |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for alg in ["Prange", "Stern", "Dumer", "MMT", "BJMM-2", "BJMM-3", "May-Ozerov", "Both-May-3", "BM-AllNNS"]:
        h = p1["half"][alg]
        f = p1["full"][alg]
        print(
            f"| {alg} | {h['time_exp']:.6f} | {h['mem_exp']:.6f} | {h['rate']:.3f} | "
            f"{f['time_exp']:.6f} | {f['mem_exp']:.6f} | {f['rate']:.3f} |"
        )

    print("\n## Pillar 3: ISD Joint Re-Optimization")
    print("| Regime | $R$ | $w$ | MM Config | Sketch Model | Pure BM3 | BM3+FMM | $\\Delta T$ |")
    print("|---|---:|---:|---|---|---:|---:|---:|")
    for r in data["pillar_3_isd_fmm"]["joint_reopt"]:
        print(
            f"| {r['regime']} | {r['rate']:.2f} | {r['weight']:.4f} | `{r['mm_name']}` | `{r['sketch_model']}` | "
            f"{r['pure_time']:.6f} | {r['fmm_time']:.6f} | {format_sci(r['delta_time'])} |"
        )

    print("\n## Pillar 4: LWE / NTRU / Subset-Sum Summary")
    print("| Case | $S$ | $M_{\\lim}$ | Base (May21/BCJ) | Pure-LSF | Best Bottleneck $\\rho$ | Slope | 2.371-Rect Exact | 2.25-Rect Exact | 2.371-Rect Ideal |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in data["pillar_4_lwe_subset_sum"]["cases"]:
        bns = [a for a in c["level_audits"] if a["is_bottleneck"]]
        if bns:
            bn = max(bns, key=lambda x: x["slope"])
            rho_s = f"{bn['rho_best']:.4f}"
            sl_s = f"{bn['slope']:.4f}"
            pr_ex = format_sci(bn["fmm"]["proven_rect_2.371339"]["exact_gain"])
            r225_ex = format_sci(bn["fmm"]["omega_2.25_rect"]["exact_gain"])
            pr_id = format_sci(bn["fmm"]["proven_rect_2.371339"]["ideal_gain"])
        else:
            rho_s = sl_s = pr_ex = r225_ex = pr_id = "—"
        ml = "—" if c["mem_limit"] is None else f"{c['mem_limit']:.2f}"
        bt = "inf" if c["base_time"] is None else f"{c['base_time']:.6f} ($S^{{{c['base_over_S']:.4f}}}$)"
        lt = "inf" if c["lsf_time"] is None else f"{c['lsf_time']:.6f} ($S^{{{c['lsf_over_S']:.4f}}}$)"
        print(f"| {c['case']} | {c['S_exp']:.4f} | {ml} | {bt} | {lt} | {rho_s} | {sl_s} | {pr_ex} | {r225_ex} | {pr_id} |")


if __name__ == "__main__":
    main()
