"""Generate upgraded submission-ready 2-panel figure for the Planar Weight-6 qLDPC arXiv paper:
  (a) Full R = d hook-safe interleaved (depth 7-8) vs. sequential (depth 12) Z-basis memory curves.
  (b) Unconstrained vs. Orthogonal-Sweep Hook-Safe SAT schedule depth & circuit-distance preservation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    s4 = json.loads((root / "research/planar_qldpc_w6/results/stage4_stim_circuit_study.json").read_text())
    s5 = json.loads((root / "research/planar_qldpc_w6/results/stage5_interleaved_rd_study.json").read_text())

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.2,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "figure.dpi": 200,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel (a): Full R = d hook-safe interleaved Z-memory threshold curves (solid) + key Stage 4 12-layer curves (dashed)
    sw5 = s5["threshold_sweep_R_eq_d"]
    curves = [
        ("Grafted_Fam1_3x4_k12_n117_k12_d6", r"Grafted Fam1 $[[117,12,6]]$ ($R=6$, $D=8$)", "#e8590c", "o", "-"),
        ("Fam1_3x4_k12_n192_k12_d8", r"Fam1 $[[192,12,8]]$ ($R=8$, $D=8$)", "#1971c2", "s", "-"),
        ("Fam1_3x4_k12_n300_k12_d10", r"Fam1 $[[300,12,10]]$ ($R=10$, $D=8$)", "#2b8a3e", "^", "-"),
        ("Pub_Liang2025_88_6_6", r"Liang 2025 $[[88,6,6]]$ ($R=6$, $D=7$)", "#862e9c", "D", "--"),
        ("Pub_Steffan2025_288_8_12", r"Steffan 2025 $[[288,8,12]]$ ($R=12$, $D=8$)", "#495057", "v", "--"),
    ]

    for key, label, col, mk, ls in curves:
        zmap = sw5[key]["Z"]
        ps = sorted(zmap.keys(), key=float)
        xs, ys, ylo, yhi = [], [], [], []
        for p_str in ps:
            rec = zmap[p_str]
            val = rec["ler_per_round_per_logical"]
            lo, hi = rec["ler_prpl_ci95"]
            if val > 0:
                xs.append(float(p_str) * 100.0)
                ys.append(val)
                ylo.append(max(val - lo, 0.0))
                yhi.append(max(hi - val, 0.0))
            else:
                # 0-fail point: plot upper 95% Wilson bound as downward marker
                xs.append(float(p_str) * 100.0)
                ys.append(hi)
                ylo.append(0.0)
                yhi.append(0.0)
        ax1.errorbar(xs, ys, yerr=[ylo, yhi], color=col, marker=mk, ls=ls, lw=1.7, ms=5.0, capsize=2.5, label=label)

    # Overlay Stage 4 12-layer sequential Fam1 [[192,12,8]] (R=4, d_circ=7/8) for direct schedule comparison!
    s4_sw = s4.get("threshold_sweep", {})
    if "Fam1_3x4_k12_n192_k12_d8" in s4_sw:
        z4 = s4_sw["Fam1_3x4_k12_n192_k12_d8"]["Z"]
        ps4 = sorted(z4.keys(), key=float)
        x4 = [float(p) * 100.0 for p in ps4 if z4[p]["ler_per_round_per_logical"] > 0]
        y4 = [z4[p]["ler_per_round_per_logical"] for p in ps4 if z4[p]["ler_per_round_per_logical"] > 0]
        ax1.plot(x4, y4, color="#1971c2", ls=":", marker="x", ms=5, lw=1.3, alpha=0.85,
                 label=r"Fam1 $[[192,12,8]]$ 12-layer seq ($R=4$, $d_{\rm circ}=7$)")

    # Mark interleaved crossing if found
    cr = s5.get("threshold_crossings_Z", {})
    cp = cr.get("Fam1_grafted_d6_vs_d8") or cr.get("Fam1_d6_vs_d8") or cr.get("Fam1_d8_vs_d10")
    if cp is not None:
        ax1.axvline(cp * 100.0, color="#c92a2a", ls="--", lw=1.2, alpha=0.75)
        ax1.text(cp * 100.0 - 0.01, 2.2e-3, f"$p_{{\\rm th}}^{{\\rm int}} \\approx {cp*100:.2f}\\%$",
                 color="#c92a2a", fontsize=8.3, fontweight="bold", ha="right",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c92a2a", alpha=0.88))

    ax1.set_yscale("log")
    ax1.set_xlim(0.18, 0.47)
    ax1.set_ylim(4e-5, 2.5e-2)
    ax1.set_xlabel("Circuit-level depolarizing noise rate $p$ (%)")
    ax1.set_ylabel(r"Per-round per-logical Z error rate $\bar{p}_L$")
    ax1.set_title(r"(a) Full $R=d$ Memory Scaling (Hook-Safe Depth 7–8 vs. 12-Layer Seq.)")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (b): Grouped bar chart of d_circ / d_exact (min(Z,X) / d_exact) across all 8 codes:
    # Unconstrained SAT vs. Orthogonal-Sweep Hook-Safe SAT (annotated with CNOT depth D)!
    scheds = s5["schedules"]
    order = [
        ("Pub_Liang2025_88_6_6", "Liang [88,6,6]"),
        ("Pub_Liang2025_188_8_9", "Liang [188,8,9]"),
        ("Pub_Steffan2025_288_8_12", "Steffan [288,8,12]"),
        ("Grafted_Fam1_3x4_k12_n117_k12_d6", "Graft-F1 [117,12,6]"),
        ("Fam1_3x4_k12_n120_k12_d6", "Fam1 [120,12,6]"),
        ("Grafted_Fam3_3x4_k10_n175_k10_d8", "Graft-F3 [175,10,8]"),
        ("Fam1_3x4_k12_n192_k12_d8", "Fam1 [192,12,8]"),
        ("Fam1_3x4_k12_n300_k12_d10", "Fam1 [300,12,10]"),
    ]
    labels = [lbl for _, lbl in order]
    x = np.arange(len(order))
    w = 0.36
    u_ratios = []
    h_ratios = []
    u_deps = []
    h_deps = []
    for k, _ in order:
        si = scheds[k]
        d_ex = si["d_exact"]
        u_ratios.append(min(si["unconstrained_sat_d_circ_Z_ub"], si["unconstrained_sat_d_circ_X_ub"], d_ex) / d_ex)
        h_ratios.append(min(si["d_circ_Z_ub"], si["d_circ_X_ub"], d_ex) / d_ex)
        u_deps.append(si["unconstrained_sat_depth"])
        h_deps.append(si["depth"])

    b1 = ax2.bar(x - w / 2, u_ratios, w, color="#fa5252", alpha=0.82, edgecolor="#c92a2a", label="Unconstrained SAT (depth 7–9)")
    b2 = ax2.bar(x + w / 2, h_ratios, w, color="#2f9e44", alpha=0.88, edgecolor="#2b8a3e", label="Orthogonal-sweep SAT (depth 7–8)")
    ax2.axhline(1.0, color="#222222", ls="--", lw=1.0, alpha=0.7)

    for rect, dep in zip(b1, u_deps):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.04, h + 0.025, f"D={dep}", ha="center", va="bottom", fontsize=6.4, color="#c92a2a")
    for rect, dep in zip(b2, h_deps):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2 + 0.05, h + 0.025, f"D={dep}", ha="center", va="bottom", fontsize=6.4, color="#2b8a3e", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.4, rotation=28, ha="right")
    ax2.set_ylim(0.0, 1.18)
    ax2.set_ylabel(r"Normalized circuit distance $\min(d_{\rm circ}^Z, d_{\rm circ}^X) / d$")
    ax2.set_title(r"(b) Hook-Error Elimination via Orthogonal-Sweep SAT (8/8 Full $d$)")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    out_dir = root / "papers/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "planar_qldpc_stim_threshold.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "planar_qldpc_stim_threshold.png", dpi=200, bbox_inches="tight")
    print("Saved upgraded papers/figures/planar_qldpc_stim_threshold.{pdf,png}")


if __name__ == "__main__":
    main()
