"""CPU-only publication-grade figure generator for the ZK Algebraic & Lattice-Folding
NTT Cryptanalysis technical report."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_all_figures() -> list[str]:
    emp = json.loads(Path("results/zk_empirical_dreg_and_freelunch.json").read_text())
    dep = json.loads(Path("results/zk_deployed_security_margins.json").read_text())
    lat = json.loads(Path("results/lattice_ntt_soundness.json").read_text())

    out_dir = Path("reports/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # -------------------------------------------------------------------------
    # Figure 1: Empirical Macaulay Non-Semi-Regular Rank Drops & FreeLunch Timing
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)
    by_prim = {r["primitive"]: r for r in emp["experiment_2_empirical_dreg_rank_drops"]}
    curves = [
        ("Poseidon2 (Partial-only, t=3, a=3, R_P=3)", "Poseidon2 (semi-regular, FreeLunch GB)", "#2563eb", "o-"),
        ("Rescue-Prime (t=2, a=3, R=2)", "Rescue-Prime (non-SR drop at D=4)", "#d97706", "s-"),
        ("Anemoi Flystel (l=1, t=2, a=3, R=2)", "Anemoi Flystel (non-SR drop at D=4)", "#7c3aed", "^-"),
        ("Reinforced Concrete Bricks (t=3, d=3, R=2, no Bars)", "RC Bricks w/o Bars (drop at D=3, 9x collapse)", "#dc2626", "D-"),
    ]
    for key, label, color, fmt in curves:
        rows = by_prim[key]["by_degree"]
        ds = [r["degree"] for r in rows]
        defs = [r["hom_rank_defect"] for r in rows]
        ax1.plot(ds, defs, fmt, color=color, linewidth=2.1, markersize=6, label=label)
    ax1.set_title("A. Empirical Macaulay Homogeneous Rank Defect vs Degree D (F_257)", fontweight="bold")
    ax1.set_xlabel("Macaulay Degree D")
    ax1.set_ylabel("Homogeneous Rank Defect  (rank_semi - rank_emp)")
    ax1.set_xticks(range(1, 8))
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Panel B: Live FreeLunch FGLM quotient dim vs solve time (log-log)
    fl_rows = [r for r in emp["experiment_3_live_cico_solvers"] if "FreeLunch" in r["case"]]
    labels_b = [
        r["case"].replace("Poseidon2 Partial FreeLunch (", "").replace(")", "").replace(", t=3, a=3", "").replace(", t=4", "")
        for r in fl_rows
    ]
    dims_b = [r["quotient_dim"] for r in fl_rows]
    times_b = [r["elapsed_ms"] for r in fl_rows]
    colors_b = ["#0284c7" if "REAL" not in l else "#dc2626" for l in labels_b]
    y_pos = np.arange(len(labels_b))
    bars = ax2.barh(y_pos, times_b, color=colors_b, alpha=0.88)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{l}\n(D={d})" for l, d in zip(labels_b, dims_b)], fontsize=8.0)
    ax2.set_xlabel("Exact CPU Solve Time (ms, log scale) — Zero F4 Reductions")
    ax2.set_title("B. Live Zero-F4 FreeLunch + Krylov FGLM CICO-1 Solves", fontweight="bold")
    for bar, t_ms in zip(bars, times_b):
        ax2.text(t_ms * 1.15, bar.get_y() + bar.get_height() / 2.0, f"{t_ms:.1f} ms", va="center", fontsize=8.0)
    ax2.set_xlim(1.0, max(times_b) * 5.0)

    fig.tight_layout()
    p1 = out_dir / "zk_empirical_macaulay_rank_drops.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # -------------------------------------------------------------------------
    # Figure 2: Deployed ZK Hash Classical & Quantum Algebraic Margins
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.2, 6.2), dpi=180)
    names = [r["name"] for r in dep]
    y = np.arange(len(names))
    h = 0.27

    fl_cl = [r["cico_msec_cheaplunch_wied_bits"] for r in dep]
    q_alg = [r["quantum_algebraic_best_bits"] for r in dep]
    tgts = [r["target_bits"] for r in dep]
    w5c = [r["wave5c_audit_wied_bits"] if r["wave5c_audit_wied_bits"] is not None else np.nan for r in dep]

    ax.barh(y - h, fl_cl, height=h, color="#2563eb", alpha=0.9, label="Corrected Classical Best Algebraic (CICO-m_sec, ω=2.0)")
    ax.barh(y, q_alg, height=h, color="#7c3aed", alpha=0.85, label="Quantum Hybrid Algebraic (Grover-Hybrid, ω=2.0)")
    ax.scatter(tgts, y, color="#16a34a", marker="|", s=260, linewidths=2.5, zorder=5, label="Claimed Target Security (100b / 128b)")
    valid_w5c = [(v, yi) for v, yi in zip(w5c, y) if not np.isnan(v)]
    ax.scatter(
        [v for v, _ in valid_w5c],
        [yi + h for _, yi in valid_w5c],
        color="#ea580c", marker="x", s=55, linewidths=1.8, zorder=5,
        label="Wave 5C Rough Estimate (Audit Comparison)",
    )

    # Annotate zero-mid-round-slack & below-target flags
    for idx, r in enumerate(dep):
        if r["mid_subspace_collapse_dim"] > 0 and r["family"] == "poseidon2":
            ax.text(fl_cl[idx] + 4, idx - h, f"0 SLACK ({r['mid_subspace_collapse_dim']}D collapse)", color="#dc2626", fontsize=7.6, va="center", fontweight="bold")
        elif r["name"].startswith("Anemoi"):
            ax.text(132.5, idx - h, "120.7b < 128b (FreeLunch!)", color="#dc2626", fontsize=7.8, va="center", fontweight="bold")
        elif r["name"].startswith("Triton"):
            ax.text(170.0, idx - h, "2/5 LUT bypass (3 active)", color="#b45309", fontsize=7.6, va="center", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlabel("Bit Security (log2 operations)")
    ax.set_title("Deployed ZK-SNARK Hash Functions: Classical, Quantum, & Wave 5C Audit Security Margins", fontweight="bold")
    ax.set_xlim(0, 395)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    p2 = out_dir / "zk_deployed_security_margins.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # -------------------------------------------------------------------------
    # Figure 3: Lattice-Folding NTT Soundness & LLL Zero-Divisor Pareto (k=2..64)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=180)
    bb_sw = lat["splitting_lll_sweeps"]["babybear_31b_d64_sweep"]
    gl_sw = lat["splitting_lll_sweeps"]["goldilocks_64b_d64_sweep"]
    ks = [r["splitting_k"] for r in bb_sw]

    ax1.plot(ks, [r["parseval_R_inv_l2"] for r in gl_sw], "--", color="#2563eb", alpha=0.7, label="Goldilocks Parseval bound q^(1/k)")
    ax1.plot(ks, [r["extracted_l2_norm"] for r in gl_sw], "o-", color="#1d4ed8", linewidth=2.0, label="Goldilocks live LLL ||c||_2")
    ax1.plot(ks, [r["parseval_R_inv_l2"] for r in bb_sw], "--", color="#dc2626", alpha=0.7, label="BabyBear Parseval bound q^(1/k)")
    ax1.plot(ks, [r["extracted_l2_norm"] for r in bb_sw], "s-", color="#b91c1c", linewidth=2.0, label="BabyBear live LLL ||c||_2")
    ax1.axhline(2.0, color="#64748b", linestyle=":", linewidth=1.2, label="Ternary diff ||c_1-c_2||_inf = 2")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_xlabel("Cyclotomic Splitting Factors k  (d = 64)")
    ax1.set_ylabel("Zero-Divisor l2 Norm ||c||_2  (log scale)")
    ax1.set_title("A. Live LLL Shortest Zero-Divisor vs Parseval Bound", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel B: Single-challenge soundness bits (-log2 P_zd) vs splitting k
    bb_snd = [-r["full_ring_zd_prob_log2"] for r in bb_sw]
    gl_snd = [-r["full_ring_zd_prob_log2"] for r in gl_sw]
    ax2.plot(ks, gl_snd, "o-", color="#1d4ed8", linewidth=2.2, label="Goldilocks (64b, d=64): optimal k*=16 (252b)")
    ax2.plot(ks, bb_snd, "s-", color="#b91c1c", linewidth=2.2, label="BabyBear (31b, d=64): optimal k*=8 (245b)")
    ax2.axhline(128.0, color="#16a34a", linestyle="--", linewidth=1.6, label="128-bit Single-Challenge Soundness Threshold")
    ax2.axhspan(10.0, 128.0, color="#fee2e2", alpha=0.35)
    ax2.annotate("k=64 BabyBear:\n24.9b (6x reps!)", xy=(64, bb_snd[-1]), xytext=(12, 22),
                 arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.3}, fontsize=8.0, color="#991b1b", fontweight="bold")
    ax2.annotate("k=64 Goldilocks:\n58.0b (3x reps!)", xy=(64, gl_snd[-1]), xytext=(20, 380),
                 arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.3}, fontsize=8.0, color="#1e3a8a", fontweight="bold")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_ylim(12.0, 4500.0)
    ax2.set_xticks(ks)
    ax2.set_xticklabels([str(k) for k in ks])
    ax2.set_xlabel("Cyclotomic Splitting Factors k  (d = 64)")
    ax2.set_ylabel("Single-Challenge Soundness Bits  (-log2 P_zd)")
    ax2.set_title("B. NTT Speed vs Folding Soundness Pareto Frontier", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True)

    fig.tight_layout()
    p3 = out_dir / "lattice_ntt_soundness_pareto.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    return saved


if __name__ == "__main__":
    paths = generate_all_figures()
    print("Generated figures:", paths)
