"""Generate publication-quality 2-panel figure for the Blackwell sm_120 Tensor-Core
MMA Arithmetic Specification paper (`papers/figures/sm120_mma_architecture.{pdf,png}`).

Reads live RTX 5080 probe measurements directly from
`research/blackwell_mma_spec/results/sm120_fp8_fp4_raw_probes.json` and
`research/blackwell_mma_spec/results/sm120_fp8_fp4_stress_verification.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    raw_path = root / "research/blackwell_mma_spec/results/sm120_fp8_fp4_raw_probes.json"
    stress_path = root / "research/blackwell_mma_spec/results/sm120_fp8_fp4_stress_verification.json"
    raw = json.loads(raw_path.read_text())
    stress = json.loads(stress_path.read_text())

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # ------------------------------------------------------------------
    # Panel (a): Effective Aligned Accumulator Width (bits)
    # ------------------------------------------------------------------
    labels = [
        "Hopper sm_90 FP8\n(WGMMA, lit. ref.)",
        "Blackwell FP16/BF16\n(m16n8k16, C5-01)",
        "Blackwell FP8\n(e4m3/e5m2, m16n8k32)",
        "Blackwell MXFP6\n(e3m2/e2m3, m16n8k32)",
        "Blackwell 2:4 Sparse\n(f16/bf16/fp8, mma.sp)",
        "Blackwell MXFP4\n(ue8m0, 4x16+outer)",
        "Blackwell NVFP4\n(ue4m3, 4x16+outer)",
    ]
    bits = [14, 26, 26, 26, 26, 36, 36]
    colors = ["#b0b7c3", "#2563eb", "#0d9488", "#0284c7", "#7c3aed", "#d97706", "#c2410c"]
    annotations = [
        "14b (FP22)",
        "26b (24+2g, 0/124k err)",
        "26b (24+2g, 0/80k err)",
        "26b (24+2g, 0/45k err)",
        "26b (24+2g, 0/50k err)",
        "36b (24+12g, 0/35k err)",
        "36b (24+12g, 0/25k err)",
    ]

    y = np.arange(len(labels))
    bars = ax1.barh(y, bits, color=colors, edgecolor="#1f2937", linewidth=0.6, height=0.62)
    ax1.axvline(24, color="#111827", linestyle="--", linewidth=1.1, zorder=3)
    ax1.text(24.7, -0.56, "FP32 (24b)", fontsize=8.0, fontweight="bold", color="#111827", va="top")

    for i, (b, txt) in enumerate(zip(bits, annotations)):
        ax1.text(b + 0.55, i, txt, va="center", ha="left", fontsize=8.0, color="#111827")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 58)
    ax1.set_xlabel("Internal Aligned Significand Width (bits = 24 + G)")
    ax1.set_title("(a) Blackwell sm_120 vs. Hopper Accumulator Width", fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel (b): Live RTX 5080 Guard-Bit & Sub-Block Cliff Probes
    # ------------------------------------------------------------------
    # Extract live C=2^12 + 32 * 2^(12-s) ULP delta for FP8 e4m3 and MXFP4
    fp8_rows = [r for r in raw["fp8_e4m3_e4m3"]["precision_probe_C_2p12"] if 18 <= r["shift_s"] <= 30]
    s_fp8 = [r["shift_s"] for r in fp8_rows]
    # index 5 corresponds to count=32
    ulp_fp8 = [r["delta_fp32_ulps"][5] for r in fp8_rows]

    mx_rows = [r for r in raw["fp4_block_scaled"]["mxfp4_C_probe"] if 18 <= r["shift_s"] <= 30]
    s_mx = [r["shift_s"] for r in mx_rows]
    ulp_mx = [r["delta_fp32_ulps"][5] for r in mx_rows]

    # Exact ideal FP32-rounded reference: floor(32 * 2^(23 - s)) = 2^(28 - s)
    s_all = np.arange(18, 31)
    ideal_32 = [max(0, 32.0 * (2.0 ** (23 - s))) for s in s_all]

    # Map 0 -> 0.25 on log2 y-axis so the sharp cliff drop to 0 is unmistakable
    def _plot_y(vals):
        return [v if v > 0 else 0.35 for v in vals]

    ax2.plot(
        s_all,
        _plot_y([int(v) if v >= 1 else 0 for v in ideal_32]),
        linestyle="--",
        color="#6b7280",
        linewidth=1.2,
        label="Exact RTZ (32 terms)",
        zorder=2,
    )
    ax2.plot(
        s_fp8,
        _plot_y(ulp_fp8),
        marker="o",
        markersize=5.2,
        linewidth=2.0,
        color="#0d9488",
        label="FP8 m16n8k32 (G=2)",
        zorder=4,
    )
    ax2.plot(
        s_mx,
        _plot_y(ulp_mx),
        marker="s",
        markersize=4.8,
        linewidth=1.8,
        color="#d97706",
        label="MXFP4 m16n8k64 (4x16+G=12)",
        zorder=3,
    )

    ax2.set_yscale("log", base=2)
    ax2.set_ylim(0.22, 2048)
    ax2.set_yticks([0.35, 1, 4, 16, 64, 256, 1024])
    ax2.set_yticklabels(["0\n(dropped)", "1", "4", "16", "64", "256", "1024"])
    ax2.set_xticks(range(18, 31, 2))
    ax2.set_xlim(17.7, 30.3)

    # Annotate cliffs
    ax2.axvline(25.5, color="#0d9488", linestyle=":", linewidth=1.2)
    ax2.annotate(
        "FP8 cutoff s=26\n(2^(E-25) kept)",
        xy=(25.0, 8.0),
        xytext=(18.5, 5.2),
        fontsize=7.8,
        color="#0f766e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.0},
    )
    ax2.annotate(
        "MXFP4 exact inner\n16-dot reaches s=28\n(neg-borrow to s=35)",
        xy=(28.0, 1.0),
        xytext=(23.1, 140),
        fontsize=7.6,
        color="#b45309",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 1.0},
    )

    ax2.set_xlabel("Product Shift s below C = 2^12  (32 terms of 2^(12-s))")
    ax2.set_ylabel("Measured Output Delta (FP32 ULPs)")
    ax2.set_title("(b) Live RTX 5080 Guard-Bit Cliffs (C + 32 Terms)", fontweight="bold", pad=10)
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.94, edgecolor="#d1d5db")
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=2.0)

    out_dir = root / "papers/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "sm120_mma_architecture.pdf"
    png_path = out_dir / "sm120_mma_architecture.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(
        f"Saved {pdf_path} and {png_path} "
        f"(verified {stress['total_mismatches']}/{stress['total_rows']} mismatches)"
    )


if __name__ == "__main__":
    main()
