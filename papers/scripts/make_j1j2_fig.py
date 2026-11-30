"""Generate publication-quality figure for the Certified 2D J1-J2 Heisenberg SDP paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    data = json.loads((root / "research/j1j2_sdp_cert/results/j1j2_certified_sdp_bounds.json").read_text())

    j2_keys = sorted(data["reference_4x4_torus_ed"].keys(), key=float)
    j2_vals = [float(k) for k in j2_keys]

    ed4 = [data["reference_4x4_torus_ed"][k] for k in j2_keys]
    c_2x2 = [data["clusters"]["2x2_4site"]["bounds"][k]["e_certified_float"] for k in j2_keys]
    c_star = [data["clusters"]["5site_star"]["bounds"][k]["e_certified_float"] for k in j2_keys]
    c_3x3 = [data["clusters"]["3x3_9site"]["bounds"][k]["e_certified_float"] for k in j2_keys]
    c_12 = [data["clusters"]["12site_octagon"]["bounds"][k]["e_certified_float"] for k in j2_keys]
    c_13 = [data["clusters"]["13site_diamond"]["bounds"][k]["e_certified_float"] for k in j2_keys]

    # Literature thermodynamic benchmarks (Sandvik 1997 QMC, Nomura & Imada PRX 2021, Wang et al. PRX 2024)
    lit_j2 = [0.0, 0.40, 0.50, 0.55, 1.00]
    lit_e0 = [-0.669437, -0.5253, -0.4958, -0.4863, -0.71436]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 200,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Full J2/J1 phase diagram [0, 1]
    ax1.axvspan(0.45, 0.60, color="#ffe8cc", alpha=0.55, label="Frustrated spin-liquid / VBS window")
    ax1.plot(lit_j2, lit_e0, "k--o", ms=5, lw=1.6, label=r"$N\to\infty$ QMC/VMC/DMRG reference")
    ax1.plot(j2_vals, c_13, color="#d9480f", marker="*", ms=7.5, lw=2.3, zorder=6, label=r"13-site $D_4$ diamond (exact 3-limb SOS)")
    ax1.plot(j2_vals, ed4, color="#555555", ls=":", marker="s", ms=4, lw=1.3, label=r"$4\times 4$ torus ED ceiling ($\mathbb{Z}_4^2$)")
    ax1.plot(j2_vals, c_12, color="#c92a2a", marker="^", ms=5.0, lw=1.6, alpha=0.85, label=r"12-site $D_4$ octagon (exact int SOS)")
    ax1.plot(j2_vals, c_3x3, color="#1864ab", marker="D", ms=4.2, lw=1.5, label=r"$3\times 3$ 9-site (50-digit $\mathrm{mpmath.iv}$)")
    ax1.plot(j2_vals, c_star, color="#2b8a3e", ls="-.", lw=1.2, label="5-site Anderson star (exact)")
    ax1.plot(j2_vals, c_2x2, color="#868e96", ls="--", lw=1.0, alpha=0.8, label=r"$2\times 2$ plaquette")

    ax1.set_xlabel(r"Frustration ratio $J_2 / J_1$")
    ax1.set_ylabel(r"Ground-state energy per site $e_0 / J_1$")
    ax1.set_title(r"(a) Certified $N\to\infty$ Lower Bounds across $J_2/J_1 \in [0, 1]$")
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(-1.05, -0.45)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.03, 0.01), frameon=True, framealpha=0.92, ncol=1, fontsize=7.3)

    # Panel B: Zoom into the frustrated spin-liquid regime J2/J1 in [0.38, 0.62]
    zoom_mask = [0.38 <= v <= 0.62 for v in j2_vals]
    zj2 = [v for v, m in zip(j2_vals, zoom_mask) if m]
    zed4 = [v for v, m in zip(ed4, zoom_mask) if m]
    zc13 = [v for v, m in zip(c_13, zoom_mask) if m]
    zc12 = [v for v, m in zip(c_12, zoom_mask) if m]
    zc33 = [v for v, m in zip(c_3x3, zoom_mask) if m]

    ax2.axvspan(0.45, 0.60, color="#ffe8cc", alpha=0.45)
    ax2.plot([0.40, 0.50, 0.55], [-0.5253, -0.4958, -0.4863], "k--o", ms=5.5, lw=1.8, label=r"$N\to\infty$ VMC/DMRG")
    ax2.plot(zj2, zc13, color="#d9480f", marker="*", ms=8.5, lw=2.4, zorder=6, label="13-site diamond (breaks torus!)")
    ax2.plot(zj2, zed4, color="#555555", ls=":", marker="s", ms=4.5, lw=1.4, label=r"$4\times 4$ torus ED ceiling")
    ax2.plot(zj2, zc12, color="#c92a2a", marker="^", ms=5.0, lw=1.6, alpha=0.85, label="12-site octagon (certified)")
    ax2.plot(zj2, zc33, color="#1864ab", marker="D", ms=4.5, lw=1.5, label=r"$3\times 3$ 9-site (certified)")
    ax2.fill_between(zj2, zed4, zc13, color="#d9480f", alpha=0.16, label=r"Gain above $\mathbb{Z}_4^2$ ceiling")

    # Annotate J2=0.50 certified breakthrough above 4x4 torus ED!
    e13_05 = data["clusters"]["13site_diamond"]["bounds"]["0.50"]["e_certified_float"]
    ed_05 = data["reference_4x4_torus_ed"]["0.50"]
    ax2.annotate(
        f"13-site cert: {e13_05:.5f}\n(+{e13_05 - ed_05:.4f} ABOVE 4x4 torus!)",
        xy=(0.50, e13_05),
        xytext=(0.405, -0.567),
        arrowprops=dict(arrowstyle="->", color="#d9480f", lw=1.2),
        fontsize=7.8,
        color="#c2410c",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d9480f", alpha=0.92),
    )

    ax2.set_xlabel(r"Frustration ratio $J_2 / J_1$")
    ax2.set_ylabel(r"Energy per site $e_0 / J_1$")
    ax2.set_title(r"(b) High-Frustration Zoom ($0.40 \leq J_2/J_1 \leq 0.60$)")
    ax2.set_xlim(0.39, 0.61)
    ax2.set_ylim(-0.575, -0.478)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)

    plt.tight_layout()
    out_dir = root / "papers/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "j1j2_certified_sdp_bounds.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "j1j2_certified_sdp_bounds.png", dpi=200, bbox_inches="tight")
    print("Saved papers/figures/j1j2_certified_sdp_bounds.{pdf,png}")


if __name__ == "__main__":
    main()
