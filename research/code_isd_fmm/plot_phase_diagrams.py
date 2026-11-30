"""Generate publication-grade phase diagram figures for Code-Based ISD & LWE FMM+NNS research."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .nns_models import (
    ALPHA_RECT_PROVEN,
    OMEGA_9_4,
    OMEGA_PROVEN,
    effective_inner_exponent_rect,
    effective_inner_exponent_square,
)


def plot_rect_vs_square_crossover(out_path: Path) -> None:
    """Plot Theorem 1 & Theorem 2: effective inner FMM exponent vs finite-d penalty ratio eps."""
    eps = np.linspace(0.0, 0.98, 400)
    k_sq_237 = np.array([effective_inner_exponent_square(OMEGA_PROVEN, e) for e in eps])
    k_sq_225 = np.array([effective_inner_exponent_square(OMEGA_9_4, e) for e in eps])
    k_rect = np.array([effective_inner_exponent_rect(ALPHA_RECT_PROVEN, e) for e in eps])
    k_ideal = np.array([effective_inner_exponent_square(2.0, e) for e in eps])

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=180)
    ax.plot(eps, np.minimum(k_sq_237, 2.05), label=r"Square MM ($\omega = 2.371339$)", lw=2.2, color="#d62728")
    ax.plot(eps, np.minimum(k_sq_225, 2.05), label=r"Square MM ($\omega = 9/4 = 2.25$)", lw=2.2, color="#ff7f0e")
    ax.plot(eps, k_rect, label=r"Proven Rect MM ($\alpha = 0.321334$, corner $D=N_g^\alpha$)", lw=2.4, color="#1f77b4")
    ax.plot(eps, np.minimum(k_ideal, 2.05), "--", label=r"Ideal limit ($\omega = 2.0$)", lw=1.6, color="#2ca02c")
    ax.axhline(2.0, color="black", ls=":", lw=1.2, label="Brute-force ceiling ($\\kappa = 2$)")

    # Mark exact crossovers
    ax.scatter([1.0 - (4.0 / 1.82418 - 2.0) / ALPHA_RECT_PROVEN], [1.82418], color="#1f77b4", zorder=5, s=45)
    ax.annotate(r"Rect beats Sq(2.371): $\kappa=1.824$", xy=(0.399, 1.824), xytext=(0.12, 1.89),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0), fontsize=8.5, color="#1f77b4")
    ax.scatter([1.0 - (4.0 / 1.88163 - 2.0) / ALPHA_RECT_PROVEN], [1.88163], color="#ff7f0e", zorder=5, s=45)
    ax.annotate(r"Rect beats Sq(2.25): $\kappa=1.882$", xy=(0.608, 1.882), xytext=(0.35, 1.945),
                arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.0), fontsize=8.5, color="#cc5500")

    ax.set_xlim(0.0, 0.98)
    ax.set_ylim(1.30, 2.04)
    ax.set_xlabel(r"Finite-$d$ linear-degree tensor penalty ratio $\epsilon(\theta) = 2\psi(\gamma_{\mathrm{eff}}, \theta) / H_2(\theta)$")
    ax.set_ylabel(r"Effective inner FMM exponent $\kappa_{\mathrm{eff}}(\epsilon)$")
    ax.set_title("Theorem 1 & 2: Rectangular MM Breaks the Square-MM Finite-$d$ Cutoff")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_spherical_and_hamming_gains(results_path: Path, out_path: Path) -> None:
    """Plot ideal large-d vs exact linear-degree Krawtchouk NNS exponent gains."""
    data = json.loads(results_path.read_text())
    sph = data["pillar_2_nns_primitive"]["spherical_saturated"]
    rhos = [r["rho"] for r in sph]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=180)

    # Panel A: Ideal large-d gains
    ax1.plot(rhos, [r["proven_rect_2.371339"]["ideal_gain"] for r in sph], "o-", label=r"$\omega=2.371339$ (ideal $d\gg\log M$)", lw=2.0, color="#d62728")
    ax1.plot(rhos, [r["omega_2.25_rect"]["ideal_gain"] for r in sph], "s-", label=r"$\omega=2.25$ (ideal $d\gg\log M$)", lw=2.0, color="#1f77b4")
    ax1.axvline(0.360744, color="#d62728", ls="--", lw=1.1, alpha=0.7, label=r"$\rho^*(2.371)=0.3607$")
    ax1.axvline(0.500000, color="#1f77b4", ls="--", lw=1.1, alpha=0.7, label=r"$\rho^*(2.25)=0.5000$")
    ax1.set_xlabel(r"Target correlation $\rho$")
    ax1.set_ylabel(r"Exponent reduction $\Delta c = c_{\mathrm{LSF}} - c_{\mathrm{hybrid}}$")
    ax1.set_title("Idealized $d \\gg \\log M$ Limit (Zero Tensor Penalty)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8)

    # Panel B: Exact linear-degree Krawtchouk gains (log scale)
    def pos(vals: list[float]) -> list[float]:
        return [v if v > 1e-13 else float("nan") for v in vals]

    ax2.semilogy(rhos, pos([r["proven_sq_2.371339"]["exact_gain"] for r in sph]), "o--", label=r"$\omega=2.371$ Square (exact $t=\theta d$)", lw=1.8, color="#d62728")
    ax2.semilogy(rhos, pos([r["proven_rect_2.371339"]["exact_gain"] for r in sph]), "o-", label=r"$\omega=2.371$ Rect $\alpha=0.321$ (exact)", lw=2.0, color="#9467bd")
    ax2.semilogy(rhos, pos([r["omega_2.25_rect"]["exact_gain"] for r in sph]), "s-", label=r"$\omega=2.25$ Rect (exact)", lw=2.0, color="#1f77b4")
    ax2.semilogy(rhos, pos([r["omega_2.25_rect"]["simhash_gain"] for r in sph]), "^:", label=r"$\omega=2.25$ Rotated SimHash (exact)", lw=1.8, color="#2ca02c")
    ax2.set_xlabel(r"Target correlation $\rho$")
    ax2.set_ylabel(r"Exact finite-$d$ gain $\Delta c$ (log scale)")
    ax2.set_title("Exact Cryptographic $d = \\Theta(\\log M)$ (Linear Degree $t=\\theta d$)")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=7.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_isd_rate_phase_diagram(results_path: Path, out_path: Path) -> None:
    """Plot ISD marginal Hamming LSF slope vs code rate R (FD GV) & LPN regimes."""
    data = json.loads(results_path.read_text())
    rows = data["pillar_3_isd_fmm"]["direct_audit"]
    fd_rows = [r for r in rows if r["regime"].startswith("FD_") and r["mem_limit"] is None]
    fd_rows.sort(key=lambda r: r["rate"])

    rates = [r["rate"] for r in fd_rows]
    slopes = [
        max(q["marginal_lsf_slope"] for q in r["audits"]["proven_rect_2.371339"]["ideal_large_d"])
        for r in fd_rows
    ]
    min_rhos = [
        min(q["rho"] for q in r["audits"]["proven_rect_2.371339"]["ideal_large_d"])
        for r in fd_rows
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=180)
    ax1.plot(rates, slopes, "o-", color="#1f77b4", lw=2.2, label=r"Max marginal LSF slope $\kappa_{\mathrm{MO}}$")
    ax1.axhline(2.0 * OMEGA_PROVEN / 3.0, color="#d62728", ls="--", lw=1.4, label=r"$2\omega/3 = 1.5809$ ($\omega=2.371339$)")
    ax1.axhline(2.0 * OMEGA_9_4 / 3.0, color="#ff7f0e", ls="--", lw=1.4, label=r"$2\omega/3 = 1.5000$ ($\omega=2.25$)")
    ax1.axhline(4.0 / 3.0, color="#2ca02c", ls=":", lw=1.3, label=r"$4/3 = 1.3333$ ($\omega=2.0$)")
    ax1.axvspan(0.0, 0.082, color="#d62728", alpha=0.10, label=r"Proven-$\omega$ FMM window ($R \lesssim 0.082$)")
    ax1.set_xlabel("Code rate $R = k/n$ (Full-Distance GV $w = \\delta_{\\mathrm{GV}}(R)$)")
    ax1.set_ylabel(r"Marginal Hamming LSF slope $\kappa_{\mathrm{MO}}$")
    ax1.set_title("Full-Distance GV ISD: FMM Activation vs. Rate")
    ax1.set_xlim(0.02, 0.45)
    ax1.set_ylim(1.25, 1.85)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper right")

    ax2.plot(rates, min_rhos, "s-", color="#9467bd", lw=2.2, label=r"Min NNS correlation $\rho = 1 - 2\gamma$")
    ax2.axhline(0.360744, color="#d62728", ls="--", lw=1.3, label=r"Spherical $\rho^*(2.371)=0.3607$")
    ax2.axhline(0.500000, color="#ff7f0e", ls="--", lw=1.3, label=r"Spherical $\rho^*(2.25)=0.5000$")
    ax2.set_xlabel("Code rate $R = k/n$ (Full-Distance GV)")
    ax2.set_ylabel(r"Target NNS correlation $\rho$")
    ax2.set_title("Why Worst-Case ISD ($R\\approx 0.42$) Rejects FMM")
    ax2.set_xlim(0.02, 0.45)
    ax2.set_ylim(0.10, 0.80)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.0, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    fig_dir = Path("reports/figures")
    plot_rect_vs_square_crossover(fig_dir / "code_isd_fmm_rect_crossover.png")
    res_path = Path("results/code_isd_fmm_results.json")
    if res_path.exists():
        plot_spherical_and_hamming_gains(res_path, fig_dir / "code_isd_fmm_nns_gains.png")
        plot_isd_rate_phase_diagram(res_path, fig_dir / "code_isd_fmm_isd_phase.png")
    print("Generated figures in", fig_dir)


if __name__ == "__main__":
    main()
