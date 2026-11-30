"""Generate publication-quality figures for the Post-Crites-Stewart RS Proximity Gaps,
PCS Soundness Repricing, and Fiat-Shamir / KRS Grinding Cryptanalysis report.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("reports/figures")

# Clean publication styling
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "figure.dpi": 220,
    }
)


def _load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text())


def plot_proximity_bounds_and_counterexamples() -> Path:
    data = _load_json("pcs_rs_counterexamples.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left panel: Rate rho vs Decoding Radius
    rhos = np.linspace(0.01, 0.85, 300)
    udr = 0.5 * (1.0 - rhos)
    johnson = 1.0 - np.sqrt(rhos)
    capacity = 1.0 - rhos
    h2 = -rhos * np.log2(rhos) - (1.0 - rhos) * np.log2(1.0 - rhos)
    wall_bb_base = np.maximum(0.0, capacity - h2 / 30.907)
    wall_f16 = np.maximum(0.0, capacity - h2 / 16.0)

    ax1.fill_between(
        rhos, johnson, capacity, color="#f97316", alpha=0.14,
        label="Crites-Stewart (2025/2046) Disproved Gap $(1-\\sqrt{\\rho}, 1-\\rho)$"
    )
    ax1.plot(rhos, capacity, color="#dc2626", lw=2.2, ls="--", label="Capacity Bound $1 - \\rho$ (Disproved CA/MCA)")
    ax1.plot(rhos, wall_bb_base, color="#9333ea", lw=1.6, ls=":", label="Diamond-Gruen Wall (BabyBear base, 30.9b)")
    ax1.plot(rhos, wall_f16, color="#7c3aed", lw=1.4, ls="-.", label="Diamond-Gruen Wall ($\\mathbb{F}_{2^{16}}$, 16b)")
    ax1.plot(rhos, johnson, color="#2563eb", lw=2.4, label="Provable Johnson Bound $1 - \\sqrt{\\rho}$")
    ax1.plot(rhos, udr, color="#059669", lw=2.0, label="Unique Decoding Radius $(1 - \\rho)/2$")

    # Overlay live-verified BabyBear / M31 counterexample points
    ex_bb = [
        r for r in data["theorem_1a_coset_vanishing_list_explosions"]
        if r["field"] in ("BabyBear", "Mersenne31_CircleGroup_Fp2")
    ]
    ca_bb = [
        r for r in data["theorem_1b_coset_sumset_correlated_agreement_counterexamples"]
        if r["field"] == "BabyBear"
    ]
    ax1.scatter(
        [r["rho"] for r in ex_bb],
        [r["delta"] for r in ex_bb],
        color="#ea580c", edgecolor="black", s=58, zorder=6, marker="o",
        label="Live Thm 1A List Explosions (BabyBear / M31)"
    )
    ax1.scatter(
        [r["rho"] for r in ca_bb],
        [r["delta"] for r in ca_bb],
        color="#b91c1c", edgecolor="black", s=72, zorder=7, marker="D",
        label="Live Thm 1B Zero-CA Line Counterexamples"
    )

    ax1.set_xlim(0.0, 0.72)
    ax1.set_ylim(0.15, 1.0)
    ax1.set_xlabel("Reed-Solomon Code Rate $\\rho = k / n$")
    ax1.set_ylabel("Relative Hamming Distance $\\delta$")
    ax1.set_title("A. RS Decoding Regimes & Live Beyond-Johnson Counterexamples")
    ax1.legend(loc="lower left", fontsize=7.8)

    # Right panel: Exponential list-size scaling vs 1/eta at rho = 1/4
    curve = data["list_size_exponential_scaling_rho_quarter"]
    inv_eta = np.array([c["s"] for c in curve], dtype=float)
    log2_L = np.array([c["log2_list_size"] for c in curve], dtype=float)
    asymp = np.array([c["H2_over_eta_asymptotic"] for c in curve], dtype=float)
    # Reference polynomial bound poly(1/eta) = (1/eta)^2
    poly_ref = 2.0 * np.log2(inv_eta)

    ax2.plot(inv_eta, log2_L, "o-", color="#dc2626", lw=2.3, ms=6, label="Exact Coset-Vanishing $\\log_2 L = \\log_2 \\binom{s}{\\rho s + 1}$")
    ax2.plot(inv_eta, asymp, "--", color="#7f1d1d", lw=1.6, alpha=0.85, label="Asymptotic Envelope $H_2(1/4) / \\eta \\approx 0.811 / \\eta$")
    ax2.plot(inv_eta, poly_ref, "-.", color="#2563eb", lw=2.0, label="Refuted Poly Conjecture $\\log_2((1/\\eta)^2)$")
    ax2.fill_between(inv_eta, poly_ref, log2_L, color="#dc2626", alpha=0.10)

    # Highlight live-verified BabyBear s=32 point (2^24.74 = 28.05M codewords!)
    ax2.annotate(
        "Live-verified on real BabyBear\n& Goldilocks: $L = 2.80 \\times 10^7$ ($2^{24.74}$)",
        xy=(32, 24.74), xytext=(44, 16),
        arrowprops=dict(arrowstyle="->", color="#111827", lw=1.3),
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#d97706")
    )

    ax2.set_xlabel("Inverse Capacity Gap $1 / \\eta = s = |H/G|$ (at fixed rate $\\rho = 1/4$)")
    ax2.set_ylabel("List Size Exponent $\\log_2 L$")
    ax2.set_title("B. Exponential List-Size Explosion Beyond Johnson ($\\rho = 1/4$)")
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout()
    out = FIGURES_DIR / "pcs_proximity_bounds_and_counterexamples.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_zkvm_soundness_repricing() -> Path:
    data = _load_json("pcs_soundness_repricing.json")
    configs = data["deployed_configs"]

    names = [c["name"].replace("_", " ") for c in configs]
    y = np.arange(len(configs))
    cap = [c["capacity_total_bits"] for c in configs]
    j_tight = [c["johnson_tight_opt"]["total_bits"] for c in configs]
    j_bciks = [c["johnson_bciks_opt"]["total_bits"] for c in configs]
    udr = [c["udr_total_bits"] for c in configs]

    q_orig = [c["num_queries"] for c in configs]
    q_100 = [c["restore_100b"]["queries_johnson_finite_m"] for c in configs]
    q_128 = [c["restore_128b"]["queries_johnson_finite_m"] for c in configs]
    e128 = [c["restore_128b"]["min_ext_degree_no_commit_pow"] for c in configs]
    e_cur = [c["ext_degree"] for c in configs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.8), sharey=True)

    # Left panel: Concrete soundness bits under 4 regimes
    h = 0.20
    ax1.barh(y + 1.5 * h, cap, height=h, color="#fca5a5", edgecolor="#991b1b", label="Optimistic Capacity (Disproved)")
    ax1.barh(y + 0.5 * h, j_tight, height=h, color="#2563eb", label="Provable Johnson (Tight Linear-$N$)")
    ax1.barh(y - 0.5 * h, j_bciks, height=h, color="#60a5fa", label="Provable Johnson (Classic BCIKS $N^2$)")
    ax1.barh(y - 1.5 * h, udr, height=h, color="#059669", label="Provable UDR $(1-\\rho)/2$")

    ax1.axvline(64, color="#dc2626", ls=":", lw=1.4, label="64-bit Danger Floor")
    ax1.axvline(100, color="#111827", ls="--", lw=1.5, label="100-bit Target")
    ax1.axvline(128, color="#7c3aed", ls="-.", lw=1.4, label="128-bit Target")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 138)
    ax1.set_xlabel("Concrete Soundness (bits)")
    ax1.set_title("A. Post-Crites-Stewart Soundness Drop Across 14 Deployed PCS Configs")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        fontsize=7.8,
        ncol=2,
    )

    # Right panel: Query-count repricing to restore 100b and 128b provable Johnson
    h2 = 0.26
    ax2.barh(y + h2, q_orig, height=h2, color="#94a3b8", label="Original Deployed Queries $q$")
    ax2.barh(y, q_100, height=h2, color="#f59e0b", label="100-bit Provable Johnson $q_{100}^*$")
    ax2.barh(y - h2, q_128, height=h2, color="#b91c1c", label="128-bit Provable Johnson $q_{128}^*$")

    for idx in range(len(configs)):
        mult = q_100[idx] / q_orig[idx]
        ext_tag = f" [e{e_cur[idx]}->e{e128[idx]}]" if e128[idx] > e_cur[idx] else " [ok]"
        ax2.text(
            q_128[idx] + 4,
            y[idx],
            f"100b: {mult:.2f}x{ext_tag}",
            va="center",
            fontsize=7.7,
            color="#1f2937",
            fontweight="bold" if e128[idx] > e_cur[idx] else "normal",
        )

    ax2.set_xlim(0, 385)
    ax2.set_xlabel("Total Verifier Queries ($q$) & Required 128-bit Ext. Upgrade")
    ax2.set_title("B. Required Query Inflation & Extension Upgrade for 100b / 128b")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        fontsize=8.2,
        ncol=3,
    )

    fig.tight_layout()
    out = FIGURES_DIR / "pcs_zkvm_soundness_repricing.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fri_folding_and_fs_grinding() -> Path:
    data = _load_json("pcs_live_experiments.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left panel: Exhaustive F_257 FRI 2-to-1 folding across rho in {1/2, 1/4, 1/8}
    rows = data["exp_3a_fri_folding_distance_and_bad_challenges"]["exhaustive_f257"]
    labels = [f"$\\rho \\approx {r['rate_label']}$\n($\\delta={r['target_beyond_johnson_delta']:.3f}$)" for r in rows]
    x = np.arange(len(rows))
    w = 0.25

    sub_j_pres = [r["class1_sub_johnson"]["distance_preserved_fraction"] * 100.0 for r in rows]
    rand_bad = [r["class2_random_far_word"]["udr_bad_challenge_rate"] * 100.0 for r in rows]
    adv_bad = [r["class3_adversarial_coset_sumset"]["folded_bad_challenge_rate"] * 100.0 for r in rows]

    b1 = ax1.bar(x - w, sub_j_pres, width=w, color="#059669", label="Class I: Sub-Johnson Distance Preserved (%)")
    b2 = ax1.bar(x, rand_bad, width=w, color="#2563eb", label="Class II: Random Far Word UDR Bad Rate (%)")
    b3 = ax1.bar(x + w, adv_bad, width=w, color="#dc2626", label="Class III: Beyond-Johnson Coset-Sumset Bad Rate (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2.0,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 142)
    ax1.set_ylabel("Percentage of All 257 Challenges in $\\mathbb{F}_{257}$ (%)")
    ax1.set_title("A. Live Exhaustive FRI 2-to-1 Folding Across $\\rho \\in \\{1/2, 1/4, 1/8\\}$")
    ax1.legend(loc="upper center", fontsize=8.0, ncol=1)

    # Right panel: Live SHA-256 Fiat-Shamir grinding sweep k = 1..6
    sweep = data["exp_3b_fiat_shamir_grinding_forgery"]["chained_sumcheck_k_sweep_f257"]
    ks = np.array([r["num_stages_k"] for r in sweep], dtype=float)
    emp_log2 = np.array([r["empirical_grind_work_log2"] for r in sweep], dtype=float)
    naive_sz_log2 = np.array([r["naive_product_work_sz_log2"] for r in sweep], dtype=float)
    naive_avg_log2 = np.array([r["naive_product_work_avg_log2"] for r in sweep], dtype=float)
    seq_theory_log2 = np.array([math.log2(r["expected_sequential_hashes_avg"]) for r in sweep], dtype=float)

    ax2.plot(ks, naive_avg_log2, "s--", color="#6b7280", lw=1.7, label="Naive Product Soundness $(p)^k$")
    ax2.plot(ks, naive_sz_log2, "^-", color="#2563eb", lw=2.1, label="Naive Schwartz-Zippel Product $(p/D)^k$")
    ax2.plot(ks, seq_theory_log2, ":", color="#d97706", lw=2.0, label="State-Restoration Theory $k \\cdot p$")
    ax2.plot(ks, emp_log2, "o-", color="#dc2626", lw=2.5, ms=7, label="Live SHA-256 Sequential Forgery (Verified!)")
    ax2.fill_between(ks, emp_log2, naive_sz_log2, color="#dc2626", alpha=0.11)

    last = sweep[-1]
    ax2.annotate(
        f"Live $k=6$ forgery:\n{last['empirical_total_sha256_hashes']:,} SHA-256 hashes ({last['elapsed_ms']:.2f} ms)\nSpeedup: $2^{{{last['log2_speedup_vs_naive_sz']:.1f}}}\\times$ vs SZ product",
        xy=(6, emp_log2[-1]), xytext=(3.15, 16.5),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.4),
        fontsize=8.3, bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#dc2626")
    )

    ax2.set_xticks(ks)
    ax2.set_xlabel("Chained Fiat-Shamir Stages $k$ (over $\\mathbb{F}_{257}$, $D=2$)")
    ax2.set_ylabel("Work in $\\log_2(\\text{SHA-256 Hashes})$")
    ax2.set_title("B. Live Multi-Round SHA-256 Fiat-Shamir Grinding Forgery Speedup")
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    out = FIGURES_DIR / "pcs_fri_folding_and_fs_grinding.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_extension_degree_grinding_matrix() -> Path:
    data = _load_json("pcs_live_experiments.json")["exp_3c_extension_degree_grinding_bounds"]
    mat = data["extension_degree_matrix"]
    trace = data["babybear_trace_size_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Left panel: BabyBear & Goldilocks extension degree classical vs Grover vs tight commit ceiling
    bb = [r for r in mat if r["field"] == "BabyBear"]
    gl = [r for r in mat if r["field"] == "Goldilocks"]

    e_bb = [r["ext_degree"] for r in bb]
    ax1.plot(e_bb, [r["sz_multi_round_rbr_classical_bits"] for r in bb], "o-", color="#2563eb", lw=2.2, label="BabyBear RBR Sumcheck Grinding (Classical)")
    ax1.plot(e_bb, [r["johnson_tight_commit_ceiling_N22_bits"] for r in bb], "s-", color="#dc2626", lw=2.3, label="BabyBear Tight Johnson Commit Ceiling ($N=2^{22}$)")
    ax1.plot(e_bb, [r["johnson_bciks_commit_ceiling_N22_bits"] for r in bb], "^--", color="#f97316", lw=1.8, label="BabyBear Classic BCIKS $N^2$ Commit Ceiling")
    ax1.plot(e_bb, [r["sz_multi_round_grover_quantum_bits"] for r in bb], "d:", color="#7c3aed", lw=2.0, label="BabyBear Multi-Round Grover (Quantum)")

    # Overlay Goldilocks e=2,3 markers at equivalent x-positions? Better: annotate Goldilocks e=2,3 explicitly
    ax1.axhline(100, color="#111827", ls="--", lw=1.3, label="100-bit Security Threshold")
    ax1.axhline(128, color="#059669", ls="-.", lw=1.3, label="128-bit Security Threshold")
    ax1.axvspan(3.75, 4.25, color="#fef08a", alpha=0.35, label="Current Deployed Standard ($e=4$)")

    ax1.annotate(
        "Deployed $e=4$:\nCommit=89.4b (<100b!)\nGrover=58.6b",
        xy=(4, 89.4), xytext=(1.2, 108),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.3),
        fontsize=8.2, bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#d97706")
    )
    ax1.annotate(
        "Goldilocks $e=2$: Commit=93.7b\nGoldilocks $e=3$: Commit=157.7b",
        xy=(5.0, 120.3), xytext=(3.85, 16),
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.35", fc="#eff6ff", ec="#2563eb")
    )

    ax1.set_xticks(e_bb)
    ax1.set_xticklabels([f"e={e}\n({e*31}b)" for e in e_bb])
    ax1.set_ylim(0, 195)
    ax1.set_xlabel("Extension Degree $e$ over 31-bit Prime (BabyBear / KoalaBear / M31)")
    ax1.set_ylabel("Effective Security (bits)")
    ax1.set_title("A. Extension-Degree Grinding & Commit-Phase Soundness Ceiling")
    ax1.legend(loc="upper left", fontsize=7.4)

    # Right panel: BabyBear trace size scaling N = 2^16..2^26 for e=4, 5, 6
    ns = [r["log2_domain_n"] for r in trace]
    ax2.plot(ns, [r["ext4_commit_tight_bits"] for r in trace], "o-", color="#dc2626", lw=2.4, label="BabyBear $\\mathbb{F}_{p^4}$ (123.6b — Deployed)")
    ax2.plot(ns, [r["ext5_commit_tight_bits"] for r in trace], "s-", color="#f59e0b", lw=2.4, label="BabyBear $\\mathbb{F}_{p^5}$ (154.5b — Quintic)")
    ax2.plot(ns, [r["ext6_commit_tight_bits"] for r in trace], "^-", color="#059669", lw=2.4, label="BabyBear $\\mathbb{F}_{p^6}$ (185.4b — Sextic)")

    ax2.axhline(100, color="#111827", ls="--", lw=1.4, label="100-bit Zero-Commit-PoW Line")
    ax2.axhline(128, color="#7c3aed", ls="-.", lw=1.4, label="128-bit Zero-Commit-PoW Line")
    ax2.fill_between(ns, 0, 100, color="#fee2e2", alpha=0.22)

    ax2.annotate(
        "$\\mathbb{F}_{p^4}$ drops below 100b\nfor ALL $N \\geq 2^{16}$ (needs commit PoW)",
        xy=(22, 89.4), xytext=(17.0, 68),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.3),
        fontsize=8.2, bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#dc2626")
    )

    ax2.set_xticks(ns)
    ax2.set_xticklabels([f"$2^{{{n}}}$" for n in ns])
    ax2.set_ylim(60, 196)
    ax2.set_xlabel("Evaluation Domain Size $N = |D_0|$ ($\\rho = 1/4, m = 8$)")
    ax2.set_ylabel("Provable Tight Johnson Commit Soundness (bits)")
    ax2.set_title("B. BabyBear Commit-Phase Ceiling vs. Domain Size $N$")
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    out = FIGURES_DIR / "pcs_extension_degree_grinding_matrix.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_figures() -> list[Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return [
        plot_proximity_bounds_and_counterexamples(),
        plot_zkvm_soundness_repricing(),
        plot_fri_folding_and_fs_grinding(),
        plot_extension_degree_grinding_matrix(),
    ]


if __name__ == "__main__":
    paths = generate_all_figures()
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")
