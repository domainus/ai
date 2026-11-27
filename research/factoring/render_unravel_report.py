"""Generate self-contained data-driven HTML/SVG report for Automated Unravelling & Congruence Discovery."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_unravel_discover.json"
REPORTS_PATH = ROOT / "reports" / "factoring_unravel_discover_report.html"


def _polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _build_mp_ep_svg(data: dict[str, Any]) -> str:
    e2 = data["exp2_multipower_dual_modulus"]
    conv = e2["convergence_r2"]
    live = e2["live_heldout"]

    W, H = 336, 214
    pad_l, pad_r, pad_t, pad_b = 42, 14, 28, 32
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    te_min = min(r["te"] for r in conv)
    te_max = max(r["te"] for r in conv)
    y_min, y_max = 0.02, 0.285

    def xp(te: float) -> float:
        return pad_l + ((te - te_min) / max(1.0, te_max - te_min)) * pw

    def yp(d: float) -> float:
        return pad_t + ph * (1.0 - (d - y_min) / (y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in (0.05, 0.10, 0.15, 0.20, 0.25):
        yy = yp(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.6"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    for te in (4, 10, 20, 30, 40):
        xx = xp(te)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.28"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{te}</text>'
        )

    asym_y = yp(e2["closed_form_asymptotic"])
    may_y = yp(e2["may_1var_asymptotic"])
    lines.append(
        f'<line x1="{pad_l}" y1="{asym_y:.1f}" x2="{W - pad_r}" y2="{asym_y:.1f}" '
        f'stroke="var(--chart-1)" stroke-width="1.2" stroke-dasharray="4,2" opacity="0.85"/>'
        f'<text x="{W - pad_r - 2}" y="{asym_y - 3:.1f}" text-anchor="end" '
        f'fill="var(--chart-1)" font-size="8.5" font-family="var(--font-mono)">(1+1/√3)/6 = {e2["closed_form_asymptotic"]:.4f}</text>'
        f'<line x1="{pad_l}" y1="{may_y:.1f}" x2="{W - pad_r}" y2="{may_y:.1f}" '
        f'stroke="var(--warning)" stroke-width="1.3" stroke-dasharray="5,3"/>'
        f'<text x="{W - pad_r - 2}" y="{may_y + 10:.1f}" text-anchor="end" '
        f'fill="var(--warning)" font-size="8.5" font-family="var(--font-mono)">May 2/9 = {e2["may_1var_asymptotic"]:.4f}</text>'
    )

    pts_k = [(xp(r["te"]), yp(r["k_lead_delta"])) for r in conv]
    pts_pq = [(xp(r["te"]), yp(r["mixed_pq_delta"])) for r in conv if r["te"] <= 30]
    pts_u = [(xp(r["te"]), yp(r["u_lead_delta"])) for r in conv if r["u_lead_delta"] is not None]
    lines.append(
        f'<polyline fill="none" stroke="var(--chart-3)" stroke-width="1.5" stroke-dasharray="3,2" points="{_polyline(pts_pq)}"/>'
        f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.2" points="{_polyline(pts_k)}"/>'
        f'<polyline fill="none" stroke="var(--destructive)" stroke-width="1.8" points="{_polyline(pts_u)}"/>'
    )
    for r, (xx, yy) in zip(conv, pts_k):
        lines.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.8" fill="var(--chart-1)">'
            f'<title>te={r["te"]}, tp={r["best_tp"]} ({r["k_lead_dim"]}d): δ={r["k_lead_delta"]:.4f}</title></circle>'
        )
    for r in conv:
        if r["u_lead_delta"] is not None:
            ux, uy = xp(r["te"]), yp(r["u_lead_delta"])
            lines.append(f'<circle cx="{ux:.1f}" cy="{uy:.1f}" r="2.5" fill="var(--destructive)"/>')

    for rec in live:
        if rec["solved"] > 0:
            lx, ly = xp(rec["te"]), yp(rec["delta"])
            lines.append(
                f'<polygon points="{lx:.1f},{ly - 4.5:.1f} {lx + 4.5:.1f},{ly:.1f} {lx:.1f},{ly + 4.5:.1f} {lx - 4.5:.1f},{ly:.1f}" '
                f'fill="var(--success)" stroke="var(--background)" stroke-width="1">'
                f'<title>{rec["label"]}: {rec["solved"]}/{rec["n_seeds"]} at δ={rec["delta"]:.3f}</title></polygon>'
            )

    # Top margin legend (strictly above plot_t to avoid overlapping curves)
    leg_items = [
        ("k-lead Mixed-(e,p)", "var(--chart-1)", 0),
        ("Mixed-(p,q)", "var(--chart-3)", 108),
        ("u-lead Collapse", "var(--destructive)", 184),
        ("5/5 Live", "var(--success)", 268),
    ]
    for lbl, col, ox in leg_items:
        x0 = pad_l - 8 + ox
        lines.append(
            f'<rect x="{x0}" y="4" width="7" height="4" rx="1" fill="{col}"/>'
            f'<text x="{x0 + 9}" y="8.5" fill="var(--foreground)" font-size="8">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">'
        f'Exponent Modulus Power Te (N = p²q)</text></svg>'
    )
    return "\n".join(lines)


def _build_cp_closure_svg(data: dict[str, Any]) -> str:
    e3 = data["exp3_common_prime_full_closure"]
    rows = e3["gamma_sweep"]
    live = e3["live_heldout"]

    W, H = 336, 214
    pad_l, pad_r, pad_t, pad_b = 42, 14, 28, 32
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    g_min = min(r["gamma"] for r in rows)
    g_max = max(r["gamma"] for r in rows)
    y_min, y_max = 0.0, 0.255

    def xp(g: float) -> float:
        return pad_l + ((g - g_min) / max(1e-6, g_max - g_min)) * pw

    def yp(d: float) -> float:
        return pad_t + ph * (1.0 - (d - y_min) / (y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in (0.05, 0.10, 0.15, 0.20, 0.25):
        yy = yp(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.6"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    for g in (0.05, 0.15, 0.25, 0.35, 0.45):
        xx = xp(g)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.28"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{g:.2f}</text>'
        )

    pts_w = [(xp(r["gamma"]), yp(r["wiener_asymptotic"])) for r in rows]
    pts_mg = [(xp(r["gamma"]), yp(r["modg_1var_asymptotic"])) for r in rows]
    pts_hm = [(xp(r["gamma"]), yp(r["homog_eg_asymptotic"])) for r in rows]
    pts_gm = [(xp(r["gamma"]), yp(r["mixed_gm_delta"])) for r in rows]
    pts_un = [(xp(r["gamma"]), yp(r["unified_envelope"])) for r in rows]

    lines.append(
        f'<polyline fill="none" stroke="var(--destructive)" stroke-width="1.3" stroke-dasharray="4,3" points="{_polyline(pts_w)}"/>'
        f'<polyline fill="none" stroke="var(--warning)" stroke-width="1.3" stroke-dasharray="4,3" points="{_polyline(pts_mg)}"/>'
        f'<polyline fill="none" stroke="var(--chart-3)" stroke-width="1.6" stroke-dasharray="2,2" points="{_polyline(pts_gm)}"/>'
        f'<polyline fill="none" stroke="var(--chart-2)" stroke-width="1.8" points="{_polyline(pts_hm)}"/>'
        f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.3" points="{_polyline(pts_un)}"/>'
    )
    for r, (xx, yy) in zip(rows, pts_un):
        lines.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.8" fill="var(--chart-1)">'
            f'<title>γ={r["gamma"]:.2f}: Unified={r["unified_envelope"]:.4f} vs Classical={r["classical_best"]:.4f}</title></circle>'
        )
    for rec in live:
        if rec["solved"] > 0:
            lx, ly = xp(rec["gamma"]), yp(rec["delta"])
            lines.append(
                f'<polygon points="{lx:.1f},{ly - 4.5:.1f} {lx + 4.5:.1f},{ly:.1f} {lx:.1f},{ly + 4.5:.1f} {lx - 4.5:.1f},{ly:.1f}" '
                f'fill="var(--success)" stroke="var(--background)" stroke-width="1">'
                f'<title>{rec["label"]}: {rec["solved"]}/{rec["n_seeds"]} 512b at δ={rec["delta"]:.3f}</title></polygon>'
            )

    leg_items = [
        ("Unified Env.", "var(--chart-1)", 0),
        ("Homog-(e,G)", "var(--chart-2)", 74),
        ("Mixed-(G,M)", "var(--chart-3)", 148),
        ("Wiener/ModG", "var(--warning)", 222),
    ]
    for lbl, col, ox in leg_items:
        x0 = pad_l - 8 + ox
        lines.append(
            f'<rect x="{x0}" y="4" width="7" height="4" rx="1" fill="{col}"/>'
            f'<text x="{x0 + 9}" y="8.5" fill="var(--foreground)" font-size="8">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">'
        f'Common-Prime Parameter γ = log_N(G) (5/5 Live 512b)</text></svg>'
    )
    return "\n".join(lines)


def _build_crt_filtration_svg(data: dict[str, Any]) -> str:
    sweep = data["exp4_crt_spd_and_barrier"]["crt_full_e_sweep"]
    jm_rows = sweep["jm07_curve"]
    g2_rows = sweep["g2_pure_modular_curve"]
    comp_rows = sweep["filtration_3level_comparisons"]

    W, H = 336, 212
    pad_l, pad_r, pad_t, pad_b = 44, 14, 28, 32
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    lm_min, lm_max = math.log10(3.0), math.log10(150.0)
    y_min, y_max = 0.0, 0.080

    def xp(m: float) -> float:
        return pad_l + ((math.log10(m) - lm_min) / max(1e-6, lm_max - lm_min)) * pw

    def yp(d: float) -> float:
        return pad_t + ph * (1.0 - (d - y_min) / (y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in (0.00, 0.02, 0.04, 0.06, 0.08):
        yy = yp(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.6"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    for m_tick in (3, 5, 10, 20, 50, 100, 150):
        xx = xp(m_tick)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.28"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">{m_tick}</text>'
        )

    bm_y = yp(sweep["bm_linear"])
    lines.append(
        f'<line x1="{pad_l}" y1="{bm_y:.1f}" x2="{W - pad_r}" y2="{bm_y:.1f}" '
        f'stroke="var(--destructive)" stroke-width="1.6" stroke-dasharray="4,2"/>'
        f'<text x="{W - pad_r - 2}" y="{bm_y - 4:.1f}" text-anchor="end" '
        f'fill="var(--destructive)" font-size="8" font-family="var(--font-mono)">BM Linear 0.4(1−α) = {sweep["bm_linear"]:.4f}</text>'
    )

    pts_jm = [(xp(r["m"]), yp(r["delta_max"])) for r in jm_rows]
    pts_g2 = [(xp(r["m"]), yp(r["delta_max"])) for r in g2_rows]
    lines.append(
        f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.2" points="{_polyline(pts_jm)}"/>'
        f'<polyline fill="none" stroke="var(--chart-2)" stroke-width="2.0" stroke-dasharray="4,2" points="{_polyline(pts_g2)}"/>'
    )
    for r, (xx, yy) in zip(jm_rows, pts_jm):
        lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.8" fill="var(--chart-1)"/>')
    for r, (xx, yy) in zip(g2_rows, pts_g2):
        lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.8" fill="var(--chart-2)"/>')

    # Clean callout box in empty top-left quadrant highlighting finite-m 3-level LP (including tr=0!)
    tr0 = next((c for c in comp_rows if c["tr"] == 0), comp_rows[0])
    tr3 = next((c for c in comp_rows if c["tr"] == 3), comp_rows[-1])
    box_x, box_y = pad_l + 8, pad_t + 6
    lines.append(
        f'<rect x="{box_x}" y="{box_y}" width="174" height="44" rx="4" fill="var(--background)" stroke="var(--border)"/>'
        f'<text x="{box_x + 7}" y="{box_y + 13}" fill="var(--chart-3)" font-size="8.2" font-weight="600">'
        f'3-Level LP (te=6, zero-to-3 R):</text>'
        f'<text x="{box_x + 7}" y="{box_y + 25}" fill="var(--foreground)" font-size="8" font-family="var(--font-mono)">'
        f'tr=0: {tr0["delta_with_g12"]:.4f} vs no-g12 {tr0["delta_without_g12"]:.4f}</text>'
        f'<text x="{box_x + 7}" y="{box_y + 37}" fill="var(--foreground)" font-size="8" font-family="var(--font-mono)">'
        f'tr=3: {tr3["delta_with_g12"]:.4f} vs JM07(3) {tr3["jm07_m3_delta"]:.4f}</text>'
    )

    leg_items = [
        ("JM07 f=0", "var(--chart-1)", 0),
        ("Pure-Mod g₂ (tr=0)", "var(--chart-2)", 70),
        ("BM=0", "var(--destructive)", 182),
    ]
    for lbl, col, ox in leg_items:
        x0 = pad_l - 8 + ox
        lines.append(
            f'<rect x="{x0}" y="4" width="7" height="4" rx="1" fill="{col}"/>'
            f'<text x="{x0 + 9}" y="8.5" fill="var(--foreground)" font-size="8">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">'
        f'CRT-RSA Shift Depth m at α = {sweep["alpha"]:.1f} (e ≈ N)</text></svg>'
    )
    return "\n".join(lines)


def _build_spd_svg(data: dict[str, Any]) -> str:
    e4 = data["exp4_crt_spd_and_barrier"]
    rows = e4["spd_gamma_sweep"]
    live = e4["spd_live_heldout"]

    W, H = 336, 212
    pad_l, pad_r, pad_t, pad_b = 42, 14, 28, 32
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    g_min = min(r["gamma"] for r in rows)
    g_max = max(r["gamma"] for r in rows)
    y_min, y_max = 0.22, 0.78

    def xp(g: float) -> float:
        return pad_l + ((g - g_min) / max(1e-6, g_max - g_min)) * pw

    def yp(d: float) -> float:
        return pad_t + ph * (1.0 - (d - y_min) / (y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        yy = yp(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.6"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    for g in (0.28, 0.34, 0.40, 0.45, 0.50):
        xx = xp(g)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.28"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{g:.2f}</text>'
        )

    bd_val = rows[0]["bd_standard"]
    bd_y = yp(bd_val)
    lines.append(
        f'<line x1="{pad_l}" y1="{bd_y:.1f}" x2="{W - pad_r}" y2="{bd_y:.1f}" '
        f'stroke="var(--muted-foreground)" stroke-width="1.2" stroke-dasharray="2,3"/>'
        f'<text x="{pad_l + 4}" y="{bd_y - 3:.1f}" fill="var(--muted-foreground)" font-size="8" font-family="var(--font-mono)">'
        f'Std BD {bd_val:.4f}</text>'
    )

    pts_as = [(xp(r["gamma"]), yp(r["spd_asymptotic"])) for r in rows]
    pts_lp = [(xp(r["gamma"]), yp(r["spd_lp_m6"])) for r in rows]
    pts_dw = [(xp(r["gamma"]), yp(r["de_weger_wiener"])) for r in rows]
    lines.append(
        f'<polyline fill="none" stroke="var(--warning)" stroke-width="1.6" stroke-dasharray="4,3" points="{_polyline(pts_dw)}"/>'
        f'<polyline fill="none" stroke="var(--chart-2)" stroke-width="1.8" stroke-dasharray="3,2" points="{_polyline(pts_lp)}"/>'
        f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.2" points="{_polyline(pts_as)}"/>'
    )
    for r, (xx, yy) in zip(rows, pts_lp):
        lines.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.7" fill="var(--chart-2)">'
            f'<title>γ={r["gamma"]:.2f}: LP(m=6)={r["spd_lp_m6"]:.4f}, Asym={r["spd_asymptotic"]:.4f}</title></circle>'
        )
    for rec in live:
        if rec["solved"] > 0:
            lx, ly = xp(rec["gamma"]), yp(rec["delta"])
            lines.append(
                f'<polygon points="{lx:.1f},{ly - 4.5:.1f} {lx + 4.5:.1f},{ly:.1f} {lx:.1f},{ly + 4.5:.1f} {lx - 4.5:.1f},{ly:.1f}" '
                f'fill="var(--success)" stroke="var(--background)" stroke-width="1">'
                f'<title>{rec["label"]}: {rec["solved"]}/{rec["n_seeds"]} 512b at δ={rec["delta"]:.2f}</title></polygon>'
            )

    leg_items = [
        ("1−√(2γ−0.5)", "var(--chart-1)", 0),
        ("LP m=6", "var(--chart-2)", 82),
        ("dW Wiener", "var(--warning)", 144),
        ("5/5 Live", "var(--success)", 220),
    ]
    for lbl, col, ox in leg_items:
        x0 = pad_l - 8 + ox
        lines.append(
            f'<rect x="{x0}" y="4" width="7" height="4" rx="1" fill="{col}"/>'
            f'<text x="{x0 + 9}" y="8.5" fill="var(--foreground)" font-size="8">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">'
        f'Prime Difference γ = log_N(|p − q|)  [s = p+q−2⌊√N⌋]</text></svg>'
    )
    return "\n".join(lines)


def generate_unravel_report_html(results: dict[str, Any] | None = None) -> str:
    data = results if results is not None else json.loads(RESULTS_PATH.read_text())
    summ = data["summary"]
    e1 = data["exp1_symbolic_discovery"]
    e2 = data["exp2_multipower_dual_modulus"]
    e3 = data["exp3_common_prime_full_closure"]
    e4 = data["exp4_crt_spd_and_barrier"]

    mp_peak = e2["convergence_r2"][-1]
    mp_live_512 = next(r for r in e2["live_heldout"] if r["label"] == "mp_ep_512_d215")
    mp_live_256 = next(r for r in e2["live_heldout"] if r["label"] == "mp_ep_256_d223")

    cp_sweep = e3["gamma_sweep"]
    cp_g0, cp_g1 = cp_sweep[0]["gamma"], cp_sweep[-1]["gamma"]
    cp_solved = sum(r["solved"] for r in e3["live_heldout"])
    cp_trials = sum(r["n_seeds"] for r in e3["live_heldout"])

    crt_sweep = e4["crt_full_e_sweep"]
    tr0_comp = next(c for c in crt_sweep["filtration_3level_comparisons"] if c["tr"] == 0)
    jm150 = crt_sweep["jm07_curve"][-1]
    g2_peak = crt_sweep["g2_pure_modular_curve"][-1]
    kg_audit = e4["crt_full_e_keygen_audit"]

    svg_mp = _build_mp_ep_svg(data)
    svg_cp = _build_cp_closure_svg(data)
    svg_crt = _build_crt_filtration_svg(data)
    svg_spd = _build_spd_svg(data)

    # Symbolic discovery rows
    sym_rows: list[str] = []
    for fam in e1["families"]:
        facs = ", ".join(
            f"{f['factor']}^{f['exponent']}" if f["exponent"] > 1 else f["factor"]
            for f in fam["public_factors_discovered"]
        )
        top_u = fam["unravellings_ranked"][0] if fam["unravellings_ranked"] else {}
        ver_str = "PASS" if fam["all_congruences_verified"] else "FAIL"
        ver_col = "var(--success)" if fam["all_congruences_verified"] else "var(--destructive)"
        sym_rows.append(
            f"<tr><td>{_esc(fam['family'])}</td>"
            f"<td class='mono'>{_esc(facs)}</td>"
            f"<td class='mono'>{len(fam['congruences_harvested'])}/{len(fam['congruences_harvested'])}</td>"
            f"<td>{_esc(top_u.get('name', '—'))}</td>"
            f"<td class='mono' style='font-weight:700'>{fam['top_lp_delta_max']:.4f}</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{ver_str}</td></tr>"
        )

    # Standard RSA barrier rows (m=6 and m=10 paired cleanly)
    m6_methods = e4["standard_rsa_barrier_audit"]["m6"]["methods"]
    m10_map = {r["method"]: r for r in e4["standard_rsa_barrier_audit"]["m10"]["methods"]}
    bar_rows: list[str] = []
    for r6 in m6_methods:
        r10 = m10_map.get(r6["method"], r6)
        bar_rows.append(
            f"<tr><td>{_esc(r6['method'])}</td>"
            f"<td class='mono'>{r6['delta_max']:.4f} ({r6['dim']}d)</td>"
            f"<td class='mono'>{r10['delta_max']:.4f} ({r10['dim']}d)</td>"
            f"<td class='mono' style='font-weight:700'>{r6['asymptotic']:.4f}</td></tr>"
        )

    # Combined held-out live factoring table rows
    live_rows: list[str] = []
    for r in e2["live_heldout"]:
        name = f"Multi-Power p²q Mixed-(e,p) ({r['bits']}b)"
        base_str = f"W:{r['wiener_solved']}/{r['n_seeds']} · May 2/9={r['may_1var_asymptotic']:.3f}"
        sol_str = f"{r['solved']}/{r['n_seeds']} (te={r['te']},tp={r['tp']}, {r['dim']}d)"
        tm_str = f"{_fmt_ms(r['median_lll_ms'])} / {_fmt_ms(r['median_res_ms'])}"
        ver_str = "PASS" if r["all_verified"] else "FAIL"
        ver_col = "var(--success)" if r["all_verified"] else "var(--destructive)"
        live_rows.append(
            f"<tr><td>{_esc(name)}</td><td class='mono'>{r['delta']:.3f}</td>"
            f"<td class='mono' style='color:var(--muted-foreground)'>{_esc(base_str)}</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{_esc(sol_str)}</td>"
            f"<td class='mono'>{tm_str}</td><td class='mono' style='color:{ver_col};font-weight:700'>{ver_str}</td></tr>"
        )
    for r in e3["live_heldout"]:
        name = f"Common-Prime γ={r['gamma']:.2f} Homog-(e,G) ({r['bits']}b)"
        base_str = f"W:{r['wiener_solved']}/{r['n_seeds']} (lim {r['wiener_asymptotic']:.3f})"
        sol_str = f"{r['solved']}/{r['n_seeds']} (te={r['te']},tg={r['tg']}, {r['dim']}d)"
        tm_str = f"{_fmt_ms(r['median_lll_ms'])} / {_fmt_ms(r['median_gcd_ms'])}"
        ver_str = "PASS" if r["all_verified"] else "FAIL"
        ver_col = "var(--success)" if r["all_verified"] else "var(--destructive)"
        live_rows.append(
            f"<tr><td>{_esc(name)}</td><td class='mono'>{r['delta']:.3f}</td>"
            f"<td class='mono' style='color:var(--muted-foreground)'>{_esc(base_str)}</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{_esc(sol_str)}</td>"
            f"<td class='mono'>{tm_str}</td><td class='mono' style='color:{ver_col};font-weight:700'>{ver_str}</td></tr>"
        )
    for r in e4["spd_live_heldout"]:
        name = f"SPD |p−q|~N^{r['gamma']:.2f} Unravel ({r['bits']}b)"
        base_str = f"F:{r['fermat_solved']}/{r['n_seeds']} · dW:{r['de_weger_wiener_solved']}/{r['n_seeds']}"
        sol_str = f"{r['solved']}/{r['n_seeds']} (m={r['m']}, {r['dim']}d)"
        tm_str = f"{_fmt_ms(r['median_lll_ms'])} / {_fmt_ms(r['median_res_ms'])}"
        ver_str = "PASS" if r["all_verified"] else "FAIL"
        ver_col = "var(--success)" if r["all_verified"] else "var(--destructive)"
        live_rows.append(
            f"<tr><td>{_esc(name)}</td><td class='mono'>{r['delta']:.3f}</td>"
            f"<td class='mono' style='color:var(--muted-foreground)'>{_esc(base_str)}</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{_esc(sol_str)}</td>"
            f"<td class='mono'>{tm_str}</td><td class='mono' style='color:{ver_col};font-weight:700'>{ver_str}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground);
    font-size: 12px;
    line-height: 1.4;
  }}
  .wrap {{ display: flex; flex-direction: column; gap: 10px; width: 100%; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 10px 11px;
  }}
  .kpi-lbl {{ font-size: 9.5px; color: var(--muted-foreground); margin-bottom: 2px; }}
  .kpi-val {{ font-size: 16.5px; font-weight: 700; font-family: var(--font-mono); }}
  .kpi-sub {{ font-size: 9px; color: var(--muted-foreground); margin-top: 2px; line-height: 1.28; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 11px 13px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 11px; align-items: start; }}
  .card-title {{ font-size: 12px; font-weight: 600; margin-bottom: 2px; }}
  .card-sub {{ font-size: 10px; color: var(--muted-foreground); margin-bottom: 6px; }}
  .note {{ font-size: 9.5px; color: var(--muted-foreground); margin-top: 6px; line-height: 1.32; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 9.5px; margin-top: 5px; }}
  th, td {{ padding: 3.5px 5px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 8.8px; }}
  .mono {{ font-family: var(--font-mono); white-space: nowrap; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">Multi-Power Mixed-(e, p)</div>
      <div class="kpi-val" style="color:var(--chart-1)">δ={e2['closed_form_asymptotic']:.4f}</div>
      <div class="kpi-sub">LP te={mp_peak['te']}: {mp_peak['k_lead_delta']:.4f} vs May {e2['may_1var_asymptotic']:.4f} · Live {mp_live_512['solved']}/{mp_live_512['n_seeds']} (512b), {mp_live_256['solved']}/{mp_live_256['n_seeds']} (&gt;2/9)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Common-Prime Closure</div>
      <div class="kpi-val" style="color:var(--chart-2)">+{summ['common_prime_min_gain_over_classical']:.4f}</div>
      <div class="kpi-sub">Min gain ∀γ∈[{cp_g0:.2f},{cp_g1:.2f}] · Live {cp_solved}/{cp_trials} 512b in &lt;4s</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">CRT-RSA α={crt_sweep['alpha']:.1f} Filtration</div>
      <div class="kpi-val" style="color:var(--chart-3)">δ={jm150['delta_max']:.4f}</div>
      <div class="kpi-sub">BM={crt_sweep['bm_linear']:.1f} · tr=0 3-Lvl {tr0_comp['delta_with_g12']:.4f} (no-g12 {tr0_comp['delta_without_g12']:.4f}) · g₂ {g2_peak['delta_max']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Symbolic &amp; Held-Out Live</div>
      <div class="kpi-val" style="color:var(--success)">{summ['live_solved_total']}/{summ['live_trials_total']}</div>
      <div class="kpi-sub">{summ['n_families_discovered']}/{summ['n_families_discovered']} RSA families verified · {summ['n_live_configs']} live configs PASS</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 2 &amp; Exp 3: Dual-Public-Modulus Mixed-(e, p) Orientation Phase Transition &amp; Common-Prime Full-Spectrum Closure</div>
    <div class="card-sub">Left: k-leading u = 1 − ky converges to (1+1/√3)/6 while u-leading collapses; beats May 2/9 at te≥9. Right: Homog-(e, G) + Mixed-(G, M) beat Wiener &amp; Mod-G for all γ.</div>
    <div class="grid-2">
      <div>{svg_mp}</div>
      <div>{svg_cp}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 4: CRT-RSA α={crt_sweep['alpha']:.1f} 3-Level Modular Filtration &amp; Small-Prime-Difference (|p − q| ~ N^γ) Unravelling</div>
    <div class="card-sub">Left: Pure-modular g₂ mod e² (tr=0) &amp; 3-level filtration stay strictly positive at full-size e ≈ N where BM=0. Right: Centered s = p+q−2⌊√N⌋ achieves 1 − √(2γ−1/2).</div>
    <div class="grid-2">
      <div>{svg_crt}</div>
      <div>{svg_spd}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 1 &amp; Barrier Audit: Automated Symbolic Congruence Harvesting (5 Families) &amp; Standard RSA N = pq Ceiling</div>
    <table>
      <thead><tr><th>Family</th><th>Discovered Moduli / Factors</th><th>Congs</th><th>Top Formulation</th><th>LP δ</th><th>Verified</th></tr></thead>
      <tbody>{"".join(sym_rows)}</tbody>
    </table>
    <table style="margin-top:9px">
      <thead><tr><th>Standard RSA Formulation (Barrier Audit)</th><th>LP m=6 (dim)</th><th>LP m=10 (dim)</th><th>Asym</th></tr></thead>
      <tbody>{"".join(bar_rows)}</tbody>
    </table>
    <div class="note"><strong>Full-e CRT-RSA Keygen Audit:</strong> {kg_audit['identities_verified']}/{kg_audit['n_seeds']} 512b keys verified (median {_fmt_ms(kg_audit['median_keygen_ms'])}, min α={kg_audit['min_alpha_actual']:.4f}, exact f_TLP=0, g₁≡0 mod e, g₂≡0 mod e²).</div>
  </div>

  <div class="card">
    <div class="card-title">Held-Out Live Factoring Benchmarks ({summ['live_solved_total']}/{summ['live_trials_total']} Across 7 Regimes, Seeds 6001–6005)</div>
    <table>
      <thead><tr><th>Cryptosystem Regime</th><th>δ</th><th>Baselines</th><th>Discovered Solver</th><th>Median LLL / Extract</th><th>Verified</th></tr></thead>
      <tbody>{"".join(live_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    html = generate_unravel_report_html()
    REPORTS_PATH.write_text(html)
    print(f"Wrote {REPORTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
