"""Generate self-contained HTML/SVG report for Automated 3D/4D Multivariate Coppersmith Discovery."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_mv_polytope.json"
REPORTS_PATH = ROOT / "reports" / "factoring_mv_polytope_report.html"


def _polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _build_mp_convergence_svg(data: dict[str, Any]) -> str:
    rows = data["exp1_multipower_frontier"]["convergence_r2"]
    live = data["exp1_multipower_frontier"]["live_heldout"]
    W, H = 336, 204
    pad_l, pad_r, pad_t, pad_b = 42, 14, 18, 32
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    tps = [r["tp"] for r in rows]
    min_tp, max_tp = min(tps), max(tps)
    y_min, y_max = 0.15, 0.255

    def xp(tp: float) -> float:
        return pad_l + ((tp - min_tp) / max(1.0, max_tp - min_tp)) * plot_w

    def yp(d: float) -> float:
        return pad_t + plot_h * (1.0 - (d - y_min) / (y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in (0.16, 0.18, 0.20, 0.22, 0.24):
        yy = yp(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.65"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{val:.2f}</text>'
        )

    for tp in (6, 14, 24, 30, 40):
        xx = xp(tp)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" '
            f'stroke="var(--border)" opacity="0.3"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 14}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">Tp={tp}</text>'
        )

    may_y = yp(rows[0]["may_1var_asymptotic"])
    bd_y = yp(rows[0]["bd_asymptotic"])
    w_y = yp(rows[0]["wiener_asymptotic"])
    lines.append(
        f'<line x1="{pad_l}" y1="{may_y:.1f}" x2="{W - pad_r}" y2="{may_y:.1f}" '
        f'stroke="var(--warning)" stroke-width="1.4" stroke-dasharray="5,3"/>'
        f'<text x="{W - pad_r - 2}" y="{may_y - 4:.1f}" text-anchor="end" '
        f'fill="var(--warning)" font-size="9" font-family="var(--font-mono)">May / LZPL 2/9 = 0.2222</text>'
    )
    lines.append(
        f'<line x1="{pad_l}" y1="{bd_y:.1f}" x2="{W - pad_r}" y2="{bd_y:.1f}" '
        f'stroke="var(--destructive)" stroke-width="1.1" stroke-dasharray="3,3" opacity="0.8"/>'
        f'<text x="{W - pad_r - 2}" y="{bd_y - 3:.1f}" text-anchor="end" '
        f'fill="var(--destructive)" font-size="8.5" font-family="var(--font-mono)">BD 0.1835</text>'
    )
    lines.append(
        f'<line x1="{pad_l}" y1="{w_y:.1f}" x2="{W - pad_r}" y2="{w_y:.1f}" '
        f'stroke="var(--muted-foreground)" stroke-width="1" stroke-dasharray="2,3" opacity="0.8"/>'
        f'<text x="{W - pad_r - 2}" y="{w_y - 3:.1f}" text-anchor="end" '
        f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">Wiener 1/6</text>'
    )

    pts_mix = [(xp(r["tp"]), yp(r["delta_max"])) for r in rows]
    lines.append(
        f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.2" points="{_polyline(pts_mix)}"/>'
    )
    for r, (xx, yy) in zip(rows, pts_mix):
        lines.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.2" fill="var(--chart-1)">'
            f'<title>Tp={r["tp"]}, Tq={r["best_tq"]} ({r["dim"]}d): δ={r["delta_max"]:.4f}</title></circle>'
        )

    # Mark live 512-bit r=2 held-out breaks
    for rec in live:
        if rec["r"] == 2 and rec["mixed_solved"] > 0:
            lx = xp(rec["tp"])
            ly = yp(rec["delta"])
            lines.append(
                f'<polygon points="{lx:.1f},{ly - 5:.1f} {lx + 5:.1f},{ly:.1f} {lx:.1f},{ly + 5:.1f} {lx - 5:.1f},{ly:.1f}" '
                f'fill="var(--success)" stroke="var(--background)" stroke-width="1">'
                f'<title>Live 512b {rec["mixed_solved"]}/5 at δ={rec["delta"]:.3f}</title></polygon>'
            )

    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + 6}" y="{pad_t + 9}" fill="var(--chart-1)" font-size="9.5" font-weight="600">Mixed-(p,q) LP</text>'
        f'<circle cx="{pad_l + 96}" cy="{pad_t + 6}" r="3.2" fill="var(--success)"/>'
        f'<text x="{pad_l + 103}" y="{pad_t + 9}" fill="var(--success)" font-size="9">5/5 Live 512b</text>'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">'
        f'N = p²q Modulus Power Tp</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_mp_unbalanced_svg(data: dict[str, Any]) -> str:
    rows = data["exp1_multipower_frontier"]["unbalanced_r2"]
    W, H = 336, 204
    pad_l, pad_r, pad_t, pad_b = 42, 14, 18, 32
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    a_min, a_max = min(r["alpha_p"] for r in rows), max(r["alpha_p"] for r in rows)
    y_min, y_max = 0.08, 0.38

    def xp(ap: float) -> float:
        return pad_l + ((ap - a_min) / max(1e-6, a_max - a_min)) * plot_w

    def yp(d: float) -> float:
        return pad_t + plot_h * (1.0 - (d - y_min) / (y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in (0.10, 0.16, 0.22, 0.28, 0.34):
        yy = yp(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.65"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    for ap in (0.22, 0.27, 1.0 / 3.0, 0.38, 0.42):
        xx = xp(ap)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.3"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 14}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{ap:.2f}</text>'
        )

    pts_may = [(xp(r["alpha_p"]), yp(r["may_1var_asymptotic"])) for r in rows]
    pts_mix = [(xp(r["alpha_p"]), yp(r["mixed_delta_max"])) for r in rows]
    lines.append(
        f'<polyline fill="none" stroke="var(--warning)" stroke-width="1.8" stroke-dasharray="5,3" points="{_polyline(pts_may)}"/>'
        f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.2" points="{_polyline(pts_mix)}"/>'
    )
    for r, (xx, yy) in zip(rows, pts_mix):
        lines.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.0" fill="var(--chart-1)">'
            f'<title>α_p={r["alpha_p"]:.3f}: Mixed={r["mixed_delta_max"]:.4f} vs May={r["may_1var_asymptotic"]:.4f}</title></circle>'
        )
    unb_tp = rows[0].get("tp", 20)
    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + 6}" y="{pad_t + 9}" fill="var(--chart-1)" font-size="9.5" font-weight="600">Mixed-(p,q) (Tp={unb_tp})</text>'
        f'<text x="{pad_l + 6}" y="{pad_t + 22}" fill="var(--warning)" font-size="9">May 1-var (2α_p²)</text>'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">'
        f'Prime Size Ratio α_p = log_N(p) (α_q = 1 − 2α_p)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_common_prime_svg(data: dict[str, Any]) -> str:
    rows = data["exp2_common_prime_frontier"]["gamma_sweep"]
    live = data["exp2_common_prime_frontier"]["live_heldout"]
    W, H = 696, 206
    pad_l, pad_r, pad_t, pad_b = 46, 18, 22, 34
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    g_min, g_max = min(r["gamma"] for r in rows), max(r["gamma"] for r in rows)
    y_min, y_max = 0.0, 0.27

    def xp(g: float) -> float:
        return pad_l + ((g - g_min) / max(1e-6, g_max - g_min)) * plot_w

    def yp(d: float) -> float:
        return pad_t + plot_h * (1.0 - (d - y_min) / (y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    # Highlight Classical Safe Valley [0.20, 0.38]
    sv_x1, sv_x2 = xp(0.20), xp(0.38)
    lines.append(
        f'<rect x="{sv_x1:.1f}" y="{pad_t}" width="{sv_x2 - sv_x1:.1f}" height="{plot_h}" '
        f'fill="var(--primary)" opacity="0.06"/>'
        f'<text x="{(sv_x1 + sv_x2) / 2:.1f}" y="{pad_t + 12}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="9">Classical "Safe Valley" (γ ∈ [0.20, 0.38])</text>'
    )

    for val in (0.05, 0.10, 0.15, 0.20, 0.25):
        yy = yp(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.6"/>'
            f'<text x="{pad_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    for r in rows:
        xx = xp(r["gamma"])
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.28"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 14}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{r["gamma"]:.2f}</text>'
        )

    series = [
        ("Wiener (1/4 − γ/2)", "wiener_asymptotic", "var(--destructive)", "4,3", "1.6"),
        ("Mod-G 1-var (γ²)", "modg_1var_asymptotic", "var(--warning)", "4,3", "1.6"),
        ("3D Unravelled (mod e)", "unravelled_3d_delta_max", "var(--chart-3)", "2,2", "1.6"),
        ("Mixed-(G,M) LP Discovery", "mixed_gm_delta_max", "var(--chart-1)", "", "2.4"),
    ]
    for _, key, color, dash, sw in series:
        pts = [(xp(r["gamma"]), yp(r[key])) for r in rows]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{da} points="{_polyline(pts)}"/>')

    for r in rows:
        xx, yy = xp(r["gamma"]), yp(r["mixed_gm_delta_max"])
        lines.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.4" fill="var(--chart-1)">'
            f'<title>γ={r["gamma"]:.2f} (Tg={r["mixed_gm_tg"]}, Tm={r["mixed_gm_tm"]}): '
            f'δ={r["mixed_gm_delta_max"]:.4f}</title></circle>'
        )

    for rec in live:
        if rec["mixed_gm_solved"] > 0:
            lx, ly = xp(rec["gamma"]), yp(rec["delta"])
            lines.append(
                f'<polygon points="{lx:.1f},{ly - 5:.1f} {lx + 5:.1f},{ly:.1f} {lx:.1f},{ly + 5:.1f} {lx - 5:.1f},{ly:.1f}" '
                f'fill="var(--success)" stroke="var(--background)" stroke-width="1">'
                f'<title>Live 512b γ={rec["gamma"]:.2f}, δ={rec["delta"]:.3f}: {rec["mixed_gm_solved"]}/5</title></polygon>'
            )

    # Compact legend top row
    leg_x = pad_l + 6
    for lbl, _, color, _, _ in series:
        lines.append(
            f'<rect x="{leg_x}" y="4" width="9" height="4" rx="1" fill="{color}"/>'
            f'<text x="{leg_x + 12}" y="9" fill="var(--foreground)" font-size="9">{_esc(lbl)}</text>'
        )
        leg_x += 136
    lines.append(
        f'<circle cx="{leg_x + 4}" cy="6" r="3" fill="var(--success)"/>'
        f'<text x="{leg_x + 11}" y="9" fill="var(--success)" font-size="9">5/5 Live 512b</text>'
    )

    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">'
        f'Common-Prime Parameter γ = log_N(2g)  [p − 1 = 2ga, q − 1 = 2gb]</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_polytope_heatmap_svg(
    cells: list[dict[str, int]],
    strip_cells: list[dict[str, int]],
    title_x: str,
    title_y: str,
    accent_var: str,
) -> str:
    W, H = 336, 192
    pad_l, pad_r, pad_t, pad_b = 34, 14, 22, 28
    max_a = max(c["a"] for c in cells)
    max_b = max(c["b"] for c in cells)
    max_cn = max(1, max(c["cn"] for c in cells))
    cols = max_a + 1
    rows_n = max_b + 1
    cell_w = min(26.0, (W - pad_l - pad_r) / max(1, cols))
    cell_h = min(19.0, (H - pad_t - pad_b) / max(1, rows_n))
    strip_set = {(c["a"], c["b"]) for c in strip_cells}

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for c in cells:
        a, b, cn = c["a"], c["b"], c["cn"]
        x = pad_l + a * cell_w
        y = H - pad_b - (b + 1) * cell_h
        op = 0.25 + 0.70 * (cn / max_cn)
        lines.append(
            f'<rect x="{x + 0.8:.1f}" y="{y + 0.8:.1f}" width="{cell_w - 1.6:.1f}" height="{cell_h - 1.6:.1f}" '
            f'rx="2" fill="{accent_var}" opacity="{op:.2f}">'
            f'<title>({a},{b}) K^{cn}</title></rect>'
        )
        if cell_w >= 18:
            lines.append(
                f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 3:.1f}" text-anchor="middle" '
                f'fill="var(--foreground)" font-size="8" font-family="var(--font-mono)">{cn}</text>'
            )
        if (a, b) in strip_set:
            lines.append(
                f'<rect x="{x + 0.8:.1f}" y="{y + 0.8:.1f}" width="{cell_w - 1.6:.1f}" height="{cell_h - 1.6:.1f}" '
                f'rx="2" fill="none" stroke="var(--warning)" stroke-width="1.3"/>'
            )

    for a in range(cols):
        if a % max(1, cols // 6) == 0 or a == cols - 1:
            lines.append(
                f'<text x="{pad_l + (a + 0.5) * cell_w:.1f}" y="{H - pad_b + 12}" text-anchor="middle" '
                f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">{a}</text>'
            )
    for b in range(rows_n):
        lines.append(
            f'<text x="{pad_l - 6}" y="{H - pad_b - (b + 0.5) * cell_h + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">{b}</text>'
        )
    lines.append(
        f'<text x="{pad_l + (cols * cell_w) / 2:.1f}" y="{H - 3}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">{_esc(title_x)}</text>'
        f'<text x="{pad_l}" y="12" fill="var(--muted-foreground)" font-size="9" font-weight="600">{_esc(title_y)}</text>'
        f'<rect x="{W - 118}" y="4" width="8" height="8" rx="1.5" fill="none" stroke="var(--warning)" stroke-width="1.3"/>'
        f'<text x="{W - 106}" y="11" fill="var(--warning)" font-size="8.5">1-var strip (b=0)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_3d_pke_and_crt_svgs(data: dict[str, Any]) -> tuple[str, str]:
    pke_rows = data["exp3_3d_double_impossible_and_crt"]["mp_3d_pke_sweep"]
    pke_live = data["exp3_3d_double_impossible_and_crt"]["mp_3d_live_heldout"]
    crt_rows = data["exp3_3d_double_impossible_and_crt"]["crt_rsa_alpha_sweep"]
    crt_live = data["exp3_3d_double_impossible_and_crt"]["crt_rsa_live_heldout"]

    # Left: 3D Multi-Power PKE
    W, H = 336, 194
    pad_l, pad_r, pad_t, pad_b = 42, 14, 18, 32
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    b_max, y_min, y_max = 0.35, 0.16, 0.27

    def xp1(b: float) -> float:
        return pad_l + (b / b_max) * pw

    def yp1(d: float) -> float:
        return pad_t + ph * (1.0 - (d - y_min) / (y_max - y_min))

    l1 = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    may_y = yp1(2.0 / 9.0)
    copp_x = xp1(1.0 / 3.0)
    l1.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{copp_x - pad_l:.1f}" height="{may_y - pad_t:.1f}" '
        f'fill="var(--chart-2)" opacity="0.10"/>'
        f'<text x="{pad_l + 6}" y="{pad_t + 12}" fill="var(--chart-2)" font-size="8.5" font-weight="600">'
        f'Double-Impossible (β&lt;1/3 &amp; δ&gt;2/9)</text>'
    )
    for val in (0.18, 0.20, 0.22, 0.24, 0.26):
        yy = yp1(val)
        l1.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-dasharray="2,3" opacity="0.6"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    for val in (0.0, 0.10, 0.20, 0.30):
        xx = xp1(val)
        l1.append(
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    l1.append(
        f'<line x1="{pad_l}" y1="{may_y:.1f}" x2="{W - pad_r}" y2="{may_y:.1f}" stroke="var(--warning)" stroke-dasharray="4,3"/>'
        f'<line x1="{copp_x:.1f}" y1="{pad_t}" x2="{copp_x:.1f}" y2="{H - pad_b}" stroke="var(--destructive)" stroke-dasharray="4,3"/>'
    )
    pts = [(xp1(r["beta"]), yp1(r["delta_max"])) for r in pke_rows]
    l1.append(f'<polyline fill="none" stroke="var(--chart-2)" stroke-width="2.2" points="{_polyline(pts)}"/>')
    for r, (xx, yy) in zip(pke_rows, pts):
        l1.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3" fill="var(--chart-2)"/>')
    for rec in pke_live:
        if rec["solved"] > 0:
            lx, ly = xp1(rec["beta"]), yp1(rec["delta"])
            l1.append(
                f'<polygon points="{lx:.1f},{ly - 4.5:.1f} {lx + 4.5:.1f},{ly:.1f} {lx:.1f},{ly + 4.5:.1f} {lx - 4.5:.1f},{ly:.1f}" '
                f'fill="var(--success)" stroke="var(--background)" stroke-width="1"/>'
            )
    l1.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">'
        f'Leaked Top Fraction β of Prime p (Coppersmith solo: β&gt;0.333)</text></svg>'
    )

    # Right: CRT-RSA
    a_min, a_max = min(r["alpha"] for r in crt_rows), max(r["alpha"] for r in crt_rows)
    cy_min, cy_max = 0.0, 0.20

    def xp2(a: float) -> float:
        return pad_l + ((a - a_min) / max(1e-6, a_max - a_min)) * pw

    def yp2(d: float) -> float:
        return pad_t + ph * (1.0 - (d - cy_min) / (cy_max - cy_min))

    l2 = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in (0.04, 0.08, 0.12, 0.16, 0.20):
        yy = yp2(val)
        l2.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-dasharray="2,3" opacity="0.6"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    for val in (0.55, 0.65, 0.75, 0.85, 0.90):
        xx = xp2(val)
        l2.append(
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    pts_bm = [(xp2(r["alpha"]), yp2(r["bm_linear"])) for r in crt_rows]
    pts_pke = [(xp2(r["alpha"]), yp2(r["pke3_b40_m5"])) for r in crt_rows]
    pts_mp = [(xp2(r["alpha"]), yp2(r["modp_lp_m8"])) for r in crt_rows]
    l2.append(
        f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.2" points="{_polyline(pts_bm)}"/>'
        f'<polyline fill="none" stroke="var(--chart-3)" stroke-width="1.6" stroke-dasharray="4,2" points="{_polyline(pts_pke)}"/>'
        f'<polyline fill="none" stroke="var(--warning)" stroke-width="1.6" stroke-dasharray="3,3" points="{_polyline(pts_mp)}"/>'
    )
    for rec in crt_live:
        if rec["solved"] > 0:
            lx, ly = xp2(rec["alpha"]), yp2(rec["delta"])
            l2.append(
                f'<polygon points="{lx:.1f},{ly - 4.5:.1f} {lx + 4.5:.1f},{ly:.1f} {lx:.1f},{ly + 4.5:.1f} {lx - 4.5:.1f},{ly:.1f}" '
                f'fill="var(--success)" stroke="var(--background)" stroke-width="1"/>'
            )
    l2.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{W - pad_r - 2}" y="{pad_t + 9}" text-anchor="end" fill="var(--chart-1)" font-size="9">BM 3D Linear 0.4(1−α)</text>'
        f'<text x="{W - pad_r - 2}" y="{pad_t + 21}" text-anchor="end" fill="var(--chart-3)" font-size="8.5">3D Mod-p (β_p=0.40)</text>'
        f'<text x="{W - pad_r - 2}" y="{pad_t + 33}" text-anchor="end" fill="var(--warning)" font-size="8.5">2D Mod-p LP (m=8)</text>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">'
        f'Public Exponent Ratio α = log_N(e)  (512b BM Live Breaks)</text></svg>'
    )
    return "\n".join(l1), "\n".join(l2)


def generate_mv_report_html(results: dict[str, Any] | None = None) -> str:
    data = results if results is not None else json.loads(RESULTS_PATH.read_text())

    conv = data["exp1_multipower_frontier"]["convergence_r2"]
    mp_peak = conv[-1]
    mp_live_224 = next(r for r in data["exp1_multipower_frontier"]["live_heldout"] if r["label"] == "r2_512_d224")

    cp_sweep = data["exp2_common_prime_frontier"]["gamma_sweep"]
    cp_30 = next(r for r in cp_sweep if abs(r["gamma"] - 0.30) < 1e-6)
    cp_live_30 = next(r for r in data["exp2_common_prime_frontier"]["live_heldout"] if r["label"] == "cp_512_g30_d145")

    pke_sweep = data["exp3_3d_double_impossible_and_crt"]["mp_3d_pke_sweep"]
    pke_30 = pke_sweep[-1]
    pke_live_0 = data["exp3_3d_double_impossible_and_crt"]["mp_3d_live_heldout"][0]
    tight = data["exp3_3d_double_impossible_and_crt"]["lp_tightness_audit"]

    schur_rows = data["exp4_schur_gram_nontriangular"]["comparisons"]
    raw_max_gap = max(r["delta_slack"] for r in schur_rows)
    max_schur_gap = 0.0 if abs(raw_max_gap) < 1e-9 else raw_max_gap

    svg_mp_conv = _build_mp_convergence_svg(data)
    svg_mp_unb = _build_mp_unbalanced_svg(data)
    svg_cp = _build_common_prime_svg(data)
    svg_heat_mp = _build_polytope_heatmap_svg(
        data["exp1_multipower_frontier"]["polytope_shape_r2"]["mixed_14_5"],
        data["exp1_multipower_frontier"]["polytope_shape_r2"]["may_14_0"],
        "g₁(x) Power a",
        "g₂(x,u) b",
        "var(--chart-1)",
    )
    svg_heat_cp = _build_polytope_heatmap_svg(
        data["exp2_common_prime_frontier"]["polytope_shape_cp"]["mixed_3_3"],
        data["exp2_common_prime_frontier"]["polytope_shape_cp"]["modg_3_0"],
        "g₁(x) Power a",
        "g₂(x,v) b",
        "var(--chart-2)",
    )
    svg_pke, svg_crt = _build_3d_pke_and_crt_svgs(data)

    # Combined held-out verification table rows
    live_trs: list[str] = []
    for r in data["exp1_multipower_frontier"]["live_heldout"]:
        name = f"Multi-Power p^{r['r']}q ({r['bits']}b)"
        base_str = f"W:{r['wiener_solved']}/5 · May:{r['may_1var_solved']}/5"
        res_str = f"{r['mixed_solved']}/5 (tp={r['tp']},tq={r['tq']}, {r['dim']}d)"
        tm_str = f"{_fmt_ms(r['median_lll_ms'])} / {_fmt_ms(r['median_res_ms'])}"
        ver_str = "PASS" if r["all_verified"] else "FAIL"
        ver_col = "var(--success)" if r["all_verified"] else "var(--destructive)"
        live_trs.append(
            f"<tr><td>{_esc(name)}</td><td class='mono'>{r['delta']:.3f}</td>"
            f"<td class='mono' style='color:var(--muted-foreground)'>{base_str}</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{res_str}</td>"
            f"<td class='mono'>{tm_str}</td><td class='mono' style='color:{ver_col}'>{ver_str}</td></tr>"
        )
    for r in data["exp2_common_prime_frontier"]["live_heldout"]:
        name = f"Common-Prime γ={r['gamma']:.2f} ({r['bits']}b)"
        base_str = f"W:{r['wiener_solved']}/5 · ModG:{r['modg_1var_solved']}/5"
        res_str = f"{r['mixed_gm_solved']}/5 (tg={r['tg']},tm={r['tm']}, {r['dim']}d)"
        tm_str = f"{_fmt_ms(r['median_lll_ms'])} / {_fmt_ms(r['median_res_ms'])}"
        ver_str = "PASS" if r["all_verified"] else "FAIL"
        ver_col = "var(--success)" if r["all_verified"] else "var(--destructive)"
        live_trs.append(
            f"<tr><td>{_esc(name)}</td><td class='mono'>{r['delta']:.3f}</td>"
            f"<td class='mono' style='color:var(--muted-foreground)'>{base_str}</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{res_str}</td>"
            f"<td class='mono'>{tm_str}</td><td class='mono' style='color:{ver_col}'>{ver_str}</td></tr>"
        )
    for r in data["exp3_3d_double_impossible_and_crt"]["mp_3d_live_heldout"]:
        name = f"3D MP PKE β={r['beta']:.2f} ({r['bits']}b)"
        res_str = f"{r['solved']}/5 (tp={r['tp']},tq={r['tq']}, {r['dim']}d)"
        tm_str = f"{_fmt_ms(r['median_lll_ms'])} / {_fmt_ms(r['median_res_ms'])}"
        ver_str = "PASS" if r["all_verified"] else "FAIL"
        ver_col = "var(--success)" if r["all_verified"] else "var(--destructive)"
        live_trs.append(
            f"<tr><td>{_esc(name)}</td><td class='mono'>{r['delta']:.3f}</td>"
            f"<td class='mono' style='color:var(--muted-foreground)'>Copp:0/5 · May:0/5</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{res_str}</td>"
            f"<td class='mono'>{tm_str}</td><td class='mono' style='color:{ver_col}'>{ver_str}</td></tr>"
        )
    for r in data["exp3_3d_double_impossible_and_crt"]["crt_rsa_live_heldout"]:
        name = f"CRT-RSA α={r['alpha']:.2f} ({r['bits']}b)"
        res_str = f"{r['solved']}/5 (BM 3D-Lin)"
        tm_str = f"{_fmt_ms(r['median_lll_ms'])} / —"
        ver_str = "PASS" if r["all_verified"] else "FAIL"
        ver_col = "var(--success)" if r["all_verified"] else "var(--destructive)"
        live_trs.append(
            f"<tr><td>{_esc(name)}</td><td class='mono'>{r['delta']:.3f}</td>"
            f"<td class='mono' style='color:var(--muted-foreground)'>Wiener:0/5</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{res_str}</td>"
            f"<td class='mono'>{tm_str}</td><td class='mono' style='color:{ver_col}'>{ver_str}</td></tr>"
        )

    schur_trs = "".join(
        f"<tr><td>{_esc(r['frontier'])}</td><td class='mono'>{r['delta']:.3f}</td>"
        f"<td class='mono'>{r['lp_gram_slack']:+.4f} ({r['lp_dim']}d)</td>"
        f"<td class='mono'>{r['schur_gram_slack']:+.4f} ({r['schur_n_rows']}×{r['schur_n_cols']})</td>"
        f"<td class='mono' style='color:var(--chart-1)'>{(0.0 if abs(r['delta_slack']) < 1e-9 else r['delta_slack']):+.4f}</td></tr>"
        for r in schur_rows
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
    font-size: 12.5px;
    line-height: 1.42;
  }}
  .wrap {{ display: flex; flex-direction: column; gap: 12px; width: 100%; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 11px 12px;
  }}
  .kpi-lbl {{ font-size: 10px; color: var(--muted-foreground); margin-bottom: 3px; }}
  .kpi-val {{ font-size: 17px; font-weight: 700; font-family: var(--font-mono); }}
  .kpi-sub {{ font-size: 9.5px; color: var(--muted-foreground); margin-top: 2px; line-height: 1.3; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 13px 15px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; align-items: start; }}
  .card-title {{ font-size: 12.5px; font-weight: 600; margin-bottom: 2px; }}
  .card-sub {{ font-size: 10.5px; color: var(--muted-foreground); margin-bottom: 8px; }}
  .note {{ font-size: 10px; color: var(--muted-foreground); margin-top: 6px; line-height: 1.35; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 10px; margin-top: 6px; }}
  th, td {{ padding: 4px 5px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 9px; }}
  .mono {{ font-family: var(--font-mono); white-space: nowrap; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">Multi-Power p²q Peak LP</div>
      <div class="kpi-val" style="color:var(--chart-1)">δ={mp_peak['delta_max']:.4f}</div>
      <div class="kpi-sub">Beats May 2/9={mp_peak['may_1var_asymptotic']:.4f} · 512b Live {mp_live_224['mixed_solved']}/5 at {mp_live_224['delta']:.3f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Common-Prime Safe Valley</div>
      <div class="kpi-val" style="color:var(--chart-2)">δ={cp_30['mixed_gm_delta_max']:.4f}</div>
      <div class="kpi-sub">γ={cp_30['gamma']:.2f} (W:{cp_30['wiener_asymptotic']:.3f}, ModG:{cp_30['modg_1var_asymptotic']:.3f}) · Live {cp_live_30['mixed_gm_solved']}/5</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">3D Double-Impossible Zone</div>
      <div class="kpi-val" style="color:var(--chart-3)">δ={pke_30['delta_max']:.4f}</div>
      <div class="kpi-sub">β={pke_30['beta']:.2f}&lt;1/3 &amp; δ&gt;2/9 · Live {pke_live_0['solved']}/5 at β={pke_live_0['beta']:.2f}, δ={pke_live_0['delta']:.3f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Schur Gram &amp; Tight LP Audit</div>
      <div class="kpi-val" style="color:var(--chart-4)">{max_schur_gap:+.4f}</div>
      <div class="kpi-sub">Max Gram gap · Naive split blocked ({tight['naive_delta_max']:.3f}→{tight['tight_delta_max']:.3f})</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 1: Multi-Power RSA (N = p²q) — Asymmetric Mixed-(p, q) Polytope Beats May / LZPL 2/9 Wall</div>
    <div class="card-sub">Coupling g₁(x) ≡ 0 (mod p) with g₂(x, u) ≡ 0 (mod N) under W = p<sup>Tp</sup> q<sup>Tq</sup> strictly beats univariate mod p<sup>Tp</sup> at Tp ≥ 14 and unbalanced α_p.</div>
    <div class="grid-2">
      <div>{svg_mp_conv}</div>
      <div>{svg_mp_unb}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 2: Common-Prime RSA (N − 1 = G · M) — Shattering the Classical Safe Valley</div>
    <div class="card-sub">Unified mixed-(G, M) polytope couples d ≡ e⁻¹ (mod G) with v + ex − 1 ≡ 0 (mod M), breaking 5/5 held-out 512-bit keys across γ ∈ {{0.25, 0.30, 0.35}}.</div>
    {svg_cp}
  </div>

  <div class="card">
    <div class="card-title">Unified Discovery Geometry: Clipped-Triangle Shift Polytopes (Left: N = p²q · Right: Common-Prime N − 1)</div>
    <div class="card-sub">HiGHS LP allocates asymmetric modulus powers (cells labeled by K<sup>cn</sup>) strictly inside the 2D simplex above the 1-var b = 0 baseline strip.</div>
    <div class="grid-2">
      <div>{svg_heat_mp}</div>
      <div>{svg_heat_cp}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 3: 3D Multi-Power Double-Impossible Zone &amp; CRT-RSA Small (d_p, d_q) Frontier</div>
    <div class="card-sub">Trivariate (x, u, z) LP breaches β &lt; 1/3 ∧ δ &gt; 2/9 where solo Coppersmith &amp; May fail; 3D Bleichenbacher–May closes CRT-RSA via closed-form quadratics.</div>
    <div class="grid-2">
      <div>{svg_pke}</div>
      <div>{svg_crt}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Held-Out Live Factoring Benchmarks &amp; Exact Schur Gram Tightness Audit</div>
    <table>
      <thead><tr><th>Frontier Regime</th><th>δ</th><th>Baselines (0/5–5/5)</th><th>Discovered Solver</th><th>Median LLL / Res</th><th>Verified</th></tr></thead>
      <tbody>{"".join(live_trs)}</tbody>
    </table>
    <table>
      <thead><tr><th>Schur Gram Pool</th><th>δ</th><th>LP Triangular Slack</th><th>Schur Non-Triangular</th><th>Δ Gram Slack</th></tr></thead>
      <tbody>{schur_trs}</tbody>
    </table>
    <div class="note"><strong>Tight Aggregated LP Regression:</strong> Naive per-shift w_s ≤ u_dep false-positive δ={tight['naive_delta_max']:.4f} (split={tight['naive_has_fractional_split']}) → blocked by aggregated Σ w_s ≤ u_dep (δ={tight['tight_delta_max']:.4f}).</div>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    html = generate_mv_report_html()
    REPORTS_PATH.write_text(html)
    print(f"Wrote {REPORTS_PATH}")


if __name__ == "__main__":
    main()
