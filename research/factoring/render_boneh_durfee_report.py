"""Generate self-contained HTML/SVG report for automated Boneh-Durfee shift-lattice discovery."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"


def _build_sweep_svg(data: dict[str, Any]) -> str:
    W, H = 696, 240
    pad_l, pad_r, pad_t, pad_b = 54, 24, 24, 42
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    rows = data["exp_b_live_sweep"]["sweep_512b"]
    deltas = [r["delta"] for r in rows]
    min_d = min(deltas) - 0.002
    max_d = max(deltas) + 0.002

    def x_pos(d: float) -> float:
        return pad_l + ((d - min_d) / (max_d - min_d)) * plot_w

    def y_pos(rate: float, offset_px: float = 0.0) -> float:
        return pad_t + plot_h * (1.0 - rate) + offset_px

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    # Shade breakthrough zone past 0.250 wall
    x_wall = x_pos(0.250)
    lines.append(
        f'<rect x="{x_wall:.1f}" y="{pad_t}" width="{W - pad_r - x_wall:.1f}" height="{plot_h}" '
        f'fill="var(--chart-1)" opacity="0.08"/>'
    )
    lines.append(
        f'<line x1="{x_wall:.1f}" y1="{pad_t}" x2="{x_wall:.1f}" y2="{H - pad_b}" '
        f'stroke="var(--destructive)" stroke-width="1.4" stroke-dasharray="4,3"/>'
    )
    lines.append(
        f'<text x="{x_wall + 6:.1f}" y="{y_pos(0.54):.1f}" fill="var(--destructive)" '
        f'font-size="10" font-weight="600">0.250 Wall → Breakthrough Zone</text>'
    )

    for pct in (0, 25, 50, 75, 100):
        yy = y_pos(pct / 100.0)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="2,3" opacity="0.6"/>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">{pct}%</text>'
        )

    for r in rows:
        d = r["delta"]
        xx = x_pos(d)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" '
            f'stroke="var(--border)" stroke-width="1" opacity="0.28"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{H - pad_b + 16}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">.{int(round(d * 1000))}</text>'
        )

    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{H - 5}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10.5">RSA Private-Exponent Ratio δ = log(d) / log(N)   (3 Held-Out 512-bit Keys / Point)</text>'
    )

    series = [
        ("wiener", "Wiener Continued Fractions", "var(--destructive)", "5,3", 1.9, 2.0, "circle"),
        ("x_only", "x-Only Coppersmith (m=4, dim=15)", "var(--warning)", "3,3", 2.0, -2.0, "square"),
        ("full_hm", "Full Herrmann–May (m=4, dim=25)", "var(--chart-3)", "", 2.0, 2.2, "diamond"),
        ("hill_climbed", "Hill-Climbed Staircase (dim=17→25)", "var(--chart-1)", "", 2.8, -1.8, "circle"),
    ]

    for key, label, color, dash, width, y_off, shape in series:
        pts = [(x_pos(r["delta"]), y_pos(r["methods"][key]["solve_rate"], y_off), r) for r in rows]
        d_path = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py, _) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<path d="{d_path}" fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} stroke-linecap="round"/>'
        )
        for px, py, r in pts:
            m_info = r["methods"][key]
            tip = f'{label} @ δ={r["delta"]:.3f}: {m_info["solved"]}/{m_info["total"]} ({_fmt_ms(m_info["median_ms"])})'
            if shape == "square":
                lines.append(f'<rect x="{px - 3.2:.1f}" y="{py - 3.2:.1f}" width="6.4" height="6.4" fill="{color}"><title>{_esc(tip)}</title></rect>')
            elif shape == "diamond":
                lines.append(
                    f'<polygon points="{px:.1f},{py - 4.2:.1f} {px + 4.2:.1f},{py:.1f} {px:.1f},{py + 4.2:.1f} {px - 4.2:.1f},{py:.1f}" '
                    f'fill="{color}"><title>{_esc(tip)}</title></polygon>'
                )
            else:
                rad = 4.2 if key == "hill_climbed" else 3.2
                lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{color}"><title>{_esc(tip)}</title></circle>')

    # Callout at 0.266 divergence
    x_lbl = x_pos(0.2625)
    lines.append(
        f'<text x="{x_lbl:.1f}" y="{y_pos(0.87):.1f}" text-anchor="end" '
        f'fill="var(--chart-1)" font-size="9.5" font-weight="600">Hill-Climbed 3/3 (m=5, dim=25)</text>'
    )
    lines.append(
        f'<text x="{x_lbl:.1f}" y="{y_pos(0.11):.1f}" text-anchor="end" '
        f'fill="var(--chart-3)" font-size="9.5" font-weight="600">Full HM collapses @ dim=25</text>'
    )

    lines.append("</svg>")
    legend = (
        '<div style="display:flex;flex-wrap:wrap;gap:14px;margin-top:6px;padding-left:8px">'
        + "".join(
            f'<span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;color:var(--muted-foreground)">'
            f'<span style="width:14px;height:0;border-top:2.2px {"dashed" if dash else "solid"} {color};"></span>{_esc(lbl)}</span>'
            for _, lbl, color, dash, _, _, _ in series
        )
        + "</div>"
    )
    return "".join(lines) + legend


def _build_discovery_panel_svg(data: dict[str, Any]) -> str:
    W, H = 696, 268
    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    # Left panel: 8x8 (j, k) shift matrix at m=8, delta=0.275
    grid = data["exp_a_discovery"]["grid_m8_delta0275"]
    m_grid = grid["m"]
    gx0, gy0, g_sz = 36, 30, 176
    cell = g_sz / m_grid

    lines.append(
        f'<text x="{gx0}" y="16" fill="var(--foreground)" font-size="11.5" font-weight="600">'
        f'(j, k) Shift Grid @ m={m_grid}, δ={grid["delta"]:.3f}</text>'
    )

    # Clip path for analytic threshold line inside the grid
    lines.append(
        f'<defs><clipPath id="gridClip"><rect x="{gx0}" y="{gy0}" width="{g_sz}" height="{g_sz}"/></clipPath></defs>'
    )

    for cell_info in grid["y_shifts"]:
        j = cell_info["j"]
        k = cell_info["k"]
        cx = gx0 + (j - 1) * cell
        # k=1 at bottom, k=m at top
        cy = gy0 + (m_grid - k) * cell
        if cell_info["kept"]:
            fill = "var(--chart-1)"
            op = "0.88"
            stroke = "var(--card)"
        elif cell_info["in_full_hm"]:
            fill = "var(--destructive)"
            op = "0.28"
            stroke = "var(--destructive)"
        else:
            fill = "var(--muted)"
            op = "0.14"
            stroke = "var(--border)"
        lines.append(
            f'<rect x="{cx + 1:.1f}" y="{cy + 1:.1f}" width="{cell - 2:.1f}" height="{cell - 2:.1f}" rx="3" '
            f'fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-opacity="0.45" stroke-width="1">'
            f'<title>y^{j} * f^{k}: kept={cell_info["kept"]}, in_full_hm={cell_info["in_full_hm"]}, diag_exp={cell_info["diag_exp"]:.2f}</title></rect>'
        )

    # Axis numbers for j (1..8) and k (1..8)
    for idx in range(1, m_grid + 1):
        lines.append(
            f'<text x="{gx0 + (idx - 0.5) * cell:.1f}" y="{gy0 + g_sz + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{idx}</text>'
        )
        lines.append(
            f'<text x="{gx0 - 6}" y="{gy0 + (m_grid - idx + 0.5) * cell + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{idx}</text>'
        )

    lines.append(
        f'<text x="{gx0 + g_sz / 2:.1f}" y="{gy0 + g_sz + 27}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10">y-shift order j   (k_mins={grid["k_mins"]})</text>'
    )
    lines.append(
        f'<text x="12" y="{gy0 + g_sz / 2:.1f}" text-anchor="middle" transform="rotate(-90 12 {gy0 + g_sz / 2:.1f})" '
        f'fill="var(--muted-foreground)" font-size="10">power k</text>'
    )

    # Threshold cut line: k = j / (1 - 2*delta) mapped to cell centers (j in [0.5 .. m+0.5])
    slope = grid["threshold_slope"]
    j0, j1 = 0.5, m_grid + 0.5
    k0, k1 = slope * j0, slope * j1
    x0_l = gx0 + (j0 - 0.5) * cell
    x1_l = gx0 + (j1 - 0.5) * cell
    y0_l = gy0 + (m_grid - k0 + 0.5) * cell
    y1_l = gy0 + (m_grid - k1 + 0.5) * cell
    lines.append(
        f'<line x1="{x0_l:.1f}" y1="{y0_l:.1f}" x2="{x1_l:.1f}" y2="{y1_l:.1f}" '
        f'stroke="var(--warning)" stroke-width="2" stroke-dasharray="4,3" clip-path="url(#gridClip)"/>'
    )

    # Mini key below left panel
    lines.append(
        f'<rect x="{gx0}" y="{gy0 + g_sz + 37}" width="9" height="9" rx="2" fill="var(--chart-1)" fill-opacity="0.88"/>'
        f'<text x="{gx0 + 13}" y="{gy0 + g_sz + 45}" fill="var(--muted-foreground)" font-size="9.5">Kept ({grid["hill_climbed_dim"]}d)</text>'
        f'<rect x="{gx0 + 76}" y="{gy0 + g_sz + 37}" width="9" height="9" rx="2" fill="var(--destructive)" fill-opacity="0.35"/>'
        f'<text x="{gx0 + 89}" y="{gy0 + g_sz + 45}" fill="var(--muted-foreground)" font-size="9.5">Pruned ({grid["full_hm_dim"]}d full)</text>'
    )

    # Right panel: Max achievable delta(m) curve across m=3..20
    rx0, rw = 280, 392
    ry0, rh = 30, 176
    curves = data["exp_a_discovery"]["curves"]
    bd_lim = data["exp_a_discovery"]["asymptotic_bd_limit"]
    min_y, max_y = 0.195, 0.300

    def rx(idx: int) -> float:
        return rx0 + (idx / max(1, len(curves) - 1)) * rw

    def ry(d: float) -> float:
        return ry0 + rh * (1.0 - (d - min_y) / (max_y - min_y))

    lines.append(
        f'<text x="{rx0}" y="16" fill="var(--foreground)" font-size="11.5" font-weight="600">'
        f'Max Solvable δ(m) Climbing Toward 1 - 1/√2 = {bd_lim:.4f}</text>'
    )

    for tick in (0.20, 0.22, 0.25, 0.27, 0.2929):
        yy = ry(tick)
        col = "var(--chart-2)" if tick > 0.29 else ("var(--warning)" if abs(tick - 0.25) < 1e-4 else "var(--border)")
        op = "0.9" if tick > 0.29 or abs(tick - 0.25) < 1e-4 else "0.55"
        dash = ' stroke-dasharray="4,3"' if (tick > 0.29 or abs(tick - 0.25) < 1e-4) else ' stroke-dasharray="2,3"'
        lines.append(
            f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.1"{dash} opacity="{op}"/>'
        )
        lbl = f"{tick:.4f}" if tick > 0.29 else f"{tick:.2f}"
        lines.append(
            f'<text x="{rx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="{col if tick > 0.29 else "var(--muted-foreground)"}" font-size="9.5" font-family="var(--font-mono)">{lbl}</text>'
        )

    for idx, r in enumerate(curves):
        xx = rx(idx)
        lines.append(
            f'<text x="{xx:.1f}" y="{ry0 + rh + 15}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{r["m"]}</text>'
        )

    lines.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0 + rh}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" stroke="var(--border)"/>')
    lines.append(
        f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 30}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10">Lattice Depth Parameter m</text>'
    )

    curve_specs = [
        ("full_hm_asym_max", "Full HM (Unpruned)", "var(--destructive)", "", 2.0),
        ("x_only_asym_max", "x-Only Wall (0.2500)", "var(--warning)", "4,3", 1.8),
        ("hill_climbed_finite_max", "Hill-Climbed (512b Finite)", "var(--chart-4)", "3,3", 1.8),
        ("hill_climbed_asym_max", "Hill-Climbed (Asymptotic)", "var(--chart-1)", "", 2.6),
    ]
    for field, lbl, col, dash, sw in curve_specs:
        d_str = " ".join(f"{'M' if i == 0 else 'L'}{rx(i):.1f},{ry(r[field]):.1f}" for i, r in enumerate(curves))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="{sw}"{da} stroke-linecap="round"/>')
        for i, r in enumerate(curves):
            lines.append(
                f'<circle cx="{rx(i):.1f}" cy="{ry(r[field]):.1f}" r="2.8" fill="{col}">'
                f'<title>{_esc(lbl)} @ m={r["m"]}: δ={r[field]:.4f}</title></circle>'
            )

    # Inline ceiling label
    lines.append(
        f'<text x="{rx0 + rw - 4:.1f}" y="{ry(bd_lim) - 4:.1f}" text-anchor="end" '
        f'fill="var(--chart-2)" font-size="9.5" font-weight="600">Asymptotic Ceiling 1 - 1/√2 = {bd_lim:.4f}</text>'
    )
    # Legend right
    lines.append(
        f'<text x="{rx0}" y="{ry0 + rh + 46}" fill="var(--chart-1)" font-size="9.5">━━ Hill-Climbed (Asym)</text>'
        f'<text x="{rx0 + 128}" y="{ry0 + rh + 46}" fill="var(--chart-4)" font-size="9.5">╌╌ 512b Finite</text>'
        f'<text x="{rx0 + 216}" y="{ry0 + rh + 46}" fill="var(--warning)" font-size="9.5">╌╌ x-Only</text>'
        f'<text x="{rx0 + 278}" y="{ry0 + rh + 46}" fill="var(--destructive)" font-size="9.5">━━ Full HM</text>'
    )

    lines.append("</svg>")
    return "".join(lines)


def _build_scaling_svg(data: dict[str, Any]) -> str:
    W, H = 696, 220
    pad_l, pad_r, pad_t, pad_b = 58, 28, 22, 40
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    exp_c = data["exp_c_poly_scaling"]
    rows = exp_c["rows"]
    min_lb = math.log2(rows[0]["bits"])
    max_lb = math.log2(rows[-1]["bits"])

    all_ms = [v for r in rows for v in (r["median_ms"], r["median_lll_ms"], r["median_res_ms"])]
    min_lt = math.floor(math.log10(max(min(all_ms), 0.5)))
    max_lt = math.ceil(math.log10(max(max(all_ms), 1000.0)))
    if max_lt <= min_lt:
        max_lt = min_lt + 1

    def x_pos(b: float) -> float:
        return pad_l + ((math.log2(b) - min_lb) / (max_lb - min_lb)) * plot_w

    def y_pos(ms: float) -> float:
        lt = math.log10(max(ms, 10 ** min_lt))
        return pad_t + plot_h * (1.0 - (lt - min_lt) / (max_lt - min_lt))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    for exp in range(min_lt, max_lt + 1):
        val = 10 ** exp
        yy = y_pos(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="2,3" opacity="0.65"/>'
        )
        lbl = f"{val:g}ms" if val < 1000 else f"{val / 1000:g}s"
        lines.append(
            f'<text x="{pad_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">{lbl}</text>'
        )

    for r in rows:
        xx = x_pos(r["bits"])
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" stroke-width="1" opacity="0.35"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{H - pad_b + 15}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">{r["bits"]}b ({r["digits"]}d)</text>'
        )

    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10.5">RSA Key Size (Log₂ Scale) at δ = {exp_c["delta"]:.3f} (Wiener 0% Solved Everywhere)</text>'
    )

    series = [
        ("median_ms", f'Total Attack (T ~ b^{exp_c["poly_fit_total"]["slope"]:.2f})', "var(--chart-1)", ""),
        ("median_res_ms", "Resultant + Root Extraction", "var(--chart-3)", "4,3"),
        ("median_lll_ms", f'C99 + GMP LLL (T ~ b^{exp_c["poly_fit_lll"]["slope"]:.2f})', "var(--chart-2)", ""),
    ]
    for field, label, col, dash in series:
        d_str = " ".join(f"{'M' if i == 0 else 'L'}{x_pos(r['bits']):.1f},{y_pos(r[field]):.1f}" for i, r in enumerate(rows))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.4"{da} stroke-linecap="round"/>')
        for r in rows:
            xx, yy = x_pos(r["bits"]), y_pos(r[field])
            lines.append(
                f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.6" fill="{col}">'
                f'<title>{_esc(label)} @ {r["bits"]}b: {_fmt_ms(r[field])}</title></circle>'
            )
            if field == "median_ms":
                lines.append(
                    f'<text x="{xx:.1f}" y="{yy - 9:.1f}" text-anchor="middle" '
                    f'fill="var(--chart-1)" font-size="9.5" font-weight="600" font-family="var(--font-mono)">{_fmt_ms(r[field])}</text>'
                )

    lines.append("</svg>")
    legend = (
        '<div style="display:flex;flex-wrap:wrap;gap:14px;margin-top:6px;padding-left:8px">'
        + "".join(
            f'<span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;color:var(--muted-foreground)">'
            f'<span style="width:14px;height:0;border-top:2.2px {"dashed" if dash else "solid"} {col};"></span>{_esc(lbl)}</span>'
            for _, lbl, col, dash in series
        )
        + "</div>"
    )
    return "".join(lines) + legend


def generate_boneh_durfee_html() -> str:
    data = json.loads((RESULTS_DIR / "factoring_boneh_durfee.json").read_text())

    exp_a = data["exp_a_discovery"]
    exp_b = data["exp_b_live_sweep"]
    exp_c = data["exp_c_poly_scaling"]

    showcase = exp_b["high_delta_showcase"]
    max_sc = max(showcase, key=lambda r: r["delta"])

    row_2048 = exp_c["rows"][-1]
    fit_tot = exp_c["poly_fit_total"]
    fit_lll = exp_c["poly_fit_lll"]

    grid = exp_a["grid_m8_delta0275"]
    row_0266 = next(r for r in exp_b["sweep_512b"] if abs(r["delta"] - 0.266) < 1e-4)
    hc_0266 = row_0266["methods"]["hill_climbed"]
    full_0266 = row_0266["methods"]["full_hm"]
    prune_pct = 100.0 * (1.0 - grid["hill_climbed_dim"] / grid["full_hm_dim"])

    m20 = exp_a["curves"][-1]
    bd_lim = exp_a["asymptotic_bd_limit"]

    table_rows_html: list[str] = []
    for r in exp_c["rows"]:
        table_rows_html.append(
            f"<tr>"
            f"<td class='mono'>{r['bits']}b ({r['digits']}d)</td>"
            f"<td class='mono'>{exp_c['delta']:.3f}</td>"
            f"<td class='mono'>m={exp_c['m']}, {exp_c['k_mins']} (dim={r['dim']})</td>"
            f"<td class='mono' style='color:var(--destructive)'>{r['wiener_solved']}/{r['total']}</td>"
            f"<td class='mono' style='color:var(--chart-1)'>{r['solved']}/{r['total']}</td>"
            f"<td class='mono'>{_fmt_ms(r['median_ms'])}</td>"
            f"<td class='mono'>{_fmt_ms(r['median_lll_ms'])} / {_fmt_ms(r['median_res_ms'])}</td>"
            f"</tr>"
        )
    table_rows_html.append(
        "<tr><td colspan='7' style='font-size:10.5px;color:var(--muted-foreground);font-weight:600;padding-top:10px'>"
        "Deep High-δ Live Breakthroughs (Single Held-Out RSA Keys Beyond δ=0.263)</td></tr>"
    )
    for sc in showcase:
        table_rows_html.append(
            f"<tr>"
            f"<td class='mono'>{sc['bits']}b ({sc['digits']}d)</td>"
            f"<td class='mono' style='color:var(--chart-2);font-weight:600'>{sc['delta']:.3f}</td>"
            f"<td class='mono'>m={sc['m']}, {sc['k_mins']} (dim={sc['dim']})</td>"
            f"<td class='mono' style='color:var(--destructive)'>{'1/1' if sc['wiener_solved'] else '0/1'}</td>"
            f"<td class='mono' style='color:var(--chart-1)'>{'1/1' if sc['hill_climbed_solved'] else '0/1'}</td>"
            f"<td class='mono'>{_fmt_ms(sc['elapsed_ms'])}</td>"
            f"<td class='mono'>{_fmt_ms(sc['t_lll_ms'])} / {_fmt_ms(sc['t_res_ms'])}</td>"
            f"</tr>"
        )

    sweep_svg = _build_sweep_svg(data)
    disc_svg = _build_discovery_panel_svg(data)
    scale_svg = _build_scaling_svg(data)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground, #e5e7eb);
    font-size: 13px;
    line-height: 1.45;
  }}
  .wrap {{ display: flex; flex-direction: column; gap: 14px; width: 100%; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }}
  .kpi {{
    background: var(--card, rgba(255,255,255,0.04));
    border: 1px solid var(--border, rgba(255,255,255,0.12));
    border-radius: var(--radius, 8px);
    padding: 12px 14px;
  }}
  .kpi-lbl {{ font-size: 11px; color: var(--muted-foreground, #9ca3af); margin-bottom: 4px; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; font-family: var(--font-mono, monospace); color: var(--foreground); }}
  .kpi-sub {{ font-size: 10.5px; color: var(--muted-foreground, #9ca3af); margin-top: 2px; }}
  .card {{
    background: var(--card, rgba(255,255,255,0.04));
    border: 1px solid var(--border, rgba(255,255,255,0.12));
    border-radius: var(--radius, 8px);
    padding: 16px;
  }}
  .card-title {{ font-size: 13px; font-weight: 600; margin-bottom: 4px; color: var(--foreground); }}
  .card-sub {{ font-size: 11px; color: var(--muted-foreground, #9ca3af); margin-bottom: 10px; }}
  .note {{ font-size: 11px; color: var(--muted-foreground, #9ca3af); margin-top: 8px; line-height: 1.4; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 12px; }}
  th, td {{ padding: 5.5px 6px; border-bottom: 1px solid var(--border, rgba(255,255,255,0.1)); text-align: left; }}
  th {{ color: var(--muted-foreground, #9ca3af); font-weight: 600; font-size: 10px; letter-spacing: 0.02em; }}
  .mono {{ font-family: var(--font-mono, monospace); white-space: nowrap; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">Max Live δ Broken</div>
      <div class="kpi-val" style="color:var(--chart-1)">{max_sc['delta']:.3f}</div>
      <div class="kpi-sub">512-bit RSA (+0.020 past 0.250 wall)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">RSA-2048 Past 0.250 Wall</div>
      <div class="kpi-val" style="color:var(--chart-2)">{_fmt_ms(row_2048['median_ms'])}</div>
      <div class="kpi-sub">{row_2048['digits']}d @ δ={exp_c['delta']:.3f} (T ~ b^{fit_tot['slope']:.2f}, R²={fit_tot['r2']:.3f})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Shift Pruning Gain (m=8)</div>
      <div class="kpi-val" style="color:var(--chart-4)">{grid['hill_climbed_dim']} vs {grid['full_hm_dim']}</div>
      <div class="kpi-sub">−{prune_pct:.0f}% rows; @0.266 dim=25: {hc_0266['solved']}/3 vs {full_0266['solved']}/3</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Asymptotic Ceiling</div>
      <div class="kpi-val" style="color:var(--chart-3)">{bd_lim:.4f}</div>
      <div class="kpi-sub">m=20 hill-climbed reaches {m20['hill_climbed_asym_max']:.4f} (Full HM: {m20['full_hm_asym_max']:.4f})</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Breaking the 0.250 Wiener / Coppersmith Wall Live on 512-bit RSA</div>
    <div class="card-sub">Classical continued fractions (Wiener) and naive x-only lattices collapse at δ &gt; 0.250; automated staircase shifts climb past it cleanly.</div>
    {sweep_svg}
    <div class="note"><strong>Why Full HM(m=4, dim=25) drops at δ=0.266:</strong> Its basis happens to embed the smaller m=4 [3] sublattice (succeeding up to 0.263 at extra cost), but wastes 10 rows on counterproductive low-k y-shifts. Spending the exact same dim=25 budget on the hill-climbed m=5 staircase [3, 5] unlocks 3/3 live breaks at δ=0.266.</div>
  </div>

  <div class="card">
    <div class="card-title">Automated Shift-Lattice Discovery: Pruning Hurtful Shifts to Approach 1 − 1/√2</div>
    <div class="card-sub">Left: Hill-climber discovers Boneh–Durfee's k &gt; j/(1−2δ) threshold automatically from determinant slack. Right: Max solvable exponent δ(m) across lattice depth.</div>
    {disc_svg}
  </div>

  <div class="card">
    <div class="card-title">True Polynomial-Time Scaling Past 0.250 (δ = 0.260) &amp; Deep Breakthrough Showcase</div>
    <div class="card-sub">Native C99+GMP LLL scales as b^{fit_lll['slope']:.2f} (R²={fit_lll['r2']:.4f}), factoring 2048-bit RSA keys beyond Wiener's reach in seconds.</div>
    {scale_svg}
    <table>
      <thead>
        <tr>
          <th>Key Size</th>
          <th>δ Ratio</th>
          <th>Lattice Profile</th>
          <th>Wiener</th>
          <th>Hill-Climbed</th>
          <th>Total</th>
          <th>LLL / Resultant</th>
        </tr>
      </thead>
      <tbody>
        {"".join(table_rows_html)}
      </tbody>
    </table>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "factoring_boneh_durfee_report.html"
    out.write_text(generate_boneh_durfee_html())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
