"""Generate self-contained HTML/SVG report for Track 1: Polytope Discovery & Native Engines."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"


def _build_crt_speedup_svg(data: dict[str, Any]) -> str:
    rows = data["exp1_1_native_speedup"]["rows"]
    W, H = 696, 196
    pad_l, pad_r, pad_t, pad_b = 112, 82, 26, 28
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    max_log = math.log10(max(r["sympy_res_ms"] for r in rows) * 1.4)
    min_log = math.log10(max(1.0, min(r["c99_res_ms"] for r in rows) * 0.6))

    def x_pos(ms: float) -> float:
        lv = math.log10(max(1.0, ms))
        t = (lv - min_log) / max(1e-6, max_log - min_log)
        return pad_l + max(0.02, min(1.0, t)) * plot_w

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    # Grid ticks at powers of 10
    for val in (10, 100, 1000, 10000):
        lv = math.log10(val)
        if min_log - 0.1 <= lv <= max_log + 0.05:
            xx = x_pos(float(val))
            lines.append(
                f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" '
                f'stroke="var(--border)" stroke-width="1" stroke-dasharray="2,3" opacity="0.6"/>'
            )
            lbl = f"{val // 1000}s" if val >= 1000 else f"{val}ms"
            lines.append(
                f'<text x="{xx:.1f}" y="{H - pad_b + 14}" text-anchor="middle" '
                f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{lbl}</text>'
            )

    n_rows = len(rows)
    band = plot_h / max(1, n_rows)
    for i, r in enumerate(rows):
        yc = pad_t + (i + 0.5) * band
        x_sym = x_pos(r["sympy_res_ms"])
        x_c99 = x_pos(r["c99_res_ms"])
        lbl = f"{r['bits']}b δ=.{int(round(r['delta']*1000))} m={r['m']}"
        lines.append(
            f'<text x="{pad_l - 8}" y="{yc + 3:.1f}" text-anchor="end" '
            f'fill="var(--foreground)" font-size="10" font-family="var(--font-mono)">{_esc(lbl)}</text>'
        )
        # SymPy bar (upper thin)
        lines.append(
            f'<rect x="{pad_l:.1f}" y="{yc - 9:.1f}" width="{max(2.0, x_sym - pad_l):.1f}" height="7.5" '
            f'rx="2" fill="var(--warning)" opacity="0.72">'
            f'<title>SymPy dmp_resultant: {_fmt_ms(r["sympy_res_ms"])}</title></rect>'
        )
        # C99 bar (lower crisp)
        lines.append(
            f'<rect x="{pad_l:.1f}" y="{yc + 0.5:.1f}" width="{max(2.0, x_c99 - pad_l):.1f}" height="8.5" '
            f'rx="2" fill="var(--chart-1)">'
            f'<title>C99 Multi-Modular CRT: {_fmt_ms(r["c99_res_ms"])} ({r["res_speedup_x"]:.1f}x)</title></rect>'
        )
        lines.append(
            f'<text x="{x_sym + 6:.1f}" y="{yc - 2:.1f}" fill="var(--chart-1)" '
            f'font-size="10" font-weight="700" font-family="var(--font-mono)">{r["res_speedup_x"]:.1f}×</text>'
        )
        lines.append(
            f'<text x="{x_c99 + 5:.1f}" y="{yc + 8:.1f}" fill="var(--muted-foreground)" '
            f'font-size="9" font-family="var(--font-mono)">{_fmt_ms(r["c99_res_ms"])}</text>'
        )

    # Legend top-right
    lines.append(
        f'<rect x="{W - 250}" y="4" width="9" height="8" rx="1.5" fill="var(--warning)" opacity="0.75"/>'
        f'<text x="{W - 237}" y="11.5" fill="var(--muted-foreground)" font-size="9.5">SymPy dmp_resultant</text>'
        f'<rect x="{W - 122}" y="4" width="9" height="8" rx="1.5" fill="var(--chart-1)"/>'
        f'<text x="{W - 109}" y="11.5" fill="var(--foreground)" font-size="9.5">C99 CRT Engine</text>'
    )
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def _build_lp_svg(data: dict[str, Any]) -> str:
    rows = data["exp1_2_lp_and_nontriangular"]["lp_curves"]
    W, H = 336, 224
    pad_l, pad_r, pad_t, pad_b = 42, 16, 22, 34
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    ms = [r["m"] for r in rows]
    min_m, max_m = min(ms), max(ms)
    min_y, max_y = 0.244, 0.298

    def x_pos(m_val: float) -> float:
        return pad_l + ((m_val - min_m) / max(1.0, max_m - min_m)) * plot_w

    def y_pos(d_val: float) -> float:
        return pad_t + (1.0 - (d_val - min_y) / (max_y - min_y)) * plot_h

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    # Horizontal grid + labels
    for yv in (0.25, 0.26, 0.27, 0.28, 0.2929):
        yy = y_pos(yv)
        is_asym = abs(yv - 0.2929) < 1e-3
        is_wall = abs(yv - 0.25) < 1e-3
        col = "var(--chart-2)" if is_asym else ("var(--destructive)" if is_wall else "var(--border)")
        dash = "4,3" if (is_asym or is_wall) else "2,3"
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="{col}" stroke-width="1" stroke-dasharray="{dash}" opacity="{0.85 if (is_asym or is_wall) else 0.55}"/>'
        )
        lbl = ".293" if is_asym else f".{int(round(yv*100)):02d}"
        lines.append(
            f'<text x="{pad_l - 6}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="{col if (is_asym or is_wall) else "var(--muted-foreground)"}" font-size="9" font-family="var(--font-mono)">{lbl}</text>'
        )

    lines.append(
        f'<text x="{W - pad_r - 2}" y="{y_pos(0.2929) - 4:.1f}" text-anchor="end" '
        f'fill="var(--chart-2)" font-size="9" font-weight="600">1 − 1/√2 = 0.2929</text>'
    )

    for mv in ms:
        xx = x_pos(mv)
        lines.append(
            f'<text x="{xx:.1f}" y="{H - pad_b + 14}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{mv}</text>'
        )
    lines.append(
        f'<text x="{pad_l + plot_w/2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="9.5">Lattice Depth m</text>'
    )

    series = [
        ("lp_raw", "Un-unravelled (x,y)", "var(--destructive)", "4,3", 1.8),
        ("tri_asym", "HM Staircase [3,5..]", "var(--chart-3)", "", 2.0),
        ("lp_unravel", "Continuous LP Ceiling", "var(--chart-1)", "2,2", 2.4),
    ]
    for key, title, col, dash, sw in series:
        pts = [(x_pos(r["m"]), y_pos(r[key]), r) for r in rows]
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py, _) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for px, py, r in pts:
            lines.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="{col}">'
                f'<title>{_esc(title)} m={r["m"]}: {r[key]:.4f}</title></circle>'
            )

    # Compact bottom-right legend inside empty zone around y=0.252..0.261? No, right below top curve left side or top
    lines.append(
        f'<g font-size="9">'
        f'<line x1="{pad_l + 6}" y1="{y_pos(0.286):.1f}" x2="{pad_l + 18}" y2="{y_pos(0.286):.1f}" stroke="var(--chart-1)" stroke-width="2.2" stroke-dasharray="2,2"/>'
        f'<text x="{pad_l + 22}" y="{y_pos(0.286) + 3:.1f}" fill="var(--foreground)">Continuous LP (Unravel)</text>'
        f'<line x1="{pad_l + 6}" y1="{y_pos(0.280):.1f}" x2="{pad_l + 18}" y2="{y_pos(0.280):.1f}" stroke="var(--chart-3)" stroke-width="2.0"/>'
        f'<text x="{pad_l + 22}" y="{y_pos(0.280) + 3:.1f}" fill="var(--foreground)">HM Staircase (Integer)</text>'
        f'<line x1="{pad_l + 6}" y1="{y_pos(0.274):.1f}" x2="{pad_l + 18}" y2="{y_pos(0.274):.1f}" stroke="var(--destructive)" stroke-width="1.8" stroke-dasharray="4,3"/>'
        f'<text x="{pad_l + 22}" y="{y_pos(0.274) + 3:.1f}" fill="var(--muted-foreground)">No Unravelling (x,y)</text>'
        f'</g>'
    )
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def _build_double_impossible_svg(data: dict[str, Any]) -> str:
    rows = data["exp1_4_open_frontiers"]["joint_partial_bd"]
    W, H = 696, 236
    pad_l, pad_r, pad_t, pad_b = 54, 28, 22, 38
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    min_x, max_x = 0.0, 48.0  # leak %
    min_y, max_y = 0.22, 0.46  # delta

    def x_pos(leak_pct: float) -> float:
        return pad_l + ((leak_pct - min_x) / (max_x - min_x)) * plot_w

    def y_pos(delta: float) -> float:
        return pad_t + (1.0 - (delta - min_y) / (max_y - min_y)) * plot_h

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    # Shade Double-Impossible region (above delta=0.2929, leak < 48%) under theoretical curve
    pts_curve = []
    for k in range(49):
        lp = float(k)
        lim = 1.0 - math.sqrt(0.5 * (1.0 - lp / 100.0))
        pts_curve.append((x_pos(lp), y_pos(min(max_y, lim))))
    poly_pts = [(x_pos(0.0), y_pos(0.2929))] + pts_curve + [(x_pos(48.0), y_pos(0.2929))]
    poly_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in poly_pts)
    lines.append(f'<polygon points="{poly_str}" fill="var(--chart-1)" opacity="0.11"/>')

    # Grid lines
    for yv in (0.25, 0.2929, 0.35, 0.40, 0.45):
        yy = y_pos(yv)
        is_bd = abs(yv - 0.2929) < 1e-3
        is_w = abs(yv - 0.25) < 1e-3
        col = "var(--warning)" if is_bd else ("var(--destructive)" if is_w else "var(--border)")
        dash = "4,3" if (is_bd or is_w) else "2,3"
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="{col}" stroke-width="1" stroke-dasharray="{dash}" opacity="{0.85 if (is_bd or is_w) else 0.55}"/>'
        )
        lbl = ".293 BD" if is_bd else (".250 W" if is_w else f".{int(round(yv*100)):02d}")
        lines.append(
            f'<text x="{pad_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="{col if (is_bd or is_w) else "var(--muted-foreground)"}" font-size="9.5" font-family="var(--font-mono)">{lbl}</text>'
        )

    for xv in (0, 10, 20, 30, 40):
        xx = x_pos(float(xv))
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" '
            f'stroke="var(--border)" stroke-width="1" opacity="0.3"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{H - pad_b + 14}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{xv}%</text>'
        )

    # Theoretical curve
    curve_d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts_curve))
    lines.append(f'<path d="{curve_d}" fill="none" stroke="var(--chart-2)" stroke-width="2" stroke-dasharray="5,3"/>')
    lines.append(
        f'<text x="{x_pos(22.0):.1f}" y="{y_pos(0.415):.1f}" text-anchor="end" fill="var(--chart-2)" '
        f'font-size="9.5" font-weight="600">Theory: δ = 1 − √(½(1−β))</text>'
    )
    lines.append(
        f'<text x="{x_pos(33.0):.1f}" y="{y_pos(0.301):.1f}" text-anchor="middle" fill="var(--chart-1)" '
        f'font-size="9.5" font-weight="600">Double-Impossible Zone (Solo 0% · Joint 100%)</text>'
    )

    # Plot benchmark points with careful label placement
    for r in rows:
        px = x_pos(r["leak_pct"])
        py = y_pos(r["delta"])
        is_1024 = r["bits"] == 1024
        col = "var(--chart-4)" if is_1024 else "var(--chart-1)"
        rad = 6.2 if is_1024 else 4.8
        dy_lbl = 14 if is_1024 else -8
        dx_lbl = 12 if r["leak_pct"] == 0 else 0
        lines.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" stroke="var(--card)" stroke-width="1.5">'
            f'<title>{r["bits"]}b leak={r["leak_pct"]}% δ={r["delta"]:.3f} (lim={r["theoretical_limit"]:.3f}): '
            f'Joint {r["joint_solved"]}/{r["total"]} vs Copp {r["coppersmith_solved"]}/{r["total"]}, BD {r["bd_solved"]}/{r["total"]}</title></circle>'
        )
        tag = f"{r['bits']}b .{int(round(r['delta']*1000))}"
        lines.append(
            f'<text x="{px + dx_lbl:.1f}" y="{py + dy_lbl:.1f}" text-anchor="middle" '
            f'fill="{col}" font-size="9" font-family="var(--font-mono)" font-weight="600">{tag}</text>'
        )

    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10">Known Top MSBs of p (β = Leaked Fraction; Standalone Coppersmith Needs 50%)</text>'
    )
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def generate_track1_html(json_path: Path | None = None) -> str:
    src = json_path or (RESULTS_DIR / "factoring_track1_polytope.json")
    data = json.loads(src.read_text())

    res_rows = data["exp1_1_native_speedup"]["rows"]
    peak_res = max(res_rows, key=lambda r: r["res_speedup_x"])

    lp_rows = data["exp1_2_lp_and_nontriangular"]["lp_curves"]
    lp_m10 = lp_rows[-1]
    gram_cmps = data["exp1_2_lp_and_nontriangular"]["gram_comparisons"]

    m7_rows = data["exp1_3_live_record_and_bkz"]["m7_records"]
    m7_best = max(m7_rows, key=lambda r: r["delta"])
    knap_rows = data["exp1_3_live_record_and_bkz"]["knapsack_bkz"]
    bd_bkz = data["exp1_3_live_record_and_bkz"]["bd_bkz"]

    joint_rows = data["exp1_4_open_frontiers"]["joint_partial_bd"]
    joint_best = max(joint_rows, key=lambda r: r["delta"])
    crt_rows = data["exp1_4_open_frontiers"]["crt_rsa"]

    res_table_html = "".join(
        f"<tr><td class='mono'>{r['bits']}b ({r['digits']}d)</td>"
        f"<td class='mono'>{r['delta']:.3f}</td>"
        f"<td class='mono'>m={r['m']} (dim={r['dim']})</td>"
        f"<td class='mono' style='color:var(--warning)'>{_fmt_ms(r['sympy_res_ms'])}</td>"
        f"<td class='mono' style='color:var(--chart-1);font-weight:600'>{_fmt_ms(r['c99_res_ms'])}</td>"
        f"<td class='mono' style='color:var(--chart-2);font-weight:700'>{r['res_speedup_x']:.1f}×</td>"
        f"<td class='mono'>{_fmt_ms(r['total_c99_ms'])}</td></tr>"
        for r in res_rows
    )

    gram_rows_html = "".join(
        f"<tr><td class='mono'>m={g['m']}</td>"
        f"<td class='mono'>{g['triangular_unravelled']['dim']}² ({g['triangular_unravelled']['gram_finite_slack']:+.4f})</td>"
        f"<td class='mono'>{g['nontriangular_unravelled']['n_rows']}×{g['nontriangular_unravelled']['n_cols']} ({g['nontriangular_unravelled']['gram_finite_slack']:+.4f})</td>"
        f"<td class='mono' style='color:var(--chart-1)'>{g['nontriangular_raw_xy']['n_rows']}×{g['nontriangular_raw_xy']['n_cols']} ({g['nontriangular_raw_xy']['gram_finite_slack']:+.4f})</td></tr>"
        for g in gram_cmps
    )

    m7_summary_html = "".join(
        f"<tr><td class='mono'>m=7 ({r['dim']}d)</td>"
        f"<td class='mono' style='color:var(--chart-1);font-weight:600'>{r['delta']:.3f}</td>"
        f"<td class='mono'>{_fmt_ms(r['elapsed_ms'])}</td>"
        f"<td class='mono'>{_fmt_ms(r['t_lll_ms'])} / {_fmt_ms(r['t_res_ms'])}</td></tr>"
        for r in m7_rows
    )

    bkz_knap_html = " · ".join(
        f"β={k['beta']} → ||b₀||={k['norm_row0']:.2f} ({_fmt_ms(k['elapsed_ms'])})"
        for k in knap_rows
    )
    bkz_bd_html = " · ".join(
        f"β={b['beta']} ({'ok' if b['solved'] else 'fail'}, {_fmt_ms(b['t_reduce_ms'])})"
        for b in bd_bkz
    )

    joint_table_html = "".join(
        f"<tr><td class='mono'>{r['bits']}b</td>"
        f"<td class='mono'>{r['leak_pct']:.0f}%</td>"
        f"<td class='mono' style='color:var(--chart-2);font-weight:600'>{r['delta']:.3f}</td>"
        f"<td class='mono'>{r['theoretical_limit']:.3f}</td>"
        f"<td class='mono' style='color:var(--destructive)'>{r['coppersmith_solved']}/{r['total']}</td>"
        f"<td class='mono' style='color:var(--warning)'>{r['bd_solved']}/{r['total']}</td>"
        f"<td class='mono' style='color:var(--chart-1);font-weight:700'>{r['joint_solved']}/{r['total']}</td>"
        f"<td class='mono'>{_fmt_ms(r['median_ms'])}</td></tr>"
        for r in joint_rows
    )

    crt_table_html = "".join(
        f"<tr><td class='mono'>{r['bits']}b α={r['alpha']:.2f}</td>"
        f"<td class='mono'>{r['delta_dp']:.3f}</td>"
        f"<td class='mono'>m={r['m']} (s={r['s']}, t={r['t']}, {r['dim']}d)</td>"
        f"<td class='mono' style='color:var(--destructive)'>{r['wiener_solved']}/{r['total']}</td>"
        f"<td class='mono' style='color:var(--chart-1);font-weight:700'>{r['crt_solved']}/{r['total']}</td>"
        f"<td class='mono'>{_fmt_ms(r['median_ms'])}</td></tr>"
        for r in crt_rows
    )

    crt_svg = _build_crt_speedup_svg(data)
    lp_svg = _build_lp_svg(data)
    di_svg = _build_double_impossible_svg(data)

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
    padding: 12px 13px;
  }}
  .kpi-lbl {{ font-size: 10.5px; color: var(--muted-foreground, #9ca3af); margin-bottom: 4px; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; font-family: var(--font-mono, monospace); }}
  .kpi-sub {{ font-size: 10px; color: var(--muted-foreground, #9ca3af); margin-top: 2px; line-height: 1.3; }}
  .card {{
    background: var(--card, rgba(255,255,255,0.04));
    border: 1px solid var(--border, rgba(255,255,255,0.12));
    border-radius: var(--radius, 8px);
    padding: 15px 16px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; align-items: start; }}
  .card-title {{ font-size: 13px; font-weight: 600; margin-bottom: 3px; }}
  .card-sub {{ font-size: 11px; color: var(--muted-foreground, #9ca3af); margin-bottom: 10px; }}
  .sub-h {{ font-size: 11px; font-weight: 600; color: var(--foreground); margin-top: 10px; margin-bottom: 4px; }}
  .note {{ font-size: 10.5px; color: var(--muted-foreground, #9ca3af); margin-top: 8px; line-height: 1.4; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 10.5px; margin-top: 8px; }}
  th, td {{ padding: 4.5px 5px; border-bottom: 1px solid var(--border, rgba(255,255,255,0.1)); text-align: left; }}
  th {{ color: var(--muted-foreground, #9ca3af); font-weight: 600; font-size: 9.5px; }}
  .mono {{ font-family: var(--font-mono, monospace); white-space: nowrap; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">Peak C99 CRT Speedup</div>
      <div class="kpi-val" style="color:var(--chart-1)">{peak_res['res_speedup_x']:.1f}×</div>
      <div class="kpi-sub">{_fmt_ms(peak_res['sympy_res_ms'])} → {_fmt_ms(peak_res['c99_res_ms'])} ({peak_res['bits']}b m={peak_res['m']})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Live m=7 BD Record</div>
      <div class="kpi-val" style="color:var(--chart-2)">δ={m7_best['delta']:.3f}</div>
      <div class="kpi-sub">512b ({m7_best['dim']}d) in {_fmt_ms(m7_best['elapsed_ms'])} · res {_fmt_ms(m7_best['t_res_ms'])}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">LP vs HM Gap (m=10)</div>
      <div class="kpi-val" style="color:var(--chart-3)">{lp_m10['gap_lp_vs_tri']:+.4f}</div>
      <div class="kpi-sub">LP={lp_m10['lp_unravel']:.4f} vs Staircase={lp_m10['tri_asym']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Double-Impossible δ</div>
      <div class="kpi-val" style="color:var(--chart-4)">{joint_best['delta']:.3f}</div>
      <div class="kpi-sub">{joint_best['leak_pct']:.0f}% MSB leak: {joint_best['joint_solved']}/{joint_best['total']} vs 0/{joint_best['total']} solo</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 1.1: Native C99 + GMP Multi-Modular CRT Bivariate Resultant</div>
    <div class="card-sub">Log-scale resultant runtime replacing SymPy subresultant PRS with 61-bit NTT/CRT primes, Newton interpolation &amp; Garner CRT.</div>
    {crt_svg}
    <table>
      <thead><tr><th>RSA Size</th><th>δ</th><th>Lattice</th><th>SymPy Res</th><th>C99 CRT</th><th>Speedup</th><th>Total Solve</th></tr></thead>
      <tbody>{res_table_html}</tbody>
    </table>
  </div>

  <div class="card">
    <div class="card-title">Exp 1.2 &amp; 1.3: LP Optimality Proof, Raw (x,y) Equivalence &amp; Live m=7 Records</div>
    <div class="card-sub">Continuous HiGHS LP caps fractional shift weights at +0.0001..+0.0010 above integer staircases; exact Schur Gram search rediscovers u=1+xy volume from raw (x,y).</div>
    <div class="grid-2">
      <div>{lp_svg}</div>
      <div>
        <div class="sub-h" style="margin-top:0">Exact Schur Gram Slack Equivalence</div>
        <table>
          <thead><tr><th>Target</th><th>Triangular</th><th>Rect Unravel</th><th>Raw Rect (x,y)</th></tr></thead>
          <tbody>{gram_rows_html}</tbody>
        </table>
        <div class="sub-h">Live m=7 Breakthroughs &amp; BKZ</div>
        <table>
          <thead><tr><th>Profile</th><th>δ</th><th>Total</th><th>LLL / C99 Res</th></tr></thead>
          <tbody>{m7_summary_html}</tbody>
        </table>
        <div class="note"><strong>Knapsack 28d SVP:</strong> {_esc(bkz_knap_html)}<br><strong>BD m=5 (25d):</strong> {_esc(bkz_bd_html)}</div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 1.4: Double-Impossible Zone &amp; CRT-RSA Small-d_p Cooperative GCD</div>
    <div class="card-sub">Joint Coppersmith+Boneh–Durfee trivariate basis shatters the region where both standalone attacks score 0/2; CRT-RSA factors via linear GCD without resultants.</div>
    {di_svg}
    <div class="sub-h">Exp 1.4A: Joint Partial-Prime + Small-d Trivariate Lattice ("Double-Impossible Zone")</div>
    <table>
      <thead><tr><th>Bits</th><th>MSB Leak</th><th>δ Ratio</th><th>Theory Lim</th><th>Coppersmith</th><th>Boneh–Durfee</th><th>Joint 3D</th><th>Median</th></tr></thead>
      <tbody>{joint_table_html}</tbody>
    </table>
    <div class="sub-h">Exp 1.4B: CRT-RSA Small-d_p Frontier (512-bit, Cooperative Linear GCD)</div>
    <table>
      <thead><tr><th>Target</th><th>δ_dp</th><th>Lattice Profile</th><th>Wiener</th><th>CRT Co-GCD</th><th>Median</th></tr></thead>
      <tbody>{crt_table_html}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "factoring_track1_polytope_report.html"
    out.write_text(generate_track1_html())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
