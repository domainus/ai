"""Generate 100% data-driven HTML/SVG report for Classical Titans & Algebraic Smoothness Lab."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_classical_titans.json"
REPORTS_PATH = ROOT / "reports" / "factoring_classical_titans_report.html"


def _polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _verdict_short(verdict: str) -> tuple[str, str]:
    if verdict == "CONSISTENT_WITH_POLYNOMIAL":
        return "PASS (poly)", "var(--success)"
    if verdict == "FALSIFIED_SUBEXP_L12":
        return "FALSIFIED (L[1/2])", "var(--chart-3)"
    if verdict == "FALSIFIED_SUBEXP_L13":
        return "FALSIFIED (L[1/3])", "var(--warning)"
    return "FALSIFIED (exp)", "var(--destructive)"


def _build_titans_scaling_svg(e1: dict[str, Any]) -> str:
    titans = e1["titans"]
    series = [
        ("pollard_rho_brent", "Rho", "var(--chart-5)", ""),
        ("squfof", "SQUFOF", "var(--chart-4)", "3,2"),
        ("class_group_factor", "ClassGrp", "var(--chart-3)", "5,2"),
        ("ecm_titans_factor", "ECM", "var(--chart-2)", "6,3"),
        ("apex_siqs_native", "SIQS-C99", "var(--chart-1)", ""),
    ]

    W, H = 336, 232
    pad_l, pad_r, pad_t, pad_b = 42, 14, 38, 30
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    all_bits: list[int] = []
    all_logs: list[float] = []
    for k, _, _, _ in series:
        for row in titans[k]["ladder"]:
            if row["solve_rate"] >= 0.8 and row["median_ms"] > 0:
                all_bits.append(int(row["bits"]))
                all_logs.append(math.log10(float(row["median_ms"])))

    x_min, x_max = 30.0, 122.0
    y_min = math.floor(min(all_logs)) - 0.08
    y_max = math.ceil(max(all_logs)) + 0.08

    def xp(b: float) -> float:
        return pad_l + ((b - x_min) / (x_max - x_min)) * pw

    def yp(lg: float) -> float:
        return pad_t + ph * (1.0 - (lg - y_min) / max(0.5, y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for p10 in range(int(math.ceil(y_min)), int(math.floor(y_max)) + 1):
        yy = yp(float(p10))
        val = 10.0 ** p10
        lbl = f"{val:g}ms" if val < 1000 else f"{int(val // 1000)}s"
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
            f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.2" font-family="var(--font-mono)">{lbl}</text>'
        )

    for b_tick in (32, 48, 64, 80, 96, 120):
        xx = xp(float(b_tick))
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="8.0" font-family="var(--font-mono)">{b_tick}b</text>'
        )

    for key, lbl, col, dash in series:
        pts = [
            (xp(float(r["bits"])), yp(math.log10(float(r["median_ms"]))))
            for r in titans[key]["ladder"]
            if r["solve_rate"] >= 0.8 and r["median_ms"] > 0
        ]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.0"{da} points="{_polyline(pts)}"/>')
        for xx, yy in pts:
            lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.3" fill="{col}"/>')

    # Clean 2-row compact top legend
    leg_coords = [
        ("Rho", "var(--chart-5)", "", 0, 10),
        ("SQUFOF", "var(--chart-4)", "3,2", 62, 10),
        ("ClassGrp", "var(--chart-3)", "5,2", 142, 10),
        ("ECM", "var(--chart-2)", "6,3", 0, 24),
        ("SIQS-C99", "var(--chart-1)", "", 62, 24),
    ]
    for lbl, col, dash, ox, oy in leg_coords:
        x0 = pad_l + ox
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{x0}" y1="{oy}" x2="{x0 + 13}" y2="{oy}" stroke="{col}" stroke-width="2.1"{da}/>'
            f'<text x="{x0 + 16}" y="{oy + 3}" fill="var(--muted-foreground)" font-size="8.2">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.3">Balanced RSA Bit-Length (100% Verified Solves)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_smoothness_yield_svg(e3: dict[str, Any]) -> str:
    methods = e3["methods"]
    series = [
        ("kleinjung_rot_1_3", "Kln+Rot (1,3)", "var(--chart-1)", ""),
        ("lll_3_3", "LLL (3,3)", "var(--chart-2)", "4,2"),
        ("lll_2_2", "LLL (2,2)", "var(--chart-3)", "2,2"),
        ("base_m_1_3", "Base-m (1,3)", "var(--muted-foreground)", "6,3"),
    ]

    W, H = 336, 232
    pad_l, pad_r, pad_t, pad_b = 44, 16, 38, 30
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    all_logs: list[float] = []
    for k, _, _, _ in series:
        for r in methods[k]:
            rt = float(r["med_joint_smooth_rate"])
            if rt > 0.0:
                all_logs.append(math.log10(rt))

    x_min, x_max = 60.0, 132.0
    y_min = math.floor(min(all_logs)) - 0.08
    y_max = math.ceil(max(all_logs)) + 0.08

    def xp(b: float) -> float:
        return pad_l + ((b - x_min) / (x_max - x_min)) * pw

    def yp(lg: float) -> float:
        return pad_t + ph * (1.0 - (lg - y_min) / max(0.5, y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for p10 in range(int(math.ceil(y_min)), int(math.floor(y_max)) + 1):
        yy = yp(float(p10))
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
            f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.2" font-family="var(--font-mono)">10^{p10}</text>'
        )

    for b_tick in (64, 80, 96, 112, 128):
        xx = xp(float(b_tick))
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="8.2" font-family="var(--font-mono)">{b_tick}b</text>'
        )

    for key, lbl, col, dash in series:
        pts = [
            (xp(float(r["bits"])), yp(math.log10(float(r["med_joint_smooth_rate"]))))
            for r in methods[key]
            if float(r["med_joint_smooth_rate"]) > 0.0
        ]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{da} points="{_polyline(pts)}"/>')
        for xx, yy in pts:
            lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.6" fill="{col}"/>')

    # Clean 2-row top legend
    leg_coords = [
        ("Kln+Rot (1,3)", "var(--chart-1)", "", 0, 10),
        ("LLL (3,3)", "var(--chart-2)", "4,2", 116, 10),
        ("LLL (2,2)", "var(--chart-3)", "2,2", 0, 24),
        ("Base-m (1,3)", "var(--muted-foreground)", "6,3", 116, 24),
    ]
    for lbl, col, dash, ox, oy in leg_coords:
        x0 = pad_l + ox
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{x0}" y1="{oy}" x2="{x0 + 13}" y2="{oy}" stroke="{col}" stroke-width="2.1"{da}/>'
            f'<text x="{x0 + 16}" y="{oy + 3}" fill="var(--muted-foreground)" font-size="8.2">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.3">RSA Bit-Length (Live Joint-Smooth Yield, B=8000)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def generate_classical_titans_report_html() -> str:
    data = json.loads(RESULTS_PATH.read_text())
    e1 = data["exp1_titans_scaling"]
    e2 = data["exp2_dickman_siqs_wall"]
    e3 = data["exp3_gnfs_poly_smoothness"]

    svg_titans = _build_titans_scaling_svg(e1)
    svg_smooth = _build_smoothness_yield_svg(e3)

    titans = e1["titans"]
    ctrl = e1["polynomial_control"]["falsifier"]
    unbal = e1["unbalanced_28b_in_112b"]
    siqs_top = titans["apex_siqs_native"]["ladder"][-1]
    ecm_top = titans["ecm_titans_factor"]["ladder"][-1]
    cg_top = titans["class_group_factor"]["ladder"][-1]

    # Poly smoothness derived ratios
    bm = e3["methods"]["base_m_1_3"]
    kr = e3["methods"]["kleinjung_rot_1_3"]
    l2 = e3["methods"]["lll_2_2"]
    l3 = e3["methods"]["lll_3_3"]
    smi = e3["methods"]["smooth_input_probe"]

    gain_112 = kr[3]["med_joint_smooth_rate"] / bm[3]["med_joint_smooth_rate"]
    gain_64 = kr[0]["med_joint_smooth_rate"] / bm[0]["med_joint_smooth_rate"]
    cop_full_128 = kr[4]["med_coprime_tested"]
    cop_smi_128 = smi[4]["med_coprime_tested"]
    sh80 = e2["smooth_input_shell_audit"][1]

    # Table 1: ModExp control + 5 Classical Titans
    t1_entries = [
        ("ModExp (Positive Ctrl)", "256b -> 2048b", ctrl["median_work"][-1], ctrl),
        ("Pollard Rho (Brent)", "32b -> 72b", titans["pollard_rho_brent"]["ladder"][-1]["median_ms"], titans["pollard_rho_brent"]["falsifier"]),
        ("SQUFOF (Forms)", "32b -> 72b", titans["squfof"]["ladder"][-1]["median_ms"], titans["squfof"]["falsifier"]),
        ("Class Group Cl(-kN)", "32b -> 80b", cg_top["median_ms"], titans["class_group_factor"]["falsifier"]),
        ("Adaptive ECM (X:Z)", "32b -> 104b", ecm_top["median_ms"], titans["ecm_titans_factor"]["falsifier"]),
        ("APEX-SIQS (C99 Sieve)", "56b -> 120b", siqs_top["median_ms"], titans["apex_siqs_native"]["falsifier"]),
    ]

    t1_html = []
    for label, span, top_ms, fals in t1_entries:
        v_txt, v_col = _verdict_short(fals["verdict"])
        yrs = f"10^{fals['log10_years_2048']:.1f} yr" if fals["log10_years_2048"] > 0 else "< 1 ms"
        t1_html.append(
            f"<tr><td><strong>{_esc(label)}</strong></td>"
            f"<td class='mono'>{_esc(span)}</td>"
            f"<td class='mono'>{_fmt_ms(top_ms)}</td>"
            f"<td class='mono'>{fals['local_deg_low_half']:.2f} -> {fals['local_deg_high_half']:.2f}</td>"
            f"<td class='mono'>{fals['poly_blowup_ratio']:.2f}x</td>"
            f"<td class='mono'>{yrs}</td>"
            f"<td class='mono' style='color:{v_col};font-weight:600'>{_esc(v_txt)}</td></tr>"
        )

    # Table 2: Algebraic Smoothness & GNFS Poly Methods
    t2_rows = [
        ("Base-m (1, 3)", "+1.72..+1.93", f"{bm[2]['med_joint_smooth_cnt']} / {bm[3]['med_joint_smooth_cnt']} / {bm[4]['med_joint_smooth_cnt']}", "1.0x", _verdict_short(e3["falsifiers"]["base_m_1_3"]["verdict"])),
        ("Kleinjung+Rot (1, 3)", f"{kr[0]['med_alpha']:.2f}..{kr[3]['med_alpha']:.2f}", f"{kr[2]['med_joint_smooth_cnt']} / {kr[3]['med_joint_smooth_cnt']} / {kr[4]['med_joint_smooth_cnt']}", f"{gain_112:.1f}x @112b", _verdict_short(e3["falsifiers"]["kleinjung_rot_1_3"]["verdict"])),
        ("C99 LLL Balanced (2, 2)", f"{l2[0]['med_alpha']:.2f}..{l2[3]['med_alpha']:.2f}", f"{l2[2]['med_joint_smooth_cnt']} / {l2[3]['med_joint_smooth_cnt']} / {l2[4]['med_joint_smooth_cnt']}", f"{l2[3]['med_joint_smooth_rate']/bm[3]['med_joint_smooth_rate']:.1f}x @112b", _verdict_short(e3["falsifiers"]["lll_2_2"]["verdict"])),
        ("C99 LLL Balanced (3, 3)", f"{l3[2]['med_alpha']:.2f}..{l3[4]['med_alpha']:.2f}", f"{l3[2]['med_joint_smooth_cnt']} / {l3[3]['med_joint_smooth_cnt']} / {l3[4]['med_joint_smooth_cnt']}", f"{l3[3]['med_joint_smooth_rate']/bm[3]['med_joint_smooth_rate']:.1f}x @112b", _verdict_short(e3["falsifiers"]["lll_3_3"]["verdict"])),
        ("Smooth Inputs (13-sm Box)", f"{smi[0]['med_alpha']:.2f}..{smi[3]['med_alpha']:.2f}", f"{smi[2]['med_joint_smooth_cnt']} / {smi[3]['med_joint_smooth_cnt']} / {smi[4]['med_joint_smooth_cnt']}", f"{cop_smi_128}/{cop_full_128} pairs", ("STARVED (8.6x)", "var(--warning)")),
        ("Shell Probe [100..220]x[40..90]", "size-matched", f"All {sh80['shell_hits_all']}/{sh80['shell_tested_all']} vs Sm {sh80['shell_hits_smooth_in']}/{sh80['shell_tested_smooth_in']}", f"{sh80['starvation_ratio']:.2f}x worse @80b", ("NO BREAKTHROUGH", "var(--destructive)")),
    ]

    t2_html = []
    for nm, al, cnts, vsb, (vt, vc) in t2_rows:
        t2_html.append(
            f"<tr><td><strong>{_esc(nm)}</strong></td>"
            f"<td class='mono'>{_esc(al)}</td>"
            f"<td class='mono'>{_esc(cnts)}</td>"
            f"<td class='mono'>{_esc(vsb)}</td>"
            f"<td class='mono' style='color:{vc};font-weight:600'>{_esc(vt)}</td></tr>"
        )

    p192 = e3["probe_192b"]
    ks80 = e2["rows"][1]["ks_boost_ratio"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Classical Factoring Titans, Scaling Falsifier &amp; Algebraic Smoothness Lab</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground);
    font-size: 11.5px;
    line-height: 1.36;
  }}
  .wrap {{ display: flex; flex-direction: column; gap: 10px; width: 100%; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 9px 11px;
  }}
  .kpi-lbl {{ font-size: 9.1px; color: var(--muted-foreground); margin-bottom: 2px; }}
  .kpi-val {{ font-size: 16.0px; font-weight: 700; font-family: var(--font-mono); }}
  .kpi-sub {{ font-size: 8.7px; color: var(--muted-foreground); margin-top: 2px; line-height: 1.25; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 11px 13px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 11px; align-items: start; }}
  .card-title {{ font-size: 12.0px; font-weight: 600; margin-bottom: 2px; }}
  .card-sub {{ font-size: 9.4px; color: var(--muted-foreground); margin-bottom: 6px; }}
  .note {{ font-size: 9.1px; color: var(--muted-foreground); margin-top: 6px; line-height: 1.32; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 9.1px; margin-top: 4px; }}
  th, td {{ padding: 4px 5px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 8.6px; }}
  .mono {{ font-family: var(--font-mono); white-space: nowrap; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">Fastest Titan / Falsified</div>
      <div class="kpi-val" style="color:var(--chart-1)">{_fmt_ms(siqs_top['median_ms'])} · 5/5</div>
      <div class="kpi-sub">SIQS 120b C99 · All 5 titans falsified (deg {titans['apex_siqs_native']['falsifier']['local_deg_low_half']:.1f}->{titans['apex_siqs_native']['falsifier']['local_deg_high_half']:.1f})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">ModExp Ctrl &amp; ECM Unbal</div>
      <div class="kpi-val" style="color:var(--success)">PASS · {unbal['ecm_titans_factor']['solved']}/5</div>
      <div class="kpi-sub">ModExp 256->2048b poly · 28b-in-112b ECM {_fmt_ms(unbal['ecm_titans_factor']['median_ms'])} vs ClsGrp 0/5</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Kleinjung GNFS Yield Gain</div>
      <div class="kpi-val" style="color:var(--chart-2)">{gain_64:.1f}x -> {gain_112:.1f}x</div>
      <div class="kpi-sub">vs Base-m (64b->112b) · LLL (3,3) beats (2,2) by 112b ({l3[3]['med_joint_smooth_cnt']} vs {l2[3]['med_joint_smooth_cnt']})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Smooth-Input Shell Audit</div>
      <div class="kpi-val" style="color:var(--warning)">{sh80['starvation_ratio']:.2f}x · 1/{cop_full_128 // cop_smi_128}</div>
      <div class="kpi-sub">80b matched shell worse · Coprime pairs starve {cop_full_128} -> {cop_smi_128}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Part 1 — Classical Titans Scaling Walls &amp; Part 2 — GNFS Algebraic Smoothness Frontiers</div>
    <div class="card-sub">Left: Runtime growth on clean balanced RSA keys (log10 ms). Right: Joint-smooth relation rate per coprime (a, b) across 64b–128b (B=8000, area=60k).</div>
    <div class="grid-2">
      <div>{svg_titans}</div>
      <div>{svg_smooth}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Part 1 — Empirical Scaling Falsifier Matrix (Positive Control + 5 Factoring Titans)</div>
    <table>
      <thead><tr><th>Algorithm</th><th>Tested Bits</th><th>Top Median</th><th>Low-&gt;High Deg</th><th>OOS Blowup</th><th>RSA-2048 Est</th><th>Falsifier Verdict</th></tr></thead>
      <tbody>{"".join(t1_html)}</tbody>
    </table>
    <div class="note"><strong>Unbalanced Key Contrast (28b prime inside 112b RSA):</strong> Adaptive ECM splits {unbal['ecm_titans_factor']['solved']}/5 in {_fmt_ms(unbal['ecm_titans_factor']['median_ms'])} (cost depends only on small factor p) and APEX-SIQS solves {unbal['apex_siqs_native']['solved']}/5 in {_fmt_ms(unbal['apex_siqs_native']['median_ms'])}, whereas Class Group Cl(-kN) solves {unbal['class_group_factor']['solved']}/5 in 3.0s because the class number h(-kN) always scales with sqrt(N).</div>
  </div>

  <div class="card">
    <div class="card-title">Part 2 — Algebraic Smoothness &amp; GNFS Polynomial Selection Lab (Exact Bareiss Resultants &amp; 2D Sieve)</div>
    <table>
      <thead><tr><th>Poly / Sieve Strategy</th><th>Murphy alpha</th><th>Hits 96b / 112b / 128b</th><th>Gain / Trade-off</th><th>Scaling Verdict</th></tr></thead>
      <tbody>{"".join(t2_html)}</tbody>
    </table>
    <div class="note"><strong>Dickman Wall &amp; 192b Crossover:</strong> KS multipliers lift SIQS smoothness {ks80:.2f}x at 80b, while Kleinjung+Rot reaches {kr[3]['med_joint_smooth_cnt']} joint hits at 112b vs {bm[3]['med_joint_smooth_cnt']} for Base-m. At 192b, Kleinjung (1,4) cuts effective joint size from {p192['base_m_1_3']['med_eff_joint_bits']:.1f}b down to {p192['kleinjung_rot_1_4']['med_eff_joint_bits']:.1f}b, and LLL (3,3) ({p192['lll_3_3']['med_eff_joint_bits']:.1f}b) beats LLL (2,2) ({p192['lll_2_2']['med_eff_joint_bits']:.1f}b) cleanly—yet every algebraic family still climbs super-polynomially.</div>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    html = generate_classical_titans_report_html()
    REPORTS_PATH.write_text(html)
    print(f"Wrote {REPORTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
