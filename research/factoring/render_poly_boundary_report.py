"""Generate self-contained HTML/SVG visual report for Coppersmith & Regev (2023) boundary lab."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"


def _fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "—"
    if ms < 1.0:
        return f"{ms:.2f} ms"
    if ms < 1000.0:
        return f"{ms:.1f} ms"
    return f"{ms / 1000.0:.2f} s"


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _build_poly_vs_subexp_svg(boundary: dict[str, Any], heldout: dict[str, Any]) -> str:
    W, H = 696, 290
    pad_l, pad_r, pad_t, pad_b = 58, 22, 20, 42
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    copp_pts = [(r["bits"], r["median_ms"]) for r in boundary["exp1a_coppersmith_scaling"]["rows"]]

    siqs_pts: list[tuple[int, float]] = []
    nat_merged: dict[int, dict[str, Any]] = {}
    for b_s, c in heldout["primary_balanced"].get("apex_siqs_native", {}).items():
        nat_merged[int(b_s)] = c
    for b_s, c in heldout.get("extrapolation_balanced", {}).get("apex_siqs_native", {}).items():
        nat_merged[int(b_s)] = c
    for b_val in sorted(nat_merged):
        c = nat_merged[b_val]
        if c.get("median_ms") and c.get("solved", 0) > 0:
            siqs_pts.append((b_val, c["median_ms"]))

    sym_pts: list[tuple[int, float]] = []
    sym_merged: dict[int, dict[str, Any]] = {}
    for b_s, c in heldout["primary_balanced"].get("sympy_factorint", {}).items():
        sym_merged[int(b_s)] = c
    for b_s, c in heldout.get("extrapolation_balanced", {}).get("sympy_factorint", {}).items():
        sym_merged[int(b_s)] = c
    for b_val in sorted(sym_merged):
        c = sym_merged[b_val]
        if c.get("median_ms") and c.get("solved", 0) > 0:
            sym_pts.append((b_val, c["median_ms"]))

    regev_pts = [
        (r["bits"], r["median_lll_ms"])
        for r in boundary["exp2b_regev_classical_and_noise"]["scaling_rows"]
        if r.get("solved", 0) > 0
    ]

    all_b = [b for pts in (copp_pts, siqs_pts, sym_pts, regev_pts) for b, _ in pts]
    min_lb = math.log2(min(all_b))
    max_lb = math.log2(max(all_b))

    all_t = [t for pts in (copp_pts, siqs_pts, sym_pts, regev_pts) for _, t in pts]
    min_lt = math.floor(math.log10(max(min(all_t), 0.5)))
    max_lt = math.ceil(math.log10(max(max(all_t), 5000.0)))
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
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="2,3" opacity="0.7"/>'
        )
        lbl = f"{val:g}ms" if val < 1000 else f"{val / 1000:g}s"
        lines.append(
            f'<text x="{pad_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">{lbl}</text>'
        )

    for b in (32, 64, 128, 256, 512, 1024, 2048):
        if math.log2(b) < min_lb - 0.05 or math.log2(b) > max_lb + 0.05:
            continue
        xx = x_pos(b)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" '
            f'stroke="var(--border)" stroke-width="1" opacity="0.35"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{H - pad_b + 16}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">{b}b</text>'
        )

    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{H - 6}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10.5">Semiprime Bit-Length (Log₂ Scale)</text>'
    )

    series = [
        (sym_pts, "SymPy factorint (0% leaked)", "var(--destructive)", ""),
        (siqs_pts, "APEX-SIQS C99 (0% leaked)", "var(--chart-2)", ""),
        (regev_pts, "Regev Classical LLL (with QFT oracle)", "var(--chart-3)", "5,3"),
        (copp_pts, "Coppersmith (60% p leaked)", "var(--chart-1)", ""),
    ]

    for pts, label, color, dash in series:
        if not pts:
            continue
        d_str = " ".join(
            f"{'M' if i == 0 else 'L'}{x_pos(b):.1f},{y_pos(ms):.1f}" for i, (b, ms) in enumerate(pts)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.4"{dash_attr} stroke-linecap="round"/>'
        )
        for b, ms in pts:
            lines.append(
                f'<circle cx="{x_pos(b):.1f}" cy="{y_pos(ms):.1f}" r="3.4" fill="{color}">'
                f'<title>{_esc(label)} @ {b}b: {_fmt_ms(ms)}</title></circle>'
            )

    lines.append("</svg>")
    legend = (
        '<div style="display:flex;flex-wrap:wrap;gap:14px;margin-top:6px;padding-left:8px">'
        + "".join(
            f'<span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;color:var(--muted-foreground)">'
            f'<span style="width:14px;height:0;border-top:2px {"dashed" if dash else "solid"} {color};"></span>{_esc(lbl)}</span>'
            for _, lbl, color, dash in series
        )
        + "</div>"
    )
    return "".join(lines) + legend


def _build_cliff_svg(boundary: dict[str, Any]) -> str:
    W, H = 696, 225
    pad_l, pad_r, pad_t, pad_b = 50, 56, 22, 42
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    rows = boundary["exp1b_coppersmith_cliff"]["rows"]
    n_pts = len(rows)
    max_guess = max((r["hybrid_guess_bits"] for r in rows), default=14)
    max_guess = max(max_guess, 12)

    def x_pos(idx: int) -> float:
        if n_pts <= 1:
            return pad_l + plot_w / 2.0
        return pad_l + (idx / (n_pts - 1)) * plot_w

    def y_rate(rate: float) -> float:
        return pad_t + plot_h * (1.0 - rate)

    def y_guess(gb: float) -> float:
        return pad_t + plot_h * (1.0 - gb / max_guess)

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    # Shade classical-barrier zone <= 50% known
    idx_50 = next((i for i, r in enumerate(rows) if r["known_pct"] <= 50.1), n_pts - 1)
    x_50 = x_pos(idx_50)
    lines.append(
        f'<rect x="{x_50:.1f}" y="{pad_t}" width="{W - pad_r - x_50:.1f}" height="{plot_h}" '
        f'fill="var(--destructive)" opacity="0.09"/>'
    )
    lines.append(
        f'<line x1="{x_50:.1f}" y1="{pad_t}" x2="{x_50:.1f}" y2="{H - pad_b}" '
        f'stroke="var(--destructive)" stroke-width="1.2" stroke-dasharray="4,3"/>'
    )
    lines.append(
        f'<text x="{x_50 + 4:.1f}" y="{pad_t + 12}" fill="var(--destructive)" font-size="9.5" font-weight="600">50% Barrier</text>'
    )

    for pct in (0, 25, 50, 75, 100):
        yy = y_rate(pct / 100.0)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="2,3" opacity="0.6"/>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--chart-1)" font-size="10" font-family="var(--font-mono)">{pct}%</text>'
        )

    for g_tick in range(0, max_guess + 1, max(2, max_guess // 4)):
        yy = y_guess(g_tick)
        lines.append(
            f'<text x="{W - pad_r + 8}" y="{yy + 3.5:.1f}" text-anchor="start" '
            f'fill="var(--warning)" font-size="10" font-family="var(--font-mono)">2^{g_tick}</text>'
        )

    for i, r in enumerate(rows):
        xx = x_pos(i)
        lines.append(
            f'<text x="{xx:.1f}" y="{H - pad_b + 16}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{r["known_pct"]:g}%</text>'
        )

    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{H - 6}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10.5">Fraction of Factor p Bits Known (256-bit N)</text>'
    )

    # 1-shot success line
    d1 = " ".join(
        f"{'M' if i == 0 else 'L'}{x_pos(i):.1f},{y_rate(r['oneshot_solved'] / r['total']):.1f}"
        for i, r in enumerate(rows)
    )
    lines.append(f'<path d="{d1}" fill="none" stroke="var(--chart-1)" stroke-width="2.4"/>')
    for i, r in enumerate(rows):
        rt = r["oneshot_solved"] / r["total"]
        lines.append(f'<circle cx="{x_pos(i):.1f}" cy="{y_rate(rt):.1f}" r="3.5" fill="var(--chart-1)"/>')

    # Hybrid brute-force search space curve
    d2 = " ".join(
        f"{'M' if i == 0 else 'L'}{x_pos(i):.1f},{y_guess(r['hybrid_guess_bits']):.1f}"
        for i, r in enumerate(rows)
    )
    lines.append(f'<path d="{d2}" fill="none" stroke="var(--warning)" stroke-width="2.2" stroke-dasharray="5,3"/>')
    for i, r in enumerate(rows):
        lines.append(
            f'<circle cx="{x_pos(i):.1f}" cy="{y_guess(r["hybrid_guess_bits"]):.1f}" r="3.2" fill="var(--warning)"/>'
        )

    lines.append("</svg>")
    legend = (
        '<div style="display:flex;flex-wrap:wrap;gap:14px;margin-top:4px;padding-left:8px">'
        '<span style="font-size:11px;color:var(--chart-1)">━━ 1-Shot Coppersmith Solve Rate (left axis)</span>'
        '<span style="font-size:11px;color:var(--warning)">╌╌ Hybrid Extra Search Space 2^Δ (right axis)</span>'
        "</div>"
    )
    return "".join(lines) + legend


def _build_regev_panel_svg(boundary: dict[str, Any]) -> str:
    W, H = 696, 245
    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block">']

    # Left panel: 64x64 QFT spectrum heatmap for N=143 (square 192x192 at x=22, y=28)
    spec = boundary["exp2a_regev_quantum_sim"].get("spectrum_143") or []
    lines.append(
        '<text x="22" y="16" fill="var(--foreground)" font-size="11.5" font-weight="600">'
        "2D QFT Spectrum (N=143, 64×64)</text>"
    )
    hm_x, hm_y, hm_sz = 22, 28, 192
    lines.append(
        f'<rect x="{hm_x}" y="{hm_y}" width="{hm_sz}" height="{hm_sz}" fill="#090d16" stroke="var(--border)" stroke-width="1"/>'
    )
    if spec:
        D = len(spec)
        cell = hm_sz / D
        max_p = max(max(row) for row in spec) or 1e-12
        # Render cells with visible intensity above floor to keep SVG lightweight and ultra-sharp
        for i in range(D):
            row = spec[i]
            for j in range(D):
                val = row[j] / max_p
                if val > 0.012:
                    # Gamma boost so dual-lattice grid lines pop clearly
                    op = min(1.0, (val ** 0.42))
                    lines.append(
                        f'<rect x="{hm_x + j * cell:.2f}" y="{hm_y + i * cell:.2f}" '
                        f'width="{cell + 0.15:.2f}" height="{cell + 0.15:.2f}" '
                        f'fill="var(--chart-2)" opacity="{op:.3f}"/>'
                    )
    lines.append(
        f'<text x="{hm_x + hm_sz / 2:.1f}" y="{hm_y + hm_sz + 16}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10">k₂ ∈ [0, 64)   (Bright peaks = dual lattice L*)</text>'
    )

    # Right panel: Noise tolerance cliff (48-bit, d=6) at x=275..676
    rx0, rw = 282, 392
    ry0, rh = 30, 170
    noise_rows = boundary["exp2b_regev_classical_and_noise"]["noise_cliff_rows"]
    lines.append(
        f'<text x="{rx0}" y="16" fill="var(--foreground)" font-size="11.5" font-weight="600">'
        "Quantum Noise Tolerance Cliff (48-bit Blind LLL)</text>"
    )
    n_pts = len(noise_rows)

    def rx(idx: int) -> float:
        return rx0 + (idx / max(1, n_pts - 1)) * rw

    def ry(rate: float) -> float:
        return ry0 + rh * (1.0 - rate)

    for pct in (0, 25, 50, 75, 100):
        yy = ry(pct / 100.0)
        lines.append(
            f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="2,3" opacity="0.6"/>'
        )
        lines.append(
            f'<text x="{rx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">{pct}%</text>'
        )

    for i, r in enumerate(noise_rows):
        xx = rx(i)
        lbl = f"{r['sigma_mult']:g}×"
        lines.append(
            f'<text x="{xx:.1f}" y="{ry0 + rh + 16}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">{lbl}</text>'
        )

    lines.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0 + rh}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" stroke="var(--border)"/>')
    lines.append(
        f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 34}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10">QFT Noise Multiplier (× nominal Minkowski bound σ)</text>'
    )

    d_n = " ".join(
        f"{'M' if i == 0 else 'L'}{rx(i):.1f},{ry(r['solved'] / r['total']):.1f}"
        for i, r in enumerate(noise_rows)
    )
    lines.append(f'<path d="{d_n}" fill="none" stroke="var(--chart-3)" stroke-width="2.4"/>')
    for i, r in enumerate(noise_rows):
        rt = r["solved"] / r["total"]
        lines.append(
            f'<circle cx="{rx(i):.1f}" cy="{ry(rt):.1f}" r="3.6" fill="var(--chart-3)">'
            f'<title>{r["sigma_mult"]}x (σ={r["sigma"]:.2e}): {r["solved"]}/{r["total"]} solved</title></circle>'
        )

    lines.append("</svg>")
    return "".join(lines)


def generate_poly_boundary_html() -> str:
    boundary = json.loads((RESULTS_DIR / "factoring_poly_boundary.json").read_text())
    heldout = json.loads((RESULTS_DIR / "factoring_heldout_benchmark.json").read_text())

    exp1a = boundary["exp1a_coppersmith_scaling"]
    row_2048 = exp1a["rows"][-1]
    copp_exp = exp1a["poly_fit_log2t_vs_log2b"]["slope"]

    cliff_rows = boundary["exp1b_coppersmith_cliff"]["rows"]
    last_full = next((r for r in reversed(cliff_rows) if r["oneshot_solved"] == r["total"]), cliff_rows[0])
    first_zero = next((r for r in cliff_rows if r["oneshot_solved"] == 0), cliff_rows[-1])

    qft_rows = boundary["exp2a_regev_quantum_sim"]["rows"]
    qft_solved = sum(r["solved"] for r in qft_rows)
    qft_total = sum(r["total"] for r in qft_rows)

    regev_rows = boundary["exp2b_regev_classical_and_noise"]["scaling_rows"]
    regev_128 = regev_rows[-1]
    regev_exp = boundary["exp2b_regev_classical_and_noise"]["lll_poly_fit"]["slope"]

    res_table = boundary["exp2b_regev_classical_and_noise"]["resource_table"]
    res_html = []
    for rr in res_table:
        regev_row = next((x for x in regev_rows if x["bits"] == rr["bits"]), None)
        lll_str = _fmt_ms(regev_row["median_lll_ms"]) if regev_row else "—"
        ram_str = f"10^{rr['classical_log10_amplitudes']:.1f} states"
        res_html.append(
            f"<tr><td class='mono'>{rr['bits']}b</td>"
            f"<td class='mono'>{rr['shor_gates_b2']:,}</td>"
            f"<td class='mono'>{rr['regev_gates_b15']:,} (d={rr['regev_d']})</td>"
            f"<td class='mono'>{lll_str}</td>"
            f"<td class='mono'>{ram_str}</td></tr>"
        )

    poly_svg = _build_poly_vs_subexp_svg(boundary, heldout)
    cliff_svg = _build_cliff_svg(boundary)
    regev_svg = _build_regev_panel_svg(boundary)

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
  .card-title {{ font-size: 13px; font-weight: 600; margin-bottom: 6px; color: var(--foreground); }}
  .card-sub {{ font-size: 11px; color: var(--muted-foreground, #9ca3af); margin-bottom: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid var(--border, rgba(255,255,255,0.1)); text-align: left; }}
  th {{ color: var(--muted-foreground, #9ca3af); font-weight: 600; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.03em; }}
  .mono {{ font-family: var(--font-mono, monospace); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">RSA-2048 Coppersmith</div>
      <div class="kpi-val" style="color:var(--chart-1)">{_fmt_ms(row_2048['median_ms'])}</div>
      <div class="kpi-sub">617 digits, 60% p known (T ~ b^{copp_exp:.2f})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Coppersmith 50% Cliff</div>
      <div class="kpi-val" style="color:var(--warning)">{last_full['known_pct']:g}% → {first_zero['known_pct']:g}%</div>
      <div class="kpi-sub">5/5 1-shot → 0/5 on 256-bit N</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">2D QFT Quantum Sim</div>
      <div class="kpi-val" style="color:var(--chart-2)">{qft_solved}/{qft_total}</div>
      <div class="kpi-sub">Exact np.fft.fftn (64×64 grid)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Regev 128b Blind LLL</div>
      <div class="kpi-val" style="color:var(--chart-3)">{_fmt_ms(regev_128['median_lll_ms'])}</div>
      <div class="kpi-sub">{regev_128['solved']}/{regev_128['total']} solved (T ~ b^{regev_exp:.2f})</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Polynomial Time (with Information / Quantum Oracle) vs Sub-Exponential Blind Factoring</div>
    <div class="card-sub">Log–log scaling across 32–2048 bits comparing 60%-leaked Coppersmith and QFT-oracle Regev against blind APEX-SIQS C99 &amp; SymPy.</div>
    {poly_svg}
  </div>

  <div class="card">
    <div class="card-title">The 50% Information Phase Transition (Coppersmith on 256-bit Semiprimes)</div>
    <div class="card-sub">Crossing below 50% known bits collapses 1-shot lattice solving and triggers exponential 2^Δ prefix guessing.</div>
    {cliff_svg}
  </div>

  <div class="card">
    <div class="card-title">Regev (2023) Quantum Interference &amp; Classical Post-Processing Boundary</div>
    <div class="card-sub">Left: exact 64×64 quantum Fourier interference peaks for N=143. Right: classical LLL recovery collapses if QFT noise exceeds the Minkowski bound.</div>
    {regev_svg}
  </div>

  <div class="card">
    <div class="card-title">Quantum Gate Advantage vs Classical Statevector Simulation Wall</div>
    <table>
      <thead>
        <tr>
          <th>Bits (b)</th>
          <th>Shor Gates (~b²)</th>
          <th>Regev Gates (~b^1.5)</th>
          <th>Measured Blind LLL</th>
          <th>Classical QFT Grid (D^d)</th>
        </tr>
      </thead>
      <tbody>
        {"".join(res_html)}
      </tbody>
    </table>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "factoring_poly_boundary_report.html"
    out.write_text(generate_poly_boundary_html())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
