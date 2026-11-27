"""Generate self-contained comparative HTML/SVG report from verified factoring JSON results."""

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


def _build_scaling_svg(heldout: dict[str, Any]) -> str:
    W, H = 696, 300
    pad_l, pad_r, pad_t, pad_b = 58, 18, 22, 42
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    series_spec = [
        ("pollard_rho_brent", "Pollard Rho", "var(--chart-5)", "4,3"),
        ("ecm_montgomery", "ECM (Montg.)", "var(--warning)", "6,3"),
        ("qs_basic", "QS Basic", "var(--chart-4)", "2,3"),
        ("sympy_factorint", "SymPy factorint", "var(--destructive)", ""),
        ("apex_siqs_v0", "APEX v0", "var(--muted-foreground)", "5,3"),
        ("apex_siqs_py", "APEX-SIQS Py", "var(--chart-1)", ""),
        ("apex_siqs_native", "APEX-SIQS C", "var(--chart-2)", ""),
    ]

    primary = heldout["primary_balanced"]
    extrap = heldout.get("extrapolation_balanced", {})
    all_bits_set: set[int] = set()
    points_by_algo: dict[str, list[tuple[int, float]]] = {}

    for key, _, _, _ in series_spec:
        pts: list[tuple[int, float]] = []
        merged: dict[int, dict[str, Any]] = {}
        for b_s, cell in primary.get(key, {}).items():
            merged[int(b_s)] = cell
        for b_s, cell in extrap.get(key, {}).items():
            merged[int(b_s)] = cell
        for b_val in sorted(merged):
            cell = merged[b_val]
            med = cell.get("median_ms")
            if med is not None and cell.get("solved", 0) > 0:
                pts.append((b_val, med))
                all_bits_set.add(b_val)
        points_by_algo[key] = pts

    bits_list = sorted(all_bits_set)
    min_b, max_b = min(bits_list), max(bits_list)
    all_vals = [v for pts in points_by_algo.values() for _, v in pts]
    min_log = math.floor(math.log10(max(min(all_vals), 0.05)))
    max_log = math.ceil(math.log10(max(max_vals := max(all_vals), 10000.0)))
    if max_log <= min_log:
        max_log = min_log + 1

    def x_pos(b: float) -> float:
        if max_b == min_b:
            return pad_l + plot_w / 2.0
        return pad_l + ((b - min_b) / (max_b - min_b)) * plot_w

    def y_pos(ms: float) -> float:
        lv = math.log10(max(ms, 10 ** min_log))
        frac = (lv - min_log) / (max_log - min_log)
        return pad_t + plot_h * (1.0 - frac)

    lines: list[str] = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">'
    ]

    # Gridlines & Y labels
    for exp in range(min_log, max_log + 1):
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

    # X gridlines & labels
    for b in bits_list:
        xx = x_pos(b)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" '
            f'stroke="var(--border)" stroke-width="1" opacity="0.35"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{H - pad_b + 16}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">{b}b</text>'
        )

    # Axes
    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)" stroke-width="1"/>'
    )
    lines.append(
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)" stroke-width="1"/>'
    )
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{H - 6}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10.5">Balanced Semiprime Size (bits)</text>'
    )

    # Series paths + markers
    for key, label, color, dash in series_spec:
        pts = points_by_algo.get(key, [])
        if not pts:
            continue
        d_attr = " ".join(
            f"{'M' if i == 0 else 'L'}{x_pos(b):.1f},{y_pos(ms):.1f}"
            for i, (b, ms) in enumerate(pts)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        sw = "2.5" if key in ("apex_siqs_py", "apex_siqs_native", "sympy_factorint") else "1.8"
        lines.append(
            f'<path d="{d_attr}" fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for b, ms in pts:
            cx, cy = x_pos(b), y_pos(ms)
            r = "3.6" if key in ("apex_siqs_py", "apex_siqs_native") else "2.8"
            lines.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{color}">'
                f'<title>{_esc(label)} @ {b}b: {_fmt_ms(ms)}</title></circle>'
            )

    lines.append("</svg>")
    # Legend row
    legend_items = []
    for key, label, color, dash in series_spec:
        if not points_by_algo.get(key):
            continue
        style = f"border-top: 2px {'dashed' if dash else 'solid'} {color};"
        legend_items.append(
            f'<span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;color:var(--muted-foreground)">'
            f'<span style="width:14px;height:0;{style}"></span>{_esc(label)}</span>'
        )
    legend_html = (
        '<div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:6px;padding-left:8px">'
        + "".join(legend_items)
        + "</div>"
    )
    return "".join(lines) + legend_html


def _build_hillclimb_svg(hc_py: dict[str, Any], hc_nat: dict[str, Any]) -> str:
    W, H = 696, 250
    # Left panel: Phase A ablation + Phase B champ horizontal bars (x=0..336)
    # Right panel: Best-so-far trajectory for Phase B & Phase C (x=360..696)
    ablation = hc_py.get("ablation_history", [])
    bars: list[tuple[str, float, str]] = []
    for row in ablation:
        bars.append((row["label"], row["score_s"] * 1000.0, "var(--chart-3)"))
    bars.append(("Phase B Champion", hc_py["champion_score_s"] * 1000.0, "var(--chart-1)"))

    max_ms = max(v for _, v, _ in bars) if bars else 1.0
    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block">']

    # Left panel title
    lines.append(
        '<text x="4" y="14" fill="var(--foreground)" font-size="11.5" font-weight="600">'
        "Ablation &amp; Pure-Py Hill-Climb (64–112b GeoMean)</text>"
    )
    bar_x0 = 122
    bar_max_w = 152
    y_start = 28
    row_h = 23
    for idx, (lbl, val_ms, color) in enumerate(bars):
        yy = y_start + idx * row_h
        bw = max(3.0, (val_ms / max_ms) * bar_max_w)
        lines.append(
            f'<text x="{bar_x0 - 6}" y="{yy + 11.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">{_esc(lbl)}</text>'
        )
        lines.append(
            f'<rect x="{bar_x0}" y="{yy}" width="{bw:.1f}" height="15" rx="3" fill="{color}" opacity="0.9"/>'
        )
        lines.append(
            f'<text x="{bar_x0 + bw + 5:.1f}" y="{yy + 11.5:.1f}" fill="var(--foreground)" '
            f'font-size="10" font-family="var(--font-mono)">{val_ms:.1f}ms</text>'
        )

    # Right panel: Best-so-far curves for Phase B (py) and Phase C (native)
    rx0, rw = 382, 298
    ry0, rh = 30, 180
    lines.append(
        f'<text x="{rx0 - 14}" y="14" fill="var(--foreground)" font-size="11.5" font-weight="600">'
        "Hill-Climb Trajectory (Best Score vs Eval Step)</text>"
    )

    def _best_trace(hist: list[dict[str, Any]]) -> list[tuple[int, float]]:
        out = []
        best = float("inf")
        for i, item in enumerate(hist):
            if item.get("accepted", False) or i == 0:
                best = min(best, item["score_s"] * 1000.0)
            out.append((i, best))
        return out

    trace_b = _best_trace(hc_py.get("hillclimb_history", []))
    trace_c = _best_trace(hc_nat.get("hillclimb_history", []))
    max_step = max(len(trace_b), len(trace_c), 2) - 1
    all_t = [v for _, v in trace_b] + [v for _, v in trace_c]
    y_min = max(0.0, min(all_t) * 0.85) if all_t else 0.0
    y_max = max(all_t) * 1.05 if all_t else 100.0
    if y_max <= y_min:
        y_max = y_min + 1.0

    def rx(s: int) -> float:
        return rx0 + (s / max(1, max_step)) * rw

    def ry(v: float) -> float:
        return ry0 + rh * (1.0 - (v - y_min) / (y_max - y_min))

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = y_min + frac * (y_max - y_min)
        yy = ry(val)
        lines.append(
            f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="2,3" opacity="0.6"/>'
        )
        lines.append(
            f'<text x="{rx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" '
            f'font-size="9.5" font-family="var(--font-mono)">{val:.1f}</text>'
        )

    lines.append(f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" stroke="var(--border)"/>')
    lines.append(
        f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 18}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="10">Candidate Evaluations (ms geo-mean)</text>'
    )

    for trace, color, label in (
        (trace_b, "var(--chart-1)", "Phase B Py (64–112b)"),
        (trace_c, "var(--chart-2)", "Phase C C99 (80–128b)"),
    ):
        if not trace:
            continue
        d_str = " ".join(
            f"{'M' if i == 0 else 'L'}{rx(s):.1f},{ry(v):.1f}" for i, (s, v) in enumerate(trace)
        )
        lines.append(f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.3"/>')
        s_end, v_end = trace[-1]
        lines.append(f'<circle cx="{rx(s_end):.1f}" cy="{ry(v_end):.1f}" r="3.5" fill="{color}"/>')

    # Mini legend inside right panel bottom-top
    lines.append(
        f'<text x="{rx0 + 6}" y="{ry0 + rh + 34}" fill="var(--chart-1)" font-size="10">● Phase B Py (64–112b)</text>'
        f'<text x="{rx0 + 150}" y="{ry0 + rh + 34}" fill="var(--chart-2)" font-size="10">● Phase C C99 (80–128b)</text>'
    )

    lines.append("</svg>")
    return "".join(lines)


def _build_stage_svg(heldout: dict[str, Any]) -> str:
    W, H = 696, 220
    rows: list[tuple[str, dict[str, float], float]] = []
    primary = heldout["primary_balanced"]
    extrap = heldout.get("extrapolation_balanced", {})

    for bits in (112, 128, 144, 160):
        b_s = str(bits)
        for algo, short in (("apex_siqs_py", "Py"), ("apex_siqs_native", "C99")):
            cell = primary.get(algo, {}).get(b_s) or extrap.get(algo, {}).get(b_s)
            if not cell or not cell.get("median_stats") or cell.get("solved", 0) == 0:
                continue
            ms_stats = cell["median_stats"]
            stages = {
                "setup": ms_stats.get("t_setup", 0.0) * 1000.0,
                "sieve": ms_stats.get("t_sieve", 0.0) * 1000.0,
                "trial_div": ms_stats.get("t_trial_div", 0.0) * 1000.0,
                "2lp": ms_stats.get("t_2lp_split", 0.0) * 1000.0,
                "linalg": ms_stats.get("t_linalg", 0.0) * 1000.0,
            }
            tot = sum(stages.values())
            if tot > 0:
                rows.append((f"{bits}b {short}", stages, cell.get("median_ms") or tot))

    if not rows:
        return ""

    palette = [
        ("setup", "Setup/Poly", "var(--chart-3)"),
        ("sieve", "Sieve", "var(--chart-4)"),
        ("trial_div", "Trial Div + Graph", "var(--chart-1)"),
        ("2lp", "2LP Rho", "var(--chart-5)"),
        ("linalg", "GF(2) LA", "var(--chart-2)"),
    ]

    x0 = 90
    bar_w = 510
    row_h = max(18, min(24, (H - 42) // max(1, len(rows))))
    y0 = 12
    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block">']

    for idx, (lbl, stages, med_ms) in enumerate(rows):
        yy = y0 + idx * row_h
        tot = sum(stages.values())
        lines.append(
            f'<text x="{x0 - 8}" y="{yy + 12:.1f}" text-anchor="end" fill="var(--muted-foreground)" '
            f'font-size="10.5" font-family="var(--font-mono)">{_esc(lbl)}</text>'
        )
        cur_x = float(x0)
        for skey, sname, scolor in palette:
            frac = stages[skey] / tot
            w_seg = frac * bar_w
            if w_seg >= 0.8:
                lines.append(
                    f'<rect x="{cur_x:.1f}" y="{yy + 1}" width="{w_seg:.1f}" height="{row_h - 6}" '
                    f'fill="{scolor}" opacity="0.9"><title>{sname}: {stages[skey]:.1f}ms ({frac*100:.1f}%)</title></rect>'
                )
            cur_x += w_seg
        lines.append(
            f'<text x="{x0 + bar_w + 8}" y="{yy + 12:.1f}" fill="var(--foreground)" '
            f'font-size="10" font-family="var(--font-mono)">{_fmt_ms(med_ms)}</text>'
        )

    leg_y = H - 14
    lx = x0
    for _, sname, scolor in palette:
        lines.append(f'<rect x="{lx}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="{scolor}"/>')
        lines.append(
            f'<text x="{lx + 14}" y="{leg_y}" fill="var(--muted-foreground)" font-size="10">{_esc(sname)}</text>'
        )
        lx += 108

    lines.append("</svg>")
    return "".join(lines)


def generate_report_html() -> str:
    """Read factoring JSON artifacts and return self-contained HTML string."""
    hc_py = json.loads((RESULTS_DIR / "factoring_hillclimb_py.json").read_text())
    hc_nat = json.loads((RESULTS_DIR / "factoring_hillclimb_native.json").read_text())
    heldout = json.loads((RESULTS_DIR / "factoring_heldout_benchmark.json").read_text())

    primary = heldout["primary_balanced"]
    extrap = heldout.get("extrapolation_balanced", {})
    fits = heldout.get("scaling_fits", {})

    sym_128 = primary.get("sympy_factorint", {}).get("128", {}).get("median_ms")
    py_128 = primary.get("apex_siqs_py", {}).get("128", {}).get("median_ms")
    nat_128 = primary.get("apex_siqs_native", {}).get("128", {}).get("median_ms")
    sym_144 = extrap.get("sympy_factorint", {}).get("144", {}).get("median_ms")
    nat_144 = extrap.get("apex_siqs_native", {}).get("144", {}).get("median_ms")

    py_vs_sym_128 = f"{sym_128 / py_128:.1f}×" if (sym_128 and py_128) else "—"
    nat_vs_sym_128 = f"{sym_128 / nat_128:.1f}×" if (sym_128 and nat_128) else "—"
    nat_vs_sym_144 = f"{sym_144 / nat_144:.1f}×" if (sym_144 and nat_144) else "—"

    max_extrap_bits = 160
    max_extrap_med = extrap.get("apex_siqs_native", {}).get("160", {}).get("median_ms")
    if extrap.get("apex_siqs_native", {}).get("176", {}).get("solved", 0) > 0:
        max_extrap_bits = 176
        max_extrap_med = extrap["apex_siqs_native"]["176"]["median_ms"]

    # Build scaling fits table rows
    fit_rows_html = []
    display_names = [
        ("pollard_rho_brent", "Pollard Rho (Brent)"),
        ("squfof", "SQUFOF"),
        ("ecm_montgomery", "ECM (Montgomery BSGS)"),
        ("qs_basic", "QS Basic (Single Poly)"),
        ("sympy_factorint", "SymPy factorint"),
        ("apex_siqs_v0", "APEX-SIQS v0"),
        ("apex_siqs_py", "APEX-SIQS Py (Champion)"),
        ("apex_siqs_native", "APEX-SIQS C99 (Champion)"),
    ]
    for key, label in display_names:
        finfo = fits.get(key)
        if not finfo:
            continue
        ef = finfo.get("exp_log2t_vs_bits") or {}
        sf = finfo.get("subexp_lnt_vs_L") or {}
        bits_span = f"{min(finfo['bits_used'])}–{max(finfo['bits_used'])}b"
        exp_str = f"{ef['slope']:.4f} ({ef['r2']:.4f})" if ef else "—"
        sub_str = f"{sf['slope']:.4f} ({sf['r2']:.4f})" if sf else "—"
        fit_rows_html.append(
            f"<tr><td>{_esc(label)}</td><td class='mono'>{bits_span}</td>"
            f"<td class='mono'>{exp_str}</td><td class='mono'>{sub_str}</td></tr>"
        )

    scaling_svg = _build_scaling_svg(heldout)
    hillclimb_svg = _build_hillclimb_svg(hc_py, hc_nat)
    stage_svg = _build_stage_svg(heldout)

    html = f"""<!DOCTYPE html>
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
  .kpi-val {{ font-size: 19px; font-weight: 700; font-family: var(--font-mono, monospace); color: var(--foreground); }}
  .kpi-sub {{ font-size: 10.5px; color: var(--muted-foreground, #9ca3af); margin-top: 2px; }}
  .card {{
    background: var(--card, rgba(255,255,255,0.04));
    border: 1px solid var(--border, rgba(255,255,255,0.12));
    border-radius: var(--radius, 8px);
    padding: 16px;
  }}
  .card-title {{ font-size: 13px; font-weight: 600; margin-bottom: 8px; color: var(--foreground); }}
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
      <div class="kpi-lbl">128b Pure Py vs SymPy</div>
      <div class="kpi-val" style="color:var(--chart-1)">{py_vs_sym_128}</div>
      <div class="kpi-sub">{_fmt_ms(py_128)} vs {_fmt_ms(sym_128)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">128b / 144b C99 vs SymPy</div>
      <div class="kpi-val" style="color:var(--chart-2)">{nat_vs_sym_128} / {nat_vs_sym_144}</div>
      <div class="kpi-sub">128b: {_fmt_ms(nat_128)} | 144b: {_fmt_ms(nat_144)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Hill-Climb Dev Gain</div>
      <div class="kpi-val" style="color:var(--chart-3)">{hc_py['speedup_vs_v0']:.2f}×</div>
      <div class="kpi-sub">v0 {_fmt_ms(hc_py['v0_score_s']*1000)} → Py {_fmt_ms(hc_py['champion_score_s']*1000)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Max Extrapolation Solved</div>
      <div class="kpi-val" style="color:var(--foreground)">{max_extrap_bits} bits</div>
      <div class="kpi-sub">C99 median: {_fmt_ms(max_extrap_med)}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Held-Out Balanced Semiprime Scaling (Seed {heldout['heldout_seed']})</div>
    <div class="card-sub">Log₁₀ median runtime across 48–{max_extrap_bits}-bit balanced semiprimes (n=5 up to 128b, n=3 at 144–160b, n=2 at 176b).</div>
    {scaling_svg}
  </div>

  <div class="card">
    <div class="card-title">Ablation Ladder &amp; Automated Hill-Climbing Progression</div>
    <div class="card-sub">Weighted geometric mean runtime on isolated dev suites (64–112b for Pure Python+NumPy; 80–128b for Native C99 sieve).</div>
    {hillclimb_svg}
  </div>

  <div class="card">
    <div class="card-title">Stage Breakdown: Pure Python+NumPy vs Cache-Blocked C99 Sieve</div>
    <div class="card-sub">Median wall-clock decomposition across 112–160b comparing NumPy strided slicing vs C99 blocked sieving.</div>
    {stage_svg}
  </div>

  <div class="card">
    <div class="card-title">Empirical Complexity Fits (Sub-Exponential L[1/2, c] vs Exponential 2^(αb))</div>
    <table>
      <thead>
        <tr>
          <th>Algorithm</th>
          <th>Range</th>
          <th>Exp α (R²)</th>
          <th>Sub-Exp c₁ in L[1/2, c₁] (R²)</th>
        </tr>
      </thead>
      <tbody>
        {"".join(fit_rows_html)}
      </tbody>
    </table>
  </div>
</div>
</body>
</html>"""
    return html


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "factoring_benchmark_report.html"
    out.write_text(generate_report_html())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
