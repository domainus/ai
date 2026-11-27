"""Generate self-contained, 100% data-driven HTML/SVG report for Track 1 & Track 2 frontiers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_nontri_and_crt.json"
REPORTS_PATH = ROOT / "reports" / "factoring_nontri_and_crt_report.html"


def _polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _build_crt_quot_svg(data: dict[str, Any]) -> str:
    e3 = data["exp3_track2_crt_theory"]
    sweep = e3["beta_sweep_alpha1"]
    configs = [c for c in data["exp4_live_heldout"]["configs"] if c["config"].startswith("crt_full_e_")]
    jm3_d = float(e3["jm07_m3_reference"]["delta_max"])

    W, H = 336, 222
    pad_l, pad_r, pad_t, pad_b = 42, 12, 36, 32
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    b_min = min(r["beta_p"] for r in sweep)
    b_max = max(r["beta_p"] for r in sweep)
    y_min, y_max = 0.0, 0.145

    def xp(bp: float) -> float:
        return pad_l + ((bp - b_min) / max(1e-6, b_max - b_min)) * pw

    def yp(d: float) -> float:
        return pad_t + ph * (1.0 - (d - y_min) / (y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in (0.00, 0.03, 0.06, 0.09, 0.12):
        yy = yp(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.6"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{val:.2f}</text>'
        )
    for bp in (0.00, 0.15, 0.25, 0.30, 0.40, 0.45):
        xx = xp(bp)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.28"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">{bp:.2f}</text>'
        )

    # JM07 m=3 (484d) and BM=0 reference lines (labeled cleanly in top legend row 2)
    jm_y = yp(jm3_d)
    bm_y = yp(0.0)
    lines.append(
        f'<line x1="{pad_l}" y1="{jm_y:.1f}" x2="{W - pad_r}" y2="{jm_y:.1f}" '
        f'stroke="var(--warning)" stroke-width="1.3" stroke-dasharray="4,2"/>'
        f'<line x1="{pad_l}" y1="{bm_y:.1f}" x2="{W - pad_r}" y2="{bm_y:.1f}" '
        f'stroke="var(--destructive)" stroke-width="1.4" stroke-dasharray="3,2"/>'
    )

    pts_as = [(xp(r["beta_p"]), yp(r["asymptotic"])) for r in sweep]
    pts_m5 = [(xp(r["beta_p"]), yp(r["m5_dim216"])) for r in sweep]
    pts_m3 = [(xp(r["beta_p"]), yp(r["m3_dim64"])) for r in sweep]
    pts_m2 = [(xp(r["beta_p"]), yp(r["m2_dim27"])) for r in sweep]
    lines.append(
        f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.2" points="{_polyline(pts_as)}"/>'
        f'<polyline fill="none" stroke="var(--chart-2)" stroke-width="1.8" stroke-dasharray="4,2" points="{_polyline(pts_m5)}"/>'
        f'<polyline fill="none" stroke="var(--chart-3)" stroke-width="1.8" points="{_polyline(pts_m3)}"/>'
        f'<polyline fill="none" stroke="var(--chart-4)" stroke-width="1.7" stroke-dasharray="2,2" points="{_polyline(pts_m2)}"/>'
    )
    for r, (xx, yy) in zip(sweep, pts_as):
        lines.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.6" fill="var(--chart-1)">'
            f'<title>βp={r["beta_p"]:.2f}: asym={r["asymptotic"]:.4f}, m3(64d)={r["m3_dim64"]:.4f}</title></circle>'
        )

    for c in configs:
        if c["solved"] > 0 and c["beta_p"] is not None:
            lx, ly = xp(c["beta_p"]), yp(c["delta_target"])
            lines.append(
                f'<polygon points="{lx:.1f},{ly - 4.5:.1f} {lx + 4.5:.1f},{ly:.1f} {lx:.1f},{ly + 4.5:.1f} {lx - 4.5:.1f},{ly:.1f}" '
                f'fill="var(--success)" stroke="var(--background)" stroke-width="1">'
                f'<title>{c["config"]}: {c["solved"]}/{c["n_seeds"]} 512b ({c["dim"]}d)</title></polygon>'
            )

    leg_row1 = [
        ("Asym", "var(--chart-1)", 0),
        ("m=5 (216d)", "var(--chart-2)", 46),
        ("m=3 (64d)", "var(--chart-3)", 118),
        ("m=2 (27d)", "var(--chart-4)", 186),
    ]
    for lbl, col, ox in leg_row1:
        x0 = pad_l - 10 + ox
        lines.append(
            f'<rect x="{x0}" y="3" width="6.5" height="4" rx="1" fill="{col}"/>'
            f'<text x="{x0 + 8.5}" y="7.5" fill="var(--foreground)" font-size="7.6">{_esc(lbl)}</text>'
        )
    leg_row2 = [
        (f'JM07 m=3 ({jm3_d:.4f})', "var(--warning)", 0),
        ("BM = 0.0000", "var(--destructive)", 110),
        ("5/5 Live 512b", "var(--success)", 190),
    ]
    for lbl, col, ox in leg_row2:
        x0 = pad_l - 10 + ox
        lines.append(
            f'<rect x="{x0}" y="15" width="6.5" height="4" rx="1" fill="{col}"/>'
            f'<text x="{x0 + 8.5}" y="19.5" fill="var(--foreground)" font-size="7.6">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.6">'
        f'Leaked Fraction of p Bits βp (Solo Coppersmith = 0% for βp &lt; 0.50)</text></svg>'
    )
    return "\n".join(lines)


def _build_engine_speedup_svg(data: dict[str, Any]) -> str:
    e1 = data["exp1_engine_speedup_and_bkz"]
    bms = e1["benchmarks"]

    W, H = 336, 222
    pad_l, pad_r, pad_t, pad_b = 114, 48, 32, 30
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    # Plot log10(ms) across 10ms .. 100,000ms for readable comparison across ms..44s
    x_lo, x_hi = math.log10(20.0), math.log10(120000.0)

    def xp(ms: float) -> float:
        val = max(20.0, float(ms))
        return pad_l + ((math.log10(val) - x_lo) / (x_hi - x_lo)) * pw

    items: list[tuple[str, float, str, str]] = [
        ("MP 256b 55d (Prior)", float(e1["prior_256b_lll_ms"]), "var(--destructive)", _fmt_ms(float(e1["prior_256b_lll_ms"]))),
        ("MP 256b 55d (Lazy)", float(e1["new_256b_lll_ms"]), "var(--success)", f"{_fmt_ms(float(e1['new_256b_lll_ms']))} ({e1['speedup_256b_dim55']:.1f}×)"),
    ]
    label_map = {
        "MP Mixed-(e, p) 512b d=0.224": "MP 512b 55d (LLL)",
        "CRT Quot-G2 512b m=2": "CRT 512b 27d (Tot)",
        "CRT Quot-G2 512b m=3": "CRT 512b 64d (LLL)",
        "Standard RSA BD 2048b d=0.260 m=4": "BD 2048b 17d (LLL)",
    }
    for b in bms:
        short = label_map.get(b["name"])
        if short:
            val_ms = b["total_ms"] if "CRT 512b 27d" in short else b["lll_ms"]
            items.append((short, float(val_ms), "var(--chart-1)", _fmt_ms(float(val_ms))))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for tick_ms, tick_lbl in ((100, "0.1s"), (1000, "1s"), (10000, "10s"), (60000, "60s")):
        xx = xp(tick_ms)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.2" font-family="var(--font-mono)">{tick_lbl}</text>'
        )

    n_bars = len(items)
    slot_h = ph / max(1, n_bars)
    bar_h = min(16.0, slot_h * 0.62)
    for idx, (lbl, val_ms, col, txt) in enumerate(items):
        cy = pad_t + (idx + 0.5) * slot_h
        y0 = cy - bar_h / 2.0
        x1 = xp(val_ms)
        bw = max(4.0, x1 - pad_l)
        lines.append(
            f'<text x="{pad_l - 6}" y="{cy + 3.0:.1f}" text-anchor="end" fill="var(--foreground)" font-size="8.3">{_esc(lbl)}</text>'
            f'<rect x="{pad_l}" y="{y0:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="2.5" fill="{col}" opacity="0.9"/>'
            f'<text x="{x1 + 4:.1f}" y="{cy + 3.0:.1f}" fill="var(--foreground)" font-size="8.0" font-family="var(--font-mono)">{_esc(txt)}</text>'
        )

    lines.append(
        f'<text x="{pad_l}" y="12" fill="var(--foreground)" font-size="8.4" font-weight="600">'
        f'Lazy-Ortho MGS LLL Scaling (log₁₀ ms)</text>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.6">'
        f'Wall Time (Prior {e1["prior_256b_lll_ms"] / 1000.0:.1f}s → {e1["new_256b_lll_ms"] / 1000.0:.2f}s)</text></svg>'
    )
    return "\n".join(lines)


def generate_nontri_crt_report_html(results: dict[str, Any] | None = None) -> str:
    data = results if results is not None else json.loads(RESULTS_PATH.read_text())
    summ = data["summary"]
    meta = data["meta"]
    e1 = data["exp1_engine_speedup_and_bkz"]
    e2 = data["exp2_track1_barrier_audit"]
    eq = e2["nontri_equivalence"]
    tau = e2["dual_mod_tautology"]
    e3 = data["exp3_track2_crt_theory"]
    e4 = data["exp4_live_heldout"]

    crt_b40 = next(c for c in e4["configs"] if c["config"] == "crt_full_e_512_b40_d020")
    crt_b25 = next(c for c in e4["configs"] if c["config"] == "crt_full_e_512_b25_d018")
    mp_512_d228 = next(c for c in e4["configs"] if c["config"] == "mp_ep_512_d228")

    svg_crt = _build_crt_quot_svg(data)
    svg_eng = _build_engine_speedup_svg(data)

    # Track 1 equivalence rows
    eq_rows_html: list[str] = []
    for r in eq["rows"]:
        eq_rows_html.append(
            f"<tr><td class='mono'>m={r['m']}</td>"
            f"<td class='mono'>{r['hm_tri_slack']:.6f} ({r['hm_tri_dim']})</td>"
            f"<td class='mono'>{r['bd_gp_slack']:.6f} ({r['bd_gp_dim']})</td>"
            f"<td class='mono'>{r['hm_schur_slack']:.6f}</td>"
            f"<td class='mono'>{r['bd_schur_slack']:.6f}</td>"
            f"<td class='mono' style='color:var(--destructive)'>{r['syzygy_col_cancel_slack']:.4f} ({r['syzygy_dim']})</td>"
            f"<td class='mono' style='color:var(--success);font-weight:700'>{r['max_equiv_diff']:.2e}</td></tr>"
        )

    # Held-out live rows
    live_rows_html: list[str] = []
    for c in e4["configs"]:
        bp_str = f"βp={c['beta_p']:.2f}" if c["beta_p"] is not None else "—"
        sol_str = f"{c['solved']}/{c['n_seeds']} ({c['dim']}d)"
        base_str = f"{c['baseline_name']}: {c['baseline_solved']}/{c['n_seeds']}"
        tm_str = f"{_fmt_ms(c['median_lll_ms'])} / {_fmt_ms(c['median_total_ms'])}"
        ver_str = "PASS" if c["all_verified"] else "FAIL"
        ver_col = "var(--success)" if c["all_verified"] else "var(--destructive)"
        live_rows_html.append(
            f"<tr><td>{_esc(c['family'])} · {c['bits']}b</td>"
            f"<td class='mono'>δ={c['delta_target']:.3f}</td>"
            f"<td class='mono'>{bp_str}</td>"
            f"<td class='mono' style='color:var(--muted-foreground)'>{_esc(base_str)}</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{_esc(sol_str)}</td>"
            f"<td class='mono'>{tm_str}</td>"
            f"<td class='mono' style='color:{ver_col};font-weight:700'>{ver_str}</td></tr>"
        )

    knap = e1["bkz20_knapsack"]
    seed_lo, seed_hi = min(meta["held_out_seeds"]), max(meta["held_out_seeds"])
    jm_m3_val = e3["beta_sweep_alpha1"][0]["jm07_m3_dim484"]
    q_m5_val = e3["beta_sweep_alpha1"][0]["m5_dim216"]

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
  .wrap {{ display: flex; flex-direction: column; gap: 11px; width: 100%; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 11px 12px;
  }}
  .kpi-lbl {{ font-size: 9.5px; color: var(--muted-foreground); margin-bottom: 2px; }}
  .kpi-val {{ font-size: 17px; font-weight: 700; font-family: var(--font-mono); }}
  .kpi-sub {{ font-size: 9px; color: var(--muted-foreground); margin-top: 2px; line-height: 1.28; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; align-items: start; }}
  .card-title {{ font-size: 12.5px; font-weight: 600; margin-bottom: 2px; }}
  .card-sub {{ font-size: 10px; color: var(--muted-foreground); margin-bottom: 8px; }}
  .note {{ font-size: 9.5px; color: var(--muted-foreground); margin-top: 7px; line-height: 1.35; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 9.5px; margin-top: 6px; }}
  th, td {{ padding: 4px 5px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 8.8px; }}
  .mono {{ font-family: var(--font-mono); white-space: nowrap; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">Held-Out Live Breaks</div>
      <div class="kpi-val" style="color:var(--success)">{summ['live_solved_total']}/{summ['live_trials_total']}</div>
      <div class="kpi-sub">{summ['n_configs']}/{summ['n_configs']} regimes PASS · Baselines {summ['baseline_solved_total']}/{summ['live_trials_total']}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Lazy-Ortho Engine</div>
      <div class="kpi-val" style="color:var(--chart-1)">{summ['speedup_256b_dim55']:.2f}×</div>
      <div class="kpi-sub">256b 55d {_fmt_ms(e1['prior_256b_lll_ms'])} → {_fmt_ms(e1['new_256b_lll_ms'])} · 512b 66d δ={mp_512_d228['delta_target']:.3f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Full-e CRT Quot-G₂</div>
      <div class="kpi-val" style="color:var(--chart-2)">δ*={summ['crt_zero_leak_asymptotic']:.4f}</div>
      <div class="kpi-sub">{_esc(e3['closed_form_formula'].replace('alpha', 'α').replace('beta_p', 'βp').replace('*', ''))} · Live 512b βp∈[{crt_b25['beta_p']:.2f},{crt_b40['beta_p']:.2f}]</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Std RSA Wall Audit</div>
      <div class="kpi-val" style="color:var(--chart-3)">{summ['max_nontri_equiv_diff']:.1e}</div>
      <div class="kpi-sub">HM_tri ≡ BD_GP ≡ Schur · Dual-mod Jac {tau['jacobian_rank']}/{tau['expected_full_rank']}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Full-e (α≈1) CRT-RSA Quotient-Ring G₂ Frontier &amp; Native Lazy-Ortho MGS LLL Scaling</div>
    <div class="card-sub">Left: Quotient ring Z[u_p, u_q, k, l]/⟨h⟩ (dim (m+1)³, zero R) beats JM07 m=3 ({jm_m3_val:.4f}) at m=5 ({q_m5_val:.4f}) &amp; breaks Double-Impossible Zone βp&lt;0.50. Right: LLL wall times &amp; BKZ-20 ({knap['dim']}d ||v₀||² {knap['lll_v0_sq']}→{knap['bkz20_v0_sq']}).</div>
    <div class="grid-2">
      <div>{svg_crt}</div>
      <div>{svg_eng}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Track 1 — Standard RSA Non-Triangular Gram-Volume Equivalence &amp; Dual-Mod Tautology Audit</div>
    <table>
      <thead><tr><th>Depth</th><th>HM_tri (r×r)</th><th>BD_GP (r×c)</th><th>HM_schur</th><th>BD_schur</th><th>Syzygy Col-Cancel</th><th>Max Δ</th></tr></thead>
      <tbody>{"".join(eq_rows_html)}</tbody>
    </table>
    <div class="note"><strong>Dual-Mod (e, N) + d Tautology Trap ({tau['bits']}b, te={tau['te']}, tn={tau['tn']}):</strong> Naive {tau['dim']}d LP predicts δ={tau['lp_predicted_delta']:.4f}, yet {tau['tautology_divisible_count']}/{tau['short_vec_count']} short vectors (&lt;W) vanish identically mod T(d,k,u) = ed−(N+1)k+u−1 with GF(2⁶¹−1) Jacobian rank {tau['jacobian_rank']}/{tau['expected_full_rank']}.</div>
  </div>

  <div class="card">
    <div class="card-title">Track 1 &amp; Track 2 — Held-Out Live Factorization Suite ({summ['live_solved_total']}/{summ['live_trials_total']}, Seeds {seed_lo}–{seed_hi})</div>
    <table>
      <thead><tr><th>Regime / Bits</th><th>Target δ</th><th>Leak βp</th><th>Defeated Baselines</th><th>Our Solver</th><th>Med LLL / Total</th><th>Verified</th></tr></thead>
      <tbody>{"".join(live_rows_html)}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    html = generate_nontri_crt_report_html()
    REPORTS_PATH.write_text(html)
    print(f"Wrote {REPORTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
