"""Generate 100% data-driven HTML/SVG report for Option 3 Engine & Path 3 Regev Lab."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_regev_classical_lab.json"
REPORTS_PATH = ROOT / "reports" / "factoring_regev_classical_lab_report.html"


def _polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _build_option3_speedup_svg(e1: dict[str, Any]) -> str:
    # Select 6 headline benchmarks showing both Coppersmith & Regev Option 3 speedups
    all_rows = e1["rows"]
    keep_names = [
        "MP Mixed-(e, p) 256b 55d",
        "MP Mixed-(e, p) 512b 55d",
        "CRT Quot-G2 512b 64d",
        "Regev 128b 64d",
        "Regev 128b 100d",
        "Regev 256b 88d",
    ]
    rows = [r for name in keep_names for r in all_rows if r["name"] == name]

    W, H = 336, 224
    pad_l, pad_r, pad_t, pad_b = 114, 44, 34, 24
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    vals_ms = [float(r["opt3_ms"]) for r in rows] + [float(r["prior_ms"]) for r in rows if r["prior_ms"]]
    log_min = math.floor(math.log10(max(10.0, min(vals_ms))))
    log_max = math.ceil(math.log10(max(100.0, max(vals_ms))))
    if log_min > 2.0:
        log_min = 2.0

    def xp(ms: float) -> float:
        lv = math.log10(max(10.0 ** log_min, ms))
        return pad_l + ((lv - log_min) / max(0.5, log_max - log_min)) * pw

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    # Vertical log10 grid lines
    for p10 in range(int(log_min), int(log_max) + 1):
        val = 10.0 ** p10
        xx = xp(val)
        lbl = f"{int(val)}ms" if val < 1000 else f"{int(val // 1000)}s"
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">{lbl}</text>'
        )

    slot_h = ph / max(1, len(rows))
    bar_h = min(9.5, slot_h * 0.34)
    for idx, r in enumerate(rows):
        y_center = pad_t + (idx + 0.5) * slot_h
        y_pri = y_center - bar_h - 0.8
        y_opt = y_center + 0.8
        short_lbl = r["name"].replace("MP Mixed-(e, p)", "MP (e,p)").replace("CRT Quot-G2", "CRT G2")
        lines.append(
            f'<text x="{pad_l - 6}" y="{y_center + 3:.1f}" text-anchor="end" '
            f'fill="var(--foreground)" font-size="8.7" font-family="var(--font-mono)">{_esc(short_lbl)}</text>'
        )
        if r["prior_ms"] is not None:
            w_p = max(2.0, xp(float(r["prior_ms"])) - pad_l)
            lines.append(
                f'<rect x="{pad_l}" y="{y_pri:.1f}" width="{w_p:.1f}" height="{bar_h:.1f}" rx="2" '
                f'fill="var(--muted-foreground)" opacity="0.48">'
                f'<title>{_esc(r["name"])} Prior: {_fmt_ms(r["prior_ms"])}</title></rect>'
            )
        w_o = max(2.0, xp(float(r["opt3_ms"])) - pad_l)
        col = "var(--chart-1)" if r["family"] == "Regev" else "var(--chart-2)"
        lines.append(
            f'<rect x="{pad_l}" y="{y_opt:.1f}" width="{w_o:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}">'
            f'<title>{_esc(r["name"])} Option 3: {_fmt_ms(r["opt3_ms"])}</title></rect>'
        )
        max_x = pad_l + max(w_o, xp(float(r["prior_ms"])) - pad_l if r["prior_ms"] else w_o)
        sp = r.get("speedup_vs_prior")
        sp_txt = f"{sp:.2f}×" if sp is not None else _fmt_ms(r["opt3_ms"])
        lines.append(
            f'<text x="{max_x + 4:.1f}" y="{y_center + 3:.1f}" text-anchor="start" '
            f'fill="var(--success)" font-size="8.7" font-weight="600" font-family="var(--font-mono)">{sp_txt}</text>'
        )

    # Top Legend Row
    leg = [
        ("Prior", "var(--muted-foreground)", 0),
        ("Opt 3 Coppersmith", "var(--chart-2)", 46),
        ("Opt 3 Regev (LD80+U)", "var(--chart-1)", 142),
    ]
    for lbl, col, ox in leg:
        x0 = 4 + ox
        lines.append(
            f'<rect x="{x0}" y="9" width="8" height="8" rx="1.5" fill="{col}" opacity="{"0.55" if lbl=="Prior" else "1"}"/>'
            f'<text x="{x0 + 11}" y="16" fill="var(--muted-foreground)" font-size="8.2">{_esc(lbl)}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_regev_oversampling_svg(e3: dict[str, Any]) -> str:
    c64 = e3["oversampling_64b"]
    c96 = e3["oversampling_96b"]

    W, H = 336, 224
    pad_l, pad_r, pad_t, pad_b = 42, 16, 34, 30
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    pts64 = [(r["m_samp"] / 8.0, float(r["lll_med_log2_sigma"])) for r in c64 if r["lll_med_log2_sigma"] is not None]
    pts96 = [(r["m_samp"] / 12.0, float(r["lll_med_log2_sigma"])) for r in c96 if r["lll_med_log2_sigma"] is not None]
    all_y = [y for _, y in pts64 + pts96]
    y_min = math.floor(min(all_y) - 0.5)
    y_max = math.ceil(max(all_y) + 0.5)
    x_min, x_max = 1.25, 4.18

    def xp(ratio: float) -> float:
        return pad_l + ((ratio - x_min) / (x_max - x_min)) * pw

    def yp(lg: float) -> float:
        return pad_t + ph * (1.0 - (lg - y_min) / max(1.0, y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in range(int(y_min), int(y_max) + 1):
        yy = yp(float(val))
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">2^{val}</text>'
        )
    for rt in (1.5, 2.0, 3.0, 4.0):
        xx = xp(rt)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.28"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">{rt:.1f}×d</text>'
        )

    px64 = [(xp(x), yp(y)) for x, y in pts64]
    px96 = [(xp(x), yp(y)) for x, y in pts96]
    lines.append(
        f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.2" points="{_polyline(px64)}"/>'
        f'<polyline fill="none" stroke="var(--chart-3)" stroke-width="2.2" stroke-dasharray="4,2" points="{_polyline(px96)}"/>'
    )
    for (rt, yv), (xx, yy) in zip(pts64, px64):
        lx = xx - 5.0 if abs(rt - 1.5) < 1e-6 else xx
        ly = yy - 9.0 if abs(rt - 1.5) < 1e-6 else yy - 7.0
        lines.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.1" fill="var(--chart-1)">'
            f'<title>64b Unconst ({rt:.1f}×d): max log2(σ) = {yv:.1f}</title></circle>'
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" '
            f'fill="var(--chart-1)" font-size="8.2" font-family="var(--font-mono)">{yv:.1f}</text>'
        )
    for (rt, yv), (xx, yy) in zip(pts96, px96):
        lines.append(
            f'<rect x="{xx - 2.8:.1f}" y="{yy - 2.8:.1f}" width="5.6" height="5.6" fill="var(--chart-3)">'
            f'<title>96b ({rt:.1f}×d): max log2(σ) = {yv:.1f}</title></rect>'
            f'<text x="{xx:.1f}" y="{yy + 13:.1f}" text-anchor="middle" '
            f'fill="var(--chart-3)" font-size="8.2" font-family="var(--font-mono)">{yv:.1f}</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.5">Oversampling Ratio m / d (phase samples per prime)</text>'
    )

    leg = [
        ("64b Unconst (d=8)", "var(--chart-1)", 0),
        ("96b (d=12, dash)", "var(--chart-3)", 128),
    ]
    for lbl, col, ox in leg:
        x0 = pad_l + ox
        lines.append(
            f'<line x1="{x0}" y1="13" x2="{x0 + 13}" y2="13" stroke="{col}" stroke-width="2.2"/>'
            f'<text x="{x0 + 17}" y="16" fill="var(--muted-foreground)" font-size="8.5">{_esc(lbl)}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def generate_regev_lab_report_html() -> str:
    data = json.loads(RESULTS_PATH.read_text())
    e1 = data["exp1_option3_engine_speedup"]
    e2 = data["exp2_classical_surrogate_audits"]
    e3 = data["exp3_regev_noise_quant_ransac"]
    e4 = data["exp4_live_high_dim_regev"]
    s2 = e2["summary"]

    svg_eng = _build_option3_speedup_svg(e1)
    svg_ov = _build_regev_oversampling_svg(e3)

    ran_last = e3["corrupted_shot_ransac"][-1]
    ran35 = next(r for r in e3["corrupted_shot_ransac"] if r["bad_frac"] == 0.35)
    q64 = e3["quantized_phase"][0]
    q128 = e3["quantized_phase"][2]
    r256_live = next(c for c in e4["configs"] if c["bits"] == 256)

    # Table 1: Part A Classical Surrogate Audits
    part_a_rows = [
        (
            "Zero-Collision DFT",
            "Random a ∈ Z_N (S clean)",
            f"1/N Σ|Fₐ|² err ≤ {s2['zero_collision_exact_err_max']:.1e}",
            f"SNR {s2['zero_collision_clean_snr_mean']:.3f} ({s2['zero_collision_clean_signals']}/{s2['n_seeds']} sig)",
            "PASS (flat noise)",
            "var(--muted-foreground)",
        ),
        (
            "Collision-Injected DFT",
            "Public g(x) = g(y) mod N cliques",
            "Coherent pair phase 1",
            f"SNR {s2['collision_injected_snr_mean']:.2f}× (z ≥ {s2['collision_injected_z_min']:.1f}σ)",
            "SPIKE ONLY W/ COLLISION",
            "var(--chart-1)",
        ),
        (
            "Fejér Low-Freq Proximity",
            "a = 1..64 on clean S",
            "No modular proxy leak",
            f"SNR {s2['fejer_snr_mean']:.3f} (max|z| {s2['fejer_z_max_abs']:.2f})",
            f"{s2['fejer_signals']}/{s2['n_seeds']} sig (noise)",
            "var(--muted-foreground)",
        ),
        (
            "Jacobi Symbol FFT",
            "d-D FFT of (∏p_i^{x_i} / N)",
            "100% power on s/2",
            f"Peak ≥ {s2['jacobi_peak_power_min']:.6f}",
            f"{s2['jacobi_exact_count']}/{s2['n_seeds']} mod-2 parity only",
            "var(--warning)",
        ),
        (
            "Smooth Subgroup (B=1000)",
            "b_i^M mod N incremental",
            "Collapses to Pollard p−1",
            f"Smooth {s2['smooth_pm1_factored_count']}/{s2['n_seeds']} vs Unconst {s2['smooth_unconstrained_factored_count']}/{s2['n_seeds']}",
            "0% on balanced RSA",
            "var(--muted-foreground)",
        ),
        (
            "Hybrid Trivial-L₀ Syndrome",
            "3 trivial rels (prod ≡ ±1)",
            f"σ_den/σ {s2['hybrid_l0_noise_ratio_mean']:.3f} (th {s2['hybrid_l0_noise_ratio_theo']:.3f})",
            f"Cliff {s2['hybrid_l0_raw_med_log2_sigma']:.1f}b → {s2['hybrid_l0_den_med_log2_sigma']:.1f}b",
            f"+{s2['hybrid_l0_gain_med_bits']:.1f}b denoised ({s2['hybrid_l0_denoised_solved_count']}/{s2['n_seeds']})",
            "var(--success)",
        ),
    ]
    part_a_html = "".join(
        f"<tr><td><strong>{_esc(nm)}</strong></td>"
        f"<td>{_esc(st)}</td>"
        f"<td class='mono'>{_esc(th)}</td>"
        f"<td class='mono'>{_esc(ob)}</td>"
        f"<td class='mono' style='color:{col};font-weight:600'>{_esc(ve)}</td></tr>"
        for nm, st, th, ob, ve, col in part_a_rows
    )

    # Table 2: Part B Live Regev + RANSAC + Quantization
    part_b_rows_html = []
    for c in e4["configs"]:
        regime = "Unconstrained balanced" if c["unconstrained"] else "Oracle smooth-(p−1,q−1)"
        noise_txt = f"q={c['s_bits']}b quant" if c["log2_sigma"] <= -99 else f"S=2^{c['s_bits']} σ=2^{int(c['log2_sigma'])}"
        part_b_rows_html.append(
            f"<tr><td><strong>{_esc(c['label'])}</strong></td>"
            f"<td>{_esc(regime)}</td>"
            f"<td class='mono'>{c['dim']}d ({c['d']}+{c['m_samp']})</td>"
            f"<td class='mono'>{_esc(noise_txt)}</td>"
            f"<td class='mono'>{_fmt_ms(c['median_lll_ms'])}</td>"
            f"<td class='mono' style='color:var(--success);font-weight:600'>{c['solved']}/{c['n_seeds']} ({c['verified']}/{c['n_seeds']})</td></tr>"
        )

    seed_lo, seed_hi = e2["zero_collision"][0]["seed"], e2["zero_collision"][-1]["seed"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Option 3 Lattice Engine &amp; Path 3 Regev Frontier</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground);
    font-size: 11.8px;
    line-height: 1.38;
  }}
  .wrap {{ display: flex; flex-direction: column; gap: 10px; width: 100%; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 10px 11px;
  }}
  .kpi-lbl {{ font-size: 9.2px; color: var(--muted-foreground); margin-bottom: 2px; }}
  .kpi-val {{ font-size: 16.5px; font-weight: 700; font-family: var(--font-mono); }}
  .kpi-sub {{ font-size: 8.8px; color: var(--muted-foreground); margin-top: 2px; line-height: 1.25; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 14px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 11px; align-items: start; }}
  .card-title {{ font-size: 12.2px; font-weight: 600; margin-bottom: 2px; }}
  .card-sub {{ font-size: 9.6px; color: var(--muted-foreground); margin-bottom: 7px; }}
  .note {{ font-size: 9.2px; color: var(--muted-foreground); margin-top: 6px; line-height: 1.32; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 9.3px; margin-top: 5px; }}
  th, td {{ padding: 4px 5px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 8.7px; }}
  .mono {{ font-family: var(--font-mono); white-space: nowrap; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">Opt 3 Engine (256b / 100d)</div>
      <div class="kpi-val" style="color:var(--chart-1)">{e1['copp_256b_cum_speedup']:.1f}× / {e1['regev_100d_speedup']:.2f}×</div>
      <div class="kpi-sub">256b 55d {_fmt_ms(e1['copp_256b_ms'])} · 100d Regev {_fmt_ms(e1['regev_100d_ms'])} · 512b {_fmt_ms(e1['copp_512b_ms'])}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Classical Zero-Coll DFT</div>
      <div class="kpi-val" style="color:var(--warning)">{s2['zero_collision_clean_snr_mean']:.2f}× vs {s2['collision_injected_snr_mean']:.2f}×</div>
      <div class="kpi-sub">Clean SNR {s2['zero_collision_clean_signals']}/{s2['n_seeds']} sig · Collisions trigger ≥{s2['collision_injected_z_min']:.1f}σ</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Hybrid L₀ + Oversampling</div>
      <div class="kpi-val" style="color:var(--success)">+{s2['hybrid_l0_gain_med_bits']:.1f}b / +{e3['oversampling_gain_64b_bits']:.1f}b</div>
      <div class="kpi-sub">48b trivial L₀ σ_den/σ={s2['hybrid_l0_noise_ratio_mean']:.3f} · 64b m=12→32 gains {e3['oversampling_gain_64b_bits']:.1f}b</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">45%-Corrupt RANSAC / Live</div>
      <div class="kpi-val" style="color:var(--chart-3)">{ran_last['ransac_solved']}/{ran_last['n_seeds']} · {e4['total_solved']}/{e4['total_trials']}</div>
      <div class="kpi-sub">Naive {ran_last['naive_solved']}/5 at 45% bad · 256b 88d in {_fmt_ms(r256_live['median_lll_ms'])}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Option 3 Hardware-Speed C99 Engine &amp; Regev Oversampling Noise-Tolerance Scaling</div>
    <div class="card-sub">Left: Batch-U + mpf_get_d_2exp + 80-bit LD speedups vs prior engine (log scale). Right: Raising samples m/d from 1.5× to 4× buys +{e3['oversampling_gain_64b_bits']:.1f} bits extra phase-noise tolerance.</div>
    <div class="grid-2">
      <div>{svg_eng}</div>
      <div>{svg_ov}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Part A — Classical Frequency-Sample Surrogate Audits &amp; Hybrid Syndrome Denoising (Seeds {seed_lo}–{seed_hi}, Zero-Leak)</div>
    <table>
      <thead><tr><th>Audit / Surrogate</th><th>Public Setup</th><th>Theoretical Limit</th><th>Observed Measurement</th><th>Verdict</th></tr></thead>
      <tbody>{part_a_html}</tbody>
    </table>
  </div>

  <div class="card">
    <div class="card-title">Part B — Extended Regev Post-Processing Frontier, Quantization &amp; Corrupted-Shot RANSAC ({e4['total_solved']}/{e4['total_trials']} Verified)</div>
    <table>
      <thead><tr><th>Benchmark / Regime</th><th>Key Structure</th><th>Lattice Dim</th><th>Quant / Noise</th><th>Med LLL</th><th>Solved (Verif)</th></tr></thead>
      <tbody>{"".join(part_b_rows_html)}</tbody>
    </table>
    <div class="note"><strong>Coarse Phase &amp; Decoherence Resilience:</strong> Unconstrained 64b RSA factors with q={q64['q_min_lll_med']} bits/coord ({q64['min_total_bits']} phase bits total); 128b drops from q={q128['q_min_lll_med']}b (LLL) to q={q128['q_min_bkz_med']}b with BKZ-20 ({q128['min_total_bits']}b). With 35%/45% random garbage shots on 64b (d=8, m=36), naive LLL falls to {ran35['naive_solved']}/5 and {ran_last['naive_solved']}/5 while RANSAC m_sub={e3['corrupted_shot_ransac'][0]['m_total'] // 3} recovers {ran35['ransac_solved']}/5 ({ran35['med_trials']} trials, {_fmt_ms(ran35['med_ms'])}) and {ran_last['ransac_solved']}/5 ({ran_last['med_trials']} trials, {_fmt_ms(ran_last['med_ms'])}).</div>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    html = generate_regev_lab_report_html()
    REPORTS_PATH.write_text(html)
    print(f"Wrote {REPORTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
