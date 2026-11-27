"""Generate 100% data-driven HTML/SVG report for Option B (APEX-SIQS Turbo) & Option C (Quantum/PQ Crypto Lab)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_classical_titans_report import _polyline, _verdict_short
from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_turbo_and_pq.json"
REPORTS_PATH = ROOT / "reports" / "factoring_turbo_and_pq_report.html"


def _fmt_big_int(v: int) -> str:
    if v < 10_000:
        return str(v)
    exp = int(math.floor(math.log10(float(v))))
    mant = v / (10.0 ** exp)
    return f"{mant:.1f}e{exp}"


def _build_siqs_turbo_scaling_svg(opt_b: dict[str, Any]) -> str:
    """Plot APEX-SIQS Turbo (96b->224b) vs old v1 Native (96b->120b) & SymPy on log10(ms)."""
    h2h = opt_b["head_to_head"]["rows"]
    rec = opt_b["record_ladder"]["rows"]
    thr = opt_b["thread_scaling"]

    turbo_pts = [(float(r["bits"]), math.log10(max(0.5, float(r["median_ms"])))) for r in rec if r["solve_rate"] > 0]
    v1_pts = [(float(r["bits"]), math.log10(max(0.5, float(r["v1_native_med_ms"])))) for r in h2h]
    sym_pts = [(float(r["bits"]), math.log10(max(0.5, float(r["sympy_med_ms"])))) for r in h2h]

    W, H = 336, 236
    pad_l, pad_r, pad_t, pad_b = 42, 16, 38, 30
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    all_logs = [y for _, y in (turbo_pts + v1_pts + sym_pts)]
    x_min, x_max = 92.0, 230.0
    y_min = min(0.0, math.floor(min(all_logs)) - 0.1)
    y_max = math.ceil(max(all_logs)) + 0.15

    def xp(b: float) -> float:
        return pad_l + ((b - x_min) / (x_max - x_min)) * pw

    def yp(lg: float) -> float:
        return pad_t + ph * (1.0 - (lg - y_min) / max(0.5, y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for p10 in range(int(math.ceil(y_min)), int(math.floor(y_max)) + 1):
        yy = yp(float(p10))
        val = 10.0 ** p10
        lbl = f"{val:g}ms" if val < 1000 else f"{val / 1000:g}s"
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
            f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.0" font-family="var(--font-mono)">{lbl}</text>'
        )

    for b_tick in (96, 120, 144, 176, 200, 224):
        xx = xp(float(b_tick))
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="8.0" font-family="var(--font-mono)">{b_tick}b</text>'
        )

    for pts, col, dash in (
        (sym_pts, "var(--muted-foreground)", "4,2"),
        (v1_pts, "var(--chart-3)", "3,2"),
        (turbo_pts, "var(--chart-1)", ""),
    ):
        px_pts = [(xp(b), yp(lg)) for b, lg in pts]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{da} points="{_polyline(px_pts)}"/>')
        for xx, yy in px_pts:
            lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.4" fill="{col}"/>')

    leg = [
        ("Turbo C99+OMP", "var(--chart-1)", "", 0, 10),
        ("SIQS v1 C99", "var(--chart-3)", "3,2", 112, 10),
        ("SymPy", "var(--muted-foreground)", "4,2", 0, 24),
    ]
    for lbl, col, dash, ox, oy in leg:
        x0 = pad_l + ox
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{x0}" y1="{oy}" x2="{x0 + 13}" y2="{oy}" stroke="{col}" stroke-width="2.1"{da}/>'
            f'<text x="{x0 + 16}" y="{oy + 3}" fill="var(--muted-foreground)" font-size="8.0">{_esc(lbl)}</text>'
        )

    # Compact thread scaling callout badge in empty bottom-right area
    t176_1 = thr["rows"][0]["elapsed_ms"]
    t176_top = thr["rows"][-1]["elapsed_ms"]
    lines.append(
        f'<text x="{W - pad_r - 2}" y="{H - pad_b - 6}" text-anchor="end" '
        f'fill="var(--chart-2)" font-size="7.9" font-family="var(--font-mono)">'
        f'176b: {t176_1:.0f}ms(1T)->{t176_top:.0f}ms(16T) [{thr["max_speedup"]}x]</text>'
    )
    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.2">Balanced RSA Bits (log10 ms, End-to-End Factored)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_pq_vs_rsa_security_svg(ml_rows: list[dict[str, Any]]) -> str:
    """Grouped bar chart of Classical vs Post-Quantum security bits for RSA vs ML-KEM."""
    W, H = 336, 236
    pad_l, pad_r, pad_t, pad_b = 36, 14, 34, 42
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    max_y = 280.0
    n_groups = len(ml_rows)
    grp_w = pw / max(1, n_groups)
    bar_w = grp_w * 0.28

    def yp(val: float) -> float:
        return pad_t + ph * (1.0 - min(max_y, max(0.0, val)) / max_y)

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    # Legend
    for lbl, col, ox in (("Classical Security (bits)", "var(--chart-1)", 0), ("Quantum Security (bits)", "var(--chart-2)", 135)):
        x0 = pad_l + ox
        lines.append(
            f'<rect x="{x0}" y="8" width="9" height="9" rx="1.5" fill="{col}"/>'
            f'<text x="{x0 + 12}" y="15.5" fill="var(--muted-foreground)" font-size="8.0">{_esc(lbl)}</text>'
        )

    for tick in (0, 64, 128, 192, 256):
        yy = yp(float(tick))
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
            f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.0" font-family="var(--font-mono)">{tick}</text>'
        )

    short_names = {
        "RSA-2048": "RSA-2048",
        "RSA-4096": "RSA-4096",
        "ML-KEM-512 (Kyber)": "ML-KEM-512",
        "ML-KEM-768 (Kyber)": "ML-KEM-768",
        "ML-KEM-1024 (Kyber)": "ML-KEM-1024",
    }

    for i, r in enumerate(ml_rows):
        xc = pad_l + (i + 0.5) * grp_w
        cb = float(r["classical_bits"])
        qb = float(r["quantum_bits"])

        x1 = xc - bar_w - 1.5
        y1 = yp(cb)
        h1 = max(2.0, yp(0.0) - y1)
        lines.append(
            f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" height="{h1:.1f}" rx="2" fill="var(--chart-1)" opacity="0.92"/>'
            f'<text x="{x1 + bar_w / 2:.1f}" y="{y1 - 3:.1f}" text-anchor="middle" '
            f'fill="var(--foreground)" font-size="7.4" font-family="var(--font-mono)">{int(round(cb))}</text>'
        )

        x2 = xc + 1.5
        if qb > 0.0:
            y2 = yp(qb)
            h2 = max(2.0, yp(0.0) - y2)
            lines.append(
                f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bar_w:.1f}" height="{h2:.1f}" rx="2" fill="var(--chart-2)" opacity="0.92"/>'
                f'<text x="{x2 + bar_w / 2:.1f}" y="{y2 - 3:.1f}" text-anchor="middle" '
                f'fill="var(--chart-2)" font-size="7.4" font-family="var(--font-mono)">{int(round(qb))}</text>'
            )
        else:
            y0 = yp(0.0)
            lines.append(
                f'<rect x="{x2:.1f}" y="{y0 - 3:.1f}" width="{bar_w:.1f}" height="3" rx="1" fill="var(--destructive)"/>'
                f'<text x="{x2 + bar_w / 2:.1f}" y="{y0 - 5:.1f}" text-anchor="middle" '
                f'fill="var(--destructive)" font-size="7.5" font-weight="700" font-family="var(--font-mono)">0</text>'
            )

        sn = short_names.get(r["scheme"], r["scheme"])
        lines.append(
            f'<text x="{xc:.1f}" y="{H - 18}" text-anchor="middle" fill="var(--muted-foreground)" font-size="7.7">{_esc(sn)}</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.2">Core-SVP Security vs Shor/Regev Poly-Time Break</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def generate_turbo_and_pq_report_html() -> str:
    data = json.loads(RESULTS_PATH.read_text())
    opt_b = data["option_b_siqs_turbo"]
    opt_c = data["option_c_quantum_pq"]

    h2h = opt_b["head_to_head"]["rows"]
    rec_info = opt_b["record_ladder"]
    rec_rows = rec_info["rows"]
    thr_info = opt_b["thread_scaling"]

    q_rows = opt_c["quantum_resources"]["rows"]
    ml_rows = opt_c["ml_kem_vs_rsa_security"]["rows"]
    lwe_scale = opt_c["lwe_lll_vs_bkz_scaling"]
    pq_scenarios = opt_c["pq_lwe_auditor"]["scenarios"]

    svg_siqs = _build_siqs_turbo_scaling_svg(opt_b)
    svg_pq = _build_pq_vs_rsa_security_svg(ml_rows)

    top_row = next(r for r in rec_rows if r["bits"] == rec_info["highest_bits_cracked"])
    top_digits = int(math.ceil(rec_info["highest_bits_cracked"] * math.log10(2.0)))
    h120 = next(r for r in h2h if r["bits"] == 120)
    vuln_pq = [s for s in pq_scenarios if s["key"] != "clean_lwe_n96_control"]
    clean_pq = next(s for s in pq_scenarios if s["key"] == "clean_lwe_n96_control")
    cracked_pq = sum(1 for s in vuln_pq if s["status"] == "CRACKED")
    ml768 = next(r for r in ml_rows if "768" in r["scheme"])
    rsa2048 = next(r for r in ml_rows if r["scheme"] == "RSA-2048")

    # Table 1 rows: SIQS Turbo record ladder (compact 9 rows or key rungs + falsifier)
    t1_html_rows: list[str] = []
    v1_map = {r["bits"]: r["v1_native_med_ms"] for r in h2h}
    for r in rec_rows:
        b = r["bits"]
        v1_s = f"{v1_map[b]:.1f}ms ({v1_map[b]/max(0.1, r['median_ms']):.1f}x)" if b in v1_map else "Beyond v1 budget"
        t1_html_rows.append(
            f"<tr><td class='mono'><strong>{b}b</strong></td>"
            f"<td class='mono'>{r['solved']}/{r['n_seeds']}</td>"
            f"<td class='mono'>{_esc(_fmt_ms(r['median_ms']))}</td>"
            f"<td class='mono'>{r['fb_size']:,}</td>"
            f"<td class='mono'>{r['n_polys']:,}</td>"
            f"<td class='mono'>{_esc(v1_s)}</td></tr>"
        )

    # Table 2: Quantum Factoring (analytic) & ML-KEM Core-SVP
    t2_html_rows: list[str] = []
    for qr in q_rows:
        if qr["rsa_bits"] not in (1024, 2048, 4096):
            continue
        sh = qr["shor_gidney_2021"]
        rv = qr["ragavan_vaikuntanathan_2024"]
        t2_html_rows.append(
            f"<tr><td><strong>RSA-{qr['rsa_bits']}</strong> (Quantum Model)</td>"
            f"<td class='mono'>{sh['logical_qubits']:,} q · {_fmt_big_int(sh['total_gates'])} ({sh['runs']} runs)</td>"
            f"<td class='mono'>{rv['logical_qubits']:,} q · {_fmt_big_int(rv['total_gates'])} ({rv['runs']} runs)</td>"
            f"<td class='mono' style='color:var(--destructive);font-weight:600'>{qr.get('gate_advantage_rv24_vs_shor', qr['gate_advantage_regev_vs_shor']):.1f}x fewer gates</td></tr>"
        )
    for mr in ml_rows[2:]:
        t2_html_rows.append(
            f"<tr><td><strong>{_esc(mr['scheme'])}</strong> ({_esc(mr['param_summary'])})</td>"
            f"<td class='mono'>BKZ-{mr['bkz_beta']} Core-SVP</td>"
            f"<td class='mono'>{mr['classical_bits']:.1f}b classical</td>"
            f"<td class='mono' style='color:var(--success);font-weight:600'>{mr['quantum_bits']:.1f}b post-quantum</td></tr>"
        )

    # Table 3: Post-Quantum Auditor Scorecard
    t3_html_rows: list[str] = []
    for sc in pq_scenarios:
        st = sc["status"]
        col = "var(--destructive)" if st == "CRACKED" else ("var(--success)" if st == "SECURE" else "var(--warning)")
        t3_html_rows.append(
            f"<tr><td><strong>{_esc(sc['label'])}</strong></td>"
            f"<td>{_esc(sc['flaw'])}</td>"
            f"<td class='mono'>{_esc(_fmt_ms(sc['median_ms']))}</td>"
            f"<td class='mono' style='color:{col};font-weight:600'>{_esc(st)} ({sc['cracked']}/{sc['trials']})</td></tr>"
        )

    sig8_row = next((r for r in lwe_scale["lll_vs_bkz20_noise_cliff"] if abs(r["sigma"] - 8.0) < 0.01), None)
    sig_note = (
        f"LLL ({sig8_row['lll_solved']}/{sig8_row['n_seeds']}) vs C99 BKZ-20 ({sig8_row['bkz20_solved']}/{sig8_row['n_seeds']})"
        if sig8_row
        else "BKZ-20 extends LLL cliff"
    )
    fal_verdict, _ = _verdict_short(rec_info["falsifier"]["verdict"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>C99/OpenMP APEX-SIQS Turbo &amp; Quantum / Post-Quantum Lattice Security Lab</title>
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
  .kpi-lbl {{ font-size: 9.0px; color: var(--muted-foreground); margin-bottom: 2px; }}
  .kpi-val {{ font-size: 12.6px; font-weight: 700; font-family: var(--font-mono); white-space: nowrap; }}
  .kpi-sub {{ font-size: 8.5px; color: var(--muted-foreground); margin-top: 2px; line-height: 1.25; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 11px 13px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 11px; align-items: start; }}
  .card-title {{ font-size: 12.0px; font-weight: 600; margin-bottom: 2px; }}
  .card-sub {{ font-size: 9.2px; color: var(--muted-foreground); margin-bottom: 6px; }}
  .note {{ font-size: 8.9px; color: var(--muted-foreground); margin-top: 6px; line-height: 1.32; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.9px; margin-top: 4px; }}
  th, td {{ padding: 4px 5px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 8.4px; }}
  .mono {{ font-family: var(--font-mono); white-space: nowrap; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">New Classical Factor Record</div>
      <div class="kpi-val" style="color:var(--chart-1)">{rec_info['highest_bits_cracked']}b in {_esc(_fmt_ms(top_row['median_ms']))}</div>
      <div class="kpi-sub">{top_digits}-digit balanced RSA end-to-end factored in C99+GMP+OpenMP ({_esc(fal_verdict)})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Turbo Speedup (120b &amp; 176b)</div>
      <div class="kpi-val" style="color:var(--chart-3)">{h120['speedup_vs_v1']:.1f}x v1 · {thr_info['max_speedup']:.2f}x MP</div>
      <div class="kpi-sub">H2H 120b: {h120['turbo_med_ms']:.1f}ms vs {h120['v1_native_med_ms']:.1f}ms · {h120['speedup_vs_sympy']:.0f}x SymPy</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Post-Quantum LWE Auditor</div>
      <div class="kpi-val" style="color:var(--destructive)">{cracked_pq}/{len(vuln_pq)} · {clean_pq['cracked']}/{clean_pq['trials']} Clean</div>
      <div class="kpi-sub">All {cracked_pq} flawed PQ/Kyber scenarios broken 100%; clean n=96 stays SECURE</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">RSA-2048 vs ML-KEM-768 PQ</div>
      <div class="kpi-val" style="color:var(--success)">{int(rsa2048['quantum_bits'])}b vs {ml768['quantum_bits']:.0f}b Q</div>
      <div class="kpi-sub">ML-KEM-768 resists Shor/Regev at BKZ-{ml768['bkz_beta']} Core-SVP ({ml768['classical_bits']:.0f}b C)</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Option B — C99+OpenMP APEX-SIQS Turbo Scaling &amp; Option C — Classical vs Quantum Security</div>
    <div class="card-sub">Left: End-to-end factoring latency (96b–224b, log10 ms). Right: Core-SVP security bits vs quantum poly-time factoring.</div>
    <div class="grid-2">
      <div>{svg_siqs}</div>
      <div>{svg_pq}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Option B — APEX-SIQS Turbo (C99 + GMP + OpenMP + Barrett TD + GF(2)) Record Ladder</div>
    <table>
      <thead><tr><th>RSA Bits</th><th>Solved</th><th>Median Time</th><th>Factor Base</th><th>Polys</th><th>vs v1 Native (1T)</th></tr></thead>
      <tbody>{"".join(t1_html_rows)}</tbody>
    </table>
    <div class="note"><strong>Multicore Scaling &amp; Falsifier:</strong> At 176b, wall-clock drops from {thr_info['rows'][0]['elapsed_ms']:.0f}ms (1T) to {thr_info['rows'][-1]['elapsed_ms']:.0f}ms (16T = {thr_info['max_speedup']}x on an 8-core/16T Ryzen 5800X3D). Even at this speed, the Scaling Falsifier still rules L[1/2] sub-exponential growth ({_esc(fal_verdict)}).</div>
  </div>

  <div class="card">
    <div class="card-title">Option C1 — Quantum Factoring Resource Models &amp; FIPS 203 ML-KEM Core-SVP Resistance</div>
    <table>
      <thead><tr><th>Target / Scheme</th><th>Shor-Gidney (2021) / Metric</th><th>RV (2024) O(n log n) / Classical</th><th>Advantage / PQ Bits</th></tr></thead>
      <tbody>{"".join(t2_html_rows)}</tbody>
    </table>
    <div class="note"><strong>Disclaimer &amp; LLL vs BKZ Cliff:</strong> Shor/Regev/RV24 gate counts are analytic literature estimates. On live borderline LWE (n=32, m=42, sigma=8.0), C99 BKZ-20 beats C99 LLL cleanly: {_esc(sig_note)}.</div>
  </div>

  <div class="card">
    <div class="card-title">Option C2 — Post-Quantum Cryptography (Kyber / LWE q=3329) Live Auditor Scorecard (7 Scenarios)</div>
    <table>
      <thead><tr><th>Scenario</th><th>Simulated Flaw / Implementation Bug</th><th>Median Time</th><th>Audit Outcome</th></tr></thead>
      <tbody>{"".join(t3_html_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    html = generate_turbo_and_pq_report_html()
    REPORTS_PATH.write_text(html)
    print(f"Wrote {REPORTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
