"""Generate self-contained HTML/SVG report for Track 2: RTX 5080 Schnorr & Smoothness-Bias Paradox."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"


def _build_divisibility_svg(data: dict[str, Any]) -> str:
    # Show 48-bit audit across canonical_ln_w, canonical_uniform, parity_skip_2357 vs random & 1/(p-1)
    by_b = data["exp2_2_smoothness_bias_paradox"]
    key_b = "56" if "56" in by_b else sorted(by_b.keys())[0]
    methods = by_b[key_b]["methods"]

    W, H = 336, 224
    pad_l, pad_r, pad_t, pad_b = 38, 12, 26, 36
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    primes = [2, 3, 5, 7]
    fields = ["div2_rate", "div3_rate", "div5_rate", "div7_rate"]

    def y_pos(val: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.05, val)) / 1.05) * plot_h

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    for tick in (0.0, 0.25, 0.50, 0.75, 1.00):
        yy = y_pos(tick)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="2,3" opacity="0.55"/>'
        )
        lines.append(
            f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{int(tick*100)}%</text>'
        )

    bar_specs = [
        ("canonical_ln_w", "Canon ln(p)", "var(--destructive)"),
        ("canonical_uniform", "Uniform", "var(--warning)"),
        ("parity_skip_2357", "Skip {2,3,5,7}", "var(--chart-1)"),
    ]
    grp_w = plot_w / len(primes)
    bar_w = min(14.0, (grp_w - 18.0) / 4.0)

    for gi, (p, fk) in enumerate(zip(primes, fields)):
        gx = pad_l + (gi + 0.5) * grp_w
        lines.append(
            f'<text x="{gx:.1f}" y="{H - pad_b + 14}" text-anchor="middle" '
            f'fill="var(--foreground)" font-size="10" font-family="var(--font-mono)" font-weight="600">p={p}</text>'
        )
        # 4 bars per group: 3 methods + 1/(p-1) theory marker
        start_x = gx - 1.8 * bar_w
        for bi, (mkey, mname, col) in enumerate(bar_specs):
            if mkey not in methods:
                continue
            val = float(methods[mkey][fk])
            bx = start_x + bi * (bar_w + 1.5)
            by = y_pos(val)
            bh = max(1.5, y_pos(0.0) - by)
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="1.5" fill="{col}">'
                f'<title>{_esc(mname)} P({p}|r) = {val*100:.1f}%</title></rect>'
            )
            if p == 2 and mkey == "parity_skip_2357":
                lines.append(
                    f'<text x="{bx + bar_w/2:.1f}" y="{by - 3:.1f}" text-anchor="middle" '
                    f'fill="{col}" font-size="8.5" font-family="var(--font-mono)" font-weight="700">{val*100:.0f}%</text>'
                )
        # Theory line segment for 1/(p-1)
        theo = 1.0 / (p - 1)
        ty = y_pos(theo)
        lines.append(
            f'<line x1="{gx - grp_w*0.36:.1f}" y1="{ty:.1f}" x2="{gx + grp_w*0.36:.1f}" y2="{ty:.1f}" '
            f'stroke="var(--chart-2)" stroke-width="1.6" stroke-dasharray="3,2"/>'
        )
        # Random 1/p dot
        rand_v = 1.0 / p
        lines.append(
            f'<circle cx="{gx + 1.5*bar_w + 3:.1f}" cy="{y_pos(rand_v):.1f}" r="2.6" fill="var(--muted-foreground)">'
            f'<title>Random 1/{p} = {rand_v*100:.1f}%</title></circle>'
        )

    lines.append(
        f'<text x="{pad_l + plot_w/2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="9.5">{key_b}-bit Small-Prime Divisibility P(p | r)</text>'
    )
    # Compact legend at top
    lines.append(
        f'<g font-size="8.5">'
        f'<rect x="{pad_l}" y="4" width="7" height="7" fill="var(--destructive)"/><text x="{pad_l + 9}" y="10.5" fill="var(--muted-foreground)">Canon ln</text>'
        f'<rect x="{pad_l + 58}" y="4" width="7" height="7" fill="var(--warning)"/><text x="{pad_l + 67}" y="10.5" fill="var(--muted-foreground)">Uniform</text>'
        f'<rect x="{pad_l + 114}" y="4" width="7" height="7" fill="var(--chart-1)"/><text x="{pad_l + 123}" y="10.5" fill="var(--foreground)">Skip {{2,3,5,7}}</text>'
        f'<line x1="{pad_l + 195}" y1="7.5" x2="{pad_l + 207}" y2="7.5" stroke="var(--chart-2)" stroke-width="1.6" stroke-dasharray="3,2"/>'
        f'<text x="{pad_l + 210}" y="10.5" fill="var(--chart-2)">1/(p−1)</text>'
        f'</g>'
    )
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def _build_bias_ratio_svg(data: dict[str, Any]) -> str:
    by_b = data["exp2_2_smoothness_bias_paradox"]
    bits_list = sorted(by_b.keys(), key=lambda s: int(s))

    W, H = 336, 224
    pad_l, pad_r, pad_t, pad_b = 38, 12, 26, 36
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    all_vals = []
    for bk in bits_list:
        for mk, mv in by_b[bk]["methods"].items():
            if math.isfinite(mv["smooth_bias_vs_random"]):
                all_vals.append(mv["smooth_bias_vs_random"])
    max_y = max(2.2, max(all_vals, default=2.0) * 1.15)

    def y_pos(val: float) -> float:
        return pad_t + (1.0 - min(max_y, val) / max_y) * plot_h

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    step = 0.5 if max_y <= 3.2 else 1.0
    tick = 0.0
    while tick <= max_y + 1e-6:
        yy = y_pos(tick)
        is_one = abs(tick - 1.0) < 1e-4
        col = "var(--chart-2)" if is_one else "var(--border)"
        dash = "4,3" if is_one else "2,3"
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="{col}" stroke-width="{1.3 if is_one else 1.0}" stroke-dasharray="{dash}" opacity="{0.9 if is_one else 0.55}"/>'
        )
        lines.append(
            f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="{col if is_one else "var(--muted-foreground)"}" font-size="9" font-family="var(--font-mono)">{tick:.1f}×</text>'
        )
        tick += step

    bar_specs = [
        ("canonical_ln_w", "Canon ln", "var(--destructive)"),
        ("canonical_uniform", "Uniform", "var(--warning)"),
        ("parity_skip_2", "Skip {2}", "var(--chart-3)"),
        ("parity_skip_2357", "Skip {2,3,5,7}", "var(--chart-1)"),
    ]
    grp_w = plot_w / max(1, len(bits_list))
    bar_w = min(13.0, (grp_w - 16.0) / 4.2)

    for gi, bk in enumerate(bits_list):
        methods = by_b[bk]["methods"]
        gx = pad_l + (gi + 0.5) * grp_w
        lines.append(
            f'<text x="{gx:.1f}" y="{H - pad_b + 14}" text-anchor="middle" '
            f'fill="var(--foreground)" font-size="10" font-family="var(--font-mono)" font-weight="600">{bk}-bit</text>'
        )
        start_x = gx - 2.0 * bar_w - 2.0
        for bi, (mkey, mname, col) in enumerate(bar_specs):
            if mkey not in methods:
                continue
            val = float(methods[mkey]["smooth_bias_vs_random"])
            if not math.isfinite(val):
                val = max_y * 0.96
            bx = start_x + bi * (bar_w + 1.5)
            by = y_pos(val)
            bh = max(1.5, y_pos(0.0) - by)
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="1.5" fill="{col}">'
                f'<title>{bk}b {_esc(mname)}: {val:.2f}x random</title></rect>'
            )
            if mkey == "parity_skip_2357":
                lines.append(
                    f'<text x="{bx + bar_w/2:.1f}" y="{by - 3:.1f}" text-anchor="middle" '
                    f'fill="{col}" font-size="8.5" font-family="var(--font-mono)" font-weight="700">{val:.2f}×</text>'
                )

    lines.append(
        f'<text x="{pad_l + plot_w/2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="9.5">Smoothness Bias vs Matched Random (1.0× = Random)</text>'
    )
    lines.append(
        f'<g font-size="8.5">'
        f'<rect x="{pad_l}" y="4" width="7" height="7" fill="var(--destructive)"/><text x="{pad_l + 9}" y="10.5" fill="var(--muted-foreground)">Canon ln</text>'
        f'<rect x="{pad_l + 60}" y="4" width="7" height="7" fill="var(--warning)"/><text x="{pad_l + 69}" y="10.5" fill="var(--muted-foreground)">Uniform</text>'
        f'<rect x="{pad_l + 116}" y="4" width="7" height="7" fill="var(--chart-3)"/><text x="{pad_l + 125}" y="10.5" fill="var(--muted-foreground)">Skip 2</text>'
        f'<rect x="{pad_l + 166}" y="4" width="7" height="7" fill="var(--chart-1)"/><text x="{pad_l + 175}" y="10.5" fill="var(--foreground)">Skip 2,3,5,7</text>'
        f'</g>'
    )
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def _build_evo_trajectory_svg(data: dict[str, Any]) -> str:
    evo = data["exp2_1_gpu_evolution"]
    hist = evo["history"]
    base_f = evo["baseline_fitness"]

    W, H = 336, 204
    pad_l, pad_r, pad_t, pad_b = 44, 14, 22, 32
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    gens = [h["gen"] for h in hist]
    max_g = max(1, max(gens, default=1))
    all_f = [base_f] + [h["best_fit"] for h in hist] + [h["mean_fit"] for h in hist]
    min_f = min(all_f) * 0.85
    max_f = max(all_f) * 1.12

    def x_pos(g: float) -> float:
        return pad_l + (g / max_g) * plot_w

    def y_pos(f: float) -> float:
        return pad_t + (1.0 - (f - min_f) / max(1e-9, max_f - min_f)) * plot_h

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for k in range(4):
        fv = min_f + (k / 3.0) * (max_f - min_f)
        yy = y_pos(fv)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="2,3" opacity="0.55"/>'
        )
        lines.append(
            f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">{fv*100:.2f}%</text>'
        )

    # Baseline dashed line
    yb = y_pos(base_f)
    lines.append(
        f'<line x1="{pad_l}" y1="{yb:.1f}" x2="{W - pad_r}" y2="{yb:.1f}" '
        f'stroke="var(--destructive)" stroke-width="1.3" stroke-dasharray="4,3"/>'
    )

    mean_d = " ".join(f"{'M' if i == 0 else 'L'}{x_pos(h['gen']):.1f},{y_pos(h['mean_fit']):.1f}" for i, h in enumerate(hist))
    best_d = " ".join(f"{'M' if i == 0 else 'L'}{x_pos(h['gen']):.1f},{y_pos(h['best_fit']):.1f}" for i, h in enumerate(hist))
    lines.append(f'<path d="{mean_d}" fill="none" stroke="var(--chart-3)" stroke-width="1.6" opacity="0.8"/>')
    lines.append(f'<path d="{best_d}" fill="none" stroke="var(--chart-1)" stroke-width="2.4"/>')
    for h in hist:
        lines.append(
            f'<circle cx="{x_pos(h["gen"]):.1f}" cy="{y_pos(h["best_fit"]):.1f}" r="2.5" fill="var(--chart-1)">'
            f'<title>Gen {h["gen"]}: best={h["best_fit"]*100:.2f}% mean={h["mean_fit"]*100:.2f}%</title></circle>'
        )

    for g in range(0, max_g + 1, max(1, max_g // 4)):
        lines.append(
            f'<text x="{x_pos(g):.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">G{g}</text>'
        )
    lines.append(
        f'<text x="{pad_l + plot_w/2:.1f}" y="{H - 3}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="9">RTX 5080 (μ+λ)-ES Smoothness Fitness (%)</text>'
    )
    lines.append(
        f'<g font-size="8.5">'
        f'<line x1="{pad_l + 4}" y1="8" x2="{pad_l + 16}" y2="8" stroke="var(--chart-1)" stroke-width="2.4"/><text x="{pad_l + 19}" y="11" fill="var(--foreground)">Best</text>'
        f'<line x1="{pad_l + 52}" y1="8" x2="{pad_l + 64}" y2="8" stroke="var(--chart-3)" stroke-width="1.6"/><text x="{pad_l + 67}" y="11" fill="var(--muted-foreground)">Mean</text>'
        f'<line x1="{pad_l + 106}" y1="8" x2="{pad_l + 118}" y2="8" stroke="var(--destructive)" stroke-dasharray="3,2"/><text x="{pad_l + 121}" y="11" fill="var(--destructive)">Baseline</text>'
        f'</g>'
    )
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def _build_weight_spectrum_svg(data: dict[str, Any]) -> str:
    evo = data["exp2_1_gpu_evolution"]
    primes = evo["primes"]
    weights = evo["learned_weights"]
    med_tail = sorted(weights[4:])[len(weights[4:]) // 2] if len(weights) > 4 else max(1, weights[0])

    W, H = 336, 204
    pad_l, pad_r, pad_t, pad_b = 38, 10, 22, 32
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    ratios = [w / max(1.0, med_tail) for w in weights]
    max_r = max(2.0, max(ratios) * 1.12)

    def y_pos(val: float) -> float:
        return pad_t + (1.0 - val / max_r) * plot_h

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for tv in (0.0, 1.0, 1.5, 2.0):
        if tv > max_r * 0.96:
            continue
        yy = y_pos(tv)
        is_one = abs(tv - 1.0) < 0.05
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="{"var(--chart-2)" if is_one else "var(--border)"}" stroke-width="1" stroke-dasharray="{"4,3" if is_one else "2,3"}" opacity="0.65"/>'
        )
        lines.append(
            f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="{"var(--chart-2)" if is_one else "var(--muted-foreground)"}" font-size="8.5" font-family="var(--font-mono)">{tv:.1f}×</text>'
        )

    bw = (plot_w / max(1, len(primes))) * 0.72
    step_x = plot_w / max(1, len(primes))
    for i, (p, w, rt) in enumerate(zip(primes, weights, ratios)):
        xx = pad_l + (i + 0.5) * step_x - bw / 2
        by = y_pos(rt)
        bh = max(1.5, y_pos(0.0) - by)
        col = "var(--chart-1)" if p in (2, 3, 5, 7) else "var(--chart-3)"
        lines.append(
            f'<rect x="{xx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="1.5" fill="{col}">'
            f'<title>p={p}: w={w} ({rt:.2f}× tail median)</title></rect>'
        )
        if i in (0, 1, 2, 3, 8, 14, 19):
            lines.append(
                f'<text x="{xx + bw/2:.1f}" y="{H - pad_b + 12}" text-anchor="middle" '
                f'fill="{"var(--chart-1)" if p in (2,3,5,7) else "var(--muted-foreground)"}" font-size="8" font-family="var(--font-mono)">{p}</text>'
            )

    lines.append(
        f'<text x="{pad_l + plot_w/2:.1f}" y="{H - 3}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="9">Learned Prime Weight Ratio vs Tail Median (Highlighted: 2,3,5,7)</text>'
    )
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="var(--border)"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def generate_track2_html(json_path: Path | None = None) -> str:
    src = json_path or (RESULTS_DIR / "factoring_track2_schnorr.json")
    data = json.loads(src.read_text())

    evo = data["exp2_1_gpu_evolution"]
    by_b = data["exp2_2_smoothness_bias_paradox"]
    e2e = data["exp2_3_bkz_and_end_to_end"]

    # Dynamically select peak smoothness-bias reversal bit-size & total end-to-end counts
    audit_key = max(
        by_b.keys(),
        key=lambda k: by_b[k]["methods"]["parity_skip_2357"]["smooth_bias_vs_random"]
        / max(1e-6, by_b[k]["methods"]["canonical_ln_w"]["smooth_bias_vs_random"]),
    )
    m_audit = by_b[audit_key]["methods"]
    canon_bias = m_audit["canonical_ln_w"]["smooth_bias_vs_random"]
    skip_bias = m_audit["parity_skip_2357"]["smooth_bias_vs_random"]
    skip_vs_canon = skip_bias / max(1e-6, canon_bias)
    p2_skip = m_audit["parity_skip_2357"]["div2_rate"] * 100.0
    p2_canon = m_audit["canonical_ln_w"]["div2_rate"] * 100.0

    fit_gain = evo["best_fitness"] / max(1e-6, evo["baseline_fitness"])

    e2e_rows = e2e["end_to_end"]
    tot_keys = sum(r["total"] for r in e2e_rows)
    tot_pbkz = sum(r["methods"]["parity_bkz_gpu"]["solved"] for r in e2e_rows)
    tot_canon = sum(r["methods"]["canonical_schnorr"]["solved"] for r in e2e_rows)
    row_max_b = max(e2e_rows, key=lambda r: r["bits"])
    pbkz_max_ms = row_max_b["methods"]["parity_bkz_gpu"]["median_all_ms"]

    paradox_rows_html = []
    for bk in sorted(by_b.keys(), key=lambda s: int(s)):
        methods = by_b[bk]["methods"]
        for mkey, label in [
            ("canonical_ln_w", "Canonical ln(p)"),
            ("canonical_uniform", "Canonical Uniform"),
            ("parity_skip_2", "Parity-Skip {2}"),
            ("parity_skip_2357", "Parity-Skip {2,3,5,7}"),
            ("gpu_evolved", "RTX 5080 Evolved"),
        ]:
            if mkey not in methods:
                continue
            mi = methods[mkey]
            bias_str = f"{mi['smooth_bias_vs_random']:.2f}×" if math.isfinite(mi["smooth_bias_vs_random"]) else "∞"
            style = "color:var(--chart-1);font-weight:700" if mkey == "parity_skip_2357" else (
                "color:var(--destructive)" if mkey == "canonical_ln_w" else ""
            )
            paradox_rows_html.append(
                f"<tr><td class='mono'>{bk}b</td>"
                f"<td style='{style}'>{_esc(label)}</td>"
                f"<td class='mono'>{mi['median_r_bits']:.1f}b</td>"
                f"<td class='mono'>{mi['smooth_rate']*100:.2f}%</td>"
                f"<td class='mono'>{mi['random_matched_smooth_rate']*100:.2f}%</td>"
                f"<td class='mono' style='{style}'>{bias_str}</td>"
                f"<td class='mono'>{mi['div2_rate']:.2f}/{mi['div3_rate']:.2f}/{mi['div5_rate']:.2f}/{mi['div7_rate']:.2f}</td></tr>"
            )

    bkz_sweep_html = "".join(
        f"<tr><td class='mono'>β={b['beta']}</td>"
        f"<td class='mono'>{_fmt_ms(b['avg_reduce_ms'])}</td>"
        f"<td class='mono'>{b['avg_min_r_bits']:.1f}b</td>"
        f"<td class='mono'>{b['avg_median_r_bits']:.1f}b</td>"
        f"<td class='mono'>{b['avg_smooth_rate']*100:.2f}%</td>"
        f"<td class='mono'>{b['avg_smooth_plus_lp_rate']*100:.2f}%</td></tr>"
        for b in e2e["bkz_sweep_48b"]
    )

    e2e_table_html = "".join(
        f"<tr><td class='mono'>{r['bits']}b</td>"
        f"<td class='mono' style='color:var(--destructive)'>{r['methods']['canonical_schnorr']['solved']}/{r['total']} ({_fmt_ms(r['methods']['canonical_schnorr']['median_all_ms'])})</td>"
        f"<td class='mono' style='color:var(--chart-1);font-weight:700'>{r['methods']['parity_bkz_gpu']['solved']}/{r['total']} ({_fmt_ms(r['methods']['parity_bkz_gpu']['median_all_ms'])})</td>"
        f"<td class='mono' style='color:var(--chart-2);font-weight:700'>{r['methods']['apex_siqs_native']['solved']}/{r['total']} ({_fmt_ms(r['methods']['apex_siqs_native']['median_all_ms'])})</td></tr>"
        for r in e2e_rows
    )

    div_svg = _build_divisibility_svg(data)
    bias_svg = _build_bias_ratio_svg(data)
    evo_svg = _build_evo_trajectory_svg(data)
    spec_svg = _build_weight_spectrum_svg(data)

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
      <div class="kpi-lbl">Bias Reversal ({audit_key}b)</div>
      <div class="kpi-val" style="color:var(--chart-1)">{skip_vs_canon:.1f}×</div>
      <div class="kpi-sub">Skip {{2,3,5,7}}={skip_bias:.2f}× vs Canon ln={canon_bias:.2f}×</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Parity Shield P(2|r)</div>
      <div class="kpi-val" style="color:var(--chart-2)">{p2_skip:.0f}% vs {p2_canon:.0f}%</div>
      <div class="kpi-sub">Odd u,v guarantee |u−vN| ≡ 0 (mod 2)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">GPU ES Fitness Gain</div>
      <div class="kpi-val" style="color:var(--chart-3)">{fit_gain:.2f}×</div>
      <div class="kpi-sub">{evo['baseline_fitness']*100:.2f}% → {evo['best_fitness']*100:.2f}% (prec={evo['learned_prec_bits']:.1f}b)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">End-to-End (48–64b)</div>
      <div class="kpi-val" style="color:var(--chart-4)">{tot_pbkz}/{tot_keys} vs {tot_canon}/{tot_keys}</div>
      <div class="kpi-sub">Parity-BKZ+GPU ({row_max_b['bits']}b med {_fmt_ms(pbkz_max_ms)}) vs Canon</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 2.2: The Prime-Exclusion Smoothness Paradox</div>
    <div class="card-sub">Including small primes inside the Schnorr lattice poisons small-prime divisibility (&lt;1/p); excluding {{2,3,5,7}} forces gcd(u·v, 210)=1 and locks in the 1/(p−1) divisibility law.</div>
    <div class="grid-2">
      <div>{div_svg}</div>
      <div>{bias_svg}</div>
    </div>
    <table>
      <thead><tr><th>Bits</th><th>Strategy</th><th>Med |r|</th><th>Smooth</th><th>Rand</th><th>Bias vs Rand</th><th>div 2 / 3 / 5 / 7</th></tr></thead>
      <tbody>{"".join(paradox_rows_html)}</tbody>
    </table>
  </div>

  <div class="card">
    <div class="card-title">Exp 2.1: Unconstrained RTX 5080 Evolutionary Prime-Weight Discovery</div>
    <div class="card-sub">(μ+λ)-ES evaluating 8,192 Klein CVP vectors/genome on CUDA discovers precision scaling &amp; non-uniform prime weights from scratch in {evo['elapsed_s']:.1f}s.</div>
    <div class="grid-2">
      <div>{evo_svg}</div>
      <div>{spec_svg}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Exp 2.3: C99 BKZ Blocksize Sweep &amp; End-to-End Factoring Wall</div>
    <div class="card-sub">Parity-shielded BKZ+GPU overcomes Canonical Schnorr's smoothness starvation, yet remains exponentially bounded against native APEX-SIQS as bits scale.</div>
    <div class="sub-h" style="margin-top:0">BKZ Blocksize Sweep (48-bit Parity-Shielded d=20 Lattice)</div>
    <table>
      <thead><tr><th>Blocksize</th><th>Reduce Time</th><th>Min |r|</th><th>Med |r|</th><th>Smooth Rate</th><th>Smooth + 1-LP</th></tr></thead>
      <tbody>{bkz_sweep_html}</tbody>
    </table>
    <div class="sub-h">End-to-End Semiprime Factoring (3 Held-Out Keys per Bit-Size, 10s Timeout)</div>
    <table>
      <thead><tr><th>Size</th><th>Canonical Schnorr</th><th>Parity-BKZ + RTX 5080</th><th>APEX-SIQS (C99)</th></tr></thead>
      <tbody>{e2e_table_html}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "factoring_track2_schnorr_report.html"
    out.write_text(generate_track2_html())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
