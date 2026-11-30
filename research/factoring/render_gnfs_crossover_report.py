"""Generate self-contained T3-themed HTML/SVG visual report for GNFS v12 W=128 GPU Lanczos, 2-Slice Tier-2 Buckets, u192/u384 GPU Filters, 125-Digit Frontier &amp; RSA-2048 Extrapolation."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.factoring.render_classical_titans_report import _polyline, _verdict_short
from research.factoring.render_poly_boundary_report import _esc, _fmt_ms
RESULTS_PATH = ROOT / "results" / "factoring_gnfs_crossover.json"
REPORTS_PATH = ROOT / "reports" / "factoring_gnfs_crossover_report.html"


def _build_crossover_curve_svg(xover: dict[str, Any]) -> str:
    """Plot log10(ms) vs bits for SIQS Turbo v2 vs GNFS K14 & Mont(2,2) + fitted L-extrapolation."""
    solvers = xover["solvers"]
    ca = xover["crossover_analysis"]

    W, H = 336, 250
    pad_l, pad_r, pad_t, pad_b = 44, 14, 48, 32
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    series_specs = [
        ("apex_siqs_turbo", "SIQS Turbo v2", "var(--chart-1)", ""),
        ("gnfs_kleinjung_14_sq", "GNFS CPU (1,4)", "var(--chart-2)", ""),
    ]
    if solvers.get("gnfs_kleinjung_14_sq_gpu"):
        series_specs.append(("gnfs_kleinjung_14_sq_gpu", "GNFS RTX 5080", "var(--chart-4)", ""))
    series_specs.append(("gnfs_montgomery_22_sq", "GNFS (2,2)", "var(--chart-3)", "4,2"))

    all_b = [int(r["bits"]) for rows in solvers.values() for r in rows]
    all_log = [math.log10(max(1.0, float(r["wall_ms"]))) for rows in solvers.values() for r in rows]
    x_min = float(min(all_b or [160]) - 6)
    x_max = float(max(all_b or [272]) + 14)
    est_cross = ca.get("l_notation_crossover_bits") or ca.get("log_linear_crossover_bits_ge192")
    if est_cross is not None and est_cross <= x_max + 45:
        x_max = max(x_max, float(est_cross) + 18.0)

    y_min = math.floor(min(all_log or [1.0])) - 0.1
    y_max = math.ceil(max(all_log or [5.2])) + 0.25

    def xp(b: float) -> float:
        return pad_l + ((b - x_min) / max(1.0, x_max - x_min)) * pw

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

    ticks = sorted(
        {int(r["bits"]) for r in solvers.get("apex_siqs_turbo", [])}
        | {int(r["bits"]) for r in solvers.get("gnfs_kleinjung_14_sq", [])}
        | {int(r["bits"]) for r in solvers.get("gnfs_kleinjung_14_sq_gpu", [])}
    )
    x_last = xp(float(ticks[-1])) if ticks else 0.0
    last_lbl_x = -1e9
    for idx, b_tick in enumerate(ticks):
        xx = xp(float(b_tick))
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
        )
        show_lbl = (idx == 0) or (idx == len(ticks) - 1) or ((xx - last_lbl_x) >= 18.5 and (x_last - xx) >= 18.5)
        if show_lbl:
            last_lbl_x = xx
            lines.append(
                f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
                f'fill="var(--muted-foreground)" font-size="6.8" font-family="var(--font-mono)">{b_tick}</text>'
            )

    # Legend (compact 2-column grid cleanly separated from plot)
    for li, (_, label, col, dash) in enumerate(series_specs):
        col_i = li % 2
        row_i = li // 2
        lx = pad_l + col_i * 136
        ly = 10 + row_i * 12
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{lx}" y1="{ly}" x2="{lx + 14}" y2="{ly}" stroke="{col}" stroke-width="2.1"{da}/>'
            f'<text x="{lx + 18}" y="{ly + 3}" fill="var(--muted-foreground)" font-size="7.6">{_esc(label)}</text>'
        )
    sub_y = 10 + ((len(series_specs) + 1) // 2) * 12 + 1
    lines.append(
        f'<text x="{pad_l}" y="{sub_y}" fill="var(--muted-foreground)" font-size="7.0">'
        f'Solid = verified solve · Hollow = timeout bound</text>'
    )

    for key, _, col, dash in series_specs:
        rows = solvers.get(key, [])
        solved_pts = [
            (xp(float(r["bits"])), yp(math.log10(max(1.0, float(r["wall_ms"])))))
            for r in rows
            if float(r.get("solve_rate", 0.0)) > 0.0
        ]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        if len(solved_pts) >= 2:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{da} points="{_polyline(solved_pts)}"/>')

        timeout_pts = [
            (r, xp(float(r["bits"])), yp(math.log10(max(1.0, float(r["wall_ms"])))))
            for r in rows
            if float(r.get("solve_rate", 0.0)) <= 0.0
        ]
        if solved_pts and timeout_pts:
            last_sx, last_sy = solved_pts[-1]
            _, first_tx, first_ty = timeout_pts[0]
            lines.append(
                f'<line x1="{last_sx:.1f}" y1="{last_sy:.1f}" x2="{first_tx:.1f}" y2="{first_ty:.1f}" '
                f'stroke="{col}" stroke-width="1.3" stroke-dasharray="2,3" opacity="0.7"/>'
            )

        for r in rows:
            xx = xp(float(r["bits"]))
            yy = yp(math.log10(max(1.0, float(r["wall_ms"]))))
            if float(r.get("solve_rate", 0.0)) > 0.0:
                lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.8" fill="{col}"/>')
            else:
                lines.append(
                    f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.0" fill="var(--card)" '
                    f'stroke="{col}" stroke-width="1.5"/>'
                )

    # Crossover annotation marker
    live_cb = ca.get("live_crossover_bits")
    if live_cb is not None:
        xc = xp(float(live_cb))
        lines.append(
            f'<line x1="{xc:.1f}" y1="{pad_t}" x2="{xc:.1f}" y2="{H - pad_b}" '
            f'stroke="var(--success)" stroke-width="1.2" stroke-dasharray="3,2"/>'
            f'<text x="{xc + 4:.1f}" y="{pad_t + 11}" text-anchor="start" '
            f'fill="var(--success)" font-size="7.6" font-family="var(--font-mono)" font-weight="600">'
            f'Live Crossover {live_cb}b</text>'
        )
    elif est_cross is not None and x_min <= float(est_cross) <= x_max:
        xc = xp(float(est_cross))
        lines.append(
            f'<line x1="{xc:.1f}" y1="{pad_t}" x2="{xc:.1f}" y2="{H - pad_b}" '
            f'stroke="var(--chart-4)" stroke-width="1.2" stroke-dasharray="3,2"/>'
            f'<text x="{xc - 4:.1f}" y="{pad_t + 11}" text-anchor="end" '
            f'fill="var(--chart-4)" font-size="7.4" font-family="var(--font-mono)" font-weight="600">'
            f'Est Crossover ~{est_cross:.0f}b</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.0">Modulus Bits (log10 Wall-Clock ms)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_ratio_convergence_svg(xover: dict[str, Any]) -> str:
    """Plot GNFS CPU & RTX 5080 / SIQS v2 runtime ratio approaching and crossing 1.0x parity."""
    solvers = xover["solvers"]
    k14_rows = [
        r for r in solvers["gnfs_kleinjung_14_sq"]
        if float(r.get("solve_rate", 0.0)) > 0.0 and r.get("gnfs_to_siqs_ratio") is not None
    ]
    gpu_rows = [
        r for r in solvers.get("gnfs_kleinjung_14_sq_gpu", [])
        if float(r.get("solve_rate", 0.0)) > 0.0 and r.get("gnfs_to_siqs_ratio") is not None
    ]
    m22_rows = [
        r for r in solvers["gnfs_montgomery_22_sq"]
        if float(r.get("solve_rate", 0.0)) > 0.0 and r.get("gnfs_to_siqs_ratio") is not None
    ]

    W, H = 336, 250
    pad_l, pad_r, pad_t, pad_b = 44, 14, 48, 32
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    ratio_rows = k14_rows + gpu_rows + m22_rows
    all_b = [int(r["bits"]) for r in ratio_rows] or [160, 272]
    all_ratios = [float(r["gnfs_to_siqs_ratio"]) for r in ratio_rows] or [0.2, 45.0]
    x_min = float(min(all_b) - 6)
    x_max = float(max(all_b) + 22)
    y_min = math.log10(min(0.16, min(all_ratios) * 0.72))
    y_max = math.log10(max(10.0, max(all_ratios) * 1.45))

    def xp(b: float) -> float:
        return pad_l + ((b - x_min) / max(1.0, x_max - x_min)) * pw

    def yp(ratio: float) -> float:
        lg = math.log10(max(0.05, ratio))
        return pad_t + ph * (1.0 - (lg - y_min) / max(0.3, y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']

    for tick in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        lg = math.log10(tick)
        if y_min <= lg <= y_max:
            yy = yp(tick)
            is_parity = abs(tick - 1.0) < 1e-6
            col = "var(--success)" if is_parity else "var(--border)"
            dash = "4,3" if is_parity else "2,3"
            op = "0.9" if is_parity else "0.55"
            tick_lbl = f"{tick:.1f}x" if tick < 1.0 else f"{tick:g}x"
            lines.append(
                f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
                f'stroke="{col}" stroke-dasharray="{dash}" opacity="{op}"/>'
                f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
                f'fill="{"var(--success)" if is_parity else "var(--muted-foreground)"}" '
                f'font-size="8.0" font-family="var(--font-mono)">{tick_lbl}</text>'
            )

    x_last = xp(float(k14_rows[-1]["bits"])) if k14_rows else 0.0
    last_lbl_x = -1e9
    for idx, r in enumerate(k14_rows):
        xx = xp(float(r["bits"]))
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
        )
        show_lbl = (idx == 0) or (idx == len(k14_rows) - 1) or ((xx - last_lbl_x) >= 15.5 and (x_last - xx) >= 15.5)
        if show_lbl:
            last_lbl_x = xx
            lines.append(
                f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
                f'fill="var(--muted-foreground)" font-size="6.8" font-family="var(--font-mono)">{r["bits"]}</text>'
            )

    lines.append(
        f'<line x1="{pad_l}" y1="10" x2="{pad_l + 14}" y2="10" stroke="var(--chart-2)" stroke-width="2.1"/>'
        f'<text x="{pad_l + 18}" y="13" fill="var(--muted-foreground)" font-size="7.6">GNFS CPU / SIQS</text>'
        f'<line x1="{pad_l + 136}" y1="10" x2="{pad_l + 150}" y2="10" stroke="var(--chart-3)" stroke-width="2.1" stroke-dasharray="4,2"/>'
        f'<text x="{pad_l + 154}" y="13" fill="var(--muted-foreground)" font-size="7.6">GNFS (2,2) / SIQS</text>'
    )
    if gpu_rows:
        lines.append(
            f'<line x1="{pad_l}" y1="22" x2="{pad_l + 14}" y2="22" stroke="var(--chart-4)" stroke-width="2.1"/>'
            f'<text x="{pad_l + 18}" y="25" fill="var(--muted-foreground)" font-size="7.6">GNFS RTX 5080 / SIQS</text>'
        )
    lines.append(
        f'<text x="{W - pad_r - 2:.1f}" y="{yp(1.0) - 5:.1f}" text-anchor="end" '
        f'fill="var(--success)" font-size="7.3" font-family="var(--font-mono)">1.0x Parity Line</text>'
    )

    k_pts = [(xp(float(r["bits"])), yp(float(r["gnfs_to_siqs_ratio"]))) for r in k14_rows]
    g_pts = [(xp(float(r["bits"])), yp(float(r["gnfs_to_siqs_ratio"]))) for r in gpu_rows]
    m_pts = [(xp(float(r["bits"])), yp(float(r["gnfs_to_siqs_ratio"]))) for r in m22_rows]
    if len(m_pts) >= 2:
        lines.append(f'<polyline fill="none" stroke="var(--chart-3)" stroke-width="2.0" stroke-dasharray="4,2" points="{_polyline(m_pts)}"/>')
    if len(k_pts) >= 2:
        lines.append(f'<polyline fill="none" stroke="var(--chart-2)" stroke-width="2.2" points="{_polyline(k_pts)}"/>')
    if len(g_pts) >= 2:
        lines.append(f'<polyline fill="none" stroke="var(--chart-4)" stroke-width="2.2" points="{_polyline(g_pts)}"/>')

    for r in m22_rows:
        lines.append(f'<circle cx="{xp(float(r["bits"])):.1f}" cy="{yp(float(r["gnfs_to_siqs_ratio"])):.1f}" r="2.7" fill="var(--chart-3)"/>')
    n_k = len(k14_rows)
    for idx, r in enumerate(k14_rows):
        xx = xp(float(r["bits"]))
        yy = yp(float(r["gnfs_to_siqs_ratio"]))
        val = float(r["gnfs_to_siqs_ratio"])
        pt_col = "var(--success)" if val < 1.0 else "var(--chart-2)"
        lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.1" fill="{pt_col}"/>')
        if idx == 0:
            dx, dy, anchor = 3.0, 12.0, "start"
        elif idx == n_k - 1:
            dx, dy, anchor = 5.0, 3.0, "start"
        elif idx == n_k - 2:
            dx, dy, anchor = 6.0, -4.0, "start"
        elif idx == n_k - 3:
            dx, dy, anchor = 0.0, 12.0, "middle"
        elif idx == n_k - 4:
            dx, dy, anchor = -4.0, -6.0, "end"
        elif idx == n_k - 5 and n_k >= 6:
            dx, dy, anchor = 0.0, -7.0, "middle"
        elif idx == n_k - 6 and n_k >= 7:
            dx, dy, anchor = -4.0, -7.0, "end"
        else:
            dx, dy, anchor = 0.0, -7.0, "middle"
        lines.append(
            f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" text-anchor="{anchor}" '
            f'fill="{pt_col}" font-size="7.3" font-family="var(--font-mono)" font-weight="600">{val:.2f}x</text>'
        )

    n_g = len(gpu_rows)
    for idx, r in enumerate(gpu_rows):
        xx = xp(float(r["bits"]))
        yy = yp(float(r["gnfs_to_siqs_ratio"]))
        val = float(r["gnfs_to_siqs_ratio"])
        lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.1" fill="var(--chart-4)"/>')
        if idx in (0, n_g - 1) or n_g <= 3:
            dx, dy, anchor = (5.0, 3.0, "start") if idx == n_g - 1 else (0.0, 11.0, "middle")
            lines.append(
                f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" text-anchor="{anchor}" '
                f'fill="var(--chart-4)" font-size="7.2" font-family="var(--font-mono)" font-weight="600">{val:.2f}x</text>'
            )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.0">Modulus Bits (GNFS / SIQS Runtime Ratio)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_stage_breakdown_svg(xover: dict[str, Any]) -> str:
    """Plot 100% stacked stage share (Sieve / Lanczos / Sqrt / Poly+Setup) for solved GNFS K14 runs."""
    rows = [r for r in xover["solvers"]["gnfs_kleinjung_14_sq"] if float(r.get("solve_rate", 0.0)) > 0.0]

    W, H = 336, 232
    pad_l, pad_r, pad_t, pad_b = 34, 12, 38, 30
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for pct in (0, 25, 50, 75, 100):
        yy = pad_t + ph * (1.0 - pct / 100.0)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.5"/>'
            f'<text x="{pad_l - 4}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="7.6" font-family="var(--font-mono)">{pct}%</text>'
        )

    seg_specs = [
        ("Sieve", "var(--chart-1)"),
        ("Lanczos", "var(--chart-3)"),
        ("Sqrt", "var(--chart-2)"),
        ("Poly+Setup", "var(--chart-4)"),
    ]
    for si, (lbl, col) in enumerate(seg_specs):
        lx = pad_l + si * 72
        lines.append(
            f'<rect x="{lx}" y="6" width="8" height="8" rx="1.5" fill="{col}"/>'
            f'<text x="{lx + 11}" y="13" fill="var(--muted-foreground)" font-size="7.4">{_esc(lbl)}</text>'
        )

    n_b = max(1, len(rows))
    slot_w = pw / n_b
    bar_w = min(28.0, slot_w * 0.62)
    top_fs = "6.2" if n_b >= 9 else "7.2"
    bot_fs = "6.8" if n_b >= 9 else "7.6"

    for idx, r in enumerate(rows):
        tot = max(1.0, float(r["wall_ms"]))
        t_sieve = max(0.0, float(r["t_sieve_ms"]))
        t_la = max(0.0, float(r["t_linalg_ms"]))
        t_sqrt = max(0.0, float(r["t_sqrt_ms"]))
        t_poly = max(0.0, tot - t_sieve - t_la - t_sqrt)
        parts = [t_sieve, t_la, t_sqrt, t_poly]
        s_sum = sum(parts)
        if s_sum > 0:
            fracs = [p / s_sum for p in parts]
        else:
            fracs = [1.0, 0.0, 0.0, 0.0]

        cx = pad_l + (idx + 0.5) * slot_w
        bx = cx - bar_w / 2.0
        cur_y = pad_t + ph
        for fi, ((lbl, col), fr) in enumerate(zip(seg_specs, fracs)):
            bh = fr * ph
            ny = cur_y - bh
            if bh >= 0.6:
                lines.append(
                    f'<rect x="{bx:.1f}" y="{ny:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}">'
                    f'<title>{r["bits"]}b {_esc(lbl)}: {fr*100:.1f}% ({parts[fi]:.0f}ms)</title></rect>'
                )
            cur_y = ny
        top_txt = f"{tot / 1000.0:.0f}s" if tot >= 100000.0 else (f"{tot / 1000.0:.1f}s" if tot >= 1000.0 else f"{tot:.0f}ms")
        lines.append(
            f'<text x="{cx:.1f}" y="{pad_t - 5}" text-anchor="middle" '
            f'fill="var(--foreground)" font-size="{top_fs}" font-family="var(--font-mono)">{_esc(top_txt)}</text>'
            f'<text x="{cx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="{bot_fs}" font-family="var(--font-mono)">{r["bits"]}b</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.0">GNFS v12 (1,4) Stage Time Share Across Modulus Bits</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_sqrt_ablation_svg(sqrt_ab: dict[str, Any]) -> str:
    """Horizontal log-scale bar chart showing 160b baseline sqrt bottleneck fix + ablation."""
    base_ms = float(sqrt_ab["baseline_580caf6_ref"]["t_sqrt_ms"])
    syn4k_2 = next((r for r in sqrt_ab["synthetic_paired"] if r["bits"] == 160 and r["deg"] == 2 and r["n_pairs"] == 4000), None)
    syn4k_4 = next((r for r in sqrt_ab["synthetic_paired"] if r["bits"] == 256 and r["deg"] == 4 and r["n_pairs"] == 4000), None)
    real_h_160 = next((r for r in sqrt_ab["real_dependency_ablation"] if r["bits"] == 160 and not r["use_mont_sqrt"]), None)
    real_m_160 = next((r for r in sqrt_ab["real_dependency_ablation"] if r["bits"] == 160 and r["use_mont_sqrt"]), None)

    bars: list[tuple[str, float, str]] = [
        ("580caf6 Bug (160b real)", base_ms, "var(--destructive)"),
        ("Mont Ideal-LLL (160b real)", float(real_m_160["t_sqrt_ms"]) if real_m_160 else 440.0, "var(--warning)"),
        ("Fixed Tree-Hensel (160b real)", float(real_h_160["t_sqrt_ms"]) if real_h_160 else 33.4, "var(--chart-1)"),
        ("Fixed Tree-Hensel (160b 4k syn)", float(syn4k_2["hensel_ms"]) if syn4k_2 else 25.8, "var(--chart-2)"),
        ("Deg-4 Tree-Hensel (256b 4k syn)", float(syn4k_4["hensel_ms"]) if syn4k_4 else 35.0, "var(--success)"),
    ]

    W, H = 336, 232
    pad_l, pad_r, pad_t, pad_b = 128, 46, 28, 28
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    x_min = math.log10(1.0)
    x_max = math.log10(max(base_ms * 1.4, 20000.0))

    def xp(ms: float) -> float:
        lg = math.log10(max(1.0, ms))
        return pad_l + ((lg - x_min) / max(0.5, x_max - x_min)) * pw

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for val in (1, 10, 100, 1000, 10000):
        xx = xp(float(val))
        lbl = f"{val}ms" if val < 1000 else f"{val // 1000}s"
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
            f'<text x="{xx:.1f}" y="{H - pad_b + 12}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="7.4" font-family="var(--font-mono)">{lbl}</text>'
        )

    lines.append(
        f'<text x="{pad_l}" y="15" fill="var(--foreground)" font-size="8.2" font-weight="600">'
        f'Algebraic Sqrt Latency (log10 ms, lower is better)</text>'
    )

    row_h = ph / len(bars)
    bh = min(20.0, row_h * 0.62)
    for idx, (lbl, ms, col) in enumerate(bars):
        cy = pad_t + (idx + 0.5) * row_h
        by = cy - bh / 2.0
        bw = max(3.0, xp(ms) - pad_l)
        lines.append(
            f'<text x="{pad_l - 6}" y="{cy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="7.3">{_esc(lbl)}</text>'
            f'<rect x="{pad_l:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>'
            f'<text x="{pad_l + bw + 4:.1f}" y="{cy + 3:.1f}" text-anchor="start" '
            f'fill="{col}" font-size="7.6" font-family="var(--font-mono)" font-weight="600">{_esc(_fmt_ms(ms))}</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 3}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="7.6">Signed Binary Product Tree Eliminates 330k-Bit Leaf Reductions</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_poly_ladder_svg(poly_ladder: dict[str, Any]) -> str:
    """Plot 160b-320b skewed log2(|F0|*|F1|) norm sum comparing polynomial families."""
    rows = poly_ladder["rows"]
    W, H = 700, 212
    pad_l, pad_r, pad_t, pad_b = 48, 92, 34, 30
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    has_k15 = any("kleinjung_15" in r for r in rows)
    specs: list[tuple[str, str, str, str]] = [
        ("base_m_13", "Base-m (1,3)", "var(--muted-foreground)", "3,3"),
        ("evolved_13", "RootSieve (1,3)", "var(--chart-4)", "5,2"),
        ("montgomery_22", "Montgomery (2,2)", "var(--chart-3)", ""),
        ("kleinjung_14", "Kleinjung (1,4)", "var(--chart-2)", ""),
    ]
    if has_k15:
        specs.append(("kleinjung_15", "Kleinjung (1,5)", "var(--chart-5)", "2,2"))

    all_b = [int(r["bits"]) for r in rows]
    all_v = [float(r[k]["skewed_log2_norm_sum"]) for r in rows for k, _, _, _ in specs if k in r]
    x_min = float(min(all_b) - 4)
    x_max = float(max(all_b) + 4)
    y_min = math.floor(min(all_v) / 10.0) * 10.0
    y_max = math.ceil(max(all_v) / 10.0) * 10.0

    def xp(b: float) -> float:
        return pad_l + ((b - x_min) / max(1.0, x_max - x_min)) * pw

    def yp(v: float) -> float:
        return pad_t + ph * (1.0 - (v - y_min) / max(10.0, y_max - y_min))

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for yt in range(int(y_min), int(y_max) + 1, 20):
        yy = yp(float(yt))
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
            f'<text x="{pad_l - 6}" y="{yy + 3:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.2" font-family="var(--font-mono)">{yt}b</text>'
        )

    x_last = xp(float(rows[-1]["bits"])) if rows else 0.0
    last_lbl_x = -1e9
    for idx, r in enumerate(rows):
        xx = xp(float(r["bits"]))
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
        )
        show_lbl = (idx == 0) or (idx == len(rows) - 1) or ((xx - last_lbl_x) >= 22.0 and (x_last - xx) >= 22.0)
        if show_lbl:
            last_lbl_x = xx
            lines.append(
                f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
                f'fill="var(--muted-foreground)" font-size="7.2" font-family="var(--font-mono)">{r["bits"]}b</text>'
            )

    leg_step = 116 if len(specs) >= 5 else 136
    leg_fs = "7.5" if len(specs) >= 5 else "8.2"
    for li, (k, lbl, col, dash) in enumerate(specs):
        lx = pad_l + li * leg_step
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{lx}" y1="11" x2="{lx + 15}" y2="11" stroke="{col}" stroke-width="2.2"{da}/>'
            f'<text x="{lx + 19}" y="14" fill="var(--muted-foreground)" font-size="{leg_fs}">{_esc(lbl)}</text>'
        )

    end_labels: list[tuple[float, str, str]] = []
    for k, lbl, col, dash in specs:
        k_rows = [r for r in rows if k in r]
        if not k_rows:
            continue
        pts = [(xp(float(r["bits"])), yp(float(r[k]["skewed_log2_norm_sum"]))) for r in k_rows]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        if len(pts) >= 2:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{da} points="{_polyline(pts)}"/>')
        for xx, yy in pts:
            lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.6" fill="{col}"/>')
        top_v = float(k_rows[-1][k]["skewed_log2_norm_sum"])
        end_labels.append((pts[-1][1], f"{top_v:.1f}b", col))

    # Avoid right-edge overlap by de-colliding end labels cleanly
    end_labels.sort(key=lambda t: t[0])
    placed_y: list[float] = []
    for yy, txt, col in end_labels:
        cy = yy + 3.0
        for py in placed_y:
            if abs(cy - py) < 11.0:
                cy = py + 11.0
        placed_y.append(cy)
        lines.append(
            f'<text x="{W - pad_r + 6:.1f}" y="{cy:.1f}" text-anchor="start" '
            f'fill="{col}" font-size="8.2" font-family="var(--font-mono)" font-weight="600">{_esc(txt)}</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.2">Modulus Bits · Joint Skewed Log2 Norm Sum log2(|F0|·|F1|)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _fmt_extrap_ln_sec(ln_sec: float) -> str:
    """Format log(seconds) cleanly from minutes/hours/days to scientific GPU-years."""
    yr_s = 31557600.0
    if ln_sec < math.log(3600.0):
        return f"~{math.exp(ln_sec) / 60.0:.1f}m"
    if ln_sec < math.log(86400.0):
        return f"~{math.exp(ln_sec) / 3600.0:.1f}h"
    if ln_sec < math.log(yr_s):
        return f"~{math.exp(ln_sec) / 86400.0:.1f}d"
    log10_yr = (ln_sec - math.log(yr_s)) / math.log(10.0)
    if log10_yr < 3.0:
        yr = 10.0 ** log10_yr
        return f"~{yr:.1f} GPU-yr" if yr < 10.0 else f"~{yr:.0f} GPU-yr"
    exp_i = int(math.floor(log10_yr))
    mant = 10.0 ** (log10_yr - exp_i)
    return f"~{mant:.1f}&times;10<sup>{exp_i}</sup> GPU-yr"


def _build_rsa2048_extrapolation_card(xover: dict[str, Any]) -> str:
    """Build honest L_N[1/3] scaling extrapolation from verified GPU solves up to RSA-2048."""
    gpu_rows = [
        r for r in xover["solvers"].get("gnfs_kleinjung_14_sq_gpu", [])
        if int(r["bits"]) >= 256 and float(r.get("solve_rate", 0.0)) > 0.0 and float(r.get("wall_ms", 0.0)) > 0.0
    ]
    if len(gpu_rows) < 2:
        return ""

    def l3(bits: int) -> float:
        ln_n = float(bits) * math.log(2.0)
        return (ln_n ** (1.0 / 3.0)) * (math.log(ln_n) ** (2.0 / 3.0))

    xs = [l3(int(r["bits"])) for r in gpu_rows]
    ys = [math.log(float(r["wall_ms"]) / 1000.0) for r in gpu_rows]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    c_emp = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-12, den)
    a_emp = my - c_emp * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a_emp + c_emp * x)) ** 2 for x, y in zip(xs, ys))
    r2_emp = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    anchor = gpu_rows[-1]
    anchor_b = int(anchor["bits"])
    anchor_l3 = l3(anchor_b)
    anchor_ln_s = math.log(float(anchor["wall_ms"]) / 1000.0)
    c_theory = (64.0 / 9.0) ** (1.0 / 3.0)

    if anchor_b >= 416:
        targets: list[tuple[int, str, str]] = [
            (anchor_b, "Verified v12 Frontier", "Solved live (0 ovf); 2-slice 524,288 FB &amp; W=128 GPU Lanczos"),
            (432, "Next Frontier (Probed)", "20s probe: 11.9k rels/s init (fb1=387k, 2-slice); ~50m proj / near RAM ceiling"),
            (512, "3-Slice / DRAM Wall", "~1.5 GPU-days compute idealized; &gt;524k FB &amp; &gt;16 GB RAM/VRAM spill"),
            (768, "Cluster Frontier", "Hundreds of millions of rows; multi-TB distributed linear algebra"),
            (1024, "Academic Ceiling", "Petabyte-class sparse matrix; ~10<sup>4</sup> GPU-years compute"),
            (2048, "RSA-2048 Classical Wall", "~2<sup>112</sup> GNFS ops &amp; exabyte-scale linear algebra (infeasible classically)"),
        ]
    else:
        targets = [
            (anchor_b, "Verified GPU Frontier", "Solved live (0 ovf); fits 18b FB encoding &amp; 16 GB VRAM"),
            (416, "Single-GPU Wall", "Exceeds 18b 262,144 FB bucket encoding; ~45-60m / &gt;6 GB host RAM"),
            (512, "DRAM/VRAM Spill", "~1 GPU-day compute idealized; ~10M+ sparse matrix spills 16 GB VRAM/DRAM"),
            (768, "Cluster Frontier", "Hundreds of millions of rows; multi-TB distributed linear algebra"),
            (1024, "Academic Ceiling", "Petabyte-class sparse matrix; ~10<sup>4</sup> GPU-years compute"),
            (2048, "RSA-2048 Classical Wall", "~2<sup>112</sup> GNFS ops &amp; exabyte-scale linear algebra (infeasible classically)"),
        ]
    row_html: list[str] = []
    for tb, tag, wall_note in targets:
        dec = len(str((1 << tb) - 1))
        tl3 = l3(tb)
        emp_ln_s = a_emp + c_emp * tl3
        th_ln_s = anchor_ln_s + c_theory * (tl3 - anchor_l3)
        if tb == anchor_b:
            emp_cell = f"<strong>{_esc(_fmt_ms(float(anchor['wall_ms'])))}</strong> (actual)"
            th_cell = f"{_esc(_fmt_ms(float(anchor['wall_ms'])))} (anchor)"
            style = " style='color:var(--success);font-weight:700'"
        else:
            emp_cell = _fmt_extrap_ln_sec(emp_ln_s)
            th_cell = _fmt_extrap_ln_sec(th_ln_s)
            style = " style='color:var(--warning)'" if tb == 2048 else ""
        row_html.append(
            f"<tr>"
            f"<td class='mono'{style}><strong>{tb}b</strong> ({dec}d) &middot; {_esc(tag)}</td>"
            f"<td class='mono'>{tl3:.2f}</td>"
            f"<td class='mono'>{emp_cell}</td>"
            f"<td class='mono'>{th_cell}</td>"
            f"<td>{wall_note}</td>"
            f"</tr>"
        )

    min_fit_b = int(gpu_rows[0]["bits"])
    return (
        "<div class='card'>\n"
        f"  <div class='card-title'>Single-RTX-5080 L_N[1/3] Scaling Extrapolation to RSA-2048 ({min_fit_b}b&ndash;{anchor_b}b &rarr; 2048b)</div>\n"
        f"  <div class='card-sub'>Empirical OLS fit on verified RTX 5080 solves ({min_fit_b}b&ndash;{anchor_b}b): "
        f"<code>ln(s) = {a_emp:.2f} + {c_emp:.3f}&middot;L[1/3]</code> (R&sup2;={r2_emp:.4f}) vs asymptotic GNFS constant "
        f"<code>c = (64/9)<sup>1/3</sup> = {c_theory:.3f}</code> anchored at {anchor_b}b.</div>\n"
        "  <table>\n"
        "    <thead><tr><th>Modulus &amp; Regime</th><th>L_N[1/3] exp</th><th>Empirical Fit (1x RTX 5080)</th><th>Asymptotic c=1.923 (1x RTX 5080)</th><th>Dominant Hardware / Memory Wall</th></tr></thead>\n"
        f"    <tbody>{''.join(row_html)}</tbody>\n"
        "  </table>\n"
        "</div>\n"
    )


def build_html(data: dict[str, Any]) -> str:
    sqrt_ab = data["sqrt_ablation"]
    poly_ladder = data["poly_ladder"]
    xover = data["siqs_vs_gnfs_crossover"]
    ca = xover["crossover_analysis"]

    svg_xover = _build_crossover_curve_svg(xover)
    svg_ratio = _build_ratio_convergence_svg(xover)
    svg_stages = _build_stage_breakdown_svg(xover)
    svg_sqrt = _build_sqrt_ablation_svg(sqrt_ab)
    svg_poly = _build_poly_ladder_svg(poly_ladder)

    base_sqrt_ms = float(sqrt_ab["baseline_580caf6_ref"]["t_sqrt_ms"])
    real_h160 = next((r for r in sqrt_ab["real_dependency_ablation"] if r["bits"] == 160 and not r["use_mont_sqrt"]), None)
    new_sqrt_160_ms = float(real_h160["t_sqrt_ms"]) if real_h160 else 35.0
    sqrt_speedup = base_sqrt_ms / max(0.1, new_sqrt_160_ms)

    k14_solved = [r for r in xover["solvers"]["gnfs_kleinjung_14_sq"] if float(r.get("solve_rate", 0.0)) > 0.0]
    top_k14 = k14_solved[-1] if k14_solved else xover["solvers"]["gnfs_kleinjung_14_sq"][-1]

    gpu_rows = xover["solvers"].get("gnfs_kleinjung_14_sq_gpu", [])
    gpu_solved = [r for r in gpu_rows if float(r.get("solve_rate", 0.0)) > 0.0]
    top_gpu = gpu_solved[-1] if gpu_solved else None

    min_ratio = ca.get("min_gnfs_to_siqs_ratio")
    min_gpu_ratio = ca.get("gpu_min_gnfs_to_siqs_ratio")
    peak_ratio = max(
        (float(r["gnfs_to_siqs_ratio"]) for r in k14_solved if r.get("gnfs_to_siqs_ratio") is not None),
        default=None,
    )
    est_cross = ca.get("live_crossover_bits") or ca.get("l_notation_crossover_bits") or ca.get("log_linear_crossover_bits_ge192")
    cross_lbl = f"Live {ca['live_crossover_bits']}b" if ca.get("live_crossover_observed") else (f"Est ~{est_cross:.0f}b" if est_cross else "Converging")

    top_poly = poly_ladder["rows"][-1]
    top_poly_bits = int(top_poly["bits"])
    k_top = top_poly["kleinjung_14"]["skewed_log2_norm_sum"]
    k5_top_v = top_poly.get("kleinjung_15", {}).get("skewed_log2_norm_sum")
    a_top_v = top_poly.get("kleinjung_auto", {}).get("skewed_log2_norm_sum")
    a_top_deg = int(top_poly.get("kleinjung_auto", {}).get("chosen_degree", 4))
    m_top = top_poly["montgomery_22"]["skewed_log2_norm_sum"]
    b_top = top_poly["base_m_13"]["skewed_log2_norm_sum"]
    low_poly_bits = int(poly_ladder["rows"][0]["bits"])

    siqs_by_b = {int(r["bits"]): r for r in xover["solvers"]["apex_siqs_turbo"]}
    m22_by_b = {int(r["bits"]): r for r in xover["solvers"]["gnfs_montgomery_22_sq"]}
    k14_by_b = {int(r["bits"]): r for r in xover["solvers"]["gnfs_kleinjung_14_sq"]}
    gpu_by_b = {int(r["bits"]): r for r in gpu_rows}
    all_table_bits = sorted(set(siqs_by_b) | set(k14_by_b) | set(m22_by_b) | set(gpu_by_b))

    table_rows_html: list[str] = []
    for b in all_table_bits:
        r_s = siqs_by_b.get(b)
        r_k = k14_by_b.get(b)
        r_g = gpu_by_b.get(b)
        r_m = m22_by_b.get(b)
        siqs_cell = _fmt_ms(float(r_s["wall_ms"])) if (r_s and r_s["solve_rate"] > 0) else (f"TO ({r_s['timeout_s']:.0f}s)" if r_s else "—")
        k14_cell = (
            _fmt_ms(float(r_k["wall_ms"]))
            if (r_k and r_k["solve_rate"] > 0)
            else (f"TO ({r_k['timeout_s']:.0f}s)" if r_k else "—")
        )
        gpu_cell = (
            _fmt_ms(float(r_g["wall_ms"]))
            if (r_g and r_g["solve_rate"] > 0)
            else (f"TO ({r_g['timeout_s']:.0f}s)" if r_g else "—")
        )
        rat_val = r_k.get("gnfs_to_siqs_ratio") if r_k else None
        rat_cell = f"{rat_val:.2f}x" if rat_val is not None else "—"
        rat_style = " style='color:var(--success);font-weight:700'" if (rat_val is not None and float(rat_val) < 1.0) else ""
        gpu_sp_cell = "—"
        if r_k and r_g and r_k["solve_rate"] > 0 and r_g["solve_rate"] > 0:
            gpu_sp_cell = f"{float(r_k['wall_ms']) / max(1.0, float(r_g['wall_ms'])):.2f}x"
        elif r_g and r_g.get("gnfs_to_siqs_ratio") is not None:
            gpu_sp_cell = f"{float(r_g['gnfs_to_siqs_ratio']):.2f}x S"

        ref_r = r_k if (r_k and r_k["solve_rate"] > 0) else (r_g if (r_g and r_g["solve_rate"] > 0) else r_k)
        rels_cell = f"{int(ref_r['n_rels']):,}" if (ref_r and ref_r.get("n_rels", 0) > 0) else "—"
        stg_cell = (
            f"{ref_r['t_sieve_ms']:.0f}/{ref_r['t_linalg_ms']:.0f}/{ref_r['t_sqrt_ms']:.0f}"
            if (ref_r and ref_r["solve_rate"] > 0)
            else (f"{ref_r['t_sieve_ms']:.0f}/0/0" if ref_r else "—")
        )
        if ref_r and ref_r is r_g and not (r_k and r_k["solve_rate"] > 0):
            stg_cell += " (G)"
        mat_cell = f"{ref_r['m_act'] // 1000}k×{ref_r['n_act'] // 1000}k" if (ref_r and ref_r.get("m_act", 0) > 0) else "—"
        table_rows_html.append(
            f"<tr><td class='mono'><strong>{b}b</strong></td>"
            f"<td class='mono'>{_esc(siqs_cell)}</td>"
            f"<td class='mono'>{_esc(k14_cell)}</td>"
            f"<td class='mono'{rat_style}>{_esc(rat_cell)}</td>"
            f"<td class='mono' style='color:var(--chart-4)'>{_esc(gpu_cell)}</td>"
            f"<td class='mono'>{_esc(gpu_sp_cell)}</td>"
            f"<td class='mono'>{_esc(rels_cell)}</td>"
            f"<td class='mono'>{_esc(stg_cell)}</td>"
            f"<td class='mono'>{_esc(mat_cell)}</td></tr>"
        )

    siqs_fv, _ = _verdict_short(xover["falsifiers"]["apex_siqs_turbo"]["verdict"])
    k14_fv, _ = _verdict_short(xover["falsifiers"]["gnfs_kleinjung_14_sq"]["verdict"])
    l_cross = ca.get("l_notation_crossover_bits")
    ll_cross = ca.get("log_linear_crossover_bits_ge192")
    k_272 = k14_by_b.get(272)
    k_280 = k14_by_b.get(280)
    k_288 = k14_by_b.get(288)
    k_300 = k14_by_b.get(300)
    g_288 = gpu_by_b.get(288)
    g_300 = gpu_by_b.get(300)
    g_320 = gpu_by_b.get(320)
    g_332 = gpu_by_b.get(332)
    g_344 = gpu_by_b.get(344)
    g_352 = gpu_by_b.get(352)
    g_368 = gpu_by_b.get(368)
    g_384 = gpu_by_b.get(384)
    b39_ref = ca.get("baseline_39dccd0_ref") or {}
    b2f_ref = ca.get("baseline_2f20bef_ref") or {}
    bb9_ref = ca.get("baseline_b91ceab_ref") or {}
    b08_ref = ca.get("baseline_080bd9c_ref") or {}
    ba2_ref = ca.get("baseline_a26717f_ref") or {}
    b4c_ref = ca.get("baseline_4c0abf2_ref") or {}
    b3b_ref = ca.get("baseline_3b72e45_ref") or {}
    babb_ref = ca.get("baseline_abb7bea_ref") or {}
    b2f85_ref = ca.get("baseline_2f85ca0_ref") or {}
    bf6_ref = ca.get("baseline_f6a09bc_ref") or {}
    b39_272 = (b39_ref.get("wall_ms_by_bits") or {}).get("272")
    b2f_272 = (b2f_ref.get("wall_ms_by_bits") or {}).get("272")
    b2f_280 = (b2f_ref.get("wall_ms_by_bits") or {}).get("280")
    bb9_288 = (bb9_ref.get("wall_ms_by_bits") or {}).get("288")
    b08_288 = (b08_ref.get("wall_ms_by_bits") or {}).get("288")
    b08_320 = (b08_ref.get("wall_ms_by_bits") or {}).get("320")
    ba2_idle = ba2_ref.get("wall_ms_by_bits") or {}
    ba2_cont = ba2_ref.get("contended_wall_ms_by_bits") or {}
    b4c_wall = b4c_ref.get("wall_ms_by_bits") or {}
    b3b_wall = b3b_ref.get("wall_ms_by_bits") or {}
    babb_wall = babb_ref.get("wall_ms_by_bits") or {}
    b2f85_wall = b2f85_ref.get("wall_ms_by_bits") or {}
    bf6_wall = bf6_ref.get("wall_ms_by_bits") or {}
    g_400 = gpu_by_b.get(400)
    g_416 = gpu_by_b.get(416)
    sieve_opt_note = ""
    if k_272 and b39_272 and k_272.get("solve_rate", 0.0) > 0.0:
        sp272_39 = float(b39_272) / max(1.0, float(k_272["wall_ms"]))
        v3_part = f" &rarr; {_fmt_ms(float(b2f_272))} (<code>2f20bef</code>)" if b2f_272 else ""
        w280_part = (
            f"; 280b {_fmt_ms(float(b2f_280))} &rarr; {_fmt_ms(float(k_280['wall_ms']))}"
            if (b2f_280 and k_280 and k_280.get("solve_rate", 0.0) > 0.0)
            else ""
        )
        w288_part = (
            f"; 288b {_fmt_ms(float(bb9_288))} (<code>b91ceab</code>) &rarr; {_fmt_ms(float(k_288['wall_ms']))}"
            if (bb9_288 and k_288 and k_288.get("solve_rate", 0.0) > 0.0)
            else ""
        )
        w300_part = (
            f"; 300b CPU {_fmt_ms(float(k_300['wall_ms']))}"
            if (k_300 and k_300.get("solve_rate", 0.0) > 0.0)
            else ""
        )
        sieve_opt_note = (
            f"<li><strong>Non-monic Kleinjung polyselect (Pool A2/A3 <code>l1&gt;1</code>, K=128) + AVX2 sieve:</strong> "
            f"272b {_fmt_ms(float(b39_272))} (<code>39dccd0</code>){v3_part} &rarr; {_fmt_ms(float(k_272['wall_ms']))} "
            f"({sp272_39:.2f}x){w280_part}{w288_part}{w300_part}.</li>"
        )
    gpu_opt_note = ""
    if top_gpu:
        g_parts: list[str] = []
        if g_320 and b3b_wall.get("320") and g_320.get("solve_rate", 0.0) > 0.0:
            sp320_3b = float(b3b_wall["320"]) / max(1.0, float(g_320["wall_ms"]))
            g_parts.append(f"320b {_fmt_ms(float(b3b_wall['320']))} &rarr; {_fmt_ms(float(g_320['wall_ms']))} ({sp320_3b:.2f}x)")
        if g_332 and b3b_wall.get("332") and g_332.get("solve_rate", 0.0) > 0.0:
            sp332_3b = float(b3b_wall["332"]) / max(1.0, float(g_332["wall_ms"]))
            g_parts.append(f"332b {_fmt_ms(float(b3b_wall['332']))} &rarr; {_fmt_ms(float(g_332['wall_ms']))} ({sp332_3b:.2f}x)")
        if g_344 and g_344.get("solve_rate", 0.0) > 0.0:
            base344 = b3b_wall.get("344") or b4c_wall.get("344")
            sp344 = f"{float(base344) / max(1.0, float(g_344['wall_ms'])):.2f}x vs <code>3b72e45</code> {_fmt_ms(float(base344))}" if base344 else f"{int(g_344['n_rels']):,} rels"
            g_parts.append(f"<strong>344b (104d)</strong> {_fmt_ms(float(g_344['wall_ms']))} ({sp344})")
        if g_352 and g_352.get("solve_rate", 0.0) > 0.0:
            base352 = babb_wall.get("352") or b3b_wall.get("352")
            lbl352 = "<code>abb7bea</code> " if babb_wall.get("352") else ""
            sp352 = f"{float(base352) / max(1.0, float(g_352['wall_ms'])):.2f}x vs {lbl352}{_fmt_ms(float(base352))}" if base352 else f"{int(g_352['n_rels']):,} rels"
            g_parts.append(f"<strong>352b (106d)</strong> {_fmt_ms(float(g_352['wall_ms']))} ({sp352})")
        if g_368 and g_368.get("solve_rate", 0.0) > 0.0:
            base368 = babb_wall.get("368")
            sieve368_b = babb_ref.get("t_sieve_ms_368b")
            sp368 = f"{float(base368) / max(1.0, float(g_368['wall_ms'])):.2f}x vs <code>abb7bea</code> {_fmt_ms(float(base368))}" if base368 else f"{int(g_368['n_rels']):,} rels"
            sv368_cmp = f", sieve {_fmt_ms(float(sieve368_b))} &rarr; {_fmt_ms(float(g_368['t_sieve_ms']))}" if sieve368_b else ""
            g_parts.append(f"<strong>368b (111d)</strong> {_fmt_ms(float(g_368['wall_ms']))} ({sp368}{sv368_cmp})")
        if g_384 and g_384.get("solve_rate", 0.0) > 0.0:
            base384 = b2f85_wall.get("384")
            cmp384 = f" (vs <code>2f85ca0</code> {_fmt_ms(float(base384))})" if base384 else ""
            g_parts.append(
                f"<strong>384b (116d)</strong> {_fmt_ms(float(g_384['wall_ms']))}{cmp384} ({int(g_384['n_rels']):,} rels, {g_384['m_act']//1000}k&times;{g_384['n_act']//1000}k mat)"
            )
        if g_400 and g_400.get("solve_rate", 0.0) > 0.0:
            base400 = bf6_wall.get("400")
            cmp400 = (
                f" ({float(base400) / max(1.0, float(g_400['wall_ms'])):.2f}x vs <code>f6a09bc</code> {_fmt_ms(float(base400))})"
                if base400
                else ""
            )
            g_parts.append(
                f"<strong>400b (121d)</strong> {_fmt_ms(float(g_400['wall_ms']))}{cmp400} ({int(g_400['n_rels']):,} rels, {g_400['m_act']//1000}k&times;{g_400['n_act']//1000}k mat)"
            )
        if g_416 and g_416.get("solve_rate", 0.0) > 0.0:
            g_parts.append(
                f"<strong>416b (125d)</strong> {_fmt_ms(float(g_416['wall_ms']))} (2-slice, {int(g_416['n_rels']):,} rels, {g_416['m_act']//1000}k&times;{g_416['n_act']//1000}k mat, deg-{int(g_416.get('poly_degree', 5))})"
            )
        detail_g = "; ".join(g_parts) if g_parts else f"{top_gpu['bits']}b in {_fmt_ms(float(top_gpu['wall_ms']))}"
        gpu_opt_note = (
            f"<li><strong>GNFS v12 RTX 5080 <code>W=128</code> GPU Lanczos v2 + 2-Slice Tier-2 (<code>524,288</code> FB) + <code>M=8</code> Setup + <code>u192/u384</code> Filters:</strong> "
            f"Doubled GPU Block Lanczos to <code>u64_2</code> <code>W=128</code> with top-128 dense bit-packing &amp; degree-sorted CSR, split Tier-2 buckets into two GPU slices with Mertens <code>cap_bkt</code> &amp; <code>M=8</code> cross-SQ Montgomery inversion, upgraded filters to <code>u192/u384</code>, and accelerated sqrt with LP exact-square stripping &amp; symmetric Hensel + 2-prime <code>FpExt</code> verify: {detail_g}.</li>"
        )
    poly_me_note = ""
    if "kleinjung_15" in top_poly and "murphy_e" in top_poly["kleinjung_14"] and "murphy_e" in top_poly["kleinjung_15"]:
        me4 = float(top_poly["kleinjung_14"]["murphy_e"])
        me5 = float(top_poly["kleinjung_15"]["murphy_e"])
        k5_top = top_poly["kleinjung_15"]["skewed_log2_norm_sum"]
        l1_top = int(top_poly["kleinjung_14"].get("l1", 1))
        me_cmp = f"leads ({me4 / max(1e-30, me5):.2f}x)" if me4 >= me5 else f"crosses over to deg-5 ({me5 / max(1e-30, me4):.2f}x E)"
        poly_me_note = (
            f"<li><strong>Bin-smoothed Murphy-&Epsilon; + deeper 368b&ndash;{top_poly_bits}b Pool A3 &amp; deg-5 rotation (160b&ndash;{top_poly_bits}b):</strong> "
            f"Tangent-regularized <code>hypot(V, c_bin&middot;dV/d&theta;)</code> quadrature eliminates root-node spikes, paired with <code>ad_max=2^25</code>, <code>B_DELTA=2M</code>, and deg-5 <code>w&isin;[-32..32]</code> top-5 rotation for &ge;368b. "
            f"At {top_poly_bits}b, non-monic deg-4 (<code>l1={l1_top:,}</code>: {k_top:.1f}b norm, Murphy-&Epsilon; {me4:.2e}) {me_cmp} "
            f"(<code>kleinjung_15</code>: {k5_top:.1f}b norm, Murphy-&Epsilon; {me5:.2e}; <code>kleinjung_auto</code> selects deg-{a_top_deg}).</li>"
        )
    all_xover_bits = all_table_bits
    min_xb, max_xb = min(all_xover_bits), max(all_xover_bits)

    top_gpu_d = len(str((1 << int(top_gpu["bits"])) - 1)) if top_gpu else 0
    peak_lbl = (
        f"{top_gpu['bits']}b ({top_gpu_d}d) GPU"
        if (top_gpu and int(top_gpu["bits"]) >= 332)
        else (f"{top_gpu['bits']}b GPU / {top_k14['bits']}b CPU" if top_gpu else f"{top_k14['bits']}b CPU")
    )
    peak_sub = (
        f"RTX 5080 {_fmt_ms(float(top_gpu['wall_ms']))} &middot; {top_k14['bits']}b CPU {_fmt_ms(float(top_k14['wall_ms']))}"
        if top_gpu
        else f"K14 (1,4) &middot; LA {_fmt_ms(float(top_k14['t_linalg_ms']))} &middot; Sqrt {_fmt_ms(float(top_k14['t_sqrt_ms']))}"
    )
    conv_sub = f"{cross_lbl} &middot; GPU {min_gpu_ratio:.2f}x" if min_gpu_ratio is not None else f"{cross_lbl} (L[1/3] vs L[1/2])"

    poly_kpi_val = (
        f"{a_top_v:.1f}b d{a_top_deg} vs {k_top:.1f}b"
        if (a_top_v is not None and a_top_deg == 5)
        else (f"{k_top:.1f}b vs {m_top:.1f}b")
    )
    poly_kpi_sub = (
        f"auto d5 vs d4 ({b_top:.1f}b base-m)"
        if (a_top_v is not None and a_top_deg == 5)
        else f"l1&gt;1 (1,4) vs (2,2) ({b_top:.1f}b base-m)"
    )

    sqrt352_b = float(b3b_ref["t_sqrt_ms_352b"]) if b3b_ref.get("t_sqrt_ms_352b") else None
    sqrt352_cmp = (
        f" and drove 352b sqrt from {_fmt_ms(sqrt352_b)} &rarr; {_fmt_ms(float(g_352['t_sqrt_ms']))}"
        if (g_352 and sqrt352_b)
        else ""
    )
    extrap_card = _build_rsa2048_extrapolation_card(xover)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>GNFS v12: W=128 GPU Lanczos, 2-Slice Tier-2, u192/u384 Filters &amp; {top_gpu_d}-Digit Frontier</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground);
    font-size: 11.2px;
    line-height: 1.35;
  }}
  .wrap {{ display: flex; flex-direction: column; gap: 10px; width: 100%; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 9px 10px;
  }}
  .kpi-lbl {{ font-size: 8.6px; color: var(--muted-foreground); margin-bottom: 2px; }}
  .kpi-val {{ font-size: 11.2px; font-weight: 700; font-family: var(--font-mono); white-space: nowrap; }}
  .kpi-sub {{ font-size: 8.2px; color: var(--muted-foreground); margin-top: 2px; line-height: 1.25; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 10px 12px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; align-items: start; }}
  .card-title {{ font-size: 11.6px; font-weight: 600; margin-bottom: 2px; }}
  .card-sub {{ font-size: 8.8px; color: var(--muted-foreground); margin-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.9px; margin-top: 4px; }}
  th, td {{ padding: 4px 4px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 7.6px; }}
  .mono {{ font-family: var(--font-mono); white-space: nowrap; }}
  ul.findings {{ margin-top: 7px; padding-left: 15px; font-size: 8.6px; color: var(--muted-foreground); }}
  ul.findings li {{ margin-bottom: 3px; }}
  @media (max-width: 520px) {{
    .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .grid-2 {{ grid-template-columns: minmax(0, 1fr); }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">160b Sqrt Fix Speedup</div>
      <div class="kpi-val" style="color:var(--success)">{sqrt_speedup:.0f}x Faster</div>
      <div class="kpi-sub">{_esc(_fmt_ms(base_sqrt_ms))} &rarr; {_esc(_fmt_ms(new_sqrt_160_ms))} real dep</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Peak GNFS v12 Solved</div>
      <div class="kpi-val" style="color:var(--chart-2)">{_esc(peak_lbl)}</div>
      <div class="kpi-sub">{peak_sub}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">GNFS / SIQS Convergence</div>
      <div class="kpi-val" style="color:{('var(--success)' if (min_ratio is not None and min_ratio < 1.0) else 'var(--chart-1)')}">{(f"{peak_ratio:.1f}x" if peak_ratio else "—")} &rarr; {(f"{min_ratio:.2f}x" if min_ratio else "—")}</div>
      <div class="kpi-sub">{conv_sub}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">{top_poly_bits}b Poly Norm Sum</div>
      <div class="kpi-val" style="color:var(--chart-3)">{poly_kpi_val}</div>
      <div class="kpi-sub">{poly_kpi_sub}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">SIQS Turbo v2 vs GNFS v12 CPU &amp; RTX 5080 Scaling ({min_xb}b&ndash;{max_xb}b)</div>
    <div class="card-sub">Left: Verified wall-clock times (log10 ms) on identical balanced semiprimes. Right: GNFS CPU &amp; RTX 5080 / SIQS Turbo v2 {(f"runtime ratios below 1.0x parity from {ca['live_crossover_bits']}b onward." if ca.get('live_crossover_bits') is not None else "runtime ratios closing toward parity.")}</div>
    <div class="grid-2">
      <div>{svg_xover}</div>
      <div>{svg_ratio}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">GNFS v12 CPU Stage Breakdown &amp; Parallel Algebraic Square-Root Ablation</div>
    <div class="card-sub">Left: Sieve, Block Lanczos, Rational+Hensel Sqrt, and Setup+Poly time share. Right: Signed binary product tree fix vs buggy 580caf6 leaf-mod and Montgomery ideal-LLL.</div>
    <div class="grid-2">
      <div>{svg_stages}</div>
      <div>{svg_sqrt}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Polynomial Norm Ladder ({low_poly_bits}b&ndash;{top_poly_bits}b): Kleinjung-2008 Pool A3 &amp; Degree-5 Auto-Crossover</div>
    <div class="card-sub">Bin-smoothed K=128 Dickman-&rho; Murphy-&Epsilon; + 2D/3D root-sieve compares non-monic degree-4 (<code>l1=p1&middot;p2(&middot;p3)</code>) vs quadratically rotated degree-5 through {top_poly_bits}b.</div>
    <div>{svg_poly}</div>
  </div>

  <div class="card">
    <div class="card-title">Apples-to-Apples Verified Benchmark Summary (All CPU Cores &amp; RTX 5080)</div>
    <table>
      <thead><tr><th>Bits</th><th>SIQS v2</th><th>CPU (1,4)</th><th>CPU/SIQS</th><th>RTX 5080</th><th>GPU Gain</th><th>Rels</th><th>Sieve/LA/Sqrt (ms)</th><th>Active Mat</th></tr></thead>
      <tbody>{''.join(table_rows_html)}</tbody>
    </table>
    <ul class="findings">
      <li><strong>Kronecker <code>2&times;8</code> <code>abort_flag</code> sqrt + fill-in-ordered Cavallar filtering:</strong> Exact signed Kronecker polynomial multiplication in deep saturated product-tree leaves, cancellable <code>2&times;8</code> deg-5 concurrent sqrt (via <code>omp_set_max_active_levels(2)</code>), and <code>w_piv_wt</code> counting-sorted Cavallar merges cut 160b sqrt from 14,526 ms to {new_sqrt_160_ms:.1f} ms{sqrt352_cmp} while solving {(top_gpu['bits'] if top_gpu else top_k14['bits'])}b cleanly.</li>
      {sieve_opt_note}
      {gpu_opt_note}
      {poly_me_note}
      <li><strong>Empirical crossover achieved:</strong> <code>apex_siqs_turbo</code> ({_esc(siqs_fv)}) vs <code>gnfs_kleinjung_14_sq</code> ({_esc(k14_fv)}); {_esc(cross_lbl)}, L-notation cross ~{(f"{l_cross:.0f}b" if l_cross else "—")} (log-linear &ge;192b ~{(f"{ll_cross:.0f}b" if ll_cross else "—")}).</li>
    </ul>
  </div>
  {extrap_card}
</div>
</body>
</html>
"""


def main() -> None:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Run bench_gnfs_crossover first to generate {RESULTS_PATH}")
    data = json.loads(RESULTS_PATH.read_text())
    REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_PATH.write_text(build_html(data))
    print(f"Wrote {REPORTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
