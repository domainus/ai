"""Generate 100% data-driven HTML/SVG report for SIQS Turbo v2, GNFS 5-Mode Showdown, and Ways Around GNFS."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.factoring.render_classical_titans_report import _polyline, _verdict_short
from research.factoring.render_poly_boundary_report import _esc, _fmt_ms

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_gnfs_and_beyond.json"
REPORTS_PATH = ROOT / "reports" / "factoring_gnfs_and_beyond_report.html"


def _build_siqs_v2_ladder_svg(rec_v2: dict[str, Any]) -> str:
    """Plot APEX-SIQS Turbo v2 end-to-end record ladder (120b->264b) log10(ms) & LP cycles."""
    rows = [r for r in rec_v2["rows"] if float(r.get("solve_rate", 0.0)) > 0.0]
    W, H = 336, 236
    pad_l, pad_r, pad_t, pad_b = 42, 14, 34, 32
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    pts = [(float(r["bits"]), math.log10(max(0.5, float(r["median_ms"])))) for r in rows]
    xs = [b for b, _ in pts] or [120.0, 264.0]
    ys = [y for _, y in pts] or [0.5, 4.5]
    x_min = min(xs) - 6.0
    x_max = max(xs) + 6.0
    y_min = min(0.0, math.floor(min(ys)) - 0.1)
    y_max = math.ceil(max(ys)) + 0.2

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

    for b_tick in (120, 144, 176, 208, 240, 264):
        if x_min <= b_tick <= x_max:
            xx = xp(float(b_tick))
            lines.append(
                f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
                f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
                f'fill="var(--muted-foreground)" font-size="7.8" font-family="var(--font-mono)">{b_tick}b</text>'
            )

    px_pts = [(xp(b), yp(y)) for b, y in pts]
    if len(px_pts) >= 2:
        lines.append(f'<polyline fill="none" stroke="var(--chart-1)" stroke-width="2.2" points="{_polyline(px_pts)}"/>')
    for idx, (xx, yy) in enumerate(px_pts):
        lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.8" fill="var(--chart-1)"/>')
        if idx in (0, len(px_pts) // 2, len(px_pts) - 1):
            r = rows[idx]
            if idx == 0:
                tx, ty, anchor = xx + 4.0, yy - 8.0, "start"
            else:
                tx, ty, anchor = xx - 6.0, yy - 7.0, "end"
            lines.append(
                f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" '
                f'fill="var(--chart-1)" font-size="7.5" font-family="var(--font-mono)">'
                f'{_esc(_fmt_ms(float(r["median_ms"])))}</text>'
            )

    lines.append(
        f'<line x1="{pad_l}" y1="12" x2="{pad_l + 14}" y2="12" stroke="var(--chart-1)" stroke-width="2.2"/>'
        f'<text x="{pad_l + 18}" y="15" fill="var(--muted-foreground)" font-size="8.0">'
        f'SIQS Turbo v2 (Block Lanczos + uint8 SWAR + 2LP)</text>'
    )
    if rows:
        top = rows[-1]
        lines.append(
            f'<text x="{W - pad_r}" y="{H - pad_b - 6}" text-anchor="end" '
            f'fill="var(--chart-3)" font-size="7.6" font-family="var(--font-mono)">'
            f'{top["bits"]}b: LA={top["t_linalg_ms"]:.0f}ms · 2LP={top["n_2lp_cycles"]}</text>'
        )
    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.0">Balanced RSA Bits (log10 ms, End-to-End Factored)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_lanczos_vs_dense_svg(lanczos: dict[str, Any]) -> str:
    """Plot Sparse SGE + Montgomery Block Lanczos vs C99 Dense Gauss GF(2) runtime."""
    rows = lanczos["rows"]
    W, H = 336, 236
    pad_l, pad_r, pad_t, pad_b = 42, 14, 34, 32
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    lan_pts = [(math.log10(float(r["n_rows"])), math.log10(max(0.1, float(r["t_lanczos_total_ms"])))) for r in rows]
    den_pts = [
        (math.log10(float(r["n_rows"])), math.log10(max(0.1, float(r["dense_gauss_ms"]))))
        for r in rows
        if r.get("dense_gauss_ms") is not None
    ]
    all_x = [x for x, _ in lan_pts]
    all_y = [y for _, y in lan_pts + den_pts]
    x_min, x_max = min(all_x) - 0.1, max(all_x) + 0.15
    y_min, y_max = min(-0.5, math.floor(min(all_y))), max(2.5, math.ceil(max(all_y)))

    def xp(lx: float) -> float:
        return pad_l + ((lx - x_min) / max(0.5, x_max - x_min)) * pw

    def yp(ly: float) -> float:
        return pad_t + ph * (1.0 - (ly - y_min) / max(0.5, y_max - y_min))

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

    for tick in (1000, 2500, 5000, 10000, 20000, 35000):
        lx = math.log10(float(tick))
        if x_min <= lx <= x_max:
            xx = xp(lx)
            lbl = f"{tick // 1000}k" if tick != 2500 else "2.5k"
            lines.append(
                f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
                f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
                f'fill="var(--muted-foreground)" font-size="7.8" font-family="var(--font-mono)">{lbl}</text>'
            )

    for pts, col, dash in (
        (den_pts, "var(--destructive)", "4,2"),
        (lan_pts, "var(--chart-2)", ""),
    ):
        px_pts = [(xp(x), yp(y)) for x, y in pts]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{da} points="{_polyline(px_pts)}"/>')
        for xx, yy in px_pts:
            lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.5" fill="{col}"/>')

    for lbl, col, dash, ox in (
        ("SGE + Block Lanczos (64-bit)", "var(--chart-2)", "", 0),
        ("C99 Dense Gauss", "var(--destructive)", "4,2", 162),
    ):
        x0 = pad_l + ox
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{x0}" y1="12" x2="{x0 + 13}" y2="12" stroke="{col}" stroke-width="2.1"{da}/>'
            f'<text x="{x0 + 16}" y="15" fill="var(--muted-foreground)" font-size="7.8">{_esc(lbl)}</text>'
        )

    r10k = next((r for r in rows if r["n_rows"] == 10000), None)
    if r10k and r10k.get("speedup_vs_dense"):
        xx10 = xp(math.log10(10000.0))
        yy10 = yp(math.log10(max(0.1, float(r10k["t_lanczos_total_ms"]))))
        lines.append(
            f'<text x="{xx10 + 14:.1f}" y="{yy10 + 16:.1f}" text-anchor="middle" '
            f'fill="var(--chart-2)" font-size="7.8" font-family="var(--font-mono)">{r10k["speedup_vs_dense"]:.1f}x faster</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.0">GF(2) Matrix Rows (log-log ms, wt~18 sparse sieve)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_gnfs_showdown_svg(showdown: dict[str, Any]) -> str:
    """Plot end-to-end 5-mode GNFS scaling (80b->160b, log10 ms)."""
    modes_dict = showdown["modes"]
    style_map = {
        "montgomery_22_sq": ("Montgomery (2,2)+SQ", "var(--chart-1)", ""),
        "evolved_13_sq_2lp": ("Evolved (1,3)+SQ+2LP", "var(--chart-2)", ""),
        "mnfs_v2": ("MNFS (V=2 cubics)", "var(--chart-3)", "5,2"),
        "evolved_13_sq_1lp": ("Evolved (1,3)+SQ 1LP", "var(--chart-4)", "3,2"),
        "base_m_line": ("Base-m (1,3) Line", "var(--destructive)", "2,2"),
    }

    W, H = 336, 250
    pad_l, pad_r, pad_t, pad_b = 42, 14, 48, 32
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    series: list[tuple[str, str, str, list[tuple[float, float]]]] = []
    all_y: list[float] = []
    all_x: list[float] = []
    for mode, (label, col, dash) in style_map.items():
        pts = [
            (float(r["bits"]), math.log10(max(1.0, float(r["median_ms"]))))
            for r in modes_dict.get(mode, [])
            if float(r.get("solve_rate", 0.0)) > 0.0
        ]
        if pts:
            series.append((label, col, dash, pts))
            all_x.extend(x for x, _ in pts)
            all_y.extend(y for _, y in pts)

    x_min = (min(all_x) if all_x else 80.0) - 4.0
    x_max = (max(all_x) if all_x else 160.0) + 6.0
    y_min = min(1.0, math.floor(min(all_y)) if all_y else 1.0)
    y_max = (math.ceil(max(all_y)) if all_y else 4.5) + 0.15

    def xp(b: float) -> float:
        return pad_l + ((b - x_min) / max(1.0, x_max - x_min)) * pw

    def yp(ly: float) -> float:
        return pad_t + ph * (1.0 - (ly - y_min) / max(0.5, y_max - y_min))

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

    for b_tick in (80, 96, 112, 128, 144, 160):
        if x_min <= b_tick <= x_max:
            xx = xp(float(b_tick))
            lines.append(
                f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
                f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
                f'fill="var(--muted-foreground)" font-size="7.8" font-family="var(--font-mono)">{b_tick}b</text>'
            )

    for idx_s, (label, col, dash, pts) in enumerate(series):
        px_pts = [(xp(x), yp(y)) for x, y in pts]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        if len(px_pts) >= 2:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{da} points="{_polyline(px_pts)}"/>')
        for xx, yy in px_pts:
            lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.6" fill="{col}"/>')

        col_idx = idx_s % 2
        row_idx = idx_s // 2
        lx0 = pad_l + col_idx * 145
        ly0 = 9 + row_idx * 12
        lines.append(
            f'<line x1="{lx0}" y1="{ly0}" x2="{lx0 + 11}" y2="{ly0}" stroke="{col}" stroke-width="2.1"{da}/>'
            f'<text x="{lx0 + 14}" y="{ly0 + 3}" fill="var(--muted-foreground)" font-size="7.5">{_esc(label)}</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.0">Balanced RSA Bits (log10 ms, End-to-End Solved Only)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_poly_norm_svg(poly_cmp: dict[str, Any]) -> str:
    """Plot max coefficient bit-length (Base-m vs RootSieve vs Montgomery (2,2)) across 128b..256b."""
    rows = poly_cmp["rows"]
    W, H = 336, 250
    pad_l, pad_r, pad_t, pad_b = 38, 14, 48, 32
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    max_y = max(90.0, max(float(r["root_sieve_max_coeff_bits"]) for r in rows) + 8.0)
    n_g = len(rows)
    grp_w = pw / max(1, n_g)
    bw = grp_w * 0.24

    def yp(val: float) -> float:
        return pad_t + ph * (1.0 - min(max_y, max(0.0, val)) / max_y)

    lines = [f'<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;overflow:visible">']
    for lbl, col, ox, oy in (
        ("Base-m (1,3) O(N^1/3)", "var(--destructive)", 0, 10),
        ("RootSieve (1,3)", "var(--chart-3)", 148, 10),
        ("Montgomery (2,2) O(N^1/4)", "var(--chart-1)", 0, 24),
    ):
        x0 = pad_l + ox
        lines.append(
            f'<rect x="{x0}" y="{oy - 7}" width="8" height="8" rx="1.5" fill="{col}"/>'
            f'<text x="{x0 + 11}" y="{oy}" fill="var(--muted-foreground)" font-size="7.6">{_esc(lbl)}</text>'
        )

    for tick in (0, 20, 40, 60, 80):
        if tick <= max_y:
            yy = yp(float(tick))
            lines.append(
                f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
                f'stroke="var(--border)" stroke-dasharray="2,3" opacity="0.55"/>'
                f'<text x="{pad_l - 5}" y="{yy + 3:.1f}" text-anchor="end" '
                f'fill="var(--muted-foreground)" font-size="8.0" font-family="var(--font-mono)">{tick}b</text>'
            )

    y_base = yp(0.0)
    for gi, r in enumerate(rows):
        cx = pad_l + (gi + 0.5) * grp_w
        vals = (
            (float(r["base_m_max_coeff_bits"]), "var(--destructive)"),
            (float(r["root_sieve_max_coeff_bits"]), "var(--chart-3)"),
            (float(r["montgomery_22_max_coeff_bits"]), "var(--chart-1)"),
        )
        for bi, (val, col) in enumerate(vals):
            bx = cx + (bi - 1.5) * bw + 1.0
            by = yp(val)
            bh = max(1.0, y_base - by)
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 1.5:.1f}" height="{bh:.1f}" rx="1.5" fill="{col}"/>')
            if bi == 2 or gi == len(rows) - 1:
                lines.append(
                    f'<text x="{bx + (bw - 1.5) / 2:.1f}" y="{by - 3:.1f}" text-anchor="middle" '
                    f'fill="{col}" font-size="7.0" font-family="var(--font-mono)">{int(round(val))}</text>'
                )
        lines.append(
            f'<text x="{cx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="7.8" font-family="var(--font-mono)">{r["bits"]}b</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.0">Modulus Size (Max Poly Coeff Bits — Lower = Exponentially Denser Norms)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _build_around_gnfs_svg(cg: dict[str, Any], rec_v2: dict[str, Any], showdown: dict[str, Any]) -> str:
    """Compare Class-Group L[1/2] (Python), C99 SIQS Turbo v2, and C99 Montgomery GNFS across 32b..160b."""
    W, H = 336, 236
    pad_l, pad_r, pad_t, pad_b = 42, 14, 38, 32
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    cg_pts = [
        (float(r["bits"]), math.log10(max(0.5, float(r["median_ms"]))))
        for r in cg["rows"]
        if float(r.get("solve_rate", 0.0)) > 0.0
    ]
    siqs_pts = [
        (float(r["bits"]), math.log10(max(0.5, float(r["median_ms"]))))
        for r in rec_v2["rows"]
        if float(r.get("solve_rate", 0.0)) > 0.0 and int(r["bits"]) <= 192
    ]
    mont_pts = [
        (float(r["bits"]), math.log10(max(0.5, float(r["median_ms"]))))
        for r in showdown["modes"].get("montgomery_22_sq", [])
        if float(r.get("solve_rate", 0.0)) > 0.0
    ]

    all_pts = cg_pts + siqs_pts + mont_pts
    x_min = min((x for x, _ in all_pts), default=32.0) - 4.0
    x_max = max((x for x, _ in all_pts), default=192.0) + 6.0
    y_min = min(0.0, math.floor(min((y for _, y in all_pts), default=0.0)))
    y_max = math.ceil(max((y for _, y in all_pts), default=4.0)) + 0.15

    def xp(b: float) -> float:
        return pad_l + ((b - x_min) / max(1.0, x_max - x_min)) * pw

    def yp(ly: float) -> float:
        return pad_t + ph * (1.0 - (ly - y_min) / max(0.5, y_max - y_min))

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

    for b_tick in (32, 64, 88, 120, 144, 176):
        if x_min <= b_tick <= x_max:
            xx = xp(float(b_tick))
            lines.append(
                f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="var(--border)" opacity="0.25"/>'
                f'<text x="{xx:.1f}" y="{H - pad_b + 13}" text-anchor="middle" '
                f'fill="var(--muted-foreground)" font-size="7.8" font-family="var(--font-mono)">{b_tick}b</text>'
            )

    for pts, col, dash, lbl, ox, oy in (
        (cg_pts, "var(--chart-4)", "", "Class-Group Cl(-kN) (Py)", 0, 10),
        (siqs_pts, "var(--chart-1)", "", "SIQS Turbo v2 (C99)", 168, 10),
        (mont_pts, "var(--chart-2)", "4,2", "Montgomery (2,2) GNFS", 0, 24),
    ):
        px_pts = [(xp(x), yp(y)) for x, y in pts]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        if len(px_pts) >= 2:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{da} points="{_polyline(px_pts)}"/>')
        for xx, yy in px_pts:
            lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.5" fill="{col}"/>')
        lx0 = pad_l + ox
        lines.append(
            f'<line x1="{lx0}" y1="{oy}" x2="{lx0 + 12}" y2="{oy}" stroke="{col}" stroke-width="2.1"{da}/>'
            f'<text x="{lx0 + 15}" y="{oy + 3}" fill="var(--muted-foreground)" font-size="7.7">{_esc(lbl)}</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.0">RSA Bits: Non-GNFS Class-Group Walks vs Native Sievers</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def build_html(data: dict[str, Any]) -> str:
    t1 = data["track1_siqs_v2"]
    t2 = data["track2_gnfs_improvements"]
    t3 = data["track3_around_gnfs"]

    rec_v2 = t1["record_ladder_v2"]
    lanczos = t1["lanczos_vs_dense"]
    showdown = t2["end_to_end_showdown"]
    poly_cmp = t2["poly_comparison"]
    bkz = t3["bkz20_schnorr"]
    cg = t3["class_group_harvesting"]
    synth = t3["synthesis_comparison"]

    svg_siqs = _build_siqs_v2_ladder_svg(rec_v2)
    svg_lanczos = _build_lanczos_vs_dense_svg(lanczos)
    svg_gnfs = _build_gnfs_showdown_svg(showdown)
    svg_poly = _build_poly_norm_svg(poly_cmp)
    svg_around = _build_around_gnfs_svg(cg, rec_v2, showdown)

    solved_siqs = [r for r in rec_v2["rows"] if float(r.get("solve_rate", 0.0)) > 0.0]
    top_siqs = solved_siqs[-1] if solved_siqs else rec_v2["rows"][-1]
    r10k = next((r for r in lanczos["rows"] if r["n_rows"] == 10000), lanczos["rows"][-1])

    mont_solved = [r for r in showdown["modes"]["montgomery_22_sq"] if float(r.get("solve_rate", 0.0)) > 0.0]
    top_mont = mont_solved[-1] if mont_solved else showdown["modes"]["montgomery_22_sq"][-1]
    m128 = next((r for r in showdown["modes"]["montgomery_22_sq"] if r["bits"] == 128), None)
    e128 = next((r for r in showdown["modes"]["evolved_13_sq_2lp"] if r["bits"] == 128), None)
    speedup_m_vs_e = (e128["median_ms"] / max(1.0, m128["median_ms"])) if (m128 and e128 and e128["solve_rate"] > 0) else 1.0

    p256 = poly_cmp["rows"][-1]
    siqs_v_short, _ = _verdict_short(rec_v2["falsifier"]["verdict"])
    bkz_v_short, _ = _verdict_short(bkz["falsifier_bkz20"]["verdict"])

    synth_rows_html: list[str] = []
    for tr in synth["tracks"]:
        v_short, v_col = _verdict_short(tr["verdict"])
        synth_rows_html.append(
            f"<tr><td><strong>{_esc(tr['name'])}</strong></td>"
            f"<td class='mono'>{tr['highest_bits_cracked']}b</td>"
            f"<td style='color:{v_col};font-weight:600'>{_esc(v_short)}</td></tr>"
        )

    bkz72 = bkz["rows"][-1]
    cg_top = next((r for r in reversed(cg["rows"]) if float(r.get("solve_rate", 0.0)) > 0.0), cg["rows"][0])

    gnfs_stage_rows: list[str] = []
    for mode in ("montgomery_22_sq", "evolved_13_sq_2lp", "mnfs_v2", "evolved_13_sq_1lp", "base_m_line"):
        mrows = [r for r in showdown["modes"].get(mode, []) if float(r.get("solve_rate", 0.0)) > 0.0]
        fv, fcol = _verdict_short(showdown["falsifiers"][mode]["verdict"])
        if mrows:
            top_m = mrows[-1]
            peak_cell = f"{top_m['bits']}b"
            tot_cell = _esc(_fmt_ms(float(top_m["median_ms"])))
            rels_cell = str(top_m["n_rels"])
            stg_cell = f"{top_m['t_sieve_ms']:.0f} / {top_m['t_linalg_ms']:.0f} / {top_m['t_sqrt_ms']:.0f}"
        else:
            last_m = showdown["modes"][mode][0]
            peak_cell = "None"
            tot_cell = f"Unsolved (&le;{last_m['bits']}b)"
            rels_cell = str(last_m["n_rels"])
            stg_cell = f"{last_m['t_sieve_ms']:.0f} / 0 / 0"
        gnfs_stage_rows.append(
            f"<tr><td class='mono'><strong>{_esc(mode)}</strong></td>"
            f"<td class='mono'>{peak_cell}</td>"
            f"<td class='mono'>{tot_cell}</td>"
            f"<td class='mono'>{rels_cell}</td>"
            f"<td class='mono'>{stg_cell}</td>"
            f"<td style='color:{fcol};font-weight:600'>{_esc(fv)}</td></tr>"
        )

    n_sqrt_ok = sum(1 for r in t2["alg_sqrt_verification"] if r["verified"])
    findings_html = "".join(f"<li>{_esc(item)}</li>" for item in synth["key_findings"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SIQS Turbo v2, Native C99 GNFS Improvements &amp; Ways Around GNFS</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground);
    font-size: 11.4px;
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
  .kpi-lbl {{ font-size: 8.8px; color: var(--muted-foreground); margin-bottom: 2px; }}
  .kpi-val {{ font-size: 11.4px; font-weight: 700; font-family: var(--font-mono); white-space: nowrap; }}
  .kpi-sub {{ font-size: 8.4px; color: var(--muted-foreground); margin-top: 2px; line-height: 1.25; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 10px 12px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 11px; align-items: start; }}
  .card-title {{ font-size: 11.8px; font-weight: 600; margin-bottom: 2px; }}
  .card-sub {{ font-size: 9.0px; color: var(--muted-foreground); margin-bottom: 6px; }}
  .note {{ font-size: 8.8px; color: var(--muted-foreground); margin-top: 6px; line-height: 1.32; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.8px; margin-top: 4px; }}
  th, td {{ padding: 4px 5px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 8.3px; }}
  .mono {{ font-family: var(--font-mono); white-space: nowrap; }}
  ul.findings {{ margin-top: 6px; padding-left: 15px; font-size: 8.9px; color: var(--muted-foreground); }}
  ul.findings li {{ margin-bottom: 3px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">SIQS Turbo v2 Record</div>
      <div class="kpi-val" style="color:var(--chart-1)">{top_siqs['bits']}b in {_esc(_fmt_ms(float(top_siqs['median_ms'])))}</div>
      <div class="kpi-sub">Block Lanczos {r10k['speedup_vs_dense']:.1f}x vs Dense (10k) · {_esc(siqs_v_short)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">GNFS Montgomery (2,2)+SQ</div>
      <div class="kpi-val" style="color:var(--chart-2)">{top_mont['bits']}b in {_esc(_fmt_ms(float(top_mont['median_ms'])))}</div>
      <div class="kpi-sub">128b {speedup_m_vs_e:.1f}x faster vs Cubic+SQ · {n_sqrt_ok}/{len(t2['alg_sqrt_verification'])} Hensel OK</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">256b Poly Norm Reduction</div>
      <div class="kpi-val" style="color:var(--chart-3)">{p256['montgomery_22_max_coeff_bits']:.0f}b vs {p256['base_m_max_coeff_bits']:.0f}b</div>
      <div class="kpi-sub">Montgomery O(N^1/4) vs Base-m O(N^1/3) max poly coeff</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Ways Around GNFS</div>
      <div class="kpi-val" style="color:var(--chart-4)">{cg_top['bits']}b Cl · 32b BKZ20</div>
      <div class="kpi-sub">Class-Group {_esc(_fmt_ms(float(cg_top['median_ms'])))} (Py) · BKZ-20: {_esc(bkz_v_short)}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Track 1 — APEX-SIQS Turbo v2 (SGE + 64-bit Block Lanczos + uint8 SWAR + 2LP)</div>
    <div class="card-sub">Left: End-to-end balanced RSA scaling up through {top_siqs['bits']}b. Right: C99 SGE+Lanczos vs Dense Gauss up to 35k rows.</div>
    <div class="grid-2">
      <div>{svg_siqs}</div>
      <div>{svg_lanczos}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Track 2 — Native C99+GMP+OpenMP GNFS Improvements Showdown</div>
    <div class="card-sub">Left: End-to-end factoring across Base-m Line vs Special-Q 1LP/2LP vs Montgomery (2,2) vs MNFS V=2. Right: Norm coefficient scaling.</div>
    <div class="grid-2">
      <div>{svg_gnfs}</div>
      <div>{svg_poly}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Track 3 — Ways Around GNFS: BKZ-20 Schnorr CVP &amp; Class-Group L[1/2] Harvesting</div>
    <div class="card-sub">Left: Empirical Class-Group relation harvesting vs native C99 sievers. Right: Cross-paradigm complexity &amp; falsifier verdicts.</div>
    <div class="grid-2">
      <div>{svg_around}</div>
      <div>
        <table>
          <thead><tr><th>Paradigm</th><th>Peak Solved</th><th>Scaling Falsifier</th></tr></thead>
          <tbody>{''.join(synth_rows_html)}</tbody>
        </table>
        <div class="note"><strong>BKZ-20 Schnorr (72b):</strong> d={bkz72['d']}, med |u-vN|={bkz72['bkz20_r_med_bits']}b (vs {bkz72['lll_r_med_bits']}b LLL), smooth+1LP yield={bkz72['bkz20_rels_per_sec']} rels/s.</div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">GNFS Peak Solved Stage Breakdown (Sieve / Lanczos / Hensel Algebraic Sqrt)</div>
    <table>
      <thead><tr><th>Mode</th><th>Peak</th><th>Total</th><th>Rels</th><th>Sieve / LA / Sqrt (ms)</th><th>Falsifier</th></tr></thead>
      <tbody>{''.join(gnfs_stage_rows)}</tbody>
    </table>
    <ul class="findings">{findings_html}</ul>
  </div>
</div>
</body>
</html>
"""


def main() -> None:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Run bench_gnfs_and_beyond first to generate {RESULTS_PATH}")
    data = json.loads(RESULTS_PATH.read_text())
    REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_PATH.write_text(build_html(data))
    print(f"Wrote {REPORTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
