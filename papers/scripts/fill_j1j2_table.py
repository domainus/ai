"""Populate the exact solver-free certified bounds table & inline values in
papers/certified_j1j2_sdp_bounds_arxiv.tex directly from
research/j1j2_sdp_cert/results/j1j2_certified_sdp_bounds.json (zero manual transcription).
"""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    data = json.loads((root / "research/j1j2_sdp_cert/results/j1j2_certified_sdp_bounds.json").read_text())
    tex_path = root / "papers/certified_j1j2_sdp_bounds_arxiv.tex"
    tex = tex_path.read_text()

    j2_keys = sorted(data["reference_4x4_torus_ed"].keys(), key=float)
    lit = data["reference_thermodynamic_literature"]

    rows = []
    for k in j2_keys:
        e4 = data["clusters"]["2x2_4site"]["bounds"][k]["e_certified_float"]
        e5 = data["clusters"]["5site_star"]["bounds"][k]["e_certified_float"]
        e9 = data["clusters"]["3x3_9site"]["bounds"][k]["e_certified_float"]
        e12 = data["clusters"]["12site_octagon"]["bounds"][k]["e_certified_float"]
        e_env = max(e4, e5, e9, e12)
        ed4 = data["reference_4x4_torus_ed"][k]
        gap_ed = ed4 - e_env
        lit_str = f"${lit[k]['e0_per_site']:.4f}$" if k in lit else "---"

        # Bold the winning certified cluster at each J2
        s9 = f"$\\mathbf{{{e9:.6f}}}$" if e9 >= e12 else f"${e9:.6f}$"
        s12 = f"$\\mathbf{{{e12:.6f}}}$" if e12 > e9 else f"${e12:.6f}$"
        rows.append(
            f"    ${k}$ & ${e4:.6f}$ & ${e5:.6f}$ & {s9} & {s12} & ${ed4:.6f}$ & ${gap_ed:.6f}$ & {lit_str} \\\\"
        )

    table_tex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{Solver-free certified thermodynamic-limit ($N\\to\\infty$) ground-state energy lower bounds $e_{\\mathrm{cert}}/J_1$ "
        "across $J_2/J_1 \\in [0, 1]$ (\\code{research/j1j2\\_sdp\\_cert/results/j1j2\\_certified\\_sdp\\_bounds.json}). "
        "All $N\\le 9$ entries are certified via 50-digit \\code{mpmath.iv} interval $\\mathrm{LDL}^T$ Cholesky directly on raw $S_z$ sectors; "
        "all 12-site octagon entries are certified via 100\\% bit-exact integer SOS+Gershgorin directly on raw $S_z$ sectors (up to $924\\times 924$). "
        "Bold entries indicate the tightest certified cluster at each $J_2/J_1$.}\n"
        "\\label{tab:j1j2_bounds}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}rrrrrrrr@{}}\n"
        "\\toprule\n"
        "$J_2/J_1$ & $2\\times 2$ (4) & 5-Star (5) & $3\\times 3$ (9, 12 duals) & Octagon (12, 70 duals) & $4\\times 4$ Torus ED & Gap to ED & $N\\to\\infty$ Lit. \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}"
    )

    e12_050 = data["clusters"]["12site_octagon"]["bounds"]["0.50"]["e_certified_float"]
    tex = tex.replace("%%TABLE_PLACEHOLDER%%", table_tex)
    tex = tex.replace("\\text{[FILL\\_12\\_050]}", f"{e12_050:.8f}")
    tex_path.write_text(tex)
    print(f"Populated {tex_path} with exact certified table (12-site J2=0.50 = {e12_050:.8f})")


if __name__ == "__main__":
    main()
