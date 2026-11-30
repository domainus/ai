"""Generate publication-quality 2-panel 2D Planar Tile-Embedding & Hook-Safe Orthogonal-Sweep
Diagram for `Fam1_3x4_k12` (`papers/figures/fam1_planar_tile_layout.{pdf,png}`).

Panel (a): 2D planar open-boundary embedding of `Fam1_3x4_k12` (`f={(0,0),(1,1),(2,3)}`,
`g={(0,3),(1,1),(2,0)}`) on vertical (V) and horizontal (H) data-qubit edges inside a 3x4 tile box,
showing an X-check stabilizer tile and an overlapping Z-check stabilizer tile sharing exactly two
data qubits (mod-2 CSS commutation).

Panel (b): Orthogonal-sweep hook-safe CNOT schedule (`z_order="xy"`, `x_order="yx"`) showing the
exact CNOT step ordering `1..6` along each check's six arms that guarantees full circuit-level
distance `d_circ >= d` while allowing CaDiCaL SAT interleaving into depth 8 (33% fewer CNOT layers
than 12 sequential).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[2]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.2,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.55))

    # Fam1_3x4_k12 exact offsets:
    # X-check at anchor (ax, ay): V edges at (ax+dx, ay+dy) for (dx,dy) in f; H edges for g
    # Z-check at anchor (zx, zy): H edges at (zx+2-dx, zy+3-dy) for (dx,dy) in f (dual flip),
    #                             V edges at (zx+2-dx, zy+3-dy) for (dx,dy) in g!
    f_off = [(0, 0), (1, 1), (2, 3)]
    g_off = [(0, 3), (1, 1), (2, 0)]

    def draw_grid(ax, xmax=5, ymax=5):
        for x in range(xmax + 1):
            ax.plot([x, x], [0, ymax], color="#e5e7eb", lw=0.9, zorder=1)
        for y in range(ymax + 1):
            ax.plot([0, xmax], [y, y], color="#e5e7eb", lw=0.9, zorder=1)
        ax.set_xlim(-0.55, xmax + 0.55)
        ax.set_ylim(-0.55, ymax + 0.55)
        ax.set_aspect("equal")
        ax.set_xticks(range(xmax + 1))
        ax.set_yticks(range(ymax + 1))
        ax.set_xlabel("Lattice coordinate x")
        ax.set_ylabel("Lattice coordinate y")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # ------------------------------------------------------------------
    # Panel (a): 2D Planar Tile Geometry & Exact Mod-2 Overlap
    # ------------------------------------------------------------------
    draw_grid(ax1, xmax=5, ymax=5)

    # X-tile anchored at (0, 0) (3x4 box: x in [0,2], y in [0,3])
    x_v = [(0 + dx, 0 + dy) for dx, dy in f_off]  # vertical edges: centered at (x, y+0.5)
    x_h = [(0 + dx, 0 + dy) for dx, dy in g_off]  # horizontal edges: centered at (x+0.5, y)
    # Z-tile anchored at (1, 0) so it overlaps X-tile cleanly at 2 shared data qubits!
    # Wait: check exact overlap between X(0,0) and Z(0,0):
    # Z(0,0) has H edges at (2-dx, 3-dy) for f_off -> (2,3), (1,2), (0,0)
    #            V edges at (2-dx, 3-dy) for g_off -> (2,0), (1,2), (0,3)
    # Check Z(1, 0):
    #   H edges: (3,3), (2,2), (1,0)
    #   V edges: (3,0), (2,2), (1,3)
    # Let's pick Z anchor (zx, zy) that shares exactly 2 qubits with X(0, 0)!
    # X(0,0) V-set = {(0,0),(1,1),(2,3)}, H-set = {(0,3),(1,1),(2,0)}
    # Z(zx,zy) V-set = {(zx+2-dx, zy+3-dy) : (dx,dy) in g} = {(zx+2,zy), (zx+1,zy+2), (zx,zy+3)}
    # Z(zx,zy) H-set = {(zx+2-dx, zy+3-dy) : (dx,dy) in f} = {(zx+2,zy+3), (zx+1,zy+2), (zx,zy)}
    # At (zx, zy) = (0, -1)? Better: shift X to (1, 1) and Z to (1, 0)!
    # Let's check X(1, 1) vs Z(1, 0):
    #   X(1,1) V = {(1,1),(2,2),(3,4)}; H = {(1,4),(2,2),(3,1)}
    #   Z(1,0) V = {(3,0),(2,2),(1,3)}; H = {(3,3),(2,2),(1,0)}
    #   Overlap: V=(2,2) AND H=(2,2) -> EXACTLY 2 SHARED DATA QUBITS!!
    # Match css_code.py verbatim:
    # X-tile at anchor (u, v): H edges at (u+dx, v+dy) for f_off; V edges for g_off
    # Z-tile at anchor (u, v): H edges at (u+2-dx, v+3-dy) for g_off; V edges for f_off
    x_anc = (1, 1)
    z_anc = (1, 0)
    xh = [(x_anc[0] + dx, x_anc[1] + dy) for dx, dy in f_off]
    xv = [(x_anc[0] + dx, x_anc[1] + dy) for dx, dy in g_off]
    zh = [(z_anc[0] + 2 - dx, z_anc[1] + 3 - dy) for dx, dy in g_off]
    zv = [(z_anc[0] + 2 - dx, z_anc[1] + 3 - dy) for dx, dy in f_off]

    # Bounding boxes
    ax1.add_patch(patches.Rectangle((0.82, 0.82), 2.86, 3.86, lw=1.4, ls="--",
                                    edgecolor="#2563eb", facecolor="#3b82f6", alpha=0.07, zorder=2))
    ax1.add_patch(patches.Rectangle((0.82, -0.18), 2.86, 3.86, lw=1.4, ls=":",
                                    edgecolor="#dc2626", facecolor="#ef4444", alpha=0.07, zorder=2))

    # Ancilla centers cleanly off the shared qubits at (2, 2.5) and (2.5, 2)
    xc_pt = (1.65, 2.85)
    zc_pt = (2.65, 1.30)

    def v_pos(e): return (e[0], e[1] + 0.5)
    def h_pos(e): return (e[0] + 0.5, e[1])

    # Draw arms & qubits for X check
    for e in xv:
        p = v_pos(e)
        ax1.plot([xc_pt[0], p[0]], [xc_pt[1], p[1]], color="#2563eb", lw=1.5, alpha=0.72, zorder=3)
    for e in xh:
        p = h_pos(e)
        ax1.plot([xc_pt[0], p[0]], [xc_pt[1], p[1]], color="#2563eb", lw=1.5, alpha=0.72, zorder=3)
    # Draw arms & qubits for Z check
    for e in zv:
        p = v_pos(e)
        ax1.plot([zc_pt[0], p[0]], [zc_pt[1], p[1]], color="#dc2626", lw=1.5, alpha=0.72, zorder=3)
    for e in zh:
        p = h_pos(e)
        ax1.plot([zc_pt[0], p[0]], [zc_pt[1], p[1]], color="#dc2626", lw=1.5, alpha=0.72, zorder=3)

    shared_v = set(xv) & set(zv)
    shared_h = set(xh) & set(zh)

    for e in set(xv) | set(zv):
        p = v_pos(e)
        is_sh = e in shared_v
        col = "#7c3aed" if is_sh else ("#2563eb" if e in xv else "#dc2626")
        ax1.scatter([p[0]], [p[1]], s=92 if is_sh else 58, color=col, edgecolor="white", lw=1.0, zorder=5, marker="o")
    for e in set(xh) | set(zh):
        p = h_pos(e)
        is_sh = e in shared_h
        col = "#7c3aed" if is_sh else ("#2563eb" if e in xh else "#dc2626")
        ax1.scatter([p[0]], [p[1]], s=92 if is_sh else 58, color=col, edgecolor="white", lw=1.0, zorder=5, marker="s")

    # Ancilla markers
    ax1.scatter([xc_pt[0]], [xc_pt[1]], s=145, color="#1d4ed8", edgecolor="white", lw=1.3, marker="D", zorder=6)
    ax1.text(xc_pt[0] - 0.16, xc_pt[1] + 0.14, "X anc.", color="#1d4ed8", fontsize=8.3, fontweight="bold", ha="right")
    ax1.scatter([zc_pt[0]], [zc_pt[1]], s=145, color="#b91c1c", edgecolor="white", lw=1.3, marker="D", zorder=6)
    ax1.text(zc_pt[0] + 0.16, zc_pt[1] - 0.10, "Z anc.", color="#b91c1c", fontsize=8.3, fontweight="bold", ha="left")

    ax1.annotate(
        "2 shared qubits\n(mod-2 commute)",
        xy=(2.5, 2.0), xytext=(3.82, 2.15),
        fontsize=7.6, color="#6d28d9", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#6d28d9", "lw": 1.1},
    )
    ax1.set_title("(a) Fam1_3x4_k12 Planar 3x4 Tile & Commutation", fontweight="bold", pad=9)

    # Legend proxies
    ax1.scatter([], [], s=55, color="#2563eb", marker="s", label="H-edge qubit (f)")
    ax1.scatter([], [], s=55, color="#dc2626", marker="o", label="V-edge qubit (g)")
    ax1.scatter([], [], s=75, color="#7c3aed", marker="o", label="Shared (X & Z)")
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (b): Hook-Safe Orthogonal-Sweep Ordering (Z: xy, X: yx)
    # ------------------------------------------------------------------
    draw_grid(ax2, xmax=5, ymax=5)

    x_anc2 = (0, 1)
    z_anc2 = (2, 0)
    x_pts = [(h_pos((x_anc2[0] + dx, x_anc2[1] + dy)), "H") for dx, dy in f_off] + [
        (v_pos((x_anc2[0] + dx, x_anc2[1] + dy)), "V") for dx, dy in g_off
    ]
    z_pts = [(h_pos((z_anc2[0] + 2 - dx, z_anc2[1] + 3 - dy)), "H") for dx, dy in g_off] + [
        (v_pos((z_anc2[0] + 2 - dx, z_anc2[1] + 3 - dy)), "V") for dx, dy in f_off
    ]
    x_ord = sorted(x_pts, key=lambda item: (item[0][1], item[0][0]))
    z_ord = sorted(z_pts, key=lambda item: (item[0][0], item[0][1]))

    xs_x = [p[0][0] for p in x_ord]
    ys_x = [p[0][1] for p in x_ord]
    ax2.plot(xs_x, ys_x, color="#2563eb", lw=2.0, alpha=0.75, zorder=3, label="X sweep (yx: steps 1..6)")
    for step, (pt, kind) in enumerate(x_ord, 1):
        ax2.scatter([pt[0]], [pt[1]], s=155, color="#2563eb", edgecolor="white", lw=1.1, zorder=5)
        ax2.text(pt[0], pt[1], str(step), color="white", fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=6)

    xs_z = [p[0][0] for p in z_ord]
    ys_z = [p[0][1] for p in z_ord]
    ax2.plot(xs_z, ys_z, color="#dc2626", lw=2.0, alpha=0.75, zorder=3, label="Z sweep (xy: steps 1..6)")
    for step, (pt, kind) in enumerate(z_ord, 1):
        ax2.scatter([pt[0]], [pt[1]], s=155, color="#dc2626", edgecolor="white", lw=1.1, zorder=5)
        ax2.text(pt[0], pt[1], str(step), color="white", fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=6)

    # Clean non-overlapping sweep direction callouts in empty corners
    ax2.annotate("X: yx sweep\n(vertical first)", xy=(0.15, 1.05), xytext=(0.15, 0.15),
                 fontsize=7.6, color="#1d4ed8", fontweight="bold", ha="left",
                 arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.6})
    ax2.annotate("Z: xy sweep\n(horizontal first)", xy=(4.75, 4.15), xytext=(3.15, 4.15),
                 fontsize=7.6, color="#b91c1c", fontweight="bold", va="center",
                 arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.6})

    ax2.set_title("(b) Hook-Safe Orthogonal Sweeps (Depth 8, d_circ >= d)", fontweight="bold", pad=9)
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    out_dir = root / "papers/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / "fam1_planar_tile_layout.pdf"
    png_p = out_dir / "fam1_planar_tile_layout.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}")


if __name__ == "__main__":
    main()
