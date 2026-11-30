"""Package self-contained, verified arXiv & IACR ePrint source tarballs for all standalone papers.

For each paper, creates `papers/arxiv_submissions/<stem>_source.tar.gz` containing only the
minimal LaTeX source, required vector figure PDFs, and bibliography (`.bib` + precompiled `.bbl`
where applicable), then extracts each archive into a fresh temporary directory and compiles it
end-to-end with `tectonic` to verify 100% self-contained buildability.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPERS = ROOT / "papers"
OUT_DIR = PAPERS / "arxiv_submissions"
TECTONIC = "/home/linuxbrew/.linuxbrew/bin/tectonic"


SPECS = {
    "sm120_tensor_core_arithmetic_arxiv": {
        "main_tex": PAPERS / "sm120_tensor_core_arithmetic_arxiv.tex",
        "files": [
            (PAPERS / "sm120_tensor_core_arithmetic_arxiv.tex", "sm120_tensor_core_arithmetic_arxiv.tex"),
            (PAPERS / "figures" / "sm120_mma_architecture.pdf", "figures/sm120_mma_architecture.pdf"),
        ],
        "compile_target": "sm120_tensor_core_arithmetic_arxiv.tex",
    },
    "planar_weight6_qldpc_arxiv": {
        "main_tex": PAPERS / "planar_weight6_qldpc_arxiv.tex",
        "files": [
            (PAPERS / "planar_weight6_qldpc_arxiv.tex", "planar_weight6_qldpc_arxiv.tex"),
            (PAPERS / "figures" / "planar_qldpc_stim_threshold.pdf", "figures/planar_qldpc_stim_threshold.pdf"),
            (PAPERS / "figures" / "fam1_planar_tile_layout.pdf", "figures/fam1_planar_tile_layout.pdf"),
        ],
        "compile_target": "planar_weight6_qldpc_arxiv.tex",
    },
    "certified_j1j2_sdp_bounds_arxiv": {
        "main_tex": PAPERS / "certified_j1j2_sdp_bounds_arxiv.tex",
        "files": [
            (PAPERS / "certified_j1j2_sdp_bounds_arxiv.tex", "certified_j1j2_sdp_bounds_arxiv.tex"),
            (PAPERS / "figures" / "j1j2_certified_sdp_bounds.pdf", "figures/j1j2_certified_sdp_bounds.pdf"),
        ],
        "compile_target": "certified_j1j2_sdp_bounds_arxiv.tex",
    },
    "dual_lwe_dsp_eprint": {
        "main_tex": ROOT / "research/dual_lwe_dsp_eprint/paper/main.tex",
        "files": [
            (ROOT / "research/dual_lwe_dsp_eprint/paper/main.tex", "main.tex"),
            (ROOT / "research/dual_lwe_dsp_eprint/paper/refs.bib", "refs.bib"),
        ],
        "include_bbl": True,
        "compile_target": "main.tex",
    },
}


def package_one(name: str) -> Path:
    spec = SPECS[name]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_DIR / f"{name}_source.tar.gz"

    with tempfile.TemporaryDirectory(prefix=f"pkg_{name}_") as td:
        stage = Path(td) / "stage"
        stage.mkdir()
        for src, rel in spec["files"]:
            if not src.exists():
                raise FileNotFoundError(f"Missing required source file for {name}: {src}")
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        if spec.get("include_bbl"):
            # Pre-generate .bbl so IACR ePrint / arXiv builds cleanly without running bibtex
            bbl_out = Path(td) / "bbl_build"
            bbl_out.mkdir()
            res = subprocess.run(
                [TECTONIC, "--keep-intermediates", "-o", str(bbl_out), str(stage / spec["compile_target"])],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Failed to generate .bbl for {name}:\n{res.stderr}")
            bbl = bbl_out / "main.bbl"
            if bbl.exists():
                shutil.copy2(bbl, stage / "main.bbl")

        # Write deterministic gzipped tarball
        with tarfile.open(tar_path, "w:gz") as tf:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    tf.add(p, arcname=str(p.relative_to(stage)))

        # Independent clean-room compile test from extracted tarball!
        verify_dir = Path(td) / "verify"
        verify_dir.mkdir()
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(verify_dir, filter="data")
        res = subprocess.run(
            [TECTONIC, "-o", str(verify_dir), str(verify_dir / spec["compile_target"])],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Clean-room compile FAILED for {tar_path}:\n{res.stderr}")
        out_pdf = verify_dir / (Path(spec["compile_target"]).stem + ".pdf")
        assert out_pdf.exists() and out_pdf.stat().st_size > 10_000, f"Empty PDF for {name}"
        print(
            f"  [OK] {tar_path.name:44s} ({tar_path.stat().st_size/1024:6.1f} KiB) "
            f"-> clean-room PDF verified ({out_pdf.stat().st_size/1024:6.1f} KiB)"
        )
    return tar_path


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(SPECS.keys())
    print("Packaging & clean-room verifying arXiv / IACR ePrint source tarballs:")
    for t in targets:
        package_one(t)


if __name__ == "__main__":
    main()
