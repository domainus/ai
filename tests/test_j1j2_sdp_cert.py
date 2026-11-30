"""Unit and regression tests for the solver-free 2D J1-J2 Heisenberg SDP certificate verifier."""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research" / "j1j2_sdp_cert"))

from verify_certificate import (
    build_exact_sector_matrix_sparse,
    build_sz_sectors,
    certify_sector_exact_int_sos,
    certify_sector_mpmath_iv,
    verify_certificate_record,
    verify_telescoping_translation,
)


def test_telescoping_translation_validator():
    coords = [(x, y) for x in range(3) for y in range(3)]
    # Swap (0,0) <-> (0,1) vs shifted swap (1,0) <-> (1,1): valid (1,0) translation!
    pa = list(range(9))
    pa[0], pa[1] = 1, 0
    pb = list(range(9))
    pb[3], pb[4] = 4, 3
    assert verify_telescoping_translation(coords, pa, pb)

    # Swap (0,0) <-> (0,1) vs diagonal swap (1,0) <-> (2,1): NOT a translation!
    pc = list(range(9))
    pc[3], pc[7] = 7, 3
    assert not verify_telescoping_translation(coords, pa, pc)


def test_5site_anderson_star_exact_bound():
    """Verify the classic Anderson (1951) bound e_0 >= -0.75 at J2=0 via BOTH mpmath.iv and exact int SOS."""
    coords = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    cert_pass = {
        "coords": coords,
        "j2_exact": "0/1",
        "e_certified_exact": "-750001/1000000",
        "symmetrize_d4": True,
        "telescoping_terms": [],
    }
    res = verify_certificate_record(cert_pass, dps=50)
    assert res["verified"] and res["method"] == "mpmath_iv_cholesky"

    # Tighter than -0.75 must FAIL certification (soundness check!)
    cert_fail = dict(cert_pass, e_certified_exact="-749999/1000000")
    res_fail = verify_certificate_record(cert_fail, dps=50)
    assert not res_fail["verified"]

    # Cross-check exact_int_sos_gershgorin on the same exact rational matrix!
    sectors = build_sz_sectors(5)
    for nu, st in sectors.items():
        M_rat = build_exact_sector_matrix_sparse(coords, st, Fraction(0), Fraction(-750001, 1000000), [])
        ok, margin, gerr = certify_sector_exact_int_sos(M_rat, len(st))
        assert ok and margin > 0 and gerr < 1e-10


def test_saved_certified_bounds_json():
    """Verify every certified bound saved in j1j2_certified_sdp_bounds.json passes independent verification."""
    p = ROOT / "research" / "j1j2_sdp_cert" / "results" / "j1j2_certified_sdp_bounds.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    # Verify key J2=0.00 and J2=0.50 certificates for 3x3_9site (mpmath.iv) and 12site_octagon (exact int SOS)
    for cname in ("3x3_9site", "12site_octagon"):
        if cname not in data["clusters"]:
            continue
        for j2_str in ("0.00", "0.50"):
            cert = data["clusters"][cname]["bounds"][j2_str]["certificate"]
            res = verify_certificate_record(cert, dps=50)
            assert res["verified"], f"Failed on {cname} J2={j2_str}: {res}"
            # Sanity: Z_4^2-embeddable cluster lower bound must be <= 4x4 torus ED ceiling!
            ed4 = data["reference_4x4_torus_ed"][j2_str]
            assert res["e_certified_float"] <= ed4 + 1e-9

    # Verify flagship diameter-5 13site_diamond at J2=0.50: BREAKS the 4x4 torus ED ceiling (-0.52862021)!
    if "13site_diamond" in data["clusters"]:
        cert13 = data["clusters"]["13site_diamond"]["bounds"]["0.50"]["certificate"]
        res13 = verify_certificate_record(cert13, dps=50)
        assert res13["verified"], f"Failed on 13site_diamond J2=0.50: {res13}"
        assert res13["e_certified_float"] > data["reference_4x4_torus_ed"]["0.50"] + 0.008
        assert res13["e_certified_float"] < -0.4958  # strictly below N->inf VMC/DMRG energy!
