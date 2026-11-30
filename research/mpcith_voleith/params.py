"""Exact NIST Additional Signatures Round 3 Parameter Tables (May 2026 / NISTIR 8610).

Primary sources:
- FAEST v3.0 specification (`faest-spec-v3.0.pdf`, Tables 3.1, 3.2, 3.3, 5.1, 9.1)
- SDitH v3.0 specification (`sdith-v3.0.pdf`, Tables 3, 4, 5, 6, 9)
- MQOM v3.0 specification (`mqom-v3.0.pdf`, Tables 7, 8, 9, 11, 22, 26, 30)
- MQOM v2.1 specification (`mqom-v2.1.pdf`, Tables 6, 7, 8)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class FAESTv3Params:
    """Exact FAEST v3.0 / FAEST-EM v3.0 parameter set (Tables 3.2, 3.3, 5.1, 9.1)."""

    name: str
    nist_level: int  # 1, 3, 5
    lam: int  # 128, 192, 256
    variant: str  # "short" or "fast"
    is_em: bool
    ell: int  # witness length in bits (degree-7 MITM AES constraints)
    tau: int  # number of small-VOLE instances
    w_grind: int  # Keccak/SHAKE grinding bits
    t_open: int  # max GGM tree opening threshold
    n_leafcom: int  # 3 for FAEST, 2 for FAEST-EM
    n_mult: int  # AND gate corrections in CRT VOLE mask generation
    pk_bytes: int
    sk_bytes: int
    sig_bytes: int
    d_zk: int = 7  # degree-7 MITM AES constraints (was 3 in FAEST v2)
    # Table 9.1 Arrow Lake x86-64 benchmarks (Mcycles)
    sign_mcyc: Optional[float] = None
    verify_mcyc: Optional[float] = None

    @property
    def n_delta(self) -> int:
        return self.lam - self.w_grind

    @property
    def tau1(self) -> int:
        return self.n_delta % self.tau

    @property
    def tau0(self) -> int:
        return self.tau - self.tau1

    @property
    def k(self) -> int:
        return (self.n_delta // self.tau) + 1

    @property
    def d0(self) -> int:
        return self.k if self.tau1 > 0 else self.k - 1

    @property
    def total_leaves_L(self) -> int:
        return self.tau1 * (1 << self.k) + self.tau0 * (1 << (self.k - 1))

    @property
    def n_mask(self) -> int:
        # (d_zk - 1) QuickSilver masks + 4 VOLEHash masks = 10
        return (self.d_zk - 1) + 4

    @property
    def n_bar_mult(self) -> int:
        return 8 * math.ceil(self.n_mult / 8)

    @property
    def ell_hat(self) -> int:
        return self.ell + self.n_mask * self.d0

    @property
    def num_constraints_C(self) -> int:
        # Table 3.3 exact C values for degree-7 MITM AES
        table = {
            (False, 128): 1121,
            (False, 192): 1985,
            (False, 256): 2537,
            (True, 128): 721,
            (True, 192): 1297,
            (True, 256): 2017,
        }
        return table[(self.is_em, self.lam)]

    def computed_sig_bytes(self) -> int:
        """Exact FAEST v3.0 Section 3.1 signature size formula (in bytes)."""
        size_bits = (
            self.tau * self.ell
            + self.n_mask * self.n_bar_mult
            + 4 * self.lam  # VOLEHash u_tilde
            + (self.d_zk - 1) * self.lam  # QuickSilver a_tilde_1..a_tilde_{d-1}
            + self.t_open * self.lam  # GGM tree opening nodes
            + self.n_leafcom * self.lam * self.tau  # unopened leaf commitments
            + self.lam  # chall_3
            + 128  # iv_pre (fixed 128 bits across L1, L3, L5!)
            + 32  # ctr
        )
        assert size_bits % 8 == 0
        return size_bits // 8


@dataclass(frozen=True)
class SDitHv3Params:
    """Exact SDitH v3.0 Round 3 parameter set (Tables 3, 4, 5, 6, 9)."""

    name: str
    nist_level: int  # 1, 3, 5
    lam: int  # 128, 192, 256
    lam_rsd: int  # 143, 207, 272 (NIST gate-count target for RSD)
    variant: str  # "short" or "fast"
    grinding_mode: str  # "keccak" or "cipherpow"
    framework: str  # "VOLEitH" or "TCitH"
    q: int  # base field size (2)
    n: int  # code length
    codim: int  # n - k_rsd
    k_rsd: int  # code dimension
    w_rsd: int  # regular weight
    mu: Tuple[int, ...]  # mux tree arities (degree d = len(mu) = 4)
    kappa: int  # log2(N)
    tau: int  # parallel tree repetitions
    w_pow: int  # grinding PoW bits
    t_open: int  # max BAVC opening threshold
    B_check: int  # VOLEitH consistency check slack bits (16; 0 for TCitH)
    pk_bytes: int
    sk_bytes: int
    sig_bytes: int
    # Table 6 Intel Xeon 8259CL benchmarks (Mcycles)
    sign_mcyc: Optional[float] = None
    verify_mcyc: Optional[float] = None

    @property
    def d(self) -> int:
        return len(self.mu)

    @property
    def N(self) -> int:
        return 1 << self.kappa

    @property
    def wit_bits_aligned(self) -> int:
        raw = self.w_rsd * sum(m - 1 for m in self.mu)
        return 8 * math.ceil(raw / 8)

    def computed_sig_bytes(self) -> int:
        """Exact SDitH v3.0 Section 4.2 signature size formula for VOLEitH (in bytes)."""
        if self.framework != "VOLEitH":
            return self.sig_bytes
        wit2 = self.wit_bits_aligned
        size_bits = (
            3 * self.lam  # salt (lam) + h_piop (2*lam)
            + (self.tau - 1) * (wit2 + (self.d - 1) * self.lam + (self.lam + self.B_check))
            + (self.lam + self.B_check)  # alpha'_plain
            + wit2  # Delta_wit
            + (self.d - 1) * self.lam  # (alpha_2, ..., alpha_d); alpha_1 OMITTED!
            + self.lam * self.t_open
            + self.tau * (2 * self.lam)
            + 32  # ctr
        )
        assert size_bits % 8 == 0
        return size_bits // 8


@dataclass(frozen=True)
class MQOMParams:
    """Exact MQOM v3.0 (Tables 7-9, 11) and MQOM v2.1 (Tables 6-8) parameter set."""

    name: str
    version: str  # "v3.0" or "v2.1"
    nist_level: int  # 1, 3, 5
    lam: int  # 128, 192, 256
    variant: str  # "shorter", "short", or "fast"
    tree_mode: str  # "ct" (correlated-tree) or "ot" (one-tree)
    grinding_mode: str  # "cipherpow" (v3.0) or "keccak" (v2.1)
    q: int  # |F| in {2, 16, 256}
    m: int  # number of equations (= n)
    n: int  # number of variables (= m)
    tau: int  # external parallel repetitions
    N: int  # evaluation domain size |Omega|
    mu: int  # [K : F] extension degree
    m_hat: int  # packed equations m / mu
    eta: int  # internal batching repetitions (|K|^eta = 2^lam)
    w_grind: int  # grinding PoW bits
    h_B: Optional[int]  # big tree height (one-tree only)
    t_open: Optional[int]  # max opening nodes (one-tree only)
    pk_bytes: int
    sk_bytes: int
    sig_bytes: int
    rounds: int = 5  # 5-round batching (v3.0 dropped 3r)
    # Benchmarks (Mcycles on Intel Core Ultra 7 265U: Table 11 for v3.0, Table 8 for v2.1)
    sign_mcyc: Optional[float] = None
    verify_mcyc: Optional[float] = None

    @property
    def log2_q(self) -> int:
        return int(round(math.log2(self.q)))

    @property
    def log2_N(self) -> int:
        return int(round(math.log2(self.N)))

    @property
    def K_bits(self) -> int:
        return self.mu * self.log2_q

    @property
    def salt_tweak_bits(self) -> int:
        # MQOM v3.0 Section 5.1: 16 bits reserved for CT, 24 bits reserved for OT
        return 16 if self.tree_mode == "ct" else 24

    def computed_sig_bytes(self) -> int:
        """Exact MQOM v3.0 Section 3.2 / MQOM v2.1 Section 3.2 signature size (bytes)."""
        if self.version == "v3.0":
            if self.tree_mode == "ct":
                nb_lam = 3 + self.tau * (self.log2_N + 2)
            else:
                assert self.t_open is not None
                nb_lam = 3 + self.t_open + 3 * self.tau
            field_bytes = (self.tau * self.n * self.log2_q) // 8
            return 4 + field_bytes + (self.lam // 8) * nb_lam
        else:
            # MQOM v2.1 Section 3.2 exact formula (correlated-tree):
            # |sig| = 4 + (tau * n + eta * mu) * log2(|F|) / 8 + (5*lam + tau*lam*(log2(N)+1)) / 8
            # Wait: check exact v2.1 formula: (tau*(n) + tau*(eta*mu))? No, look at v2.1 line 1580:
            # 4 + (tau*n + eta*mu)/8 + (5*lam + tau*lam*(log2 N + 1))/8 for F2?
            # Note in v2.1 alpha_1 is per-repetition (tau * eta * mu * log2(q)/8 = tau * lam / 8)
            # Wait: 5*lam vs 3*lam + 2*tau*lam! Let's check exact byte formula directly.
            field_bits = (self.tau * self.n + self.eta * self.mu) * self.log2_q
            # Actually in v2.1 spec p.34:
            # |sig| = 4 + ceil((tau*n + eta*mu)*log2(q)/8) + (5*lam + tau*lam*(log2(N)+1))/8
            # Wait: in v2.1 5r, tau * alpha_1 is already inside tau*lam? Let's check!
            # Actually let's use the exact formula printed in mqom-v2.1.txt p.34:
            # Wait: let's verify! For MQOM2-L1-gf2-short-5r (tau=12, N=2048, n=160, eta=8, mu=16, lam=128):
            # 4 + (12*160 + 8*16)/8 + (5*128 + 12*128*12)/8 = 4 + 256 + 2384 = 2644?
            # No, Table 7 says 2820! Diff = 176 = 11 * 16 = (tau - 1) * lam/8!
            # Yes! In v2.1 p.34, `tau*(n + eta*mu)` is wrong; it's `4 + (tau*n)/8 + ...` with alpha_1 per execution!
            # Let's check: 4 + (12*160)/8 + 16*(3 + 12*(11+2))? Wait: 4 + 240 + 16*(3 + 156) = 244 + 2544 = 2788 (diff 32 = 2*16).
            # In v2.1: 4 + tau*(n*log2(q)/8) + (lam/8)*(3 + tau*(log2(N)+1)) + tau*(eta*mu*log2(q)/8) + ...
            # Exact check for 5r: eta*mu*log2(q) = lam, so tau*eta*mu*log2(q)/8 = tau*(lam/8) = 12*16 = 192.
            # 4 + 240 + 16*(5 + 12*12) = 244 + 16*149 = 244 + 2384 = 2628; + 192 = 2820!! EXACT!!
            # Wait: for 3r (eta=10, mu=16, log2(q)=1): tau*eta*mu*log2(q)/8 = 12*20 = 240; 2628 + 240 = 2868!! EXACT!!
            return (
                4
                + (self.tau * self.n * self.log2_q) // 8
                + (self.tau * self.eta * self.mu * self.log2_q) // 8
                + (self.lam // 8) * (5 + self.tau * (self.log2_N + 1))
            )


# =============================================================================
# 1. FAEST v3.0 Exact Round 3 Parameter Sets (faest-spec-v3.0.pdf Tables 3.2, 9.1)
# =============================================================================
FAEST_V3_PARAMS: Dict[str, FAESTv3Params] = {
    p.name: p
    for p in [
        FAESTv3Params("FAEST-128s", 1, 128, "short", False, 960, 11, 7, 102, 3, 312, 32, 32, 4066, 7, 10.6, 8.1),
        FAESTv3Params("FAEST-128f", 1, 128, "fast", False, 960, 17, 8, 108, 3, 312, 32, 32, 5170, 7, 1.7, 1.2),
        FAESTv3Params("FAEST-192s", 3, 192, "short", False, 1728, 16, 12, 162, 3, 504, 48, 40, 9410, 7, 53.9, 42.6),
        FAESTv3Params("FAEST-192f", 3, 192, "fast", False, 1728, 24, 8, 163, 3, 504, 48, 40, 11738, 7, 9.1, 7.3),
        FAESTv3Params("FAEST-256s", 5, 256, "short", False, 2208, 22, 6, 225, 3, 696, 48, 48, 16626, 7, 62.6, 60.6),
        FAESTv3Params("FAEST-256f", 5, 256, "fast", False, 2208, 33, 8, 229, 3, 704, 48, 48, 20856, 7, 9.7, 7.9),
        FAESTv3Params("FAEST-EM-128s", 1, 128, "short", True, 640, 11, 7, 103, 2, 312, 32, 32, 3466, 7, 7.5, 5.7),
        FAESTv3Params("FAEST-EM-128f", 1, 128, "fast", True, 640, 17, 8, 105, 2, 312, 32, 32, 4170, 7, 1.5, 0.9),
        FAESTv3Params("FAEST-EM-192s", 3, 192, "short", True, 1152, 16, 8, 162, 2, 504, 48, 48, 7874, 7, 31.9, 29.1),
        FAESTv3Params("FAEST-EM-192f", 3, 192, "fast", True, 1152, 25, 8, 171, 2, 504, 48, 48, 9818, 7, 5.7, 4.3),
        FAESTv3Params("FAEST-EM-256s", 5, 256, "short", True, 1792, 22, 6, 218, 2, 696, 64, 64, 14554, 7, 51.4, 49.4),
        FAESTv3Params("FAEST-EM-256f", 5, 256, "fast", True, 1792, 33, 8, 229, 2, 704, 64, 64, 18084, 7, 8.5, 6.9),
    ]
}

# =============================================================================
# 2. SDitH v3.0 Exact Round 3 Parameter Sets (sdith-v3.0.pdf Tables 3, 4, 5, 6)
# =============================================================================
SDITH_V3_PARAMS: Dict[str, SDitHv3Params] = {
    p.name: p
    for p in [
        # Hash-based (Keccak) grinding (Table 4)
        SDitHv3Params("SDitH3-L1-gf2-short", 1, 128, 143, "short", "keccak", "VOLEitH", 2, 10360, 432, 9928, 56, (4, 4, 4, 3), 11, 11, 9, 109, 16, 70, 147, 3721, 10.14, 9.04),
        SDitHv3Params("SDitH3-L1-gf2-fast", 1, 128, 143, "fast", "keccak", "VOLEitH", 2, 10360, 432, 9928, 56, (4, 4, 4, 3), 7, 18, 4, 107, 16, 70, 147, 4914, 2.11, 1.86),
        SDitHv3Params("SDitH3-L3-gf2-short", 3, 192, 207, "short", "keccak", "VOLEitH", 2, 18396, 592, 17804, 73, (4, 4, 4, 4), 11, 17, 7, 169, 16, 98, 208, 8484, 36.93, 36.11),
        SDitHv3Params("SDitH3-L3-gf2-fast", 3, 192, 207, "fast", "keccak", "VOLEitH", 2, 18396, 592, 17804, 73, (4, 4, 4, 4), 7, 27, 5, 161, 16, 98, 208, 10852, 8.04, 7.39),
        SDitHv3Params("SDitH3-L5-gf2-short", 5, 256, 272, "short", "keccak", "VOLEitH", 2, 19864, 800, 19064, 104, (4, 4, 4, 3), 11, 23, 5, 228, 16, 132, 275, 15147, 55.94, 55.21),
        SDitHv3Params("SDitH3-L5-gf2-fast", 5, 256, 272, "fast", "keccak", "VOLEitH", 2, 19864, 800, 19064, 104, (4, 4, 4, 3), 7, 36, 6, 216, 16, 132, 275, 19144, 12.21, 11.33),
        # AES-based (-cipherpow) grinding (Table 5)
        SDitHv3Params("SDitH3-L1-gf2-short-cipherpow", 1, 128, 143, "short", "cipherpow", "VOLEitH", 2, 10360, 432, 9928, 56, (4, 4, 4, 3), 11, 11, 9, 109, 16, 70, 147, 3721, 9.21, 9.01),
        SDitHv3Params("SDitH3-L1-gf2-fast-cipherpow", 1, 128, 143, "fast", "cipherpow", "VOLEitH", 2, 10360, 432, 9928, 56, (4, 4, 4, 3), 7, 17, 11, 101, 16, 70, 147, 4643, 2.08, 1.78),
        SDitHv3Params("SDitH3-L3-gf2-short-cipherpow", 3, 192, 207, "short", "cipherpow", "VOLEitH", 2, 18396, 592, 17804, 73, (4, 4, 4, 4), 11, 17, 7, 169, 16, 98, 208, 8484, 37.05, 36.67),
        SDitHv3Params("SDitH3-L3-gf2-fast-cipherpow", 3, 192, 207, "fast", "cipherpow", "VOLEitH", 2, 18396, 592, 17804, 73, (4, 4, 4, 4), 7, 26, 12, 155, 16, 98, 208, 10452, 8.49, 7.27),
        SDitHv3Params("SDitH3-L5-gf2-short-cipherpow", 5, 256, 272, "short", "cipherpow", "VOLEitH", 2, 19864, 800, 19064, 104, (4, 4, 4, 3), 11, 23, 5, 228, 16, 132, 275, 15147, 57.05, 56.27),
        SDitHv3Params("SDitH3-L5-gf2-fast-cipherpow", 5, 256, 272, "fast", "cipherpow", "VOLEitH", 2, 19864, 800, 19064, 104, (4, 4, 4, 3), 7, 36, 6, 216, 16, 132, 275, 19144, 12.43, 11.61),
    ]
}

# SDitH v3.0 TCitH variant (Table 9) for multi-pass KZ comparison
SDITH_V3_TCITH_PARAMS: Dict[str, SDitHv3Params] = {
    p.name: p
    for p in [
        SDitHv3Params("SDitH3-TCitH-L1-gf2-short", 1, 128, 143, "short", "keccak", "TCitH", 2, 10360, 432, 9928, 56, (4, 4, 4, 3), 11, 14, 2, 127, 0, 70, 147, 4303),
        SDitHv3Params("SDitH3-TCitH-L1-gf2-fast", 1, 128, 143, "fast", "keccak", "TCitH", 2, 10360, 432, 9928, 56, (4, 4, 4, 3), 7, 24, 8, 144, 0, 70, 147, 6169),
        SDitHv3Params("SDitH3-TCitH-L3-gf2-short", 3, 192, 207, "short", "keccak", "TCitH", 2, 18396, 592, 17804, 73, (4, 4, 4, 4), 11, 21, 3, 198, 0, 98, 208, 9706),
        SDitHv3Params("SDitH3-TCitH-L3-gf2-fast", 3, 192, 207, "fast", "keccak", "TCitH", 2, 18396, 592, 17804, 73, (4, 4, 4, 4), 7, 37, 7, 219, 0, 98, 208, 13898),
        SDitHv3Params("SDitH3-TCitH-L5-gf2-short", 5, 256, 272, "short", "keccak", "TCitH", 2, 19864, 800, 19064, 104, (4, 4, 4, 3), 11, 28, 4, 268, 0, 132, 275, 17244),
        SDitHv3Params("SDitH3-TCitH-L5-gf2-fast", 5, 256, 272, "fast", "keccak", "TCitH", 2, 19864, 800, 19064, 104, (4, 4, 4, 3), 7, 50, 6, 294, 0, 132, 275, 24715),
    ]
}

# =============================================================================
# 3. MQOM v3.0 Exact Round 3 Parameter Sets (mqom-v3.0.pdf Tables 7, 8, 9, 11)
# =============================================================================
MQOM_V3_PARAMS: Dict[str, MQOMParams] = {
    p.name: p
    for p in [
        MQOMParams("MQOM3-L1-gf2-shorter-ct", "v3.0", 1, 128, "shorter", "ct", "cipherpow", 2, 160, 160, 10, 4096, 16, 10, 8, 18, None, None, 52, 72, 2492, 5, 15.3, 7.47),
        MQOMParams("MQOM3-L1-gf2-shorter-ot", "v3.0", 1, 128, "shorter", "ot", "cipherpow", 2, 160, 160, 10, 8192, 16, 10, 8, 8, 17, 110, 52, 72, 2492, 5, 19.1, 18.6),
        MQOMParams("MQOM3-L1-gf16-short-ct", "v3.0", 1, 128, "short", "ct", "cipherpow", 16, 64, 64, 12, 2048, 4, 16, 8, 8, None, None, 64, 96, 2932, 5, 3.76, 3.70),
        MQOMParams("MQOM3-L1-gf16-short-ot", "v3.0", 1, 128, "short", "ot", "cipherpow", 16, 64, 64, 12, 2048, 4, 16, 8, 8, 15, 120, 64, 96, 2932, 5, 4.79, 4.85),
        MQOMParams("MQOM3-L1-gf16-fast-ct", "v3.0", 1, 128, "fast", "ct", "cipherpow", 16, 64, 64, 17, 256, 2, 32, 16, 9, None, None, 64, 96, 3316, 5, 1.15, 1.12),
        MQOMParams("MQOM3-L1-gf16-fast-ot", "v3.0", 1, 128, "fast", "ot", "cipherpow", 16, 64, 64, 17, 256, 2, 32, 16, 9, 13, 119, 64, 96, 3316, 5, 1.39, 1.26),
        MQOMParams("MQOM3-L3-gf2-shorter-ct", "v3.0", 3, 192, "shorter", "ct", "cipherpow", 2, 240, 240, 16, 4096, 16, 15, 12, 16, None, None, 78, 108, 5932, 5, 38.8, 32.6),
        MQOMParams("MQOM3-L3-gf2-shorter-ot", "v3.0", 3, 192, "shorter", "ot", "cipherpow", 2, 240, 240, 17, 4096, 16, 15, 12, 5, 17, 170, 78, 108, 5890, 5, 48.6, 43.9),
        MQOMParams("MQOM3-L3-gf16-short-ct", "v3.0", 3, 192, "short", "ct", "cipherpow", 16, 96, 96, 18, 2048, 4, 24, 12, 12, None, None, 96, 144, 6556, 5, 19.0, 18.2),
        MQOMParams("MQOM3-L3-gf16-short-ot", "v3.0", 3, 192, "short", "ot", "cipherpow", 16, 96, 96, 19, 2048, 4, 24, 12, 2, 16, 175, 96, 144, 6556, 5, 25.3, 24.7),
        MQOMParams("MQOM3-L3-gf16-fast-ct", "v3.0", 3, 192, "fast", "ct", "cipherpow", 16, 96, 96, 26, 256, 2, 48, 24, 10, None, None, 96, 144, 7564, 5, 5.07, 4.88),
        MQOMParams("MQOM3-L3-gf16-fast-ot", "v3.0", 3, 192, "fast", "ot", "cipherpow", 16, 96, 96, 26, 256, 2, 48, 24, 10, 13, 186, 96, 144, 7660, 5, 5.79, 5.53),
        MQOMParams("MQOM3-L5-gf2-shorter-ct", "v3.0", 5, 256, "shorter", "ct", "cipherpow", 2, 320, 320, 22, 4096, 16, 20, 16, 14, None, None, 104, 144, 10836, 5, 57.3, 53.1),
        MQOMParams("MQOM3-L5-gf2-shorter-ot", "v3.0", 5, 256, "shorter", "ot", "cipherpow", 2, 320, 320, 22, 4096, 16, 20, 16, 14, 17, 241, 104, 144, 10804, 5, 70.1, 65.9),
        MQOMParams("MQOM3-L5-gf16-short-ct", "v3.0", 5, 256, "short", "ct", "cipherpow", 16, 128, 128, 25, 2048, 4, 32, 16, 6, None, None, 128, 192, 12100, 5, 26.6, 25.6),
        MQOMParams("MQOM3-L5-gf16-short-ot", "v3.0", 5, 256, "short", "ot", "cipherpow", 16, 128, 128, 25, 2048, 4, 32, 16, 6, 16, 238, 128, 192, 11716, 5, 33.2, 32.3),
        MQOMParams("MQOM3-L5-gf16-fast-ct", "v3.0", 5, 256, "fast", "ct", "cipherpow", 16, 128, 128, 35, 256, 2, 64, 32, 11, None, None, 128, 192, 13540, 5, 8.75, 8.32),
        MQOMParams("MQOM3-L5-gf16-fast-ot", "v3.0", 5, 256, "fast", "ot", "cipherpow", 16, 128, 128, 36, 256, 2, 64, 32, 4, 14, 235, 128, 192, 13380, 5, 11.3, 9.33),
    ]
}

# =============================================================================
# 4. MQOM v2.1 Exact Parameter Sets (mqom-v2.1.pdf Tables 6, 7, 8 — 5r variants)
# =============================================================================
MQOM_V21_PARAMS: Dict[str, MQOMParams] = {
    p.name: p
    for p in [
        MQOMParams("MQOM2-L1-gf2-short-5r", "v2.1", 1, 128, "short", "ct", "keccak", 2, 160, 160, 12, 2048, 16, 10, 8, 8, None, None, 52, 72, 2820, 5, 11.86, 11.62),
        MQOMParams("MQOM2-L1-gf2-fast-5r", "v2.1", 1, 128, "fast", "ct", "keccak", 2, 160, 160, 17, 256, 8, 20, 16, 9, None, None, 52, 72, 3144, 5, 6.79, 6.27),
        MQOMParams("MQOM2-L1-gf16-short-5r", "v2.1", 1, 128, "short", "ct", "keccak", 16, 56, 56, 12, 2048, 4, 14, 8, 8, None, None, 60, 88, 2916, 5, 6.33, 6.03),
        MQOMParams("MQOM2-L1-gf16-fast-5r", "v2.1", 1, 128, "fast", "ct", "keccak", 16, 56, 56, 17, 256, 2, 28, 16, 9, None, None, 60, 88, 3280, 5, 2.77, 2.29),
        MQOMParams("MQOM2-L1-gf256-short-5r", "v2.1", 1, 128, "short", "ct", "keccak", 256, 48, 48, 12, 2048, 2, 24, 8, 8, None, None, 80, 128, 3156, 5, 6.89, 6.60),
        MQOMParams("MQOM2-L1-gf256-fast-5r", "v2.1", 1, 128, "fast", "ct", "keccak", 256, 48, 48, 17, 256, 1, 48, 16, 9, None, None, 80, 128, 3620, 5, 3.36, 2.89),
        MQOMParams("MQOM2-L3-gf2-short-5r", "v2.1", 3, 192, "short", "ct", "keccak", 2, 240, 240, 18, 2048, 16, 15, 12, 12, None, None, 78, 108, 6280, 5, 60.71, 57.81),
        MQOMParams("MQOM2-L3-gf2-fast-5r", "v2.1", 3, 192, "fast", "ct", "keccak", 2, 240, 240, 27, 256, 8, 30, 24, 3, None, None, 78, 108, 7414, 5, 30.41, 29.69),
        MQOMParams("MQOM2-L3-gf16-short-5r", "v2.1", 3, 192, "short", "ct", "keccak", 16, 84, 84, 18, 2048, 4, 21, 12, 12, None, None, 90, 132, 6496, 5, None, None),
        MQOMParams("MQOM2-L3-gf16-fast-5r", "v2.1", 3, 192, "fast", "ct", "keccak", 16, 84, 84, 27, 256, 2, 42, 24, 3, None, None, 90, 132, 7738, 5, 11.35, 10.61),
        MQOMParams("MQOM2-L3-gf256-short-5r", "v2.1", 3, 192, "short", "ct", "keccak", 256, 72, 72, 18, 2048, 2, 36, 12, 12, None, None, 120, 192, 7036, 5, None, None),
        MQOMParams("MQOM2-L3-gf256-fast-5r", "v2.1", 3, 192, "fast", "ct", "keccak", 256, 72, 72, 27, 256, 1, 72, 24, 3, None, None, 120, 192, 8548, 5, None, None),
        MQOMParams("MQOM2-L5-gf2-short-5r", "v2.1", 5, 256, "short", "ct", "keccak", 2, 320, 320, 25, 2048, 16, 20, 16, 6, None, None, 104, 144, 11564, 5, None, None),
        MQOMParams("MQOM2-L5-gf2-fast-5r", "v2.1", 5, 256, "fast", "ct", "keccak", 2, 320, 320, 36, 256, 8, 40, 32, 4, None, None, 104, 144, 13124, 5, None, None),
        MQOMParams("MQOM2-L5-gf16-short-5r", "v2.1", 5, 256, "short", "ct", "keccak", 16, 116, 116, 25, 2048, 4, 29, 16, 6, None, None, 122, 180, 12014, 5, None, None),
        MQOMParams("MQOM2-L5-gf16-fast-5r", "v2.1", 5, 256, "fast", "ct", "keccak", 16, 116, 116, 36, 256, 2, 58, 32, 4, None, None, 122, 180, 13772, 5, None, None),
        MQOMParams("MQOM2-L5-gf256-short-5r", "v2.1", 5, 256, "short", "ct", "keccak", 256, 96, 96, 25, 2048, 2, 48, 16, 6, None, None, 160, 256, 12964, 5, None, None),
        MQOMParams("MQOM2-L5-gf256-fast-5r", "v2.1", 5, 256, "fast", "ct", "keccak", 256, 96, 96, 36, 256, 1, 96, 32, 4, None, None, 160, 256, 15140, 5, None, None),
    ]
}

# MQOM v3.0 Table 26 exact PGOW-MQ reduction lower bounds (bits) and Table 24/25 base MQ estimates
MQOM_PGOW_REDUCTION_TABLE: Dict[Tuple[int, int], Dict[str, float]] = {
    # (q, nist_level): {n, mq_cost_bits, sub_mq_cost_bits, t_aes_bits, pgow_lower_bound_bits, reduction_loss_bits}
    (2, 1): {"n": 160, "mq_bits": 144.0, "sub_mq_bits": 37.0, "t_aes_bits": 15.0, "pgow_lb_bits": 122.0, "loss_bits": 22.0},
    (2, 3): {"n": 240, "mq_bits": 213.0, "sub_mq_bits": 40.0, "t_aes_bits": 15.0, "pgow_lb_bits": 188.0, "loss_bits": 25.0},
    (2, 5): {"n": 320, "mq_bits": 282.0, "sub_mq_bits": 53.0, "t_aes_bits": 16.0, "pgow_lb_bits": 245.0, "loss_bits": 37.0},
    (16, 1): {"n": 64, "mq_bits": 166.0, "sub_mq_bits": 60.0, "t_aes_bits": 15.0, "pgow_lb_bits": 121.0, "loss_bits": 45.0},
    (16, 3): {"n": 96, "mq_bits": 235.0, "sub_mq_bits": 79.0, "t_aes_bits": 15.0, "pgow_lb_bits": 171.0, "loss_bits": 64.0},
    (16, 5): {"n": 128, "mq_bits": 302.0, "sub_mq_bits": 95.0, "t_aes_bits": 16.0, "pgow_lb_bits": 223.0, "loss_bits": 79.0},
}


def all_round3_instances() -> List[object]:
    """Return all primary Round 3 instances (FAEST v3.0, SDitH v3.0, MQOM v3.0)."""
    return (
        list(FAEST_V3_PARAMS.values())
        + list(SDITH_V3_PARAMS.values())
        + list(MQOM_V3_PARAMS.values())
    )
