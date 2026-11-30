"""Module 1: Unified Advantage-Normalized SPRP, Multi-User, & Exact Bit-vs-Block
Security Margin Engine for NISTIR 8552 Cryptographic Accordions & Modern AEAD.

Covers:
  - AES-128-GCM / AES-256-GCM (NIST SP 800-38D)
  - HCTR2 / Acc128 (Crowley-Huckleberry-Biggers 2022; NISTIR 8552 2^48-bit / 2^41-block limit)
  - HCTR++ (ePrint 2026/383, Öztürk-Koçak-Yayla; audited w/ Khairallah ePrint 2026/591)
  - CHCTR2 (Cascaded HCTR2, BBBAcc, 2^{2n/3} multi-user VIL-SPRP; EtE O(1) break ePrint 2026/2811)
  - CACH-CHCTR2 (ePrint 2026/2811, Chang-Hiraga-Naito-Sasaki-Sugawara key-committing BBB RAE)
  - BBBAcc Optimal Envelope (2^{3n/4} reference threshold vs NISTIR 8552 >= 2^64-bit / 2^57-block floor)
  - Acc256 (HCTR2[Rijndael-256], 256-bit block / 256-bit key, NISTIR 8552 Acc256)
  - RFC 10032 AEGIS-128L (128b vs 256b tag key-commitment)
  - RFC 10032 AEGIS-256 (128b vs 256b tag key-commitment)

All advantage calculations use 80-digit mpmath arithmetic to avoid float64 underflow on
2^{-128}..2^{-256} probabilities and explicitly separate block counts (sigma) from bit
volumes (D_bits = n * sigma) to prevent the 7-bit (128x) / 8-bit (256x) bit-vs-block error.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Callable

import mpmath as mp

mp.mp.dps = 80


# =============================================================================
# Core Unit Conversions: Exact Bit-vs-Block Accounting
# =============================================================================

def bits_to_blocks_log2(log2_bits: float, block_bits: int) -> float:
    """Convert log2(data_bits) to log2(n-bit blocks): log2(sigma) = log2(D_bits) - log2(n)."""
    return log2_bits - math.log2(block_bits)


def blocks_to_bits_log2(log2_blocks: float, block_bits: int) -> float:
    """Convert log2(n-bit blocks) to log2(data_bits): log2(D_bits) = log2(sigma) + log2(n)."""
    return log2_blocks + math.log2(block_bits)


def bits_to_bytes_str(log2_bits: float) -> str:
    """Human-readable IEC size string from log2(bits)."""
    log2_bytes = log2_bits - 3.0
    units = [
        (80, "YiB"),
        (70, "ZiB"),
        (60, "EiB"),
        (50, "PiB"),
        (40, "TiB"),
        (30, "GiB"),
        (20, "MiB"),
        (10, "KiB"),
        (0, "B"),
    ]
    for exp, name in units:
        if log2_bytes >= exp:
            val = 2.0 ** (log2_bytes - exp)
            if val >= 1e6:
                return f"2^{log2_bytes - exp:.1f} {name}"
            return f"{val:.2f} {name}"
    return f"2^{log2_bytes:.1f} B"


# =============================================================================
# Mode Specification & Exact Advantage Models
# =============================================================================

@dataclass(frozen=True)
class SymmetricModeSpec:
    mode_id: str
    display_name: str
    standard_or_paper: str
    category: str
    block_bits: int
    key_bits: int
    nonce_bits: int  # 0 for tweakable length-preserving SPRP (nonce-free)
    tag_bits: int    # 0 for raw length-preserving SPRP, else AEAD / EtE redundancy tau
    security_regime: str  # "birthday_n/2", "bbb_2n/3", "bbb_3n/4", "aegis_stream"
    nist_single_key_limit_log2_bits: float  # Official standard limit in BITS
    key_commit_cmt1_bits: float
    key_commit_cmt4_bits: float
    key_commit_note: str
    nonce_misuse_behavior: str
    q1_offline_security_bits: float
    q2_superposition_security_bits: float
    notes: str

    @property
    def nist_single_key_limit_log2_blocks(self) -> float:
        return bits_to_blocks_log2(self.nist_single_key_limit_log2_bits, self.block_bits)


MODE_SPECS: list[SymmetricModeSpec] = [
    SymmetricModeSpec(
        mode_id="aes128_gcm",
        display_name="AES-128-GCM",
        standard_or_paper="NIST SP 800-38D (2007)",
        category="AEAD (CTR + GHASH)",
        block_bits=128,
        key_bits=128,
        nonce_bits=96,
        tag_bits=128,
        security_regime="birthday_n/2",
        # SP 800-38D: <= 2^32 random 96-bit IVs (or 2^39-256 bits per message; 2^39 bits = 2^32 blocks total safe cap for single-block messages, 2^43 bits for multi-block; we track 2^39 bits = 2^32 blocks per message / 2^43 bits overall)
        nist_single_key_limit_log2_bits=43.0,  # 2^36 blocks = 2^43 bits (1 TiB) standard SP 800-38D / TLS 1.3 data limit
        key_commit_cmt1_bits=0.0,
        key_commit_cmt4_bits=0.0,
        key_commit_note="O(1) Invisible Salamanders attack (Albertini et al. 2020): 1 linear solve in GF(2^128).",
        nonce_misuse_behavior="CATASTROPHIC: 1 nonce reuse leaks P1^P2 and exact 128-bit GHASH key H -> universal forgery.",
        q1_offline_security_bits=64.0,  # Grover on AES-128 key
        q2_superposition_security_bits=7.0,  # O(n) ~ 128 queries (log2(128)=7) Simon GHASH key recovery (Kaplan et al. 2016)
        notes="96-bit random IV hits 2^-32 birthday collision at only 2^32 messages.",
    ),
    SymmetricModeSpec(
        mode_id="aes256_gcm",
        display_name="AES-256-GCM",
        standard_or_paper="NIST SP 800-38D (2007)",
        category="AEAD (CTR + GHASH)",
        block_bits=128,
        key_bits=256,
        nonce_bits=96,
        tag_bits=128,
        security_regime="birthday_n/2",
        nist_single_key_limit_log2_bits=43.0,  # Still capped by 128-bit block birthday & 96-bit IV!
        key_commit_cmt1_bits=0.0,
        key_commit_cmt4_bits=0.0,
        key_commit_note="O(1) Invisible Salamanders attack (independent of AES-256 key size; algebraic in GHASH).",
        nonce_misuse_behavior="CATASTROPHIC: 1 nonce reuse leaks P1^P2 and exact 128-bit GHASH key H -> universal forgery.",
        q1_offline_security_bits=128.0,  # Grover on 256-bit key (block birthday remains classical 2^64)
        q2_superposition_security_bits=7.0,  # O(n) Simon GHASH H recovery
        notes="Doubling key to 256 bits fixes multi-user key search (224b at u=2^32) & Q1 Grover, NOT 96b IV or CMT-1.",
    ),
    SymmetricModeSpec(
        mode_id="hctr2_acc128",
        display_name="HCTR2 (Acc128, AES-256)",
        standard_or_paper="Crowley-Huckleberry-Biggers (ToSC 2022) / NISTIR 8552 Acc128",
        category="Wide-Block VIL-SPRP Accordion (POLYVAL + XCTR)",
        block_bits=128,
        key_bits=256,
        nonce_bits=0,
        tag_bits=128,  # When used with EtE_P/EtE_A tau=128 zero padding
        security_regime="birthday_n/2",
        nist_single_key_limit_log2_bits=48.0,  # NISTIR 8552 Acc128: 2^48 BITS = 2^41 128-bit blocks (32 TiB)
        key_commit_cmt1_bits=42.67,  # CRYPTO 2026 ("Key Committing Security of HCTR2, Revisited"): O(2^{max(tau/3, tau-n)}) = 2^{42.7} for EtE_A (tau=128); 64b for EtE_P
        key_commit_cmt4_bits=42.67,
        key_commit_note="CRYPTO 2026 (Chang et al.): single-key EtE_A-HCTR2 (tau=128) has O(2^{tau/3})=2^{42.7} CMT attack (< 64b birthday); EtE_P stays ~64b.",
        nonce_misuse_behavior="NONCE-FREE / TWEAK-REUSE SAFE (VIL-SPRP): repeating (T, M) only leaks equality M1 == M2.",
        q1_offline_security_bits=64.0,  # Q1 block collision / BHT on 128-bit POLYVAL internal state (Grover key is 128b)
        q2_superposition_security_bits=8.0,  # 2*O(n) ~ 256 Q2 Simon queries recover exact 128-bit POLYVAL key H & break SPRP
        notes="Exact Crowley et al. Theorem 1 bound: (3*sigma^2 + 2*q*sigma + q^2 + 7*sigma + 2) / 2^(n+1). At NISTIR 8552 2^48-bit (2^41-block) cap, Adv = 2^-45.4.",
    ),
    SymmetricModeSpec(
        mode_id="hctr_pp",
        display_name="HCTR++ (BBBAcc, AES-256)",
        standard_or_paper="Öztürk-Koçak-Yayla (ePrint 2026/383) + Khairallah fix (ePrint 2026/591)",
        category="Beyond-Birthday Wide-Block Accordion (Re-keyed + 2n-bit AXU)",
        block_bits=128,
        key_bits=256,
        nonce_bits=0,
        tag_bits=128,
        security_regime="bbb_2n/3",
        nist_single_key_limit_log2_bits=64.0,  # NISTIR 8552 BBBAcc floor: >= 2^64 BITS = 2^57 128-bit blocks (2 EiB)
        key_commit_cmt1_bits=0.0,
        key_commit_cmt4_bits=0.0,
        key_commit_note="ePrint 2026/2811: multi-key EtE BBB accordions with independent hash/re-key degrees of freedom suffer O(1) key-committing attacks without CACH.",
        nonce_misuse_behavior="NONCE-FREE / TWEAK-REUSE SAFE (BBB VIL-SPRP); NOTE: v1 spec had decryption-inversion flaw (Khairallah ePrint 2026/591), patched in v2.",
        q1_offline_security_bits=85.33,  # BBB 2n/3 state barrier against Q1 collision; 128b Grover on 256b key
        q2_superposition_security_bits=8.0,  # Q2 superposition queries expose linear AXU/tweak period
        notes="Fresh re-keying + 2n-bit eps-AXU hash lifts SPRP beyond 2^64 blocks to ~2^{2n/3} = 2^{85.3} blocks.",
    ),
    SymmetricModeSpec(
        mode_id="chctr2_ete",
        display_name="EtE-CHCTR2 (BBBAcc, 2x AES-256)",
        standard_or_paper="Cascaded HCTR2 (ePrint 2026/085) / EtE attack (ePrint 2026/2811)",
        category="Cascaded Beyond-Birthday Accordion (EtE wrapper)",
        block_bits=128,
        key_bits=256,  # Two independent 128-bit or 256-bit layer keys (K1, K2)
        nonce_bits=0,
        tag_bits=128,
        security_regime="bbb_2n/3",
        nist_single_key_limit_log2_bits=64.0,  # NISTIR 8552 BBBAcc: >= 2^64 BITS = 2^57 128-bit blocks
        key_commit_cmt1_bits=0.0,
        key_commit_cmt4_bits=0.0,
        key_commit_note="ePrint 2026/2811 ('More Keys, Less Commitment'): O(1) CMT attack via 2-key (K1,K2)<->(K2,K1) commutative head invariance + 2x2 Vandermonde solve (live-verified!).",
        nonce_misuse_behavior="NONCE-FREE / TWEAK-REUSE SAFE (BBB VIL-SPRP up to 2^{2n/3} = 2^{85.3} blocks), but EtE key commitment collapses to O(1)!",
        q1_offline_security_bits=85.33,
        q2_superposition_security_bits=8.0,  # Layer-wise Q2 superposition period exposure
        notes="Demonstrates the core paradox of ePrint 2026/2811: adding a second key boosts SPRP from 2^64 to 2^85.3 blocks while collapsing EtE key-commitment to O(1).",
    ),
    SymmetricModeSpec(
        mode_id="cach_chctr2",
        display_name="CACH-CHCTR2 (BBB RAE, AES-256)",
        standard_or_paper="Chang-Hiraga-Naito-Sasaki-Sugawara (ePrint 2026/2811)",
        category="Key-Committing BBB Robust AE (CACH black-box transform)",
        block_bits=128,
        key_bits=256,
        nonce_bits=0,
        tag_bits=256,  # Optimal CMT-4 = tau/2 = 128 bits with 256-bit committing tag (or 64b with 128-bit tag)
        security_regime="bbb_2n/3",
        nist_single_key_limit_log2_bits=64.0,  # Meets NISTIR 8552 BBBAcc >= 2^64 bits = 2^57 blocks
        key_commit_cmt1_bits=128.0,  # Optimal tau/2 for tau=256 (64b for tau=128)
        key_commit_cmt4_bits=128.0,
        key_commit_note="ePrint 2026/2811: CACH black-box transform binds (K, T, C) with an AES-based committing tag, restoring optimal tau/2 CMT-4 security (128b at tau=256, 64b at tau=128).",
        nonce_misuse_behavior="FULL RAE / NONCE-MISUSE RESISTANT + BBB multi-user SPRP (2^{2n/3}) + optimal key-commitment.",
        q1_offline_security_bits=85.33,
        q2_superposition_security_bits=64.0,  # Committing tag hash resists trivial linear period on tag; underlying 128b mode still Q2-limited
        notes="Eliminates EtE zero-padding overhead on short messages and defeats O(1) multi-key commitment attacks.",
    ),
    SymmetricModeSpec(
        mode_id="bbbacc_3n4",
        display_name="BBBAcc-3n/4 Reference Envelope",
        standard_or_paper="NISTIR 8552 BBBAcc High-Margin Envelope (3n/4 = 96b blocks)",
        category="Theoretical BBB Accordion Benchmark (2^{3n/4})",
        block_bits=128,
        key_bits=256,
        nonce_bits=0,
        tag_bits=256,
        security_regime="bbb_3n/4",
        nist_single_key_limit_log2_bits=80.0,  # At Adv=2^-32, sigma^4/2^{3n} <= 2^-32 => sigma <= 2^88 blocks = 2^95 bits; conservative 2^80 bits = 2^73 blocks
        key_commit_cmt1_bits=128.0,
        key_commit_cmt4_bits=128.0,
        key_commit_note="Requires CACH-style explicit commitment wrapper; multi-key EtE would collapse to O(1).",
        nonce_misuse_behavior="NONCE-FREE / TWEAK-REUSE SAFE (3n/4 = 96-bit block threshold).",
        q1_offline_security_bits=96.0,
        q2_superposition_security_bits=64.0,
        notes="Reference upper-tier BBB envelope (sigma^4 / 2^{3n}) contrasting 2n/3 vs 3n/4 vs Acc256.",
    ),
    SymmetricModeSpec(
        mode_id="acc256_rijndael256",
        display_name="Acc256 (HCTR2[Rijndael-256])",
        standard_or_paper="NISTIR 8552 Acc256 + SoK: Rijndael-256 (ePrint 2026/1035)",
        category="256-Bit Wide-Block Accordion (256b block, 256b key)",
        block_bits=256,
        key_bits=256,
        nonce_bits=0,
        tag_bits=256,  # With 256-bit committing redundancy / CACH
        security_regime="birthday_n/2",
        nist_single_key_limit_log2_bits=104.0,  # 2^96 256-bit blocks = 2^104 bits -> Adv = 2^-62.4 (conservative NISTIR 8552 Acc256 tier; Adv=2^-32 allows 2^111.7 blocks = 2^119.7 bits!)
        key_commit_cmt1_bits=128.0,  # Single-key EtE_P tau=256 gives tau/2=128b; EtE_A gives tau/3=85.3b; CACH gives 128b
        key_commit_cmt4_bits=128.0,
        key_commit_note="Single-key 256-bit block avoids multi-key BBB commitment trap! EtE_P (tau=256) or CACH gives 128b CMT-4 (EtE_A drops to tau/3=85.3b per CRYPTO 2026).",
        nonce_misuse_behavior="NONCE-FREE / TWEAK-REUSE SAFE + 128-bit single-key birthday bound (2^128 blocks = 2^136 bits)!",
        q1_offline_security_bits=128.0,  # Grover=128b, BHT/CNS birthday=128b (or 2^{n/3}=85.3b ONLY if idealized FX/EM; full Rijndael-256 Q1 SPRP >= 128b!)
        q2_superposition_security_bits=9.0,  # Still O(n)=O(256) in unphysical Q2 superposition model (POLYVAL-256 linear tweak period)
        notes="Single-key 256-bit block achieves 128b birthday, 224b mu-security (u=2^32), 128b Q1 security, without multi-key commitment collapse.",
    ),
    SymmetricModeSpec(
        mode_id="aegis_128l_t128",
        display_name="AEGIS-128L (128-bit tag)",
        standard_or_paper="IRTF CFRG RFC 10032 (2026)",
        category="AES-Round AEAD (1024-bit state, 128b key/nonce, 128b tag)",
        block_bits=256,  # 32-byte (256-bit) rate per step
        key_bits=128,
        nonce_bits=128,
        tag_bits=128,
        security_regime="aegis_stream",
        nist_single_key_limit_log2_bits=64.0,  # RFC 10032: up to 2^61 bytes (2^64 bits) per message; random 128b nonce safe to 2^48 msgs at 2^-32
        key_commit_cmt1_bits=64.0,  # RFC 10032: 128-bit tag yields 2^64 birthday key-commitment
        key_commit_cmt4_bits=64.0,
        key_commit_note="RFC 10032: 128-bit tag gives birthday-bound ~64-bit key/nonce commitment (vulnerable to 2^64 multi-key collision).",
        nonce_misuse_behavior="CATASTROPHIC: strict nonce-respecting required; nonce reuse leaks P1^P2 and exposes internal AES-round state.",
        q1_offline_security_bits=64.0,  # Grover on 128-bit key
        q2_superposition_security_bits=64.0,  # Non-linear 1024-bit AES-round sponge absorption avoids trivial linear GHASH/CBC-MAC Q2 Simon period
        notes="128-bit nonce fixes AES-GCM's 96-bit random-IV cliff (2^48 vs 2^32 msgs), but 128b key limits mu-security (96b at u=2^32) & Grover (64b).",
    ),
    SymmetricModeSpec(
        mode_id="aegis_128l_t256",
        display_name="AEGIS-128L (256-bit tag)",
        standard_or_paper="IRTF CFRG RFC 10032 (2026)",
        category="AES-Round AEAD (1024-bit state, 128b key/nonce, 256b tag)",
        block_bits=256,
        key_bits=128,
        nonce_bits=128,
        tag_bits=256,
        security_regime="aegis_stream",
        nist_single_key_limit_log2_bits=64.0,
        key_commit_cmt1_bits=128.0,  # RFC 10032: 256-bit tag lifts key-commitment from 64b to 128b!
        key_commit_cmt4_bits=128.0,
        key_commit_note="RFC 10032 recommended config for key-commitment: 256-bit tag boosts CMT-1/CMT-4 from 64b -> 128b (matching key size).",
        nonce_misuse_behavior="CATASTROPHIC: strict nonce-respecting required; nonce reuse leaks P1^P2 and exposes internal AES-round state.",
        q1_offline_security_bits=64.0,  # Still bounded by 128-bit key under Grover
        q2_superposition_security_bits=64.0,
        notes="256-bit tag doubles key-commitment from 64b to 128b with negligible throughput overhead, while forgery stays capped by 128b key.",
    ),
    SymmetricModeSpec(
        mode_id="aegis_256_t128",
        display_name="AEGIS-256 (128-bit tag)",
        standard_or_paper="IRTF CFRG RFC 10032 (2026)",
        category="AES-Round AEAD (768-bit state, 256b key/nonce, 128b tag)",
        block_bits=128,  # 16-byte (128-bit) rate per step
        key_bits=256,
        nonce_bits=256,
        tag_bits=128,
        security_regime="aegis_stream",
        nist_single_key_limit_log2_bits=64.0,  # Up to 2^61 bytes/msg; 256-bit random nonce has effectively zero collision risk (< 2^-128 up to 2^64 msgs)
        key_commit_cmt1_bits=64.0,  # STILL capped at 64b by the 128-bit tag!
        key_commit_cmt4_bits=64.0,
        key_commit_note="WARNING (RFC 10032): Even with 256-bit key & 256-bit nonce, truncating tag to 128 bits caps key-commitment at 64 bits (birthday on tag)!",
        nonce_misuse_behavior="CATASTROPHIC on nonce reuse, though 256-bit random nonce eliminates accidental collision risk.",
        q1_offline_security_bits=128.0,  # 256-bit key -> 128b Grover; forgery 128b classical / 64b quantum tag search if unkeyed
        q2_superposition_security_bits=128.0,
        notes="256b key & 256b nonce give 224b mu-security (u=2^32), but 128b tag creates an unnecessary 64b key-commitment bottleneck.",
    ),
    SymmetricModeSpec(
        mode_id="aegis_256_t256",
        display_name="AEGIS-256 (256-bit tag)",
        standard_or_paper="IRTF CFRG RFC 10032 (2026)",
        category="AES-Round AEAD (768-bit state, 256b key/nonce, 256b tag)",
        block_bits=128,
        key_bits=256,
        nonce_bits=256,
        tag_bits=256,
        security_regime="aegis_stream",
        nist_single_key_limit_log2_bits=64.0,
        key_commit_cmt1_bits=128.0,  # Full 128-bit key-commitment!
        key_commit_cmt4_bits=128.0,
        key_commit_note="RFC 10032 optimal AEAD profile: 256-bit key, 256-bit nonce, 256-bit tag -> 256b forgery, 128b key-commitment, 128b Q1 Grover.",
        nonce_misuse_behavior="CATASTROPHIC on nonce reuse (strict nonce-respecting), but 256-bit random nonce makes random collision infeasible (2^112 msgs @ 2^-32).",
        q1_offline_security_bits=128.0,
        q2_superposition_security_bits=128.0,
        notes="Full 256-bit forgery + 128-bit key-commitment + 256-bit random-nonce safety + 224-bit multi-user security (u=2^32).",
    ),
]


# =============================================================================
# Exact Advantage Formulas (mpmath 80-digit)
# =============================================================================

def sprp_or_aead_advantage(
    spec: SymmetricModeSpec,
    log2_sigma: float,
    log2_q: float | None = None,
    assume_random_nonce: bool = False,
) -> mp.mpf:
    """Compute exact single-user distinguishing/collision advantage Adv(q, sigma) in mpmath.

    Args:
      spec: Mode specification.
      log2_sigma: log2 of total processed blocks (in units of spec.block_bits).
      log2_q: log2 of query/message count (defaults to max(0, log2_sigma - 5), i.e., 32-block avg msgs,
              capped <= log2_sigma).
      assume_random_nonce: If True and spec.nonce_bits > 0, include random-IV birthday term q^2 / 2^{|N|+1}.
    """
    sigma = mp.power(2, mp.mpf(log2_sigma))
    if log2_q is None:
        log2_q = max(0.0, log2_sigma - 5.0)
    q = mp.power(2, mp.mpf(min(log2_q, log2_sigma)))
    n = spec.block_bits

    if spec.mode_id in ("hctr2_acc128", "acc256_rijndael256"):
        # Exact Crowley-Huckleberry-Biggers (ToSC 2022) Theorem 1:
        # Adv <= (3*sigma^2 + 2*q*sigma + q^2 + 7*sigma + 2) / 2^{n+1}
        adv = (3 * sigma**2 + 2 * q * sigma + q**2 + 7 * sigma + 2) / mp.power(2, n + 1)
    elif spec.mode_id in ("aes128_gcm", "aes256_gcm"):
        # SP 800-38D CTR + GHASH single-user birthday bound (PRP->PRF switching + counter overlap):
        # Adv_conf <= sigma^2 / 2^{n+1}; if random 96-bit nonce, add q*(q-1)/2^{|N|+1}
        adv = (sigma**2) / mp.power(2, n + 1)
        if assume_random_nonce and spec.nonce_bits > 0:
            adv += (q * max(mp.mpf(0), q - 1)) / mp.power(2, spec.nonce_bits + 1)
    elif spec.security_regime == "bbb_2n/3":
        # Cascaded / Re-keyed BBB Accordion (CHCTR2 / HCTR++ / CACH-CHCTR2):
        # Dominant beyond-birthday term: c * sigma^3 / 2^{2n} (taking conservative constant c = 4)
        # plus linear term sigma / 2^n
        adv = (4 * sigma**3) / mp.power(2, 2 * n) + sigma / mp.power(2, n)
    elif spec.security_regime == "bbb_3n/4":
        # Higher-tier 3n/4 BBB Accordion envelope:
        # Dominant term: 4 * sigma^4 / 2^{3n} + sigma / 2^n
        adv = (4 * sigma**4) / mp.power(2, 3 * n) + sigma / mp.power(2, n)
    elif spec.security_regime == "aegis_stream":
        # AEGIS-128L (1024-bit state, 128-bit key/nonce) and AEGIS-256 (768-bit state, 256-bit key/nonce):
        # No 128-bit PRP->PRF birthday cliff on message blocks; bounded by key-size/internal-state
        # collision & random-nonce collision q^2 / 2^{|N|+1} + sigma / 2^{key_bits}
        # Note: Linear bias of AEGIS-128L (Minaud 2014) is ~2^{-140} (beyond 2^128 key);
        # practical single-key distinguishing bound is dominated by random-nonce collision when random IVs are used,
        # or 2^{-key_bits} * sigma for deterministic nonces.
        adv = sigma / mp.power(2, spec.key_bits)
        if assume_random_nonce and spec.nonce_bits > 0:
            adv += (q * max(mp.mpf(0), q - 1)) / mp.power(2, spec.nonce_bits + 1)
    else:
        raise ValueError(f"Unknown regime: {spec.security_regime}")

    return min(mp.mpf(1), adv)


def solve_max_log2_blocks_for_advantage(
    spec: SymmetricModeSpec,
    target_log2_adv: float,
    assume_random_nonce: bool = False,
) -> float:
    """Invert Adv(sigma) == 2^{target_log2_adv} via binary search in log2(sigma)."""
    target = mp.power(2, mp.mpf(target_log2_adv))
    lo = 0.0
    hi = 260.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        val = sprp_or_aead_advantage(spec, mid, assume_random_nonce=assume_random_nonce)
        if val <= target:
            lo = mid
        else:
            hi = mid
    return lo


def multi_user_effective_key_bits(spec: SymmetricModeSpec, log2_users: float) -> float:
    """Multi-user generic key-recovery security: max(0, key_bits - log2(u)) (Biham / BT16 bound)."""
    return max(0.0, float(spec.key_bits) - log2_users)


def multi_user_data_advantage(
    spec: SymmetricModeSpec,
    log2_users: float,
    log2_sigma_per_user: float,
    assume_random_nonce: bool = False,
) -> mp.mpf:
    """Multi-user data advantage across u independent users each processing sigma_1 blocks:
    Adv_mu(u, sigma_1) <= min(1, u * Adv_su(sigma_1)).
    """
    u = mp.power(2, mp.mpf(log2_users))
    su = sprp_or_aead_advantage(spec, log2_sigma_per_user, assume_random_nonce=assume_random_nonce)
    return min(mp.mpf(1), u * su)


# =============================================================================
# Comprehensive Evaluation & Bit-vs-Block Trap Analysis
# =============================================================================

def evaluate_all_security_margins() -> dict:
    """Compute complete advantage-normalized single-user, multi-user, bit-vs-block,
    key-commitment, and Q1/Q2 security margin tables for all 11 mode configurations.
    """
    target_adv_exps = [-32.0, -48.0, -64.0]
    user_scales = [0.0, 20.0, 32.0, 40.0]

    mode_rows = []
    for spec in MODE_SPECS:
        # Exact advantage at official NIST/RFC single-key limit (using true BLOCK count!)
        limit_log2_blocks = spec.nist_single_key_limit_log2_blocks
        adv_at_limit = sprp_or_aead_advantage(spec, limit_log2_blocks, assume_random_nonce=False)
        log2_adv_at_limit = float(mp.log(adv_at_limit, 2)) if adv_at_limit > 0 else -999.0

        # Also evaluate random-nonce limit for AEAD modes
        adv_at_limit_rand_iv = sprp_or_aead_advantage(spec, limit_log2_blocks, assume_random_nonce=True)
        log2_adv_at_limit_rand_iv = float(mp.log(adv_at_limit_rand_iv, 2)) if adv_at_limit_rand_iv > 0 else -999.0

        # Advantage-normalized max data limits in BOTH blocks and bits!
        normalized_limits = {}
        for eps_exp in target_adv_exps:
            max_blk = solve_max_log2_blocks_for_advantage(spec, eps_exp, assume_random_nonce=False)
            max_bits = blocks_to_bits_log2(max_blk, spec.block_bits)
            max_blk_rand = solve_max_log2_blocks_for_advantage(spec, eps_exp, assume_random_nonce=True)
            max_bits_rand = blocks_to_bits_log2(max_blk_rand, spec.block_bits)
            normalized_limits[f"eps_2e{int(eps_exp)}"] = {
                "max_log2_blocks": round(max_blk, 2),
                "max_log2_bits": round(max_bits, 2),
                "human_size": bits_to_bytes_str(max_bits),
                "random_nonce_max_log2_blocks": round(max_blk_rand, 2),
                "random_nonce_max_log2_bits": round(max_bits_rand, 2),
                "random_nonce_human_size": bits_to_bytes_str(max_bits_rand),
            }

        # Multi-user effective key security & mu data advantage at u users
        mu_table = {}
        for log2_u in user_scales:
            key_bits_mu = multi_user_effective_key_bits(spec, log2_u)
            # Total fleet data advantage if each of u users hits 2^32 blocks (64 GiB for 128b blocks)
            adv_mu_32 = multi_user_data_advantage(spec, log2_u, 32.0, assume_random_nonce=False)
            mu_table[f"u_2e{int(log2_u)}"] = {
                "effective_key_bits": round(key_bits_mu, 2),
                "log2_mu_data_adv_at_2e32_blk_per_user": round(
                    float(mp.log(adv_mu_32, 2)) if adv_mu_32 > 0 else -999.0, 2
                ),
            }

        # Curve points for plotting: log2(bits) from 32 to 128 in steps of 4
        curve_bits = list(range(32, 132, 4))
        curve_log2_adv_det = []
        curve_log2_adv_rand = []
        for b in curve_bits:
            blk = bits_to_blocks_log2(float(b), spec.block_bits)
            a_det = sprp_or_aead_advantage(spec, blk, assume_random_nonce=False)
            a_rnd = sprp_or_aead_advantage(spec, blk, assume_random_nonce=True)
            curve_log2_adv_det.append(round(float(mp.log(a_det, 2)) if a_det > 0 else -300.0, 2))
            curve_log2_adv_rand.append(round(float(mp.log(a_rnd, 2)) if a_rnd > 0 else -300.0, 2))

        row = {
            **asdict(spec),
            "nist_single_key_limit_log2_blocks": round(limit_log2_blocks, 2),
            "nist_single_key_limit_human": bits_to_bytes_str(spec.nist_single_key_limit_log2_bits),
            "log2_adv_at_nist_limit": round(log2_adv_at_limit, 2),
            "log2_adv_at_nist_limit_random_nonce": round(log2_adv_at_limit_rand_iv, 2),
            "normalized_limits": normalized_limits,
            "multi_user": mu_table,
            "curve_log2_bits": curve_bits,
            "curve_log2_adv_deterministic": curve_log2_adv_det,
            "curve_log2_adv_random_nonce": curve_log2_adv_rand,
        }
        mode_rows.append(row)

    # Exact Bit-vs-Block Conversion Trap Analysis (NISTIR 8552 Acc128 & BBBAcc)
    hctr2_spec = next(s for s in MODE_SPECS if s.mode_id == "hctr2_acc128")
    chctr2_spec = next(s for s in MODE_SPECS if s.mode_id == "chctr2_ete")
    acc256_spec = next(s for s in MODE_SPECS if s.mode_id == "acc256_rijndael256")

    adv_hctr2_true_2p41_blk = sprp_or_aead_advantage(hctr2_spec, 41.0)
    adv_hctr2_confused_2p48_blk = sprp_or_aead_advantage(hctr2_spec, 48.0)
    ratio_hctr2 = adv_hctr2_confused_2p48_blk / adv_hctr2_true_2p41_blk

    adv_chctr2_true_2p57_blk = sprp_or_aead_advantage(chctr2_spec, 57.0)
    adv_chctr2_confused_2p64_blk = sprp_or_aead_advantage(chctr2_spec, 64.0)
    ratio_chctr2 = adv_chctr2_confused_2p64_blk / adv_chctr2_true_2p57_blk

    bit_vs_block_trap = {
        "description": (
            "NISTIR 8552 specifies operational data caps in BITS (2^48 bits for Acc128, >= 2^64 bits for BBBAcc), "
            "whereas academic SPRP theorems (Crowley et al., CHCTR2, HCTR++) parameterize advantage in n-bit BLOCKS (sigma). "
            "Confusing bits with 128-bit blocks shifts data by 2^7 = 128x, inflating quadratic advantage by 2^14 = 16,384x "
            "and cubic BBB advantage by 2^21 = 2,097,152x."
        ),
        "acc128_hctr2": {
            "nistir_8552_bits_log2": 48.0,
            "true_blocks_log2": 41.0,
            "true_size": bits_to_bytes_str(48.0),
            "true_log2_adv": round(float(mp.log(adv_hctr2_true_2p41_blk, 2)), 2),
            "confused_blocks_log2": 48.0,
            "confused_size": bits_to_bytes_str(55.0),
            "confused_log2_adv": round(float(mp.log(adv_hctr2_confused_2p48_blk, 2)), 2),
            "advantage_inflation_factor": round(float(ratio_hctr2), 1),
            "advantage_inflation_log2": round(float(mp.log(ratio_hctr2, 2)), 2),
        },
        "bbbacc_chctr2": {
            "nistir_8552_bits_log2": 64.0,
            "true_blocks_log2": 57.0,
            "true_size": bits_to_bytes_str(64.0),
            "true_log2_adv": round(float(mp.log(adv_chctr2_true_2p57_blk, 2)), 2),
            "confused_blocks_log2": 64.0,
            "confused_size": bits_to_bytes_str(71.0),
            "confused_log2_adv": round(float(mp.log(adv_chctr2_confused_2p64_blk, 2)), 2),
            "advantage_inflation_factor": round(float(ratio_chctr2), 1),
            "advantage_inflation_log2": round(float(mp.log(ratio_chctr2, 2)), 2),
        },
        "acc256_rijndael256": {
            "block_bits": 256,
            "bits_per_block_log2": 8.0,
            "quadratic_inflation_factor": 65536,
            "max_log2_blocks_at_2e_minus32": round(
                solve_max_log2_blocks_for_advantage(acc256_spec, -32.0), 2
            ),
            "max_log2_bits_at_2e_minus32": round(
                blocks_to_bits_log2(solve_max_log2_blocks_for_advantage(acc256_spec, -32.0), 256), 2
            ),
        },
    }

    # RFC 10032 AEGIS-128L vs AEGIS-256 128b vs 256b Tag Key-Commitment Summary
    aegis_comparison = {
        "AEGIS-128L (128b tag)": {
            "key_bits": 128, "nonce_bits": 128, "state_bits": 1024, "tag_bits": 128,
            "forgery_bits": 128, "key_commit_bits": 64, "mu_2p32_key_bits": 96,
            "random_nonce_2e_minus32_log2_msgs": 48.5,
        },
        "AEGIS-128L (256b tag)": {
            "key_bits": 128, "nonce_bits": 128, "state_bits": 1024, "tag_bits": 256,
            "forgery_bits": 128, "key_commit_bits": 128, "mu_2p32_key_bits": 96,
            "random_nonce_2e_minus32_log2_msgs": 48.5,
        },
        "AEGIS-256 (128b tag)": {
            "key_bits": 256, "nonce_bits": 256, "state_bits": 768, "tag_bits": 128,
            "forgery_bits": 128, "key_commit_bits": 64, "mu_2p32_key_bits": 224,
            "random_nonce_2e_minus32_log2_msgs": 112.5,
        },
        "AEGIS-256 (256b tag)": {
            "key_bits": 256, "nonce_bits": 256, "state_bits": 768, "tag_bits": 256,
            "forgery_bits": 256, "key_commit_bits": 128, "mu_2p32_key_bits": 224,
            "random_nonce_2e_minus32_log2_msgs": 112.5,
        },
    }

    return {
        "modes": mode_rows,
        "bit_vs_block_trap": bit_vs_block_trap,
        "rfc10032_aegis_comparison": aegis_comparison,
    }


if __name__ == "__main__":
    import json
    res = evaluate_all_security_margins()
    print(json.dumps(res["bit_vs_block_trap"], indent=2))
    for m in res["modes"]:
        lim32 = m["normalized_limits"]["eps_2e-32"]
        print(
            f"{m['display_name']:32s} | NIST cap: 2^{m['nist_single_key_limit_log2_bits']:.0f}b "
            f"(2^{m['nist_single_key_limit_log2_blocks']:.0f} blk, Adv=2^{m['log2_adv_at_nist_limit']:.1f}) | "
            f"eps=2^-32: 2^{lim32['max_log2_blocks']:.1f} blk / 2^{lim32['max_log2_bits']:.1f}b | "
            f"CMT-4: {m['key_commit_cmt4_bits']:.1f}b | mu(2^32): {m['multi_user']['u_2e32']['effective_key_bits']:.0f}b"
        )
