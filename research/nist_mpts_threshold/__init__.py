"""NIST IR 8214C (Jan 2026) Multi-Party Threshold Signatures (MPTS) Cryptanalysis Suite.

Covers classical threshold Schnorr (FROST2/FROST2+ RFC 9591, MuSig2 BIP-327) and
threshold ECDSA (DKLs23, CGGMP21):
  1. Exact ROS algebraic solver, Wagner k-tree, binding-factor defenses, and
     FROST2 (TS-SUF-2) vs. FROST2+ (TS-SUF-4) rogue-token malleability.
  2. Quantitative DKLs23 split-view statistical vs. computational UC audit
     (Segev 2026/929) and CGGMP21 Paillier slack / small-factor (BitForge) audit.
  3. Live CPU HNP / LLL / BKZ biased-nonce ECDSA key-recovery experiments on
     secp256k1 and NIST P-256.
  4. SymPy symbolic verification and adversarial self-audit engine.
"""

__all__ = [
    "ec_curves",
    "ros_wagner_schnorr",
    "dkls23_cggmp21_audit",
    "hnp_lattice_ecdsa",
    "symbolic_and_audit",
]
