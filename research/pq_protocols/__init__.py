"""Post-Quantum Protocol & Composite Standard Cryptanalysis Suite.

Four verifiable CPU-only pillars:
1. Signal SPQR Triple Ratchet (Oct 2025) discrete-event simulator & GF(2^16)
   Reed-Solomon erasure-code Braid PCS healing-delay analysis.
2. PQ-MLS / RFC 9420 TreeKEM & ETK (ePrint 2025/229) formal/computational model
   of external-commit PCS degradation, blanking/resolution blowup, and EUF-vs-SUF
   tree-integrity requirements.
3. RFC 10073 Parallel Composite Signatures (ML-DSA + ECDSA/Ed25519) vs CFRG
   nested/bound hybrids (Mothma, Silithium) live CPU cryptanalytic PoCs.
4. draft-ietf-hpke-pq (-03 to -05) & real FIPS 203 ML-KEM-768 expanded-key
   MAL-BIND (ePrint 2024/523) + X-Wing propagation + multi-recipient AES-GCM
   key-commitment collision audit.
"""
