"""Pillar 2: PQ-MLS / RFC 9420 TreeKEM & ETK (ePrint 2025/229) Formal & Computational Model.

Implements:
1. Exact RFC 9420 Left-Balanced Binary Tree (LBBT) indexing, direct_path, copath,
   recursive blank-node resolution, unmerged_leaves, and key schedule.
2. Exact ETK (Cremers, Gunsay, Wesselkamp, Zhao, ePrint 2025/229) compromise-taint
   tracking quantifying:
   - External-commit PCS healing-window expansion vs internal-only TreeKEM
     (exact analytic match to N * H_k / (1 - f_ext) and growing-group amplification)
   - Blanking / unmerged-leaf resolution blowup and PQ-MLS bandwidth explosion
     (X25519 vs ML-KEM-768 vs X-Wing) across N in {16, 64, 256, 1024}
   - ETK vs ETK^PSK immediate epoch-secret & external_secret healing verification.
3. Live RFC 9420 EUF-CMA vs SUF-CMA tree-integrity PoC demonstrating ProposalRef
   and confirmed_transcript_hash / epoch_secret group split under ECDSA-P256 and
   RFC 10073 parallel composite signatures vs strict Ed25519, Mothma, Silithium,
   and Dual-SUF-Hybrid.
"""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from research.pq_protocols.composite_signatures import (
    ED_L,
    RFC10073_DOMAIN_MLDSA65_ED25519,
    dual_suf_hybrid_sign,
    dual_suf_hybrid_verify,
    ecdsa_p256_malleate,
    ecdsa_p256_sign,
    ecdsa_p256_verify,
    ecdsa_sig_bytes,
    ed25519_keygen,
    ed25519_sign,
    ed25519_verify,
    mldsa_keygen,
    mothma_sign,
    mothma_verify,
    p256_keygen,
    rfc10073_ecdsa_sign,
    rfc10073_ecdsa_verify,
    rfc10073_ed25519_sign,
    rfc10073_ed25519_verify,
    rfc10073_message_rep,
    silithium_sign,
    silithium_verify,
)

# Exact KEM ciphertext + public-key wire sizes for MLS UpdatePath accounting
MLS_KEM_SIZES = {
    "X25519 (Classical RFC 9420)": {"ct_bytes": 32, "pk_bytes": 32},
    "ML-KEM-768 (Pure PQ-MLS)": {"ct_bytes": 1088, "pk_bytes": 1184},
    "X-Wing / MLKEM768-X25519 (Hybrid PQ-MLS)": {"ct_bytes": 1120, "pk_bytes": 1216},
}


# =============================================================================
# 1. Exact RFC 9420 Appendix C Left-Balanced Binary Tree Indexing
# =============================================================================

def node_width(n_leaves: int) -> int:
    return 0 if n_leaves == 0 else 2 * n_leaves - 1


def level(x: int) -> int:
    if (x & 1) == 0:
        return 0
    k = 0
    while ((x >> k) & 1) == 1:
        k += 1
    return k


def log2_floor(x: int) -> int:
    return x.bit_length() - 1


def root(n_leaves: int) -> int:
    w = node_width(n_leaves)
    return (1 << log2_floor(w)) - 1


def left(x: int) -> int:
    k = level(x)
    if k == 0:
        raise ValueError("Leaf node has no left child")
    return x ^ (0x01 << (k - 1))


def right(x: int, n_leaves: int) -> int:
    k = level(x)
    if k == 0:
        raise ValueError("Leaf node has no right child")
    r = x ^ (0x03 << (k - 1))
    while r >= node_width(n_leaves):
        r = left(r)
    return r


def parent_step(x: int) -> int:
    k = level(x)
    b = (x >> (k + 1)) & 1
    return (x | (1 << k)) ^ (b << (k + 1))


def parent(x: int, n_leaves: int) -> int:
    if x == root(n_leaves):
        raise ValueError("Root has no parent")
    p = parent_step(x)
    while p >= node_width(n_leaves):
        p = parent_step(p)
    return p


def sibling(x: int, n_leaves: int) -> int:
    p = parent(x, n_leaves)
    return right(p, n_leaves) if x < p else left(p)


def direct_path(leaf_idx: int, n_leaves: int) -> List[int]:
    """Direct path of leaf_idx (parent up to root, excluding leaf itself)."""
    x = 2 * leaf_idx
    r = root(n_leaves)
    if x == r:
        return []
    path = []
    while x != r:
        x = parent(x, n_leaves)
        path.append(x)
    return path


def copath(leaf_idx: int, n_leaves: int) -> List[int]:
    """Copath of leaf_idx: sibling of leaf, then siblings of direct_path[:-1]."""
    dp = direct_path(leaf_idx, n_leaves)
    if not dp:
        return []
    nodes = [2 * leaf_idx] + dp[:-1]
    return [sibling(u, n_leaves) for u in nodes]


# =============================================================================
# 2. Exact RFC 9420 TreeKEM + ETK State & Taint-Tracking Model
# =============================================================================

@dataclass
class TreeNode:
    blank: bool = False
    # Exact adversary-knowledge taint: True iff adversary knows this node's private key
    tainted: bool = False
    unmerged_leaves: Set[int] = field(default_factory=set)
    key_epoch: int = 0


class TreeKEMState:
    """Exact RFC 9420 Ratchet Tree with ETK (ePrint 2025/229) compromise-taint tracking."""

    def __init__(self, n_leaves: int):
        self.n_leaves = n_leaves
        self.epoch = 0
        self.nodes: List[TreeNode] = [TreeNode(blank=False, tainted=False, key_epoch=0) for _ in range(node_width(n_leaves))]
        self.epoch_secret_tainted: bool = False
        self.external_secret_tainted: bool = False
        self.compromised_leaves: Set[int] = set()
        self.active_leaves: Set[int] = set(range(n_leaves))

    def resolution(self, x: int) -> List[int]:
        """RFC 9420 Section 4.1.2 recursive resolution of node x."""
        node = self.nodes[x]
        if not node.blank:
            res = [x]
            for leaf_idx in sorted(node.unmerged_leaves):
                res.append(2 * leaf_idx)
            return res
        if level(x) == 0:
            return []
        return self.resolution(left(x)) + self.resolution(right(x, self.n_leaves))

    def copath_resolution_nodes(self, leaf_idx: int) -> List[List[int]]:
        return [self.resolution(c) for c in copath(leaf_idx, self.n_leaves)]

    def total_copath_ciphertexts(self, leaf_idx: int) -> int:
        return sum(len(res) for res in self.copath_resolution_nodes(leaf_idx))

    def compromise_members(self, member_leaves: List[int]) -> None:
        """Leak full state of member_leaves at current epoch (leaf, direct path, epoch_secret, external_secret)."""
        for u in member_leaves:
            if u not in self.active_leaves:
                continue
            self.compromised_leaves.add(u)
            self.nodes[2 * u].tainted = True
            for p in direct_path(u, self.n_leaves):
                if not self.nodes[p].blank and u not in self.nodes[p].unmerged_leaves:
                    self.nodes[p].tainted = True
        if member_leaves:
            self.epoch_secret_tainted = True
            self.external_secret_tainted = True

    def _expand_tree_for_new_leaf(self) -> int:
        """Append a new leaf to the LBBT (RFC 9420 Section 12.1.1)."""
        new_leaf = self.n_leaves
        self.n_leaves += 1
        # Append one blank intermediate parent and the new leaf
        self.nodes.append(TreeNode(blank=True, tainted=False, key_epoch=self.epoch))
        self.nodes.append(TreeNode(blank=False, tainted=False, key_epoch=self.epoch))
        self.active_leaves.add(new_leaf)
        return new_leaf

    def _find_or_append_blank_leaf(self, reuse_blank: bool = True) -> int:
        if reuse_blank:
            for i in range(self.n_leaves):
                if self.nodes[2 * i].blank:
                    self.nodes[2 * i] = TreeNode(blank=False, tainted=False, key_epoch=self.epoch)
                    self.active_leaves.add(i)
                    return i
        return self._expand_tree_for_new_leaf()

    def apply_external_add_proposal(self, reuse_blank: bool = True) -> int:
        """External Add proposal: places new leaf without UpdatePath, adding to ancestors' unmerged_leaves."""
        leaf_idx = self._find_or_append_blank_leaf(reuse_blank=reuse_blank)
        for p in direct_path(leaf_idx, self.n_leaves):
            if not self.nodes[p].blank:
                self.nodes[p].unmerged_leaves.add(leaf_idx)
        return leaf_idx

    def apply_remove(self, target_leaf: int) -> None:
        """RFC 9420 Remove proposal: blanks target_leaf and every node on its direct_path."""
        if target_leaf in self.active_leaves:
            self.active_leaves.remove(target_leaf)
        self.compromised_leaves.discard(target_leaf)
        self.nodes[2 * target_leaf] = TreeNode(blank=True, tainted=False, key_epoch=self.epoch)
        for p in direct_path(target_leaf, self.n_leaves):
            self.nodes[p] = TreeNode(blank=True, tainted=False, key_epoch=self.epoch)

    def apply_internal_commit(
        self,
        committer_leaf: int,
        remove_leaf: Optional[int] = None,
        add_member: bool = False,
        fresh_psk: bool = False,
    ) -> Dict[str, object]:
        """Execute an honest internal Update+Commit (optionally bundling Remove/Add/PSK)."""
        self.epoch += 1
        if remove_leaf is not None and remove_leaf != committer_leaf:
            self.apply_remove(remove_leaf)
        if add_member:
            self.apply_external_add_proposal(reuse_blank=True)

        # Filtered direct path: skip nodes whose copath resolution is empty
        dp = direct_path(committer_leaf, self.n_leaves)
        cp = copath(committer_leaf, self.n_leaves)
        cp_resolutions = [self.resolution(c) for c in cp]

        # Adversary learns commit_secret iff ANY copath resolution contains a tainted node
        # (from the lowest tainted copath level, adversary decrypts path_secret and hashes up to root)
        commit_secret_tainted = False
        ct_count = 0
        pk_count = 1  # leaf pk
        for p_node, res in zip(dp, cp_resolutions):
            if not res:
                # Filtered out: blank parent
                self.nodes[p_node] = TreeNode(blank=True, tainted=False, key_epoch=self.epoch)
                continue
            ct_count += len(res)
            pk_count += 1
            if any(self.nodes[r_node].tainted for r_node in res):
                commit_secret_tainted = True
            # Committer refreshes p_node with fresh entropy (unless adversary decrypts via copath)
            # Note: node's private key is tainted iff adversary could decrypt a path_secret at or below p_node
            self.nodes[p_node] = TreeNode(
                blank=False,
                tainted=commit_secret_tainted,
                unmerged_leaves=set(),
                key_epoch=self.epoch,
            )

        # Committer's own leaf is refreshed with fresh local entropy -> heals committer_leaf!
        self.nodes[2 * committer_leaf] = TreeNode(
            blank=False, tainted=False, unmerged_leaves=set(), key_epoch=self.epoch
        )
        self.compromised_leaves.discard(committer_leaf)

        # Key schedule: epoch_secret = KDF(init_secret, commit_secret, psk)
        # Fresh iff commit_secret is untainted OR fresh_psk is injected!
        # Wait: even if init_secret (prev epoch_secret) is tainted, an untainted commit_secret heals!
        # Conversely, if BOTH prev epoch_secret AND commit_secret are tainted and no fresh_psk -> tainted!
        if fresh_psk:
            self.epoch_secret_tainted = False
            self.external_secret_tainted = False
        else:
            self.epoch_secret_tainted = commit_secret_tainted
            self.external_secret_tainted = commit_secret_tainted

        return {
            "op": "internal_commit",
            "epoch": self.epoch,
            "ct_count": ct_count,
            "pk_count": pk_count,
            "epoch_secret_tainted": self.epoch_secret_tainted,
            "remaining_compromised_leaves": len(self.compromised_leaves),
        }

    def apply_external_commit(
        self,
        reuse_blank: bool = True,
        fresh_psk: bool = False,
        remove_leaf: Optional[int] = None,
    ) -> Dict[str, object]:
        """Execute an RFC 9420 External Commit (ExternalInit + UpdatePath) per ETK (2025/229).

        Key ETK 2025/229 mechanics:
        - External joiner encapsulates to current epoch's external_pub (which is tainted
          whenever external_secret_tainted is True!).
        - Joiner inserts at a blank/appended leaf and encrypts UpdatePath to copath resolutions.
        - Without fresh_psk (standard ETK), if any existing compromised leaf sits in the
          joiner's copath resolution AND external_secret was tainted, adversary decrypts BOTH
          init_secret_ext (via external_priv) AND commit_secret (via compromised copath leaf),
          preserving full compromise into the new epoch!
        - With fresh_psk (ETK^PSK), epoch_secret and external_secret heal immediately in 1 epoch!
        """
        self.epoch += 1
        if remove_leaf is not None:
            self.apply_remove(remove_leaf)

        joiner_leaf = self._find_or_append_blank_leaf(reuse_blank=reuse_blank)
        dp = direct_path(joiner_leaf, self.n_leaves)
        cp = copath(joiner_leaf, self.n_leaves)
        cp_resolutions = [self.resolution(c) for c in cp]

        commit_secret_tainted = False
        ct_count = 1  # +1 KEM ciphertext for ExternalInit to external_pub!
        pk_count = 1
        for p_node, res in zip(dp, cp_resolutions):
            if not res:
                self.nodes[p_node] = TreeNode(blank=True, tainted=False, key_epoch=self.epoch)
                continue
            ct_count += len(res)
            pk_count += 1
            if any(self.nodes[r_node].tainted for r_node in res):
                commit_secret_tainted = True
            self.nodes[p_node] = TreeNode(
                blank=False,
                tainted=commit_secret_tainted,
                unmerged_leaves=set(),
                key_epoch=self.epoch,
            )

        self.nodes[2 * joiner_leaf] = TreeNode(
            blank=False, tainted=False, unmerged_leaves=set(), key_epoch=self.epoch
        )

        # In External Commit, init_secret_ext = KEM.Encap(external_pub).
        # If adversary knows external_priv (external_secret_tainted) AND commit_secret_tainted
        # AND no fresh_psk -> adversary derives new epoch_secret & new external_secret!
        init_secret_ext_tainted = self.external_secret_tainted
        if fresh_psk:
            self.epoch_secret_tainted = False
            self.external_secret_tainted = False
        else:
            still_compromised = init_secret_ext_tainted and commit_secret_tainted
            self.epoch_secret_tainted = still_compromised
            self.external_secret_tainted = still_compromised

        return {
            "op": "external_commit",
            "epoch": self.epoch,
            "ct_count": ct_count,
            "pk_count": pk_count,
            "init_secret_ext_tainted": init_secret_ext_tainted,
            "commit_secret_tainted": commit_secret_tainted,
            "epoch_secret_tainted": self.epoch_secret_tainted,
            "remaining_compromised_leaves": len(self.compromised_leaves),
        }

    def tree_has_tainted_nodes(self) -> bool:
        return any((not nd.blank) and nd.tainted for nd in self.nodes)

    def blank_internal_fraction(self) -> float:
        internals = [self.nodes[i] for i in range(len(self.nodes)) if (i & 1) == 1]
        if not internals:
            return 0.0
        return sum(1 for nd in internals if nd.blank) / len(internals)


def simulate_etk_pcs_healing_window(
    n_members: int,
    k_comp: int,
    f_ext: float,
    growing_external: bool,
    trials: int,
    rng: np.random.Generator,
    max_epochs: int = 5000,
) -> Dict[str, float]:
    """Measure exact ETK PCS healing window (epochs until epoch_secret is permanently healed
    i.e. all compromised leaves are healed/removed, AND immediate 1-epoch ETK^PSK healing).
    """
    full_heal_epochs = []
    # Also track epochs where epoch_secret itself remains directly readable by adversary
    readable_epochs_list = []

    for _ in range(trials):
        tree = TreeKEMState(n_members)
        comp_targets = rng.choice(n_members, size=k_comp, replace=False).tolist()
        tree.compromise_members(comp_targets)

        readable_epochs = 0
        healed_at = max_epochs
        for ep in range(1, max_epochs + 1):
            if rng.random() < f_ext:
                if growing_external:
                    res = tree.apply_external_commit(reuse_blank=False, fresh_psk=False)
                else:
                    # Steady-state churn: remove an uncompromised random member and rejoin externally
                    # (models constant-size group with external re-joins/rotations)
                    non_comp = [m for m in tree.active_leaves if m not in tree.compromised_leaves]
                    rm = int(rng.choice(non_comp)) if non_comp else None
                    res = tree.apply_external_commit(reuse_blank=True, fresh_psk=False, remove_leaf=rm)
            else:
                active = sorted(tree.active_leaves)
                committer = int(active[int(rng.integers(0, len(active)))])
                res = tree.apply_internal_commit(committer)

            if res["epoch_secret_tainted"]:
                readable_epochs += 1

            if len(tree.compromised_leaves) == 0 and not res["epoch_secret_tainted"]:
                healed_at = ep
                break

        full_heal_epochs.append(healed_at)
        readable_epochs_list.append(readable_epochs)

    harmonic_k = sum(1.0 / j for j in range(1, k_comp + 1))
    analytic_steady = (n_members * harmonic_k) / (1.0 - f_ext) if f_ext < 1.0 else float("inf")

    return {
        "n_members": n_members,
        "k_comp": k_comp,
        "f_ext": f_ext,
        "growing_external": growing_external,
        "mean_full_heal_epochs": float(np.mean(full_heal_epochs)),
        "p50_full_heal_epochs": float(np.percentile(full_heal_epochs, 50)),
        "p95_full_heal_epochs": float(np.percentile(full_heal_epochs, 95)),
        "mean_readable_epochs": float(np.mean(readable_epochs_list)),
        "analytic_steady_mean": float(analytic_steady),
        "rel_err_steady_theory": (
            float(abs(np.mean(full_heal_epochs) - analytic_steady) / analytic_steady)
            if (not growing_external and f_ext < 1.0)
            else None
        ),
    }


def simulate_pq_mls_blanking_bandwidth(
    group_sizes: List[int],
    churn_ops: int,
    f_ext_list: List[float],
    seed: int = 20260402,
) -> List[Dict[str, object]]:
    """Quantify TreeKEM blanking/unmerged-leaf resolution blowup & PQ-MLS commit bytes."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in group_sizes:
        ideal_log2 = math.log2(n)
        for f_ext in f_ext_list:
            tree = TreeKEMState(n)
            ct_counts = []
            pk_counts = []
            blank_fracs = []
            # Warmup churn: mix of removes, external add proposals, external commits, and internal updates
            for step in range(churn_ops):
                u = rng.random()
                if u < f_ext:
                    # External activity: 50% external Remove+Add proposal burst (creates blanks/unmerged),
                    # 50% External Commit
                    if rng.random() < 0.5 and len(tree.active_leaves) > max(4, n // 2):
                        victim = int(rng.choice(sorted(tree.active_leaves)))
                        tree.apply_remove(victim)
                        tree.apply_external_add_proposal(reuse_blank=True)
                    else:
                        if len(tree.active_leaves) > max(4, n // 2):
                            victim = int(rng.choice(sorted(tree.active_leaves)))
                        else:
                            victim = None
                        res = tree.apply_external_commit(reuse_blank=True, remove_leaf=victim)
                        if step >= churn_ops // 3:
                            ct_counts.append(res["ct_count"])
                            pk_counts.append(res["pk_count"])
                            blank_fracs.append(tree.blank_internal_fraction())
                else:
                    committer = int(rng.choice(sorted(tree.active_leaves)))
                    res = tree.apply_internal_commit(committer)
                    if step >= churn_ops // 3:
                        ct_counts.append(res["ct_count"])
                        pk_counts.append(res["pk_count"])
                        blank_fracs.append(tree.blank_internal_fraction())

            mean_ct = float(np.mean(ct_counts)) if ct_counts else ideal_log2
            p95_ct = float(np.percentile(ct_counts, 95)) if ct_counts else ideal_log2
            mean_pk = float(np.mean(pk_counts)) if pk_counts else ideal_log2 + 1.0
            mean_blank = float(np.mean(blank_fracs)) if blank_fracs else 0.0

            byte_costs = {}
            for name, sz in MLS_KEM_SIZES.items():
                byte_costs[name] = {
                    "mean_commit_bytes": mean_ct * sz["ct_bytes"] + mean_pk * sz["pk_bytes"],
                    "p95_commit_bytes": p95_ct * sz["ct_bytes"] + mean_pk * sz["pk_bytes"],
                }

            rows.append({
                "n_members": n,
                "ideal_log2_n": ideal_log2,
                "f_ext": f_ext,
                "mean_copath_ciphertexts": mean_ct,
                "p95_copath_ciphertexts": p95_ct,
                "resolution_blowup_vs_log2": mean_ct / ideal_log2,
                "mean_blank_internal_frac": mean_blank,
                "commit_bytes": byte_costs,
                "pq_mlkem_vs_x25519_ratio": (
                    byte_costs["ML-KEM-768 (Pure PQ-MLS)"]["mean_commit_bytes"]
                    / byte_costs["X25519 (Classical RFC 9420)"]["mean_commit_bytes"]
                ),
            })
    return rows


# =============================================================================
# 3. Live RFC 9420 EUF-CMA vs SUF-CMA Group-Split PoC (ETK 2025/229)
# =============================================================================

def _mls_proposal_ref(framed_content: bytes, sig_bytes: bytes) -> bytes:
    """RFC 9420 Section 5.2: ProposalRef = RefHash('MLS 1.0 Proposal Reference', AuthenticatedContent)."""
    return hashlib.sha256(b"MLS 1.0 Proposal Reference" + framed_content + sig_bytes).digest()


def _mls_confirmed_transcript_hash(
    prev_interim_hash: bytes, framed_content: bytes, sig_bytes: bytes
) -> bytes:
    """RFC 9420 Section 8.2: ConfirmedTranscriptHashInput includes FramedContent AND signature."""
    return hashlib.sha256(prev_interim_hash + framed_content + sig_bytes).digest()


def _mls_derive_epoch_secret(
    init_secret: bytes, commit_secret: bytes, confirmed_transcript_hash: bytes
) -> bytes:
    group_context = hashlib.sha256(b"MLS-1.0-GroupContext" + confirmed_transcript_hash).digest()
    joiner = hmac.new(init_secret, commit_secret, hashlib.sha256).digest()
    return hmac.new(joiner, b"epoch" + group_context, hashlib.sha256).digest()


def run_mls_euf_vs_suf_group_split_poc(seed: int = 20260402) -> Dict[str, object]:
    """Live PoC proving RFC 9420 requires SUF-CMA (ETK 2025/229):
    Malleating ONLY the signature of an honest Commit/Proposal under an EUF-only
    signature (ECDSA-P256 or RFC 10073 parallel composite) causes two honest group
    partitions A and B to accept the SAME valid Commit yet derive DIFFERENT
    ProposalRefs, confirmed_transcript_hashes, and incompatible epoch_secrets!
    """
    framed_commit = b"MLS1.0|PublicMessage|group=0x4242|epoch=7|sender=leaf0|Commit(path_hash=0xabcd)"
    prev_interim = hashlib.sha256(b"interim-transcript-epoch-6").digest()
    init_secret = hashlib.sha256(b"init-secret-epoch-6").digest()
    commit_secret = hashlib.sha256(b"commit-secret-epoch-7").digest()

    sk_ec, pk_ec = p256_keygen(seed=f"mls-ec-{seed}".encode())
    pk_pq, sk_pq = mldsa_keygen(seed=hashlib.sha256(f"mls-pq-{seed}".encode()).digest())
    ed_seed, ed_a, pk_ed = ed25519_keygen(seed=hashlib.sha256(f"mls-ed-{seed}".encode()).digest())

    results = {}

    # 1. Classical ECDSA-P256 (MLS_128_DHKEMP256_AES128GCM_SHA256_P256, FIPS 186-5 verifier)
    sig_a = ecdsa_p256_sign(sk_ec, framed_commit, low_s=True)
    sig_b = ecdsa_p256_malleate(sig_a)
    ok_a = ecdsa_p256_verify(pk_ec, framed_commit, sig_a, enforce_low_s=False)
    ok_b = ecdsa_p256_verify(pk_ec, framed_commit, sig_b, enforce_low_s=False)
    sb_a, sb_b = ecdsa_sig_bytes(sig_a), ecdsa_sig_bytes(sig_b)
    pref_a, pref_b = _mls_proposal_ref(framed_commit, sb_a), _mls_proposal_ref(framed_commit, sb_b)
    cth_a = _mls_confirmed_transcript_hash(prev_interim, framed_commit, sb_a)
    cth_b = _mls_confirmed_transcript_hash(prev_interim, framed_commit, sb_b)
    ep_a = _mls_derive_epoch_secret(init_secret, commit_secret, cth_a)
    ep_b = _mls_derive_epoch_secret(init_secret, commit_secret, cth_b)
    results["ecdsa_p256_fips186_5"] = {
        "both_partitions_accept_commit": bool(ok_a and ok_b),
        "proposal_ref_diverged": bool(pref_a != pref_b),
        "transcript_hash_diverged": bool(cth_a != cth_b),
        "epoch_secret_split": bool(ep_a != ep_b),
        "group_split_succeeded": bool(ok_a and ok_b and ep_a != ep_b),
        "epoch_secret_A_prefix": ep_a.hex()[:16],
        "epoch_secret_B_prefix": ep_b.hex()[:16],
    }

    # 2. RFC 10073 Parallel Composite (ML-DSA + ECDSA-P256) — classical group split!
    csig_a = rfc10073_ecdsa_sign(sk_pq, sk_ec, framed_commit, ec_low_s=True)
    csig_b = (csig_a[0], ecdsa_p256_malleate(csig_a[1]))
    c_ok_a = rfc10073_ecdsa_verify(pk_pq, pk_ec, framed_commit, csig_a, enforce_low_s=False)
    c_ok_b = rfc10073_ecdsa_verify(pk_pq, pk_ec, framed_commit, csig_b, enforce_low_s=False)
    cb_a = csig_a[0].to_bytes() + ecdsa_sig_bytes(csig_a[1])
    cb_b = csig_b[0].to_bytes() + ecdsa_sig_bytes(csig_b[1])
    ccth_a = _mls_confirmed_transcript_hash(prev_interim, framed_commit, cb_a)
    ccth_b = _mls_confirmed_transcript_hash(prev_interim, framed_commit, cb_b)
    cep_a = _mls_derive_epoch_secret(init_secret, commit_secret, ccth_a)
    cep_b = _mls_derive_epoch_secret(init_secret, commit_secret, ccth_b)
    results["rfc10073_mldsa_ecdsa_classical"] = {
        "both_partitions_accept_commit": bool(c_ok_a and c_ok_b),
        "transcript_hash_diverged": bool(ccth_a != ccth_b),
        "epoch_secret_split": bool(cep_a != cep_b),
        "group_split_succeeded": bool(c_ok_a and c_ok_b and cep_a != cep_b),
    }

    # 3. RFC 10073 Parallel Composite (ML-DSA + Ed25519) under Post-Shor DS (knows ed_a)
    esig_a = rfc10073_ed25519_sign(sk_pq, ed_seed, framed_commit)
    m_prime_ed = rfc10073_message_rep(framed_commit, RFC10073_DOMAIN_MLDSA65_ED25519)
    forged_ed = ed25519_sign(b"", m_prime_ed, r_override=123456789 % ED_L, scalar_override=ed_a)
    esig_b = (esig_a[0], forged_ed)
    e_ok_a = rfc10073_ed25519_verify(pk_pq, pk_ed, framed_commit, esig_a)
    e_ok_b = rfc10073_ed25519_verify(pk_pq, pk_ed, framed_commit, esig_b)
    eb_a = esig_a[0].to_bytes() + esig_a[1]
    eb_b = esig_b[0].to_bytes() + esig_b[1]
    eep_a = _mls_derive_epoch_secret(
        init_secret, commit_secret, _mls_confirmed_transcript_hash(prev_interim, framed_commit, eb_a)
    )
    eep_b = _mls_derive_epoch_secret(
        init_secret, commit_secret, _mls_confirmed_transcript_hash(prev_interim, framed_commit, eb_b)
    )
    results["rfc10073_mldsa_ed25519_post_shor"] = {
        "both_partitions_accept_commit": bool(e_ok_a and e_ok_b),
        "epoch_secret_split": bool(eep_a != eep_b),
        "group_split_succeeded": bool(e_ok_a and e_ok_b and eep_a != eep_b),
    }

    # 4. Defenses: Strict RFC 8032 Ed25519 (classical), Mothma, Silithium, Dual-SUF-Hybrid
    ed_sig = ed25519_sign(ed_seed, framed_commit)
    ed_s_int = int.from_bytes(ed_sig[32:], "little")
    # Classic non-canonical S + L malleation attempt rejected by strict RFC 8032 verifier
    ed_sig_noncanon = ed_sig[:32] + (ed_s_int + ED_L).to_bytes(32, "little")
    results["strict_ed25519_classical"] = {
        "valid_accepted": ed25519_verify(pk_ed, framed_commit, ed_sig, strict_s=True),
        "noncanonical_s_plus_L_accepted_if_lax": ed25519_verify(pk_ed, framed_commit, ed_sig_noncanon, strict_s=False),
        "noncanonical_s_plus_L_rejected_strict": not ed25519_verify(pk_ed, framed_commit, ed_sig_noncanon, strict_s=True),
        "group_split_blocked": not ed25519_verify(pk_ed, framed_commit, ed_sig_noncanon, strict_s=True),
    }

    msig = mothma_sign(pk_pq, sk_pq, pk_ec, sk_ec, framed_commit, salt=b"M" * 32)
    msig_mal = (msig[0], ecdsa_p256_malleate(msig[1]), msig[2])
    results["cfrg_mothma_defense"] = {
        "valid_accepted": mothma_verify(pk_pq, pk_ec, framed_commit, msig),
        "malleated_rejected": not mothma_verify(pk_pq, pk_ec, framed_commit, msig_mal),
        "group_split_blocked": not mothma_verify(pk_pq, pk_ec, framed_commit, msig_mal),
    }

    ssig = silithium_sign(pk_pq, sk_pq, pk_ec, sk_ec, framed_commit)
    ssig_mal = (ssig[0], ssig[1], (ssig[2] + 1) % (1 << 255))
    results["cfrg_silithium_defense"] = {
        "valid_accepted": silithium_verify(pk_pq, pk_ec, framed_commit, ssig),
        "malleated_rejected": not silithium_verify(pk_pq, pk_ec, framed_commit, ssig_mal),
        "group_split_blocked": not silithium_verify(pk_pq, pk_ec, framed_commit, ssig_mal),
    }

    dsig = dual_suf_hybrid_sign(pk_pq, sk_pq, pk_ec, sk_ec, framed_commit)
    dsig_mal = (dsig[0], dsig[1], (dsig[2] + 1) % (1 << 255))
    results["dual_suf_hybrid_defense"] = {
        "valid_accepted": dual_suf_hybrid_verify(pk_pq, pk_ec, framed_commit, dsig),
        "malleated_rejected": not dual_suf_hybrid_verify(pk_pq, pk_ec, framed_commit, dsig_mal),
        "group_split_blocked": not dual_suf_hybrid_verify(pk_pq, pk_ec, framed_commit, dsig_mal),
    }

    return results


def verify_etk_vs_etk_psk_healing() -> Dict[str, object]:
    """Deterministic exact-state proof of ETK (without PSK) compromise persistence vs
    ETK^PSK (with fresh PSK) immediate 1-epoch healing (Cremers et al. ePrint 2025/229).
    """
    # Group of N=16, compromise leaf 0 at epoch 0
    tree_no_psk = TreeKEMState(16)
    tree_no_psk.compromise_members([0])
    # Run 5 consecutive external commits (joiners entering group) without PSK
    no_psk_trace = [tree_no_psk.apply_external_commit(reuse_blank=False, fresh_psk=False) for _ in range(5)]

    # Same scenario with ETK^PSK on epoch 1
    tree_psk = TreeKEMState(16)
    tree_psk.compromise_members([0])
    ep1_psk = tree_psk.apply_external_commit(reuse_blank=False, fresh_psk=True)
    # Follow-up epoch 2 without PSK (still checks whether external_secret healed!)
    ep2_after_psk = tree_psk.apply_external_commit(reuse_blank=False, fresh_psk=False)
    # Follow-up epoch 3: internal commit by honest leaf 1 (not leaf 0) without PSK -> leaf 0 still tainted!
    ep3_internal_unhealed_leaf = tree_psk.apply_internal_commit(1, fresh_psk=False)

    return {
        "etk_without_psk_all_5_external_epochs_compromised": all(
            r["epoch_secret_tainted"] for r in no_psk_trace
        ),
        "etk_psk_epoch1_healed_immediately": not ep1_psk["epoch_secret_tainted"],
        "etk_psk_epoch2_external_remains_healed_because_external_secret_reset": (
            not ep2_after_psk["epoch_secret_tainted"]
        ),
        "etk_psk_caveat_epoch3_internal_commit_still_re_taints_via_unhealed_leaf0": (
            ep3_internal_unhealed_leaf["epoch_secret_tainted"]
        ),
        "no_psk_trace": no_psk_trace,
    }


def run_mls_treekem_etk_experiments(seed: int = 20260402, trials: int = 400) -> Dict[str, object]:
    """Run full Pillar 2 PQ-MLS TreeKEM & ETK (2025/229) suite."""
    rng = np.random.default_rng(seed)

    # 1. Exact ETK vs ETK^PSK state-machine verification
    etk_psk_proof = verify_etk_vs_etk_psk_healing()

    # 2. PCS healing-window expansion across external-commit fraction f_ext
    pcs_window_sweep = []
    n_base = 32
    k_comp = 2
    base_mean = None
    for f_ext in [0.0, 0.10, 0.25, 0.50, 0.75]:
        steady = simulate_etk_pcs_healing_window(
            n_members=n_base, k_comp=k_comp, f_ext=f_ext, growing_external=False, trials=trials, rng=rng
        )
        growing = simulate_etk_pcs_healing_window(
            n_members=n_base, k_comp=k_comp, f_ext=f_ext, growing_external=True, trials=trials, rng=rng
        )
        if base_mean is None:
            base_mean = steady["mean_full_heal_epochs"]
        pcs_window_sweep.append({
            "f_ext": f_ext,
            "theoretical_steady_multiplier": 1.0 / (1.0 - f_ext),
            "steady_state": steady,
            "growing_group": growing,
            "observed_steady_multiplier": steady["mean_full_heal_epochs"] / base_mean,
            "observed_growing_multiplier": growing["mean_full_heal_epochs"] / base_mean,
        })

    # 3. PQ-MLS blanking/resolution blowup & commit bandwidth across group sizes
    bandwidth_sweep = simulate_pq_mls_blanking_bandwidth(
        group_sizes=[16, 64, 256, 1024],
        churn_ops=160,
        f_ext_list=[0.0, 0.25, 0.50, 0.75],
        seed=seed,
    )

    # 4. Live EUF-CMA vs SUF-CMA group-split PoC
    euf_suf_poc = run_mls_euf_vs_suf_group_split_poc(seed=seed)

    return {
        "pillar": "Pillar 2: PQ-MLS / RFC 9420 TreeKEM & ETK (ePrint 2025/229)",
        "parameters": {"n_base": n_base, "k_comp": k_comp, "trials": trials, "seed": seed},
        "etk_vs_etk_psk_proof": etk_psk_proof,
        "pcs_window_expansion_sweep": pcs_window_sweep,
        "pq_mls_bandwidth_sweep": bandwidth_sweep,
        "euf_vs_suf_group_split_poc": euf_suf_poc,
    }


if __name__ == "__main__":
    import json
    out = run_mls_treekem_etk_experiments(trials=200)
    print(json.dumps({
        "etk_psk_summary": {k: v for k, v in out["etk_vs_etk_psk_proof"].items() if k != "no_psk_trace"},
        "pcs_f50": out["pcs_window_expansion_sweep"][3]["observed_steady_multiplier"],
        "pcs_f50_growing": out["pcs_window_expansion_sweep"][3]["observed_growing_multiplier"],
        "bw_n256_f75": [r for r in out["pq_mls_bandwidth_sweep"] if r["n_members"] == 256 and r["f_ext"] == 0.75][0],
        "euf_suf": out["euf_vs_suf_group_split_poc"],
    }, indent=2))
