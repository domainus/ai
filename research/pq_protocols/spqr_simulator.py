"""Pillar 1: Signal SPQR Triple Ratchet (Oct 2025) Discrete-Event Simulator.

Implements:
1. Exact GF(2^16) systematic Cauchy-Reed-Solomon erasure codec verified live on
   1,184-byte ML-KEM-768 encapsulation keys (ek) and 1,088-byte ciphertexts (ct).
2. Discrete-event simulator of Signal SPQR Braid ratcheting (42-byte default
   chunks, ek -> ct phase dependency) vs naive dense ML-KEM-768 ratcheting and
   classical X25519 Double Ratchet.
3. Exact PCS healing-delay distributions under:
   - i.i.d. network packet loss p (exact Negative Binomial verification)
   - mid-epoch state compromise (tainted-epoch completion + fresh epoch)
   - conversational burst asymmetry (b_A : b_B)
   - adversarial budget-constrained selective packet drop & reordering stalls
   - adaptive minority-turn chunking hardening defense.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# FIPS 203 ML-KEM-768 exact wire sizes (bytes)
MLKEM768_EK_BYTES = 1184
MLKEM768_CT_BYTES = 1088
MLKEM768_SS_BYTES = 32
X25519_PK_BYTES = 32

# Signal SPQR defaults (Oct 2025 Braid architecture)
SPQR_DEFAULT_CHUNK_BYTES = 42  # 21 GF(2^16) symbols per chunk
SPQR_CHUNK_HEADER_BYTES = 6    # epoch_id (2B) + chunk_idx (2B) + flags/role (2B)

# Primitive polynomial for GF(2^16): x^16 + x^12 + x^3 + x + 1 (0x1100B)
GF16_POLY = 0x1100B
GF16_ORDER = 65535  # 2^16 - 1


class GF2_16:
    """Exact arithmetic in GF(2^16) = F_2[x] / (x^16 + x^12 + x^3 + x + 1)."""

    _exp: Optional[List[int]] = None
    _log: Optional[List[int]] = None

    @classmethod
    def _init_tables(cls) -> None:
        if cls._exp is not None:
            return
        exp = [0] * (2 * GF16_ORDER + 2)
        log = [0] * (GF16_ORDER + 1)
        x = 1
        for i in range(GF16_ORDER):
            exp[i] = x
            exp[i + GF16_ORDER] = x
            log[x] = i
            x <<= 1
            if x & 0x10000:
                x ^= GF16_POLY
        # Verify primitivity: x returned to 1 exactly at order 65535
        assert x == 1, "Polynomial is not primitive in GF(2^16)"
        cls._exp = exp
        cls._log = log

    @classmethod
    def verify_primitive(cls) -> bool:
        """Verify generator x has exact multiplicative order 65535 = 3*5*17*257."""
        cls._init_tables()
        assert cls._exp is not None
        if cls._exp[GF16_ORDER] != 1:
            return False
        for prime_div in (3, 5, 17, 257):
            if cls._exp[GF16_ORDER // prime_div] == 1:
                return False
        return True

    @classmethod
    def mul(cls, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        cls._init_tables()
        assert cls._exp is not None and cls._log is not None
        return cls._exp[cls._log[a] + cls._log[b]]

    @classmethod
    def inv(cls, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("Zero has no multiplicative inverse in GF(2^16)")
        cls._init_tables()
        assert cls._exp is not None and cls._log is not None
        return cls._exp[GF16_ORDER - cls._log[a]]

    @classmethod
    def div(cls, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("Division by zero in GF(2^16)")
        if a == 0:
            return 0
        cls._init_tables()
        assert cls._exp is not None and cls._log is not None
        return cls._exp[(cls._log[a] - cls._log[b]) % GF16_ORDER]


class SystematicCauchyRS:
    """Exact systematic MDS erasure code over GF(2^16) using a Cauchy parity matrix.

    For a payload split into k systematic chunks (each of `chunk_bytes`, padded
    to an even byte length so it maps to `s = chunk_bytes // 2` GF(2^16) symbols):
      - Chunk index i in [0, k-1]: verbatim data chunk D_i
      - Chunk index i >= k: parity chunk sum_{j=0}^{k-1} C_{i-k, j} * D_j
        where C_{r, j} = 1 / ((k + r) XOR j) in GF(2^16).
    Every k x k submatrix of [I_k ; C] is nonsingular over GF(2^16), guaranteeing
    exact recovery from ANY k distinct chunks under arbitrary drops & reordering.
    """

    def __init__(self, payload: bytes, chunk_bytes: int = SPQR_DEFAULT_CHUNK_BYTES):
        if chunk_bytes < 2 or chunk_bytes % 2 != 0:
            raise ValueError("chunk_bytes must be an even integer >= 2")
        GF2_16._init_tables()
        self.payload_len = len(payload)
        self.chunk_bytes = chunk_bytes
        self.k = math.ceil(len(payload) / chunk_bytes)
        self.symbols_per_chunk = chunk_bytes // 2

        padded = payload + b"\x00" * (self.k * chunk_bytes - len(payload))
        self.data_chunks: List[List[int]] = []
        for i in range(self.k):
            seg = padded[i * chunk_bytes : (i + 1) * chunk_bytes]
            syms = [
                int.from_bytes(seg[2 * t : 2 * t + 2], "little")
                for t in range(self.symbols_per_chunk)
            ]
            self.data_chunks.append(syms)

    @staticmethod
    def _row_coeffs(chunk_idx: int, k: int) -> List[int]:
        if chunk_idx < k:
            row = [0] * k
            row[chunk_idx] = 1
            return row
        # Cauchy row with distinct x = chunk_idx >= k and y = j < k
        return [GF2_16.inv(chunk_idx ^ j) for j in range(k)]

    def emit_chunk(self, chunk_idx: int) -> Tuple[int, bytes]:
        """Generate systematic (idx < k) or Cauchy parity (idx >= k) chunk."""
        if chunk_idx < 0 or chunk_idx >= GF16_ORDER:
            raise ValueError("chunk_idx out of GF(2^16) range")
        if chunk_idx < self.k:
            syms = self.data_chunks[chunk_idx]
        else:
            coeffs = self._row_coeffs(chunk_idx, self.k)
            syms = [0] * self.symbols_per_chunk
            for j, c in enumerate(coeffs):
                dj = self.data_chunks[j]
                for t in range(self.symbols_per_chunk):
                    syms[t] ^= GF2_16.mul(c, dj[t])
        raw = b"".join(s.to_bytes(2, "little") for s in syms)
        return chunk_idx, raw

    @classmethod
    def decode(
        cls,
        chunks: Sequence[Tuple[int, bytes]],
        k: int,
        payload_len: int,
        chunk_bytes: int = SPQR_DEFAULT_CHUNK_BYTES,
    ) -> bytes:
        """Reconstruct exact payload from any k distinct (chunk_idx, raw_bytes)."""
        GF2_16._init_tables()
        seen = {}
        for idx, raw in chunks:
            if len(raw) != chunk_bytes:
                raise ValueError(f"Expected {chunk_bytes}B chunk, got {len(raw)}B")
            if idx not in seen:
                seen[idx] = raw
            if len(seen) == k:
                break
        if len(seen) < k:
            raise ValueError(f"Insufficient distinct chunks: {len(seen)} < {k}")

        indices = list(seen.keys())
        s = chunk_bytes // 2

        # Build augmented matrix [M | Y] over GF(2^16)
        M = [cls._row_coeffs(idx, k) for idx in indices]
        Y = [
            [
                int.from_bytes(seen[idx][2 * t : 2 * t + 2], "little")
                for t in range(s)
            ]
            for idx in indices
        ]

        # Gauss-Jordan elimination over GF(2^16)
        for col in range(k):
            pivot = None
            for row in range(col, k):
                if M[row][col] != 0:
                    pivot = row
                    break
            if pivot is None:
                raise ValueError("Singular decoding matrix (duplicate chunk?)")
            if pivot != col:
                M[col], M[pivot] = M[pivot], M[col]
                Y[col], Y[pivot] = Y[pivot], Y[col]

            inv_p = GF2_16.inv(M[col][col])
            for c in range(col, k):
                M[col][c] = GF2_16.mul(M[col][c], inv_p)
            for t in range(s):
                Y[col][t] = GF2_16.mul(Y[col][t], inv_p)

            for row in range(k):
                if row == col:
                    continue
                factor = M[row][col]
                if factor == 0:
                    continue
                for c in range(col, k):
                    M[row][c] ^= GF2_16.mul(factor, M[col][c])
                for t in range(s):
                    Y[row][t] ^= GF2_16.mul(factor, Y[col][t])

        out = bytearray()
        for row in range(k):
            for t in range(s):
                out.extend(Y[row][t].to_bytes(2, "little"))
        return bytes(out[:payload_len])


def verify_gf16_erasure_codec_on_mlkem768(seed: int = 2026) -> Dict[str, object]:
    """Live test of GF(2^16) Cauchy RS codec on 1,184B ek & 1,088B ct under drops/reordering."""
    rng = random.Random(seed)
    ek = bytes(rng.getrandbits(8) for _ in range(MLKEM768_EK_BYTES))
    ct = bytes(rng.getrandbits(8) for _ in range(MLKEM768_CT_BYTES))

    ek_codec = SystematicCauchyRS(ek, SPQR_DEFAULT_CHUNK_BYTES)
    ct_codec = SystematicCauchyRS(ct, SPQR_DEFAULT_CHUNK_BYTES)

    # Emit 60 chunks (29 systematic + 31 parity), drop 50% randomly, shuffle out of order
    ek_stream = [ek_codec.emit_chunk(i) for i in range(60)]
    ek_surviving = [c for c in ek_stream if rng.random() > 0.45]
    if len(ek_surviving) < ek_codec.k:
        ek_surviving = ek_stream[10 : 10 + ek_codec.k]
    rng.shuffle(ek_surviving)
    ek_rec = SystematicCauchyRS.decode(
        ek_surviving[: ek_codec.k], ek_codec.k, MLKEM768_EK_BYTES, SPQR_DEFAULT_CHUNK_BYTES
    )

    # Emit 55 ct chunks, drop ALL first 15 systematic chunks (worst-case burst loss), reverse order
    ct_stream = [ct_codec.emit_chunk(i) for i in range(55)]
    ct_surviving = list(reversed(ct_stream[15 : 15 + ct_codec.k]))
    ct_rec = SystematicCauchyRS.decode(
        ct_surviving, ct_codec.k, MLKEM768_CT_BYTES, SPQR_DEFAULT_CHUNK_BYTES
    )

    return {
        "gf16_primitive_verified": GF2_16.verify_primitive(),
        "chunk_bytes": SPQR_DEFAULT_CHUNK_BYTES,
        "k_ek": ek_codec.k,
        "k_ct": ct_codec.k,
        "k_total_epoch": ek_codec.k + ct_codec.k,
        "ek_exact_recovery": ek_rec == ek,
        "ct_exact_recovery": ct_rec == ct,
        "ek_sha256": hashlib.sha256(ek).hexdigest()[:16],
        "ct_sha256": hashlib.sha256(ct).hexdigest()[:16],
        "ek_tested_drop_and_shuffle": True,
        "ct_tested_15_burst_loss_and_reverse": True,
    }


@dataclass(frozen=True)
class SPQRConfig:
    chunk_bytes: int = SPQR_DEFAULT_CHUNK_BYTES
    header_bytes: int = SPQR_CHUNK_HEADER_BYTES
    ek_bytes: int = MLKEM768_EK_BYTES
    ct_bytes: int = MLKEM768_CT_BYTES
    adaptive_minority_chunk_cap: Optional[int] = None  # Hardening defense if set

    @property
    def k_ek(self) -> int:
        return math.ceil(self.ek_bytes / self.chunk_bytes)

    @property
    def k_ct(self) -> int:
        return math.ceil(self.ct_bytes / self.chunk_bytes)

    @property
    def k_full(self) -> int:
        return self.k_ek + self.k_ct

    @property
    def overhead_per_msg(self) -> int:
        return self.chunk_bytes + self.header_bytes


def simulate_spqr_epoch_symmetric(
    k_ek: int,
    k_ct: int,
    drop_rate: float,
    trials: int,
    rng: np.random.Generator,
    mid_epoch_compromise: bool = False,
) -> Dict[str, float]:
    """Simulate symmetric alternating-turn SPQR epoch completion under i.i.d. loss p.

    In symmetric chat, Alice sends ek chunks until Bob receives k_ek distinct chunks;
    then Bob encapsulates and sends ct chunks until Alice receives k_ct distinct chunks.
    Total transmitted SPQR-carrying messages until full bidirectional PQ PCS heals:
      - Epoch-aligned compromise: M ~ NB(k_ek + k_ct, 1 - p)
      - Random mid-epoch compromise: remaining tainted chunks U ~ Uniform{1..k_full-1}
        plus a brand-new clean epoch of k_full chunks.
    """
    if drop_rate >= 1.0:
        return {"mean": float("inf"), "p50": float("inf"), "p95": float("inf"), "p99": float("inf")}

    p_deliver = 1.0 - drop_rate
    k_full = k_ek + k_ct

    if not mid_epoch_compromise:
        # Exact Negative Binomial: number of failures before k_full successes + k_full
        failures = rng.negative_binomial(k_full, p_deliver, size=trials)
        samples = failures + k_full
    else:
        # Compromise occurs uniformly across all K message positions u in {1, ..., k_full}
        # Remaining tainted chunks = k_full - u in {0, ..., k_full - 1}, plus fresh epoch k_full
        u = rng.integers(1, k_full + 1, size=trials)
        needed = (k_full - u) + k_full
        # Sample NB(needed_i, p_deliver) + needed_i
        failures = rng.negative_binomial(needed, p_deliver)
        samples = failures + needed

    analytic_mean = (
        (3 * k_full - 1) / (2.0 * p_deliver)
        if mid_epoch_compromise
        else k_full / p_deliver
    )
    analytic_std = (
        math.sqrt(
            ((3 * k_full - 1) / 2.0) * drop_rate / (p_deliver ** 2)
            + (k_full ** 2 - 1) / (12.0 * p_deliver ** 2)
        )
        if mid_epoch_compromise
        else math.sqrt(k_full * drop_rate) / p_deliver
    )

    return {
        "k_ek": int(k_ek),
        "k_ct": int(k_ct),
        "drop_rate": float(drop_rate),
        "mean": float(np.mean(samples)),
        "std": float(np.std(samples)),
        "p50": float(np.percentile(samples, 50)),
        "p90": float(np.percentile(samples, 90)),
        "p95": float(np.percentile(samples, 95)),
        "p99": float(np.percentile(samples, 99)),
        "max": float(np.max(samples)),
        "analytic_mean": float(analytic_mean),
        "analytic_std": float(analytic_std),
        "rel_err_vs_theory": float(abs(np.mean(samples) - analytic_mean) / analytic_mean),
    }


def simulate_asymmetric_turn_chat(
    k_ek: int,
    k_ct: int,
    burst_alice: int,
    burst_bob: int,
    drop_alice: float,
    drop_bob: float,
    trials: int,
    rng: np.random.Generator,
    max_turns: int = 5000,
) -> Dict[str, float]:
    """Discrete-event simulator of asymmetric turn-taking chat (b_A Alice msgs : b_B Bob msgs).

    Phase 1 (EK): Alice streams ek chunks in bursts of b_A; Bob's b_B replies cannot
                  carry ct chunks until Bob receives >= k_ek distinct ek chunks.
    Phase 2 (CT): Once Bob reconstructs ek, Bob streams ct chunks in bursts of b_B;
                  Alice's b_A messages cannot advance ct until Alice receives >= k_ct chunks.

    Returns distribution of total conversation messages exposed (both directions)
    before full PQ PCS heals, plus classical DH healing comparison (2 turns / b_A + b_B msgs).
    """
    exposed_msgs = np.empty(trials, dtype=np.float64)
    turns_used = np.empty(trials, dtype=np.float64)
    stalled = 0

    for t in range(trials):
        ek_recv = 0
        ct_recv = 0
        msgs = 0
        turns = 0
        phase = "EK"

        while turns < max_turns:
            turns += 1
            # Alice burst
            if phase == "EK":
                for _ in range(burst_alice):
                    msgs += 1
                    if rng.random() >= drop_alice:
                        ek_recv += 1
                    if ek_recv >= k_ek:
                        phase = "CT"
                        # Remaining Alice messages in this burst still flow before Bob replies
                # Bob burst (if phase switched to CT during Alice's burst, Bob can start sending ct!)
                if phase == "CT":
                    for _ in range(burst_bob):
                        msgs += 1
                        if rng.random() >= drop_bob:
                            ct_recv += 1
                        if ct_recv >= k_ct:
                            break
                    if ct_recv >= k_ct:
                        break
                else:
                    msgs += burst_bob
            else:
                # Phase == CT: Alice's burst flows while waiting for Bob's remaining ct chunks
                msgs += burst_alice
                for _ in range(burst_bob):
                    msgs += 1
                    if rng.random() >= drop_bob:
                        ct_recv += 1
                    if ct_recv >= k_ct:
                        break
                if ct_recv >= k_ct:
                    break

        if ct_recv < k_ct:
            stalled += 1
            exposed_msgs[t] = float(max_turns * (burst_alice + burst_bob))
            turns_used[t] = float(max_turns)
        else:
            exposed_msgs[t] = float(msgs)
            turns_used[t] = float(turns)

    return {
        "burst_alice": burst_alice,
        "burst_bob": burst_bob,
        "asymmetry_ratio": float(burst_alice / burst_bob),
        "drop_alice": float(drop_alice),
        "drop_bob": float(drop_bob),
        "mean_exposed_msgs": float(np.mean(exposed_msgs)),
        "p50_exposed_msgs": float(np.percentile(exposed_msgs, 50)),
        "p95_exposed_msgs": float(np.percentile(exposed_msgs, 95)),
        "p99_exposed_msgs": float(np.percentile(exposed_msgs, 99)),
        "mean_turns": float(np.mean(turns_used)),
        "stall_rate": float(stalled / trials),
    }


def simulate_adversarial_reorder_buffer_stall(
    k_ek: int,
    k_ct: int,
    reorder_window: int,
    reorder_prob: float,
    max_jitter: int,
    trials: int,
    rng: np.random.Generator,
    max_msgs: int = 4000,
) -> Dict[str, float]:
    """Compare unbounded erasure accumulator (SPQR Braid design) vs bounded reorder window W.

    If a naive receiver evicts chunks older than sliding window W (e.g. W = 2*k_ek)
    under adversarial packet delay/reordering, packets delayed beyond W are dropped
    from the active accumulator, amplifying healing delay. Signal SPQR's unbounded
    epoch accumulator resists pure reordering (delaying only by tail jitter), whereas
    bounded-window implementations suffer severe delay amplification.
    """
    bounded_delays = []
    unbounded_delays = []
    bounded_stalls = 0

    for _ in range(trials):
        # Simulate delivery arrival times for a stream of chunks
        # Unbounded: wait until k_ek chunks arrive, then k_ct chunks arrive
        # Bounded window W: chunk arrives at t_arr; only chunks with seq >= max_seq - W count
        for bounded in (False, True):
            t_total = 0
            stalled = False
            for k_req in (k_ek, k_ct):
                delivered_seqs: set[int] = set()
                in_flight: List[Tuple[int, int]] = []  # (arrival_step, seq)
                max_seen_seq = -1
                step = 0
                seq = 0
                while step < max_msgs:
                    step += 1
                    seq += 1
                    # Adversary delays selected packets by Uniform[1, max_jitter]
                    delay = int(rng.integers(1, max_jitter + 1)) if rng.random() < reorder_prob else 0
                    in_flight.append((step + delay, seq))
                    # Deliver packets arriving at `step`
                    remaining = []
                    for arr_t, s_id in in_flight:
                        if arr_t <= step:
                            if s_id > max_seen_seq:
                                max_seen_seq = s_id
                            if (not bounded) or (s_id >= max_seen_seq - reorder_window):
                                delivered_seqs.add(s_id)
                        else:
                            remaining.append((arr_t, s_id))
                    in_flight = remaining
                    if bounded:
                        delivered_seqs = {s for s in delivered_seqs if s >= max_seen_seq - reorder_window}
                    if len(delivered_seqs) >= k_req:
                        break
                if len(delivered_seqs) < k_req:
                    stalled = True
                t_total += step
            if bounded:
                bounded_delays.append(t_total)
                if stalled:
                    bounded_stalls += 1
            else:
                unbounded_delays.append(t_total)

    return {
        "k_ek": k_ek,
        "k_ct": k_ct,
        "reorder_window": reorder_window,
        "reorder_prob": reorder_prob,
        "max_jitter": max_jitter,
        "unbounded_mean_msgs": float(np.mean(unbounded_delays)),
        "bounded_mean_msgs": float(np.mean(bounded_delays)),
        "bounded_p95_msgs": float(np.percentile(bounded_delays, 95)),
        "bounded_stall_rate": float(bounded_stalls / trials),
        "amplification_bounded_vs_unbounded": float(
            np.mean(bounded_delays) / max(1.0, float(np.mean(unbounded_delays)))
        ),
    }


def run_spqr_experiments(seed: int = 20260401, trials: int = 4000) -> Dict[str, object]:
    """Run full Pillar 1 SPQR discrete-event cryptanalysis & hardening suite."""
    rng = np.random.default_rng(seed)

    # 1. Live GF(2^16) Cauchy RS codec verification on real ML-KEM-768 byte lengths
    codec_verification = verify_gf16_erasure_codec_on_mlkem768(seed=seed)

    spqr = SPQRConfig(chunk_bytes=SPQR_DEFAULT_CHUNK_BYTES)
    dense = SPQRConfig(chunk_bytes=MLKEM768_EK_BYTES, header_bytes=4)

    # 2. Symmetric i.i.d. packet-loss sweep: SPQR vs Dense ML-KEM-768 (aligned & mid-epoch)
    loss_grid = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
    loss_sweep = []
    for p in loss_grid:
        spqr_aligned = simulate_spqr_epoch_symmetric(spqr.k_ek, spqr.k_ct, p, trials, rng, False)
        spqr_mid = simulate_spqr_epoch_symmetric(spqr.k_ek, spqr.k_ct, p, trials, rng, True)
        dense_aligned = simulate_spqr_epoch_symmetric(1, 1, p, trials, rng, False)
        dense_mid = simulate_spqr_epoch_symmetric(1, 1, p, trials, rng, True)
        loss_sweep.append({
            "drop_rate": p,
            "spqr_aligned": spqr_aligned,
            "spqr_mid_epoch": spqr_mid,
            "dense_aligned": dense_aligned,
            "dense_mid_epoch": dense_mid,
            "spqr_vs_dense_aligned_ratio": spqr_aligned["mean"] / dense_aligned["mean"],
            "spqr_mid_vs_dense_aligned_ratio": spqr_mid["mean"] / dense_aligned["mean"],
        })

    # 3. Chunk-size Pareto frontier (per-message overhead vs PCS healing delay)
    chunk_sizes = [24, 32, 42, 64, 96, 128, 256, 512, 1184]
    pareto_frontier = []
    for c in chunk_sizes:
        cfg = SPQRConfig(chunk_bytes=c)
        avg_dense_hdr = (MLKEM768_EK_BYTES + MLKEM768_CT_BYTES) / 2.0 + 4.0
        eff_hdr = (
            avg_dense_hdr
            if c >= MLKEM768_EK_BYTES
            else float(cfg.overhead_per_msg)
        )
        pareto_frontier.append({
            "chunk_bytes": c,
            "header_bytes_per_msg": eff_hdr,
            "bandwidth_reduction_vs_dense": avg_dense_hdr / eff_hdr,
            "k_ek": cfg.k_ek,
            "k_ct": cfg.k_ct,
            "k_full_p0": cfg.k_full,
            "mean_msgs_p20": cfg.k_full / 0.80,
            "mid_epoch_worst_p0": 2 * cfg.k_full - 1,
            "delay_x_bandwidth_product": cfg.k_full * eff_hdr,
        })

    # 4. Asymmetric chat burstiness & adversarial budget-constrained minority-direction drop
    asym_trials = max(400, trials // 8)
    asymmetry_sweep = []
    for b_a, b_b in [(1, 1), (2, 1), (5, 1), (10, 1), (20, 1)]:
        # Honest p = 0
        honest_p0 = simulate_asymmetric_turn_chat(
            spqr.k_ek, spqr.k_ct, b_a, b_b, 0.0, 0.0, asym_trials, rng
        )
        dense_p0 = simulate_asymmetric_turn_chat(
            1, 1, b_a, b_b, 0.0, 0.0, asym_trials, rng
        )
        # Adversarial stealthy 8% global drop budget:
        # (a) Uniform random 8% drop across all packets
        uniform_8pct = simulate_asymmetric_turn_chat(
            spqr.k_ek, spqr.k_ct, b_a, b_b, 0.08, 0.08, asym_trials, rng
        )
        # (b) Targeted minority-direction drop with same 8% global drop budget
        # Effective drop on Bob = min(1.0, delta * (b_A + b_B) / b_B)
        delta = 0.08
        p_bob_targeted = min(1.0, delta * (b_a + b_b) / b_b)
        p_alice_rem = max(0.0, (delta * (b_a + b_b) - p_bob_targeted * b_b) / b_a)
        targeted_8pct = simulate_asymmetric_turn_chat(
            spqr.k_ek, spqr.k_ct, b_a, b_b, p_alice_rem, p_bob_targeted, asym_trials, rng, max_turns=600
        )
        # Hardening defense: adaptive minority-direction chunk scaling (up to 256B on minority bursts)
        c_bob_adapt = min(256, SPQR_DEFAULT_CHUNK_BYTES * max(1, b_a // b_b))
        k_ct_adapt = math.ceil(MLKEM768_CT_BYTES / c_bob_adapt)
        hardened_p0 = simulate_asymmetric_turn_chat(
            spqr.k_ek, k_ct_adapt, b_a, b_b, 0.0, 0.0, asym_trials, rng
        )
        hardened_targeted_8pct = simulate_asymmetric_turn_chat(
            spqr.k_ek, k_ct_adapt, b_a, b_b, p_alice_rem, p_bob_targeted, asym_trials, rng, max_turns=600
        )
        starvation_budget_threshold = b_b / (b_a + b_b)
        asymmetry_sweep.append({
            "burst_alice": b_a,
            "burst_bob": b_b,
            "ratio": b_a / b_b,
            "starvation_drop_budget_threshold": starvation_budget_threshold,
            "spqr_honest_p0_mean": honest_p0["mean_exposed_msgs"],
            "dense_honest_p0_mean": dense_p0["mean_exposed_msgs"],
            "spqr_uniform_8pct_mean": uniform_8pct["mean_exposed_msgs"],
            "spqr_targeted_8pct_p_bob": p_bob_targeted,
            "spqr_targeted_8pct_mean": targeted_8pct["mean_exposed_msgs"],
            "spqr_targeted_8pct_stall_rate": targeted_8pct["stall_rate"],
            "targeted_vs_uniform_amp": (
                targeted_8pct["mean_exposed_msgs"] / uniform_8pct["mean_exposed_msgs"]
            ),
            "hardened_chunk_bytes_bob": c_bob_adapt,
            "hardened_k_ct": k_ct_adapt,
            "hardened_p0_mean": hardened_p0["mean_exposed_msgs"],
            "hardened_targeted_8pct_mean": hardened_targeted_8pct["mean_exposed_msgs"],
            "hardening_p0_speedup": honest_p0["mean_exposed_msgs"] / hardened_p0["mean_exposed_msgs"],
        })

    # 5. Adversarial reorder-window stall analysis
    reorder_sweep = []
    for r_prob in (0.1, 0.3, 0.5, 0.7):
        res = simulate_adversarial_reorder_buffer_stall(
            k_ek=spqr.k_ek,
            k_ct=spqr.k_ct,
            reorder_window=36,
            reorder_prob=r_prob,
            max_jitter=60,
            trials=max(200, trials // 20),
            rng=rng,
            max_msgs=1200,
        )
        reorder_sweep.append(res)

    return {
        "pillar": "Pillar 1: Signal SPQR Triple Ratchet (Oct 2025)",
        "parameters": {
            "mlkem768_ek_bytes": MLKEM768_EK_BYTES,
            "mlkem768_ct_bytes": MLKEM768_CT_BYTES,
            "default_chunk_bytes": SPQR_DEFAULT_CHUNK_BYTES,
            "chunk_header_bytes": SPQR_CHUNK_HEADER_BYTES,
            "k_ek": spqr.k_ek,
            "k_ct": spqr.k_ct,
            "k_full": spqr.k_full,
            "trials": trials,
            "seed": seed,
        },
        "codec_verification": codec_verification,
        "loss_sweep": loss_sweep,
        "pareto_frontier": pareto_frontier,
        "asymmetry_and_targeted_drop_sweep": asymmetry_sweep,
        "reorder_window_sweep": reorder_sweep,
    }


if __name__ == "__main__":
    import json
    out = run_spqr_experiments(trials=2000)
    print(json.dumps({
        "codec": out["codec_verification"],
        "loss_p0_p50": [out["loss_sweep"][0]["spqr_aligned"]["mean"], out["loss_sweep"][5]["spqr_aligned"]["mean"]],
        "asym_10_1": out["asymmetry_and_targeted_drop_sweep"][3],
        "reorder_50pct": out["reorder_window_sweep"][2],
    }, indent=2))
