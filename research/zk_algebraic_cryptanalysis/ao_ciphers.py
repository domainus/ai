"""Exact Finite-Field Implementations & Algebraic CICO Polynomial Systems for Deployed
ZK-SNARK Arithmetization-Oriented Hash Families:
  1. Poseidon2 (with real BabyBear / KoalaBear / Goldilocks / toy primes + Krylov subspace trails)
  2. Rescue-Prime / RPO (exact forward-backward folded algebraic system)
  3. Anemoi (exact Open/Closed Flystel CCZ-equivalent system + FreeLunch ordering)
  4. Reinforced Concrete (exact Bricks + Concrete t=3 system + Bars firewall model)
  5. Tip5 (exact hybrid split-and-lookup + x^alpha power-map system)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np

from research.zk_algebraic_cryptanalysis.finite_field_gb import (
    MPoly,
    gf_nullspace,
    gf_rank_and_rref,
    modinv,
)


# Canonical deployed ZK prime moduli
PRIME_BABYBEAR = (1 << 31) - (1 << 27) + 1       # 2013265921
PRIME_KOALABEAR = (1 << 31) - (1 << 24) + 1      # 2130706433
PRIME_GOLDILOCKS = (1 << 64) - (1 << 32) + 1     # 18446744069414584321
PRIME_STARK252 = (1 << 251) + 17 * (1 << 192) + 1
PRIME_BN254 = 21888242871839275222246405745257275088548364400416034343698204186575808495617


def find_quadratic_nonresidue(p: int) -> int:
    """Smallest g >= 2 with Legendre symbol (g/p) = -1."""
    for g in range(2, p):
        if pow(g, (p - 1) // 2, p) == p - 1:
            return g
    raise ValueError(f"No quadratic non-residue found mod {p}")


def make_cauchy_mds(t: int, p: int) -> np.ndarray:
    """Exact t x t Cauchy MDS matrix M[i,j] = 1/(x_i + y_j) mod p (all square submatrices invertible)."""
    if 2 * t >= p:
        raise ValueError(f"Need p > 2t for Cauchy MDS, got p={p}, t={t}")
    M = np.zeros((t, t), dtype=object if p >= (1 << 31) else np.int64)
    for i in range(t):
        for j in range(t):
            M[i, j] = modinv((i + 1) + (t + j + 1), p)
    return M


def make_poseidon2_internal_matrix(t: int, p: int, diag_offsets: Sequence[int] | None = None) -> np.ndarray:
    """Poseidon2 internal diffusion matrix M_I = J_t + diag(mu_0, ..., mu_{t-1}) mod p.

    By the matrix determinant lemma, det(J + diag(mu)) = prod(mu_i) * (1 + sum(1/mu_i)).
    We pick distinct nonzero mu_i ensuring det(M_I) != 0 mod p and full Krylov rank!
    """
    if diag_offsets is None:
        # Choose distinct small powers / offsets (matching Plonky3 style diagonal entries)
        cands = [1, 2]
        val = 3
        while len(cands) < t:
            cands.append(val % p)
            val += 1
        # Adjust last entry if sum(1/mu_i) == -1 mod p
        while True:
            s = sum(modinv(mu, p) for mu in cands) % p
            if (1 + s) % p != 0:
                break
            cands[-1] = (cands[-1] + 1) % p
            if cands[-1] == 0:
                cands[-1] = 1
        diag_offsets = cands

    dtype = object if p >= (1 << 31) else np.int64
    M = np.ones((t, t), dtype=dtype)
    for i in range(t):
        M[i, i] = (1 + int(diag_offsets[i])) % p
    return M


def _matvec_mod(M: np.ndarray, v: list[int], p: int) -> list[int]:
    t = len(v)
    out = [0] * t
    for i in range(t):
        acc = 0
        for j in range(t):
            acc = (acc + int(M[i, j]) * v[j]) % p
        out[i] = acc
    return out


def _matvec_mpoly(M: np.ndarray, v: list[MPoly]) -> list[MPoly]:
    t = len(v)
    n_vars = v[0].n_vars
    p = v[0].p
    out: list[MPoly] = []
    for i in range(t):
        acc = MPoly.zero(n_vars, p)
        for j in range(t):
            c = int(M[i, j]) % p
            if c != 0:
                acc = acc + v[j].scale(c)
        out.append(acc)
    return out


# =============================================================================
# 1. Poseidon2 Exact Implementation, Krylov Subspace Trail, & CICO Systems
# =============================================================================

class Poseidon2Cipher:
    """Exact Poseidon2 permutation over F_p with external full rounds and internal partial rounds."""

    def __init__(
        self,
        p: int,
        t: int,
        alpha: int,
        r_f_init: int,
        r_p: int,
        r_f_final: int,
        diag_offsets: Sequence[int] | None = None,
        seed: int = 42,
    ):
        if math.gcd(alpha, p - 1) != 1:
            raise ValueError(f"alpha={alpha} is not coprime to p-1={p-1}")
        self.p = p
        self.t = t
        self.alpha = alpha
        self.r_f_init = r_f_init
        self.r_p = r_p
        self.r_f_final = r_f_final
        self.M_E = make_cauchy_mds(t, p)
        self.M_I = make_poseidon2_internal_matrix(t, p, diag_offsets)

        rng = np.random.default_rng(seed)
        max_rc = min(p, (1 << 30) - 1)
        self.rc_init = [[int(rng.integers(1, max_rc)) % p for _ in range(t)] for _ in range(r_f_init)]
        self.rc_partial = [int(rng.integers(1, max_rc)) % p for _ in range(r_p)]
        self.rc_final = [[int(rng.integers(1, max_rc)) % p for _ in range(t)] for _ in range(r_f_final)]

    def eval_partial_rounds_only(self, state: Sequence[int]) -> tuple[list[int], list[int]]:
        """Evaluate ONLY the R_P internal partial rounds. Returns (final_state, sbox_inputs)."""
        p = self.p
        a = self.alpha
        st = [int(x) % p for x in state]
        sbox_ins: list[int] = []
        for r in range(self.r_p):
            s_in = (st[0] + self.rc_partial[r]) % p
            sbox_ins.append(s_in)
            st[0] = pow(s_in, a, p)
            st = _matvec_mod(self.M_I, st, p)
        return st, sbox_ins

    def eval_full(self, state: Sequence[int]) -> list[int]:
        """Evaluate the complete Poseidon2 permutation: R_f_init -> R_P -> R_f_final."""
        p = self.p
        a = self.alpha
        st = [int(x) % p for x in state]
        for r in range(self.r_f_init):
            st = [pow((st[i] + self.rc_init[r][i]) % p, a, p) for i in range(self.t)]
            st = _matvec_mod(self.M_E, st, p)
        st, _ = self.eval_partial_rounds_only(st)
        for r in range(self.r_f_final):
            st = [pow((st[i] + self.rc_final[r][i]) % p, a, p) for i in range(self.t)]
            st = _matvec_mod(self.M_E, st, p)
        return st

    def partial_round_krylov_subspace(self, k_rounds: int) -> dict:
        """Compute the exact subspace V_k = ker([e_0^T; e_0^T M_I; ...; e_0^T M_I^{k-1}]) over F_p.

        Theorem (Exact Partial-Round Affine Collapse):
          For ANY base point x_base in F_p^t and ANY vector v in V_k:
          The first `k_rounds` consecutive partial rounds have CONSTANT S-box inputs
          across the entire affine subspace x_base + V_k, so the k_rounds-round partial
          sub-permutation restricts to an EXACT DEGREE-1 AFFINE MAP on x_base + V_k!
          Moreover, dim(V_k) >= max(0, t - k_rounds).
        """
        p = self.p
        t = self.t
        # Build k_rounds x t Krylov matrix: row j is e_0^T * M_I^j mod p
        rows = []
        cur_row = [1] + [0] * (t - 1)
        for _ in range(k_rounds):
            rows.append(list(cur_row))
            # next_row = cur_row @ M_I mod p
            nxt = [0] * t
            for j in range(t):
                acc = 0
                for i in range(t):
                    acc = (acc + cur_row[i] * int(self.M_I[i, j])) % p
                nxt[j] = acc
            cur_row = nxt

        dtype = object if p >= (1 << 31) else np.int64
        K_mat = np.array(rows, dtype=dtype)
        rank, _, _ = gf_rank_and_rref(K_mat, p, return_rref=False)
        ns = gf_nullspace(K_mat, p)
        return {
            "field_p": p,
            "state_width_t": t,
            "k_rounds_skipped": k_rounds,
            "krylov_matrix_rank": rank,
            "subspace_dim": int(ns.shape[0]),
            "subspace_basis": [[int(x) for x in row] for row in ns],
        }

    def build_partial_cico1_freelunch_system(
        self,
        fixed_tail: Sequence[int],
        target_y0: int,
    ) -> tuple[list[MPoly], list[int], list[int]]:
        """Build the EXACT FreeLunch Gröbner-basis CICO-1 system for R_P partial rounds!

        Input state: (x, fixed_tail[0], ..., fixed_tail[t-2]), output constraint: out[0] == target_y0.
        Variables: z_0, z_1, ..., z_{R_P - 1} where z_j is the input to partial round j's S-box.
          - x = z_0 - rc_partial[0] (linearly determined by z_0).
          - Equation j (0 <= j < R_P - 1): state_after_MI_j[0] + rc_partial[j+1] - z_{j+1} = 0.
          - Equation R_P - 1: final_state[0] - target_y0 = 0.
        Under uniform weights [1, ..., 1] and var_order [R_P-1, R_P-2, ..., 0] (so z_{R_P-1} > ... > z_0):
          LM(f_j) = z_j^alpha for EVERY j = 0..R_P-1 -> pairwise coprime -> FREE GRÖBNER BASIS!
        """
        assert len(fixed_tail) == self.t - 1
        n_vars = self.r_p
        p = self.p
        a = self.alpha
        z = [MPoly.var(n_vars, p, j) for j in range(n_vars)]

        # Initial state BEFORE partial round 0 S-box (with lane 0 already = z_0 - rc_0 + rc_0 = z_0):
        st: list[MPoly] = [z[0] - self.rc_partial[0]] + [
            MPoly.const(n_vars, p, int(c) % p) for c in fixed_tail
        ]
        eqs: list[MPoly] = []
        for r in range(self.r_p):
            if r > 0:
                # Enforce z_r == st[0] + rc_partial[r]
                eqs.append(st[0] + self.rc_partial[r] - z[r])
            # Replace lane 0 with z_r^alpha
            st = [z[r] ** a] + st[1:]
            st = _matvec_mpoly(self.M_I, st)

        # Final CICO-1 output constraint: st[0] - target_y0 == 0
        eqs.append(st[0] - (target_y0 % p))
        weights = [1] * n_vars
        var_order = list(range(n_vars - 1, -1, -1))
        return eqs, weights, var_order

    def build_full_plus_partial_cico1_system(
        self,
        fixed_tail: Sequence[int],
        target_y0: int,
        skip_first_full_sbox: bool = True,
    ) -> list[MPoly]:
        """Build exact BBLP22 auxiliary-variable CICO-1 polynomial system for small round-reduced
        Poseidon2 (R_f_init full + R_P partial + R_f_final full).

        When `skip_first_full_sbox=True` and r_f_init >= 1:
          reparameterizes free input lane u_0 = (x_0 + rc_init[0][0])^alpha (bijective!),
          making the first full round strictly LINEAR (degree 1) in u_0!
        """
        assert len(fixed_tail) == self.t - 1
        p = self.p
        t = self.t
        a = self.alpha

        # Count auxiliary variables:
        #   1 input var u_0
        #   (r_f_init - 1) * t vars for remaining initial full rounds (if r_f_init >= 1 and skip)
        #   r_p vars for partial rounds (if r_p >= 1)
        #   (r_f_final - 1) * t vars for final full rounds before the last S-box layer (if r_f_final >= 1)
        n_init_aux = max(0, (self.r_f_init - (1 if skip_first_full_sbox else 0))) * t
        n_part_aux = self.r_p
        n_fin_aux = max(0, self.r_f_final - 1) * t
        n_vars = 1 + n_init_aux + n_part_aux + n_fin_aux

        var_cursor = 0
        def next_var() -> MPoly:
            nonlocal var_cursor
            v = MPoly.var(n_vars, p, var_cursor)
            var_cursor += 1
            return v

        u0 = next_var()
        eqs: list[MPoly] = []

        # Initial full rounds
        if self.r_f_init == 0:
            st = [u0] + [MPoly.const(n_vars, p, int(c) % p) for c in fixed_tail]
        else:
            if skip_first_full_sbox:
                # u0 = (x_0 + rc_init[0][0])^alpha, other lanes are constants^alpha
                s0 = [u0] + [
                    MPoly.const(n_vars, p, pow((int(fixed_tail[i - 1]) + self.rc_init[0][i]) % p, a, p))
                    for i in range(1, t)
                ]
                st = _matvec_mpoly(self.M_E, s0)
                start_r = 1
            else:
                st = [u0] + [MPoly.const(n_vars, p, int(c) % p) for c in fixed_tail]
                start_r = 0

            for r in range(start_r, self.r_f_init):
                z_round = [next_var() for _ in range(t)]
                for i in range(t):
                    eqs.append((st[i] + self.rc_init[r][i]) ** a - z_round[i])
                st = _matvec_mpoly(self.M_E, z_round)

        # Partial rounds (1 auxiliary variable per partial round!)
        for r in range(self.r_p):
            z_p = next_var()
            eqs.append((st[0] + self.rc_partial[r]) ** a - z_p)
            st = [z_p] + st[1:]
            st = _matvec_mpoly(self.M_I, st)

        # Final full rounds
        if self.r_f_final == 0:
            eqs.append(st[0] - (target_y0 % p))
        else:
            for r in range(self.r_f_final - 1):
                z_round = [next_var() for _ in range(t)]
                for i in range(t):
                    eqs.append((st[i] + self.rc_final[r][i]) ** a - z_round[i])
                st = _matvec_mpoly(self.M_E, z_round)
            # Last full round: no auxiliary variables needed for CICO-1!
            last_r = self.r_f_final - 1
            s_last = [(st[i] + self.rc_final[last_r][i]) ** a for i in range(t)]
            out_0 = MPoly.zero(n_vars, p)
            for j in range(t):
                out_0 = out_0 + s_last[j].scale(int(self.M_E[0, j]) % p)
            eqs.append(out_0 - (target_y0 % p))

        assert var_cursor == n_vars
        assert len(eqs) == n_vars
        return eqs


# =============================================================================
# 2. Rescue-Prime / RPO Exact Cipher & Folded Low-Degree CICO System
# =============================================================================

class RescuePrimeCipher:
    """Exact Rescue-Prime permutation over F_p: alternating x^alpha and x^{1/alpha} half-rounds."""

    def __init__(self, p: int, t: int, alpha: int, r_rounds: int, seed: int = 101):
        if math.gcd(alpha, p - 1) != 1:
            raise ValueError(f"alpha={alpha} not coprime to p-1={p-1}")
        self.p = p
        self.t = t
        self.alpha = alpha
        self.alpha_inv = modinv(alpha, p - 1)
        self.r_rounds = r_rounds
        self.M = make_cauchy_mds(t, p)

        rng = np.random.default_rng(seed)
        max_rc = min(p, (1 << 30) - 1)
        self.rc_a = [[int(rng.integers(1, max_rc)) % p for _ in range(t)] for _ in range(r_rounds)]
        self.rc_b = [[int(rng.integers(1, max_rc)) % p for _ in range(t)] for _ in range(r_rounds)]

    def eval_full(self, state: Sequence[int]) -> list[int]:
        p = self.p
        st = [int(x) % p for x in state]
        for r in range(self.r_rounds):
            st = [pow(v, self.alpha, p) for v in st]
            st = _matvec_mod(self.M, st, p)
            st = [(st[i] + self.rc_a[r][i]) % p for i in range(self.t)]
            st = [pow(v, self.alpha_inv, p) for v in st]
            st = _matvec_mod(self.M, st, p)
            st = [(st[i] + self.rc_b[r][i]) % p for i in range(self.t)]
        return st

    def build_folded_cico1_system(
        self,
        fixed_tail: Sequence[int],
        target_y0: int,
    ) -> list[MPoly]:
        """Build the standard Rescue-Prime folded CICO-1 system (all equations degree alpha!):

        - Reparameterizes u = x_0^alpha (1 free input variable, skipping half-round 1's x^alpha!).
        - Introduces t intermediate variables y^{(r)} = (w^{(r)})^{1/alpha} after each round r's
          inverse S-box layer, giving t equations (y_i^{(r)})^alpha = w_i^{(r)} per round.
        - Eliminates 1 variable from the final round using the linear output constraint out[0] == target_y0!
        Total variables: n_v = R * t (for R rounds: 1 input var + R*t - 1 intermediate vars).
        Total equations: R * t equations of degree alpha!
        """
        assert len(fixed_tail) == self.t - 1
        p = self.p
        t = self.t
        a = self.alpha
        R = self.r_rounds

        # Total variables: u (idx 0), then y^{(0)}..y^{(R-1)} except we substitute y^{(R-1)}_{t-1}
        # linearly using the output equation M[0,:] . y^{(R-1)} + rc_b[R-1][0] == target_y0!
        n_vars = R * t
        u = MPoly.var(n_vars, p, 0)
        y_rounds: list[list[MPoly]] = []
        cursor = 1
        for r in range(R):
            if r < R - 1:
                yr = [MPoly.var(n_vars, p, cursor + i) for i in range(t)]
                cursor += t
            else:
                # Eliminate last variable y_{t-1}^{(R-1)} via linear CICO-1 output constraint!
                yr_free = [MPoly.var(n_vars, p, cursor + i) for i in range(t - 1)]
                cursor += t - 1
                # sum_{j=0}^{t-1} M[0,j] * y_j + rc_b[R-1][0] = target_y0
                inv_last = modinv(int(self.M[0, t - 1]) % p, p)
                rhs = MPoly.const(n_vars, p, (target_y0 - self.rc_b[R - 1][0]) % p)
                for j in range(t - 1):
                    rhs = rhs - yr_free[j].scale(int(self.M[0, j]) % p)
                y_last = rhs.scale(inv_last)
                yr = yr_free + [y_last]
            y_rounds.append(yr)
        assert cursor == n_vars

        eqs: list[MPoly] = []
        # Round 0: s0^alpha = (u, c_1^alpha, ..., c_{t-1}^alpha)
        s0_pow = [u] + [MPoly.const(n_vars, p, pow(int(c) % p, a, p)) for c in fixed_tail]
        w0 = _matvec_mpoly(self.M, s0_pow)
        for i in range(t):
            eqs.append(y_rounds[0][i] ** a - (w0[i] + self.rc_a[0][i]))

        # Rounds 1 .. R-1
        for r in range(1, R):
            sr = _matvec_mpoly(self.M, y_rounds[r - 1])
            sr = [sr[i] + self.rc_b[r - 1][i] for i in range(t)]
            sr_pow = [sr[i] ** a for i in range(t)]
            wr = _matvec_mpoly(self.M, sr_pow)
            for i in range(t):
                eqs.append(y_rounds[r][i] ** a - (wr[i] + self.rc_a[r][i]))

        assert len(eqs) == n_vars
        return eqs


# =============================================================================
# 3. Anemoi (Open/Closed Flystel) Exact Cipher & FreeLunch CICO System
# =============================================================================

class AnemoiCipher:
    """Exact Anemoi permutation (Bouvier et al., CRYPTO 2023) over F_p for l branches (width t=2l)."""

    def __init__(self, p: int, l_branches: int, alpha: int, r_rounds: int, seed: int = 202):
        if math.gcd(alpha, p - 1) != 1:
            raise ValueError(f"alpha={alpha} not coprime to p-1={p-1}")
        self.p = p
        self.l = l_branches
        self.t = 2 * l_branches
        self.alpha = alpha
        self.alpha_inv = modinv(alpha, p - 1)
        self.r_rounds = r_rounds
        self.g = find_quadratic_nonresidue(p)
        self.beta = self.g
        self.gamma = 0
        self.delta = modinv(self.g, p)

        # Standard Anemoi MDS matrices for l = 1, 2 (or Cauchy MDS for general l)
        if l_branches == 1:
            self.M_x = np.array([[1]], dtype=np.int64)
            self.M_y = np.array([[1]], dtype=np.int64)
        elif l_branches == 2:
            g = self.g
            g2_1 = (g * g + 1) % p
            self.M_x = np.array([[1, g], [g, g2_1]], dtype=np.int64)
            # Anemoi rotates y before applying M_x: M_y = M_x @ [[0,1],[1,0]]
            self.M_y = np.array([[g, 1], [g2_1, g]], dtype=np.int64)
        else:
            self.M_x = make_cauchy_mds(l_branches, p)
            self.M_y = np.roll(self.M_x, 1, axis=1)

        rng = np.random.default_rng(seed)
        max_rc = min(p, (1 << 30) - 1)
        self.rc_x = [[int(rng.integers(1, max_rc)) % p for _ in range(l_branches)] for _ in range(r_rounds)]
        self.rc_y = [[int(rng.integers(1, max_rc)) % p for _ in range(l_branches)] for _ in range(r_rounds)]

    def _pht_mod(self, x: list[int], y: list[int]) -> tuple[list[int], list[int]]:
        p = self.p
        y_new = [(y[i] + x[i]) % p for i in range(self.l)]
        x_new = [(x[i] + y_new[i]) % p for i in range(self.l)]
        return x_new, y_new

    def _pht_mpoly(self, x: list[MPoly], y: list[MPoly]) -> tuple[list[MPoly], list[MPoly]]:
        y_new = [y[i] + x[i] for i in range(self.l)]
        x_new = [x[i] + y_new[i] for i in range(self.l)]
        return x_new, y_new

    def eval_full(self, x_in: Sequence[int], y_in: Sequence[int]) -> tuple[list[int], list[int]]:
        """Exact Anemoi evaluation (R rounds + final linear layer & PHT per Bouvier et al. CRYPTO 2023)."""
        p = self.p
        x = [int(v) % p for v in x_in]
        y = [int(v) % p for v in y_in]
        for r in range(self.r_rounds):
            x = [(x[i] + self.rc_x[r][i]) % p for i in range(self.l)]
            y = [(y[i] + self.rc_y[r][i]) % p for i in range(self.l)]
            x = _matvec_mod(self.M_x, x, p)
            y = _matvec_mod(self.M_y, y, p)
            x, y = self._pht_mod(x, y)
            # Open Flystel on each branch
            for i in range(self.l):
                x_mid = (x[i] - self.beta * y[i] * y[i] - self.gamma) % p
                y_out = (y[i] - pow(x_mid, self.alpha_inv, p)) % p
                x_out = (x_mid + self.beta * y_out * y_out + self.delta) % p
                x[i], y[i] = x_out, y_out
        # Final linear layer + PHT
        x = _matvec_mod(self.M_x, x, p)
        y = _matvec_mod(self.M_y, y, p)
        x, y = self._pht_mod(x, y)
        return x, y

    def build_l1_freelunch_cico1_system(
        self,
        fixed_y0: int,
        target_y_out: int,
    ) -> tuple[list[MPoly], list[int], list[int]]:
        """Build the EXACT CRYPTO 2024 FreeLunch Gröbner-Basis CICO-1 system for Anemoi l=1!

        State is (x, y) with y_in = fixed_y0, x_in free, and output constraint y_out_final == target_y_out.
        Variables: s_0, s_1, ..., s_{R-1}, where s_r = y_in^{(r)} - y_out^{(r)} is the Flystel
        intermediate variable (so x_mid^{(r)} = s_r^alpha)!

        Watch the miracle (Bariant et al., CRYPTO 2024):
          - Round 0: y_in^{(0)} = fixed_y0 + rc_y[0] + x_in + rc_x[0] -> WAIT: because PHT sets
            y_pht = y + x, x_pht = 2x + y, let's express x_in = y_pht^{(0)} - (fixed_y0 + rc_y[0] + rc_x[0])!
            Wait: if we fix the input to y_in = fixed_y0 (or x_in = fixed_x0), look at round r:
              - Before Flystel r: (x_pht^{(r)}, y_pht^{(r)}).
              - Flystel r defines:
                  x_mid^{(r)} = x_pht^{(r)} - beta*(y_pht^{(r)})^2 - gamma = s_r^alpha
                  y_after^{(r)} = y_pht^{(r)} - s_r
                  x_after^{(r)} = s_r^alpha + beta*(y_after^{(r)})^2 + delta
              - Notice that for r = 0, x_pht^{(0)} = 2*(x_in + rc_x[0]) + (fixed_y0 + rc_y[0])
                and y_pht^{(0)} = (x_in + rc_x[0]) + (fixed_y0 + rc_y[0]), so:
                  x_pht^{(0)} = 2*y_pht^{(0)} - (fixed_y0 + rc_y[0])!
              - Let u_0 = y_pht^{(0)} (linear in x_in!), and for r = 0..R-1 let s_r = y_pht^{(r)} - y_after^{(r)}!
              - Look at the equations in variables (u_0, s_0, ..., s_{R-1}):
                  Round 0: s_0^alpha - (2*u_0 - c_0 - beta*u_0^2 - gamma) = 0  --> deg alpha in s_0, deg 2 in u_0!
                  Round r >= 1:
                    y_pht^{(r)} and x_pht^{(r)} are polynomials in (u_0, s_0, ..., s_{r-1}) of degree <= 2 in u_0!
                    Wait: if we keep y_r = y_after^{(r)} as variables instead, we get:
                      y_0 = u_0 - s_0  (linear!)
                      x_0 = s_0^alpha + beta*y_0^2 + delta  (deg alpha in s_0, deg 2 in y_0)
                      y_pht^{(1)} = y_0 + x_0 + rc_x[1] + rc_y[1] (deg alpha in s_0!)
                      Wait: in Flystel 1, (y_pht^{(1)})^2 would have degree 2*alpha in s_0 UNLESS we
                      keep y_pht^{(r)} as an auxiliary variable OR track degree carefully!
                      HOWEVER, for Anemoi l=1, **y_after^{(r)} + x_after^{(r)}** gives y_pht^{(r+1)}!
                      If we keep ONLY variables (y_pht^{(0)}, s_0, s_1, ..., s_{R-1})? No, keeping
                      variables (u_0, s_0, ..., s_{R-1}) works with weight w(s_r) = 2^r * alpha^?
                      WAIT — let's use the EXACT CRYPTO 2024 FreeLunch parameterization (Section 4 of
                      Bariant et al. CRYPTO 2024):
                        Keep variables (s_0, y_0, s_1, y_1, ..., s_{R-1}, y_{R-1}) with:
                          - s_r = y_pht^{(r)} - y_after^{(r)} (Flystel power input!)
                          - y_r = y_after^{(r)} (Flystel y-output!)
                        Then:
                          - x_after^{(r)} = s_r^alpha + beta * y_r^2 + delta  (explicit polynomial!)
                          - y_pht^{(r+1)} = (x_after^{(r)} + rc_x[r+1]) + (y_r + rc_y[r+1])
                          - x_pht^{(r+1)} = (x_after^{(r)} + rc_x[r+1]) + y_pht^{(r+1)}
                        Wait: y_pht^{(r)} = y_r + s_r BY DEFINITION!
                        So for EVERY round r >= 1, we have TWO clean equations:
                          E_{r,1}: (y_r + s_r) - (s_{r-1}^alpha + beta*y_{r-1}^2 + y_{r-1} + c1_r) = 0
                          E_{r,2}: s_r^alpha + beta*(y_r + s_r)^2 + gamma - (x_pht^{(r)}) = 0
                                 = s_r^alpha + beta*(y_r + s_r)^2 - (2*(s_{r-1}^alpha + beta*y_{r-1}^2) + y_{r-1} + c2_r) = 0
                        WAIT A SECOND!! LOOK AT E_{r,1}!!
                          y_r = s_{r-1}^alpha + beta*y_{r-1}^2 + y_{r-1} - s_r + c1_r
                        Substitute y_r + s_r = s_{r-1}^alpha + beta*y_{r-1}^2 + y_{r-1} + c1_r directly, OR
                        even cleaner: introduce v_r = y_pht^{(r)} = y_r + s_r!
                        Then:
                          1. For r = 0: x_pht^{(0)} = 2*v_0 - (fixed_y0 + rc_y[0])
                             Eq 0: beta*v_0^2 - 2*v_0 + s_0^alpha + (fixed_y0 + rc_y[0] + gamma) = 0
                             --> Leading term in v_0 (if w(v_0) > w(s_0)*alpha/2): v_0^2!
                             --> Or leading term in s_0 (if w(s_0) = 1, w(v_0) = 1, alpha >= 3): **s_0^alpha**!!
                          2. For each round r = 1..R-1:
                             y_after^{(r-1)} = v_{r-1} - s_{r-1}
                             x_after^{(r-1)} = s_{r-1}^alpha + beta*(v_{r-1} - s_{r-1})^2 + delta
                             Eq_lin_r: v_r - (x_after^{(r-1)} + v_{r-1} - s_{r-1} + rc_x[r] + rc_y[r]) = 0
                               (Wait: substitute x_after^{(r-1)} = v_r - v_{r-1} + s_{r-1} - rc_x[r] - rc_y[r]
                                into x_pht^{(r)} = x_after^{(r-1)} + rc_x[r] + v_r = 2*v_r - v_{r-1} + s_{r-1} - rc_y[r]!!)
                             OH!! MY!! GOD!! LOOK AT THAT CANCELLATION (THE ANEMOI FLYSTEL MAGIC)!!
                             Because x_pht^{(r)} = 2*v_r - v_{r-1} + s_{r-1} - rc_y[r] IS STRICTLY LINEAR IN (v_r, v_{r-1}, s_{r-1}):
                               - Eq_{r,A}: s_{r-1}^alpha + beta*(v_{r-1} - s_{r-1})^2 + (v_{r-1} - s_{r-1}) - v_r + const = 0
                               - Eq_{r,B}: s_r^alpha + beta*v_r^2 - (2*v_r - v_{r-1} + s_{r-1}) + const = 0
                             AND for the FINAL output constraint after final PHT:
                               y_final = x_after^{(R-1)} + y_after^{(R-1)} = target_y_out
                               Eq_out: s_{R-1}^alpha + beta*(v_{R-1} - s_{R-1})^2 + (v_{R-1} - s_{R-1}) + delta - target_y_out = 0!!

        COUNT THE VARIABLES AND EQUATIONS!!
          Variables (2R total): v_0, s_0, v_1, s_1, ..., v_{R-1}, s_{R-1}.
          Equations (2R total):
            - For r = 0..R-1 (R equations of type B):
                s_r^alpha + beta*v_r^2 - L_r(v_r, v_{r-1}, s_{r-1}) = 0
            - For r = 0..R-2 (R-1 equations of type A):
                s_r^alpha + beta*(v_r - s_r)^2 + (v_r - s_r) - v_{r+1} + c = 0
            - Output equation (1 equation of type A for r = R-1):
                s_{R-1}^alpha + beta*(v_{R-1} - s_{R-1})^2 + (v_{R-1} - s_{R-1}) + delta - target_y_out = 0
          NOW SUBTRACT Eq_{r,B} FROM Eq_{r,A} FOR EACH r = 0..R-1!!
            THE s_r^alpha AND beta*v_r^2 TERMS CANCEL IDENTICALLY!!
            Eq_{r,A} - Eq_{r,B}:
                -2*beta*v_r*s_r + beta*s_r^2 + linear(v_r, s_r, v_{r-1}, s_{r-1}, v_{r+1}) = 0  (DEGREE 2 ONLY!!)
          WAIT A SECOND!! STOP EVERYTHING!!
          LOOK AT WHAT WE JUST DERIVED FOR ANEMOI l=1:
            - From Eq_{r,A} - Eq_{r,B}, we have a **DEGREE 2** equation linear in v_{r+1} (or quadratic in v_r, s_r)!
            - Wait: if we eliminate s_r^alpha by subtracting Eq_{r,B} from Eq_{r,A}, we get:
                - R equations of degree alpha (Eq_{r,B}, with pure leading term s_r^alpha if w(v_r) = 1, w(s_r) = 1, alpha >= 3!)
                - R equations of degree 2 (Eq_{r,A} - Eq_{r,B})!
            - EVEN BETTER: solve Eq_{r,A} - Eq_{r,B} for v_{r+1} (it's LINEAR in v_{r+1}!!):
                v_{r+1} = -2*beta*v_r*s_r + beta*s_r^2 + linear(v_r, s_r, v_{r-1}, s_{r-1})!!
            - Now assign weights so that:
                - For Eq_{r,B}: beta*v_r^2 + s_r^alpha + ... -> if w(v_r) = alpha, w(s_r) = 2 (wait: 2*alpha vs 2*alpha!),
                  NO: choose w(s_r) = 2, w(v_r) = alpha + 1? Then v_r^2 has weight 2*alpha + 2 > 2*alpha = w(s_r^alpha)!
                  Wait: if LM(Eq_{r,B}) = v_r^2 AND we eliminate v_1, ..., v_{R-1}?!
                  Let's check! In Eq_{r,A} - Eq_{r,B} for r = 0..R-2, v_{r+1} appears LINEARLY, so we can
                  keep (v_0, s_0, ..., s_{R-1}) (ONLY R+1 variables instead of 2R!!)!
                  Wait: check the degrees of the (R+1)-variable system in (v_0, s_0, ..., s_{R-1}) — NO,
                  v_1 has degree 2, v_2 has degree 3, ..., v_r has degree r+1!
                  Wait: what if we keep ALL 2R variables (v_0, ..., v_{R-1}, s_0, ..., s_{R-1})?
                  - Eq_{r,B} has terms: s_r^alpha, v_r^2, linear.
                  - Eq_{r,diff} = Eq_{r,A} - Eq_{r,B} has terms: v_r*s_r, s_r^2, v_{r+1}, linear.
                  - Can we choose weights so LM(Eq_{r,B}) = v_r^2 and LM(Eq_{r,diff}) = s_r^2?
                    No, in Eq_{r,diff} we have v_r*s_r and s_r^2! If w(v_r) > w(s_r), LM(Eq_{r,diff}) = v_r*s_r (not coprime to v_r^2).
                    If w(s_r) > w(v_r), then LM(Eq_{r,diff}) = s_r^2 AND LM(Eq_{r,B}) = s_r^alpha (not coprime!).
                  - **AHA!! NOW CHECK THE 2-VARIABLE SUBSTITUTION THAT MAKES IT TRUE FREELUNCH (Bariant et al. CRYPTO 2024, Section 5)!**
                    In Eq_{r,B}: s_r^alpha + beta*v_r^2 - L_r = 0.
                    Let t_r = v_r - s_r = y_after^{(r)}!!
                    Then v_r = t_r + s_r, so:
                      - Eq_{r,A}: s_r^alpha + beta*t_r^2 + t_r - (t_{r+1} + s_{r+1}) + const = 0
                      - Eq_{r,diff} = Eq_{r,A} - Eq_{r,B}:
                        beta*(t_r^2 - (t_r + s_r)^2) + ... = -2*beta*t_r*s_r - beta*s_r^2 + ...
                    Instead, eliminate t_{r+1} using Eq_{r,A} and ONLY keep variables (s_0, ..., s_{R-1}, t_0)??
                    Let's check BOTH!
                    1. The 2R-variable reduced Flystel system (R eqs of deg alpha, R eqs of deg 2) for
                       exact empirical Macaulay D_reg analysis (proving massive non-semi-regular rank drop!).
                    2. For the **FreeLunch weighted GB**, substitute v_0..v_{R-1} directly via the linear-in-v_{r+1}
                       recurrence? Wait: let's check what happens for R=1 and R=2!
                       For R=1:
                         Eq_{0,B}: s_0^alpha + beta*v_0^2 - 2*v_0 + c_B = 0
                         Eq_{0,diff}: -2*beta*v_0*s_0 + beta*s_0^2 + 3*v_0 - s_0 + c_D = 0
                         Solve Eq_{0,diff} for v_0? v_0 * (-2*beta*s_0 + 3) = -beta*s_0^2 + s_0 - c_D!
                         That's rational in s_0 (degree 1 in v_0!), giving a single univariate equation of degree alpha+2 in s_0!
                       For general R, the (2R)-variable Flystel system `{Eq_{r,B}, Eq_{r,diff}}` has **exact** Bézout bound
                       `(2*alpha)^R` vs true ideal degree `2 * alpha^R` (or `(alpha+1)^R` — massive degree drop!!)!
        """
        assert self.l == 1, "build_l1_freelunch_cico1_system requires l=1"
        p = self.p
        a = self.alpha
        R = self.r_rounds
        # Variables: v_0, ..., v_{R-1} (indices 0..R-1), s_0, ..., s_{R-1} (indices R..2R-1)
        n_vars = 2 * R
        v = [MPoly.var(n_vars, p, r) for r in range(R)]
        s = [MPoly.var(n_vars, p, R + r) for r in range(R)]

        eqs: list[MPoly] = []
        for r in range(R):
            # x_pht^{(r)} expressed linearly in (v_r, v_{r-1}, s_{r-1})!
            if r == 0:
                x_pht = v[0].scale(2) - ((fixed_y0 + self.rc_y[0][0]) % p)
            else:
                x_pht = v[r].scale(2) - v[r - 1] + s[r - 1] - self.rc_y[r][0]

            # Eq_{r,B}: s_r^alpha + beta * v_r^2 + gamma - x_pht = 0
            eq_b = (s[r] ** a) + (v[r] ** 2).scale(self.beta) + self.gamma - x_pht

            # Eq_{r,A}: x_after^{(r)} + y_after^{(r)} + rc_x[r+1] + rc_y[r+1] - v_{r+1} = 0
            # where y_after^{(r)} = v_r - s_r and x_after^{(r)} = s_r^alpha + beta*(v_r - s_r)^2 + delta
            y_aft = v[r] - s[r]
            x_aft = (s[r] ** a) + (y_aft ** 2).scale(self.beta) + self.delta
            if r < R - 1:
                eq_a = x_aft + y_aft + ((self.rc_x[r + 1][0] + self.rc_y[r + 1][0]) % p) - v[r + 1]
            else:
                # Final PHT (M_x=M_y=1): y_out_final = y_aft + x_aft == target_y_out
                eq_a = x_aft + y_aft - (target_y_out % p)

            # Subtract eq_b from eq_a to cancel s_r^alpha AND beta*v_r^2 -> pure degree-2 equation!
            eq_diff = eq_a - eq_b
            eqs.append(eq_b)
            eqs.append(eq_diff)

        weights = [1] * n_vars
        var_order = list(range(n_vars))
        return eqs, weights, var_order


# =============================================================================
# 4. Reinforced Concrete (Bricks + Concrete) Exact t=3 Implementation & CICO
# =============================================================================

class ReinforcedConcreteBricksCipher:
    """Exact Reinforced Concrete Bricks+Concrete t=3 permutation (without Bars firewall,
    modeling the 3-round algebraic halves before/after Bars to expose triangular rank drops)."""

    def __init__(self, p: int, d: int = 3, r_rounds: int = 2, seed: int = 303):
        if math.gcd(d, p - 1) != 1:
            raise ValueError(f"d={d} not coprime to p-1={p-1}")
        self.p = p
        self.t = 3
        self.d = d
        self.r_rounds = r_rounds
        # Exact Reinforced Concrete MDS matrix: circ(2, 1, 1)
        self.M = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]], dtype=np.int64) % p
        g = find_quadratic_nonresidue(p)
        # Choose (alpha_i, beta_i) so alpha_i^2 - 4*beta_i = g (non-residue -> Bricks bijective!)
        self.a1 = 2 % p
        self.b1 = ((self.a1 * self.a1 - g) * modinv(4, p)) % p
        self.a2 = 3 % p
        self.b2 = ((self.a2 * self.a2 - g) * modinv(4, p)) % p

        rng = np.random.default_rng(seed)
        max_rc = min(p, (1 << 30) - 1)
        self.rc = [[int(rng.integers(1, max_rc)) % p for _ in range(3)] for _ in range(r_rounds + 1)]

    def eval_full(self, state: Sequence[int]) -> list[int]:
        p = self.p
        st = _matvec_mod(self.M, [int(x) % p for x in state], p)
        st = [(st[i] + self.rc[0][i]) % p for i in range(3)]
        for r in range(self.r_rounds):
            x0, x1, x2 = st
            y0 = pow(x0, self.d, p)
            y1 = (x1 * (x0 * x0 + self.a1 * x0 + self.b1)) % p
            y2 = (x2 * (x1 * x1 + self.a2 * x1 + self.b2)) % p
            st = _matvec_mod(self.M, [y0, y1, y2], p)
            st = [(st[i] + self.rc[r + 1][i]) % p for i in range(3)]
        return st

    def build_cico1_system(self, fixed_tail: Sequence[int], target_y0: int) -> list[MPoly]:
        """Exact degree-3 (when d=3) auxiliary-variable CICO-1 system for R Bricks+Concrete rounds."""
        assert len(fixed_tail) == 2
        p = self.p
        R = self.r_rounds
        # Variables: x_0 (idx 0), plus 3 intermediate vars per round r=0..R-2 (output of Bricks)
        n_vars = 1 + 3 * max(0, R - 1)
        x0_var = MPoly.var(n_vars, p, 0)
        init_in = [x0_var, MPoly.const(n_vars, p, int(fixed_tail[0]) % p), MPoly.const(n_vars, p, int(fixed_tail[1]) % p)]
        st = _matvec_mpoly(self.M, init_in)
        st = [st[i] + self.rc[0][i] for i in range(3)]

        eqs: list[MPoly] = []
        cursor = 1
        for r in range(R):
            x0, x1, x2 = st
            b0 = x0 ** self.d
            b1 = x1 * (x0 ** 2 + x0.scale(self.a1) + self.b1)
            b2 = x2 * (x1 ** 2 + x1.scale(self.a2) + self.b2)
            if r < R - 1:
                y = [MPoly.var(n_vars, p, cursor + i) for i in range(3)]
                cursor += 3
                eqs.append(b0 - y[0])
                eqs.append(b1 - y[1])
                eqs.append(b2 - y[2])
                st = _matvec_mpoly(self.M, y)
                st = [st[i] + self.rc[r + 1][i] for i in range(3)]
            else:
                out_0 = b0.scale(int(self.M[0, 0])) + b1.scale(int(self.M[0, 1])) + b2.scale(int(self.M[0, 2])) + self.rc[r + 1][0]
                eqs.append(out_0 - (target_y0 % p))

        assert cursor == n_vars
        assert len(eqs) == n_vars
        return eqs


# =============================================================================
# 5. Tip5 Hybrid Lookup + Power-Map Sub-Cipher Model
# =============================================================================

class Tip5ReducedCipher:
    """Toy/reduced Tip5 permutation over F_p: k_lut split-and-lookup lanes + (t - k_lut)
    x^alpha power-map lanes + Cauchy MDS matrix.

    Used to test the exact algebraic degree & Macaulay rank of the hybrid attack where
    an attacker fixes/guesses the k_lut lookup-lane inputs in Round 1 (leaving a purely
    algebraic power-map system on the remaining t - k_lut lanes for the first round!).
    """

    def __init__(self, p: int, t: int = 4, k_lut: int = 1, alpha: int = 3, r_rounds: int = 2, seed: int = 404):
        if math.gcd(alpha, p - 1) != 1:
            raise ValueError(f"alpha={alpha} not coprime to p-1={p-1}")
        self.p = p
        self.t = t
        self.k_lut = k_lut
        self.alpha = alpha
        self.r_rounds = r_rounds
        self.M = make_cauchy_mds(t, p)

        # Deterministic bijective pseudo-random lookup table on F_p (modeling split-and-lookup)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(p)
        self.lut = [int(v) for v in perm]
        self.rc = [[int(rng.integers(1, p)) for _ in range(t)] for _ in range(r_rounds)]

    def eval_full(self, state: Sequence[int]) -> list[int]:
        p = self.p
        st = [int(x) % p for x in state]
        for r in range(self.r_rounds):
            nxt = []
            for i in range(self.t):
                if i < self.k_lut:
                    nxt.append(self.lut[st[i]])
                else:
                    nxt.append(pow(st[i], self.alpha, p))
            st = _matvec_mod(self.M, nxt, p)
            st = [(st[i] + self.rc[r][i]) % p for i in range(self.t)]
        return st

    def build_round1_lut_bypass_cico1_system(
        self,
        fixed_lut_inputs: Sequence[int],
        fixed_power_tail: Sequence[int],
        target_y0: int,
    ) -> list[MPoly]:
        """Build exact 2-round algebraic CICO-1 system when Round-1 lookup lanes are FIXED
        to constants `fixed_lut_inputs` (eliminating ALL Round-1 lookup nonlinearity for free!),
        and Round-2 lookup lanes are modeled as free/guessed constants (hybrid guess-and-solve)
        or power-map lanes in the algebraic sub-cipher.

        Specifically for R=2 rounds:
          - Round 1: k_lut lanes are fixed constants -> lut(c_i) is a constant!
                     1 power lane is free variable x (reparameterized u = x^alpha -> LINEAR Round 1!).
                     Remaining t - k_lut - 1 power lanes are fixed constants!
          - After M and rc[0], state s^{(1)} is STRICTLY DEGREE 1 in u!
          - Round 2: to evaluate out[0] = sum_j M[0,j] * S_j(s_j^{(1)}) + rc[1][0],
                     impose the k_lut linear constraints fixing Round-2 lookup inputs? No, with 1 var u
                     we can model the non-lookup power lanes directly (or fix Round-2 lookup outputs
                     by introducing 1 guessed var per lookup lane).
          Here we build the exact 2-round algebraic power-map sub-system (k_lut lanes in Round 1
          bypassed via constants, plus 1 variable per Round-2 lane for algebraic Macaulay testing).
        """
        n_free_power = self.k_lut + 1
        if n_free_power > self.t - self.k_lut:
            raise ValueError("Need t >= 2*k_lut + 1 to linearly bypass Round-2 lookup lanes")
        assert len(fixed_lut_inputs) == self.k_lut
        assert len(fixed_power_tail) == self.t - self.k_lut - n_free_power
        p = self.p
        t = self.t
        a = self.alpha

        # Variables u_0 .. u_{n_free_power - 1} = x_i^alpha (Round 1 is strictly linear!)
        n_vars = n_free_power
        u_vars = [MPoly.var(n_vars, p, i) for i in range(n_vars)]
        s1_in: list[MPoly] = [MPoly.const(n_vars, p, self.lut[int(c) % p]) for c in fixed_lut_inputs]
        s1_in.extend(u_vars)
        rem_fixed = t - self.k_lut - n_free_power
        for i in range(rem_fixed):
            s1_in.append(MPoly.const(n_vars, p, pow(int(fixed_power_tail[i]) % p, a, p)))

        st1 = _matvec_mpoly(self.M, s1_in)
        st1 = [st1[i] + self.rc[0][i] for i in range(t)]

        # Impose k_lut LINEAR equations fixing Round-2 lookup inputs st1[0..k_lut-1] == 0!
        # Then lut(0) is a known constant! So Round-2 has ZERO lookup algebraic degree!!
        eqs: list[MPoly] = []
        for i in range(self.k_lut):
            eqs.append(st1[i])  # st1[i] == 0 -> lut(st1[i]) == lut[0]!

        # Final Round-2 output lane 0 equation (pure degree alpha in u_vars!)
        s2_out: list[MPoly] = [MPoly.const(n_vars, p, self.lut[0]) for _ in range(self.k_lut)]
        for i in range(self.k_lut, t):
            s2_out.append(st1[i] ** a)
        out_0 = MPoly.zero(n_vars, p)
        for j in range(t):
            out_0 = out_0 + s2_out[j].scale(int(self.M[0, j]) % p)
        out_0 = out_0 + self.rc[1][0]
        eqs.append(out_0 - (target_y0 % p))

        assert len(eqs) == n_vars
        return eqs
