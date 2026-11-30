"""Exact synthetic finite-field generators & verifiers for UOV, MAYO, and SNOVA.

Strictly theoretical / toy synthetic instances over small finite fields GF(q)
for exact algebraic cryptanalysis, Macaulay rank verification, and Oil-subspace testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .finite_field import FiniteField, GF


def upper_triangularize(field: FiniteField, M: np.ndarray) -> np.ndarray:
    """Return upper-triangular matrix U such that x^T U x == x^T M x for all x over GF(q)."""
    n = M.shape[0]
    U = field.zeros((n, n))
    for i in range(n):
        U[i, i] = M[i, i]
        for j in range(i + 1, n):
            U[i, j] = field.add(int(M[i, j]), int(M[j, i]))
    return U


def polar_matrix(field: FiniteField, M: np.ndarray) -> np.ndarray:
    """Return polar bilinear form matrix B = M + M^T of quadratic form x^T M x.

    In characteristic 2, B is strictly alternating (0 diagonal, B == B^T).
    In odd characteristic, B is symmetric and B(x, y) = P(x + y) - P(x) - P(y).
    """
    return field.add_arr(M, M.T)


def eval_quadratic_form(field: FiniteField, U: np.ndarray, x: np.ndarray) -> int:
    """Evaluate x^T U x over GF(q)."""
    Ux = field.matvec(U, x)
    return field.dot(x, Ux)


def verify_oil_subspace(
    field: FiniteField,
    P_mats: List[np.ndarray],
    O_basis: np.ndarray,
    expected_dim: Optional[int] = None,
    check_bilinear_direct: bool = False,
) -> Tuple[bool, str]:
    """Verify that O_basis spans an isotropic subspace O where P_i(O) == 0 for all i.

    Parameters
    ----------
    P_mats : list of (n, n) matrices defining quadratic forms x^T P_i x (or bilinear forms).
    O_basis : (o, n) matrix whose rows span the candidate Oil subspace.
    expected_dim : if provided, assert rank(O_basis) == expected_dim.
    check_bilinear_direct : if True, verify u^T P_i w == 0 for all u, w in O directly
        (exact SNOVA condition for non-symmetric [P_i]). Otherwise verify both
        P_i(u) == 0 and polar P'_i(u, w) == 0 for all basis vectors u, w in O.
    """
    rk = field.rank(O_basis)
    if expected_dim is not None and rk != expected_dim:
        return False, f"Expected Oil dim {expected_dim}, got rank {rk}"
    o = O_basis.shape[0]
    for idx, P in enumerate(P_mats):
        # Compute O P O^T (shape o x o)
        OPO = field.matmul(field.matmul(O_basis, P), O_basis.T)
        if check_bilinear_direct:
            if not np.all(OPO == 0):
                return False, f"Direct bilinear form P[{idx}] nonzero on O x O"
        else:
            # Diagonal entries must be 0: P_i(u_a) = 0
            if not np.all(np.diag(OPO) == 0):
                return False, f"Quadratic form P[{idx}] nonzero on basis vector of O"
            # Polar form B_i = P_i + P_i^T must vanish on O x O
            OBO = field.add_arr(OPO, OPO.T)
            if not np.all(OBO == 0):
                return False, f"Polar form P'[{idx}] nonzero on O x O"
    return True, "OK"


# =============================================================================
# 1. UOV (Unbalanced Oil and Vinegar)
# =============================================================================


@dataclass
class UOVInstance:
    field: FiniteField
    n: int
    m: int
    o: int
    P_mats: List[np.ndarray]      # Upper-triangular public quadratic matrices
    B_mats: List[np.ndarray]      # Polar matrices P_i + P_i^T (alternating in char 2)
    O_basis: np.ndarray           # (o, n) secret Oil subspace basis (rows)
    T: np.ndarray                 # Secret invertible (n, n) linear map

    @property
    def v(self) -> int:
        return self.n - self.o

    def verify(self, O_cand: np.ndarray) -> Tuple[bool, str]:
        return verify_oil_subspace(self.field, self.P_mats, O_cand, expected_dim=self.o)


def generate_uov(
    q: int,
    n: int,
    m: int,
    o: Optional[int] = None,
    seed: int = 0,
) -> UOVInstance:
    """Generate a synthetic UOV instance over GF(q) with n vars, m eqs, o oil vars."""
    if o is None:
        o = m
    if not (1 <= o < n):
        raise ValueError(f"Need 1 <= o < n, got o={o}, n={n}")
    field = GF(q)
    rng = np.random.default_rng(seed)
    v = n - o

    # Secret transformation T = [[I_v, T_12], [0, I_o]] * random_mix or general invertible T
    # Use a general random invertible T so Oil space is in generic position!
    T = field.random_invertible(n, rng)
    T_inv = field.inv_matrix(T)
    # Oil space O = T^{-1}({0}^v x F^o), basis rows = last o columns of T_inv transposed
    O_basis = T_inv[:, v:].T.copy()

    P_mats: List[np.ndarray] = []
    B_mats: List[np.ndarray] = []
    for _ in range(m):
        F = field.zeros((n, n))
        # Vinegar-vinegar upper triangle + vinegar-oil block
        F[:v, :v] = np.triu(field.random_array((v, v), rng))
        F[:v, v:] = field.random_array((v, o), rng)
        # Oil-oil block is identically ZERO
        raw_P = field.matmul(field.matmul(T.T, F), T)
        U = upper_triangularize(field, raw_P)
        B = polar_matrix(field, U)
        P_mats.append(U)
        B_mats.append(B)

    inst = UOVInstance(
        field=field, n=n, m=m, o=o, P_mats=P_mats, B_mats=B_mats, O_basis=O_basis, T=T
    )
    ok, msg = inst.verify(O_basis)
    assert ok, f"Internal UOV generation failure: {msg}"
    return inst


# =============================================================================
# 2. MAYO (Whipped UOV)
# =============================================================================


def _poly_mod_gfq(field: FiniteField, a: List[int], mod: List[int]) -> List[int]:
    """Return a(x) mod mod(x) over GF(q), where mod is monic of degree m >= 0."""
    m = len(mod) - 1
    if m == 0:
        return [0]
    res = list(a)
    while len(res) - 1 >= m:
        c = res[-1]
        if c != 0:
            shift = len(res) - 1 - m
            for k in range(m + 1):
                if mod[k] != 0:
                    res[shift + k] = field.sub(res[shift + k], field.mul(c, mod[k]))
        res.pop()
    while len(res) > 1 and res[-1] == 0:
        res.pop()
    return res if res else [0]


def _poly_mul_mod_gfq(field: FiniteField, a: List[int], b: List[int], mod: List[int]) -> List[int]:
    if (len(a) == 1 and a[0] == 0) or (len(b) == 1 and b[0] == 0):
        return [0]
    prod = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj != 0:
                prod[i + j] = field.add(prod[i + j], field.mul(ai, bj))
    return _poly_mod_gfq(field, prod, mod)


def _poly_pow_mod_gfq(field: FiniteField, base: List[int], exp: int, mod: List[int]) -> List[int]:
    res = [1]
    cur = _poly_mod_gfq(field, base, mod)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mul_mod_gfq(field, res, cur, mod)
        cur = _poly_mul_mod_gfq(field, cur, cur, mod)
        e >>= 1
    return res


def _poly_gcd_gfq(field: FiniteField, a: List[int], b: List[int]) -> List[int]:
    a = list(a)
    b = list(b)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    while len(b) > 1 and b[-1] == 0:
        b.pop()
    while not (len(b) == 1 and b[0] == 0):
        # Make b monic for division
        inv_lead = field.inv(b[-1])
        b_monic = [field.mul(c, inv_lead) for c in b]
        rem = _poly_mod_gfq(field, a, b_monic)
        a, b = b_monic, rem
    if not (len(a) == 1 and a[0] == 0):
        inv_lead = field.inv(a[-1])
        a = [field.mul(c, inv_lead) for c in a]
    return a


def _is_irreducible_gfq(field: FiniteField, poly: List[int]) -> bool:
    """Rabin's exact irreducibility test over GF(q) for monic poly of degree m >= 1."""
    m = len(poly) - 1
    if m == 1:
        return True
    if poly[0] == 0:
        return False
    q = field.q
    # Compute prime divisors of m
    primes = []
    tmp = m
    d = 2
    while d * d <= tmp:
        if tmp % d == 0:
            primes.append(d)
            while tmp % d == 0:
                tmp //= d
        d += 1
    if tmp > 1:
        primes.append(tmp)

    x_poly = [0, 1]
    # Check x^{q^m} == x mod poly
    xq = x_poly
    for k in range(1, m + 1):
        xq = _poly_pow_mod_gfq(field, xq, q, poly)
        if k in [m // r for r in primes]:
            # Check gcd(x^{q^k} - x, poly) == 1
            diff = list(xq)
            if len(diff) < 2:
                diff.extend([0] * (2 - len(diff)))
            diff[1] = field.sub(diff[1], 1)
            g = _poly_gcd_gfq(field, poly, diff)
            if len(g) > 1:
                return False
    return xq == [0, 1]


def _find_irreducible_companion(field: FiniteField, m: int, seed: int = 0) -> np.ndarray:
    """Construct an m x m companion matrix E over GF(q) of a PROVABLY IRREDUCIBLE monic
    polynomial of degree m over GF(q) (verified via Rabin's irreducibility test).
    """
    rng = np.random.default_rng(seed + 10007 * m + field.q)
    for _ in range(5000):
        c = [int(rng.integers(0, field.q)) for _ in range(m)]
        if c[0] == 0:
            c[0] = int(rng.integers(1, field.q))
        poly = c + [1]
        if _is_irreducible_gfq(field, poly):
            E = field.zeros((m, m))
            for i in range(m - 1):
                E[i + 1, i] = 1
            for i in range(m):
                E[i, m - 1] = field.neg(c[i])
            return E
    raise RuntimeError(f"Failed to find irreducible degree-{m} polynomial over {field}")


@dataclass
class MAYOInstance:
    field: FiniteField
    n: int
    m: int
    o: int
    k: int
    P_mats: List[np.ndarray]      # Base UOV public map P = (P_1, ..., P_m)
    B_mats: List[np.ndarray]      # Polar forms of base map P
    E_mat: np.ndarray             # m x m emulsification companion matrix E
    E_exponents: Dict[Tuple[int, int], int]  # (i, j) -> power of E for block (i, j)
    O_basis: np.ndarray           # (o, n) secret Oil subspace basis
    T: np.ndarray

    @property
    def v(self) -> int:
        return self.n - self.o

    def eval_base(self, x: np.ndarray) -> np.ndarray:
        return self.field.arr([eval_quadratic_form(self.field, U, x) for U in self.P_mats])

    def eval_polar(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.field.arr([self.field.dot(x, self.field.matvec(B, y)) for B in self.B_mats])

    def _E_pow(self, exp: int) -> np.ndarray:
        res = self.field.eye(self.m)
        base = self.E_mat
        e = exp
        while e > 0:
            if e & 1:
                res = self.field.matmul(res, base)
            base = self.field.matmul(base, base)
            e >>= 1
        return res

    def eval_whipped(self, xs: List[np.ndarray]) -> np.ndarray:
        """Evaluate whipped map P*(x_0, ..., x_{k-1}) in GF(q)^m."""
        if len(xs) != self.k:
            raise ValueError(f"Expected {self.k} vectors, got {len(xs)}")
        acc = self.field.zeros(self.m)
        for i in range(self.k):
            E_ii = self._E_pow(self.E_exponents[(i, i)])
            acc = self.field.add_arr(acc, self.field.matvec(E_ii, self.eval_base(xs[i])))
            for j in range(i + 1, self.k):
                E_ij = self._E_pow(self.E_exponents[(i, j)])
                acc = self.field.add_arr(
                    acc, self.field.matvec(E_ij, self.eval_polar(xs[i], xs[j]))
                )
        return acc

    def whipped_public_matrices(self) -> List[np.ndarray]:
        """Return the m explicit (k*n) x (k*n) quadratic form matrices of P*(x_0, ..., x_{k-1})."""
        N = self.k * self.n
        W_mats = [self.field.zeros((N, N)) for _ in range(self.m)]
        for i in range(self.k):
            E_ii = self._E_pow(self.E_exponents[(i, i)])
            for r in range(self.m):
                block = self.field.zeros((self.n, self.n))
                for s in range(self.m):
                    c = int(E_ii[r, s])
                    if c != 0:
                        block = self.field.add_arr(block, self.field.mul_scalar(self.P_mats[s], c))
                W_mats[r][i * self.n : (i + 1) * self.n, i * self.n : (i + 1) * self.n] = block
            for j in range(i + 1, self.k):
                E_ij = self._E_pow(self.E_exponents[(i, j)])
                for r in range(self.m):
                    block = self.field.zeros((self.n, self.n))
                    for s in range(self.m):
                        c = int(E_ij[r, s])
                        if c != 0:
                            block = self.field.add_arr(
                                block, self.field.mul_scalar(self.B_mats[s], c)
                            )
                    W_mats[r][i * self.n : (i + 1) * self.n, j * self.n : (j + 1) * self.n] = block
        return W_mats

    def verify(self, O_cand: np.ndarray) -> Tuple[bool, str]:
        ok, msg = verify_oil_subspace(self.field, self.P_mats, O_cand, expected_dim=self.o)
        if not ok:
            return False, msg
        # Also verify whipped map P*(u_0, ..., u_{k-1}) == 0 on O^k
        rng = np.random.default_rng(12345)
        for _ in range(3):
            coeffs = self.field.random_array((self.k, O_cand.shape[0]), rng)
            xs = [self.field.matvec(O_cand.T, coeffs[i]) for i in range(self.k)]
            if not np.all(self.eval_whipped(xs) == 0):
                return False, "Whipped map P* failed to vanish on O^k"
        return True, "OK"


def generate_mayo(
    q: int,
    n: int,
    m: int,
    o: int,
    k: int,
    seed: int = 0,
) -> MAYOInstance:
    """Generate a synthetic MAYO (whipped UOV) instance over GF(q)."""
    base = generate_uov(q=q, n=n, m=m, o=o, seed=seed)
    E_mat = _find_irreducible_companion(base.field, m, seed=seed)
    E_exponents: Dict[Tuple[int, int], int] = {}
    cnt = 0
    for i in range(k):
        for j in range(i, k):
            E_exponents[(i, j)] = cnt
            cnt += 1
    inst = MAYOInstance(
        field=base.field,
        n=n,
        m=m,
        o=o,
        k=k,
        P_mats=base.P_mats,
        B_mats=base.B_mats,
        E_mat=E_mat,
        E_exponents=E_exponents,
        O_basis=base.O_basis,
        T=base.T,
    )
    ok, msg = inst.verify(base.O_basis)
    assert ok, f"Internal MAYO generation failure: {msg}"
    return inst


# =============================================================================
# 3. SNOVA (Matrix-Ring / Block-Ring UOV over Mat_{l x l}(GF(q)) with F_q[S])
# =============================================================================


def find_symmetric_irreducible_S(
    field: FiniteField,
    l: int,
    seed: int = 0,
) -> Tuple[np.ndarray, FiniteField, np.ndarray, List[int]]:
    """Find a symmetric l x l matrix S over GF(q) whose characteristic polynomial
    is irreducible of degree l over GF(q).

    Returns (S, ext_field, embed_map, eigenvalues_in_ext) where eigenvalues are
    ordered as a Galois orbit [lam, lam^q, lam^(q^2), ..., lam^(q^(l-1))].
    """
    q = field.q
    ext = GF(q**l)
    embed = ext.embed_subfield(field)
    rng = np.random.default_rng(seed + 997 * l + 31 * q)

    for _attempt in range(5000):
        # Sample random symmetric l x l matrix over GF(q)
        A = field.random_array((l, l), rng)
        S = field.zeros((l, l))
        for i in range(l):
            S[i, i] = A[i, i]
            for j in range(i + 1, l):
                S[i, j] = A[i, j]
                S[j, i] = A[i, j]
        # Embed into GF(q^l) and check roots of det(S - lam I)
        S_ext = embed[S]
        # Quick check: no eigenvalues in base field GF(q)
        if any(field.det(field.sub_arr(S, field.mul_scalar(field.eye(l), lam))) == 0 for lam in range(q)):
            continue
        roots = ext.eval_charpoly_roots(S_ext)
        if len(roots) != l:
            continue
        # Verify single Galois orbit under x -> x^q
        lam0 = roots[0]
        orbit = [lam0]
        cur = lam0
        for _ in range(l - 1):
            cur = ext.pow(cur, q)
            orbit.append(cur)
        if len(set(orbit)) == l and set(orbit) == set(roots):
            return S, ext, embed, orbit

    raise RuntimeError(f"Failed to find symmetric irreducible {l}x{l} matrix S over {field}")


def random_FqS_element(field: FiniteField, S: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample a random element of the commutative subalgebra F_q[S] = span{I, S, ..., S^{l-1}}."""
    l = S.shape[0]
    coeffs = field.random_array(l, rng)
    res = field.zeros((l, l))
    S_pow = field.eye(l)
    for k in range(l):
        c = int(coeffs[k])
        if c != 0:
            res = field.add_arr(res, field.mul_scalar(S_pow, c))
        S_pow = field.matmul(S_pow, S)
    return res


@dataclass
class SNOVAInstance:
    field: FiniteField
    ext_field: FiniteField
    embed: np.ndarray             # Subfield embedding GF(q) -> GF(q^l)
    v: int                        # Vinegar block count
    o: int                        # Oil block count
    m: int                        # Number of central/public block matrices [P_i]
    l: int                        # Matrix ring dimension l (Mat_{l x l}(GF(q)))
    symmetric_F: bool             # False = standard SNOVA R1/R2; True = hardened symmetric [F_i]
    S_mat: np.ndarray             # Symmetric l x l generator S with irreducible charpoly
    eigenvalues: List[int]        # Galois orbit [lam_0, ..., lam_{l-1}] in GF(q^l)
    P_mats: List[np.ndarray]      # m public (nl x nl) matrices [P_i] = [T]^T [F_i] [T]
    F_mats: List[np.ndarray]      # m secret (nl x nl) matrices [F_i]
    T_mat: np.ndarray             # Secret (nl x nl) block matrix with T_{12} in Mat_{v x o}(F_q[S])
    O_basis: np.ndarray           # (ol, nl) secret Oil subspace basis over GF(q)

    @property
    def n_blocks(self) -> int:
        return self.v + self.o

    @property
    def N(self) -> int:
        return (self.v + self.o) * self.l

    @property
    def Lambda_S(self) -> np.ndarray:
        """Return block-diagonal matrix I_n (x) S of shape (nl, nl)."""
        n = self.n_blocks
        L = self.field.zeros((self.N, self.N))
        for b in range(n):
            L[b * self.l : (b + 1) * self.l, b * self.l : (b + 1) * self.l] = self.S_mat
        return L

    def eigenspace_decomposition(self) -> Dict[str, object]:
        """Decompose V (x) F_{q^l} = E_0 (+) ... (+) E_{l-1} using eigenvectors of S.

        Returns dictionary containing:
        - 'eigenvectors': (l, l) matrix U_eig whose r-th column is eigenvector u_r of S
          for eigenvalue lam_r (with u_r = Frob^r(u_0)),
        - 'P_blocks': dict (i, r, s) -> (n_blocks, n_blocks) matrix M_i^{(r,s)} over GF(q^l),
          where M_i^{(r,s)}[a, b] = u_r^T ([P_i]_{a,b}) u_s,
        - 'O_ext_blocks': list of l matrices of shape (o, n_blocks) over GF(q^l) spanning O_r.
        """
        ext = self.ext_field
        l = self.l
        n = self.n_blocks
        S_ext = self.embed[self.S_mat]
        I_l = ext.eye(l)

        # Compute eigenvector u_0 for lam_0, then generate u_r = Frob_q^r(u_0)
        # so Galois conjugacy is exact!
        ker0 = ext.nullspace(ext.sub_arr(S_ext, ext.mul_scalar(I_l, self.eigenvalues[0])))
        assert ker0.shape[0] == 1, f"Expected 1D eigenspace, got {ker0.shape[0]}"
        u0 = ker0[0]
        # Normalize first nonzero entry to 1
        nz0 = int(np.flatnonzero(u0)[0])
        u0 = ext.mul_scalar(u0, ext.inv(int(u0[nz0])))

        U_eig = ext.zeros((l, l))
        cur_u = u0.copy()
        for r in range(l):
            U_eig[:, r] = cur_u
            # Verify S * cur_u == lam_r * cur_u
            Su = ext.matvec(S_ext, cur_u)
            lu = ext.mul_scalar(cur_u, self.eigenvalues[r])
            assert np.array_equal(Su, lu), "Eigenvector check failed"
            cur_u = np.array([ext.pow(int(x), self.field.q) for x in cur_u], dtype=ext.dtype)

        # Verify U_eig is invertible over GF(q^l)
        U_eig_inv = ext.inv_matrix(U_eig)

        # Extract n x n blocks M_i^{(r, s)} = (I_n (x) u_r^T) P_i (I_n (x) u_s)
        P_blocks: Dict[Tuple[int, int, int], np.ndarray] = {}
        for i, P in enumerate(self.P_mats):
            P_ext = self.embed[P]
            # Reshape into (n, l, n, l) blocks and contract with U_eig
            # For each block (a, b): C_{a,b} = U_eig^T @ P_ext[a, b] @ U_eig (shape l x l)
            # Then M_i^{(r,s)}[a, b] = C_{a,b}[r, s]
            for r in range(l):
                for s in range(l):
                    P_blocks[(i, r, s)] = ext.zeros((n, n))
            for a in range(n):
                for b in range(n):
                    blk = P_ext[a * l : (a + 1) * l, b * l : (b + 1) * l]
                    C = ext.matmul(ext.matmul(U_eig.T, blk), U_eig)
                    for r in range(l):
                        for s in range(l):
                            P_blocks[(i, r, s)][a, b] = C[r, s]

        # Project secret Oil subspace O into each eigenspace E_r:
        # Express O_basis in the (I_n (x) U_eig) coordinates:
        # Every vector x in F_{q^l}^{nl} is written as sum_r (x_r (x) u_r) with x_r in F_{q^l}^n.
        # In block coordinate a, x[a*l:(a+1)*l] = U_eig @ [x_0[a], ..., x_{l-1}[a]]^T,
        # so [x_0[a], ..., x_{l-1}[a]]^T = U_eig_inv @ x[a*l:(a+1)*l].
        O_ext = self.embed[self.O_basis]  # shape (ol, nl)
        O_ext_blocks: List[np.ndarray] = []
        for r in range(l):
            # Project all ol rows of O_ext onto E_r (extracting the r-th eigen-coordinate)
            proj = ext.zeros((O_ext.shape[0], n))
            for row_idx in range(O_ext.shape[0]):
                for a in range(n):
                    vec_a = O_ext[row_idx, a * l : (a + 1) * l]
                    coord = ext.dot(U_eig_inv[r, :], vec_a)
                    proj[row_idx, a] = coord
            R_proj, pivs = ext.rref(proj)
            O_r = R_proj[: len(pivs)].copy()
            assert O_r.shape[0] == self.o, f"Expected dim O_{r} == {self.o}, got {O_r.shape[0]}"
            O_ext_blocks.append(O_r)

        return {
            "U_eig": U_eig,
            "U_eig_inv": U_eig_inv,
            "P_blocks": P_blocks,
            "O_ext_blocks": O_ext_blocks,
        }

    def verify(self, O_cand: np.ndarray) -> Tuple[bool, str]:
        ok, msg = verify_oil_subspace(
            self.field,
            self.P_mats,
            O_cand,
            expected_dim=self.o * self.l,
            check_bilinear_direct=True,
        )
        if not ok:
            return False, msg
        # Check Lambda_S-invariance: O_cand * Lambda_S^T spans same subspace as O_cand
        # (since S is symmetric, Lambda_S^T == Lambda_S)
        O_shifted = self.field.matmul(O_cand, self.Lambda_S.T)
        if not self.field.subspace_equal(O_cand, O_shifted):
            return False, "Candidate Oil space is NOT invariant under Lambda_S = I_n (x) S"
        return True, "OK"


def generate_snova(
    q: int,
    v: int,
    o: int,
    l: int,
    m: Optional[int] = None,
    symmetric_F: bool = False,
    seed: int = 0,
) -> SNOVAInstance:
    """Generate a synthetic SNOVA instance over Mat_{l x l}(GF(q)) with F_q[S] secret map."""
    if m is None:
        m = o
    field = GF(q)
    rng = np.random.default_rng(seed)
    n = v + o
    N = n * l

    S_mat, ext_field, embed, eigenvalues = find_symmetric_irreducible_S(field, l, seed=seed)

    # Secret transformation T = [[I_{vl}, T_{12}], [0, I_{ol}]] with T_{12} blocks in F_q[S]
    T_mat = field.eye(N)
    for bi in range(v):
        for bj in range(o):
            blk = random_FqS_element(field, S_mat, rng)
            T_mat[bi * l : (bi + 1) * l, (v + bj) * l : (v + bj + 1) * l] = blk

    # Secret Oil subspace basis: columns of [[-T_{12}], [I_{ol}]] -> rows of [-T_{12}^T, I_{ol}]
    T_inv = field.inv_matrix(T_mat)
    O_basis = T_inv[:, v * l :].T.copy()

    F_mats: List[np.ndarray] = []
    P_mats: List[np.ndarray] = []
    for _ in range(m):
        F = field.zeros((N, N))
        F[: v * l, : v * l] = field.random_array((v * l, v * l), rng)
        F[: v * l, v * l :] = field.random_array((v * l, o * l), rng)
        if symmetric_F:
            # Symmetrize F_{11} and set F_{21} = F_{12}^T.
            # NOTE (Char-2 Diagonal Linear-Leak Lemma): Over char 2, a symmetric matrix with
            # nonzero diagonal leaks m linear equations sum_a sqrt(M_{aa}) u_a = 0 directly on O
            # because u^T M u = sum_a M_{aa} u_a^2 = (sum_a sqrt(M_{aa}) u_a)^2 == 0!
            # Therefore, non-degenerate symmetric SNOVA in char 2 MUST be alternating (0 diagonal),
            # matching the polar forms of symmetric quadratic maps in char 2.
            F11 = F[: v * l, : v * l]
            for r in range(v * l):
                if field.char == 2:
                    F11[r, r] = 0
                for c in range(r + 1, v * l):
                    F11[c, r] = F11[r, c]
            F[v * l :, : v * l] = F[: v * l, v * l :].T.copy()
        else:
            F[v * l :, : v * l] = field.random_array((o * l, v * l), rng)
        # Oil-oil block is identically ZERO
        P = field.matmul(field.matmul(T_mat.T, F), T_mat)
        F_mats.append(F)
        P_mats.append(P)

    inst = SNOVAInstance(
        field=field,
        ext_field=ext_field,
        embed=embed,
        v=v,
        o=o,
        m=m,
        l=l,
        symmetric_F=symmetric_F,
        S_mat=S_mat,
        eigenvalues=eigenvalues,
        P_mats=P_mats,
        F_mats=F_mats,
        T_mat=T_mat,
        O_basis=O_basis,
    )
    ok, msg = inst.verify(O_basis)
    assert ok, f"Internal SNOVA generation failure: {msg}"
    return inst
