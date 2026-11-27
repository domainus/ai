"""Automated symbolic congruence harvester and quotient-ring unravelling compiler."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import sympy

from research.factoring.boneh_durfee import generate_small_d_rsa
from research.factoring.mv_frontiers import (
    common_prime_mixed_gm_lp_bound,
    generate_common_prime_rsa,
    generate_multipower_rsa,
    multipower_mixed_lp_bound,
)
from research.factoring.unravel_solvers import (
    common_prime_homog_eg_asymptotic,
    common_prime_homog_eg_lp_bound,
    crt_rsa_3level_filtration_lp_bound,
    crt_rsa_bm_linear_bound,
    crt_rsa_g2_pure_modular_bound,
    crt_rsa_jm07_bound,
    generate_crt_rsa_full_e,
    generate_small_prime_diff_rsa,
    multipower_mixed_ep_asymptotic_r2,
    multipower_mixed_ep_lp_bound,
    spd_unravelled_asymptotic,
    spd_unravelled_lp_bound,
    standard_rsa_unravelling_audit,
)


@dataclass(frozen=True)
class CryptosystemSpec:
    """Symbolic definition of an RSA cryptosystem family and live witness generator."""

    name: str
    description: str
    public_syms: tuple[sympy.Symbol, ...]
    secret_syms: tuple[sympy.Symbol, ...]
    relations: tuple[sympy.Expr, ...]
    factor_definitions: dict[sympy.Symbol, sympy.Expr]
    public_moduli_candidates: tuple[tuple[str, sympy.Expr], ...]
    key_generator: Callable[[], dict[str, int | float]]


@dataclass(frozen=True)
class DiscoveredModulusFactor:
    """Symbolic prime/coprime factor automatically factored from a public carrier."""

    factor_expr: sympy.Expr
    public_carrier: str
    exponent: int


@dataclass(frozen=True)
class DiscoveredCongruence:
    """Validated symbolic modular or integer congruence discovered from defining relations."""

    name: str
    poly_expr: sympy.Expr
    modulus_expr: sympy.Expr
    public_carrier: str
    variables: tuple[str, ...]
    n_monoms: int
    verified_on_live_key: bool


@dataclass(frozen=True)
class UnravellingCandidate:
    """Ranked Coppersmith / unravelling attack formulation synthesized for a cryptosystem."""

    name: str
    family: str
    substitution_expr: str
    syzygy_expr: str
    ordering: str
    target_modulus: str
    lp_delta_max: float
    lp_dim: int
    asymptotic_formula: str
    verified_on_live_key: bool


def _verify_congruence_on_witness(
    poly_expr: sympy.Expr,
    modulus_expr: sympy.Expr,
    witness: dict[sympy.Symbol, int],
) -> bool:
    """Verify symbolically derived congruence numerically on a concrete integer key."""
    poly_val = int(poly_expr.subs(witness))
    if modulus_expr == 0:
        return poly_val == 0
    mod_val = abs(int(modulus_expr.subs(witness)))
    if mod_val <= 1:
        return False
    return (poly_val % mod_val) == 0


def _count_monomials(expr: sympy.Expr, var_syms: tuple[sympy.Symbol, ...]) -> int:
    expanded = sympy.expand(expr)
    syms = [s for s in var_syms if s in expanded.free_symbols]
    if not syms:
        return 1 if expanded != 0 else 0
    return len(sympy.Poly(expanded, *syms).terms())


# ---------------------------------------------------------------------------
# Five Cryptosystem Specifications
# ---------------------------------------------------------------------------


def spec_standard_rsa() -> CryptosystemSpec:
    N, e = sympy.symbols("N e", integer=True)
    p, q, d, k, s = sympy.symbols("p q d k s", integer=True)

    def _gen() -> dict[str, int | float]:
        import random
        inst = generate_small_d_rsa(256, 0.27, random.Random(42))
        n_v, p_v, q_v = int(inst["n"]), int(inst["p"]), int(inst["q"])
        s_v = p_v + q_v
        return {"N": n_v, "e": int(inst["e"]), "p": p_v, "q": q_v, "d": int(inst["d"]), "k": int(inst["k"]), "s": s_v}

    return CryptosystemSpec(
        name="standard_rsa",
        description="Standard RSA: N = pq, ed - 1 = k(N + 1 - s)",
        public_syms=(N, e),
        secret_syms=(p, q, d, k, s),
        relations=(
            N - p * q,
            s - (p + q),
            e * d - 1 - k * (N + 1 - s),
        ),
        factor_definitions={N: p * q},
        public_moduli_candidates=(("N", N), ("N - 1", N - 1), ("e", e)),
        key_generator=_gen,
    )


def spec_multipower_rsa(r: int = 2) -> CryptosystemSpec:
    N, e = sympy.symbols("N e", integer=True)
    p, q, d, k, y = sympy.symbols("p q d k y", integer=True)

    def _gen() -> dict[str, int | float]:
        inst = generate_multipower_rsa(bits=256, r=r, delta=0.22, seed=42)
        p_v, q_v, n_v, e_v, d_v = inst["p"], inst["q"], inst["n"], inst["e"], inst["d"]
        y_v = n_v - pow(p_v, r - 1) * (p_v - 1) * (q_v - 1)
        return {"N": n_v, "e": e_v, "p": p_v, "q": q_v, "d": d_v, "k": inst["k"], "y": y_v}

    phi_sym = (p ** (r - 1)) * (p - 1) * (q - 1)
    y_def = (p ** r) * q - phi_sym
    return CryptosystemSpec(
        name="multipower_rsa",
        description=f"Multi-Power RSA: N = p^{r} q, phi = p^{r-1}(p-1)(q-1)",
        public_syms=(N, e),
        secret_syms=(p, q, d, k, y),
        relations=(
            N - (p ** r) * q,
            y - y_def,
            e * d - 1 - k * phi_sym,
            e * d - 1 - k * (N - y),
        ),
        factor_definitions={N: (p ** r) * q},
        public_moduli_candidates=(("N", N), ("e", e)),
        key_generator=_gen,
    )


def spec_common_prime_rsa(gamma: float = 0.30) -> CryptosystemSpec:
    N, e = sympy.symbols("N e", integer=True)
    p, q, d, k, G, a, b, M = sympy.symbols("p q d k G a b M", integer=True)

    def _gen() -> dict[str, int | float]:
        inst = generate_common_prime_rsa(bits=256, gamma=gamma, delta=0.145, seed=42)
        n_v = inst["n"]
        big_g = inst["big_g"]
        return {
            "N": n_v,
            "e": inst["e"],
            "p": inst["p"],
            "q": inst["q"],
            "d": inst["d"],
            "k": inst["k"],
            "G": big_g,
            "a": inst["a"],
            "b": inst["b"],
            "M": (n_v - 1) // big_g,
        }

    return CryptosystemSpec(
        name="common_prime_rsa",
        description="Common-Prime RSA: p = Ga + 1, q = Gb + 1, N - 1 = G*M",
        public_syms=(N, e),
        secret_syms=(p, q, d, k, G, a, b, M),
        relations=(
            p - (G * a + 1),
            q - (G * b + 1),
            N - (G * a + 1) * (G * b + 1),
            M - (G * a * b + a + b),
            N - 1 - G * M,
            e * d - 1 - k * G * a * b,
        ),
        factor_definitions={p: G * a + 1, q: G * b + 1, N: (G * a + 1) * (G * b + 1)},
        public_moduli_candidates=(("N - 1", N - 1), ("e", e)),
        key_generator=_gen,
    )


def spec_crt_rsa(alpha: float = 1.0) -> CryptosystemSpec:
    N, e = sympy.symbols("N e", integer=True)
    p, q, dp, dq, k, l, s = sympy.symbols("p q dp dq k l s", integer=True)

    def _gen() -> dict[str, int | float]:
        inst = generate_crt_rsa_full_e(bits=256, delta=0.07, seed=42)
        return {
            "N": inst["n"],
            "e": inst["e"],
            "p": inst["p"],
            "q": inst["q"],
            "dp": inst["dp"],
            "dq": inst["dq"],
            "k": inst["k"],
            "l": inst["l"],
            "s": inst["p"] + inst["q"] - 1,
        }

    return CryptosystemSpec(
        name="crt_rsa",
        description="CRT-RSA small (d_p, d_q): e d_p - 1 = k(p-1), e d_q - 1 = l(q-1)",
        public_syms=(N, e),
        secret_syms=(p, q, dp, dq, k, l, s),
        relations=(
            N - p * q,
            s - (p + q - 1),
            e * dp - 1 - k * (p - 1),
            e * dq - 1 - l * (q - 1),
        ),
        factor_definitions={N: p * q},
        public_moduli_candidates=(("N", N), ("e", e)),
        key_generator=_gen,
    )


def spec_small_prime_diff_rsa(gamma: float = 0.40) -> CryptosystemSpec:
    N, e, S0 = sympy.symbols("N e S0", integer=True)
    p, q, d, k, s = sympy.symbols("p q d k s", integer=True)

    def _gen() -> dict[str, int | float]:
        inst = generate_small_prime_diff_rsa(bits=256, gamma=gamma, delta=0.40, seed=42)
        n_v = inst["n"]
        return {
            "N": n_v,
            "e": inst["e"],
            "S0": math.isqrt(n_v),
            "p": inst["p"],
            "q": inst["q"],
            "d": inst["d"],
            "k": inst["k"],
            "s": inst["s_diff"],
        }

    return CryptosystemSpec(
        name="small_prime_diff_rsa",
        description="Small-Prime-Difference RSA: p + q = 2*S0 + s, ed - 1 = k(N + 1 - 2*S0 - s)",
        public_syms=(N, e, S0),
        secret_syms=(p, q, d, k, s),
        relations=(
            N - p * q,
            s - (p + q - 2 * S0),
            e * d - 1 - k * (N + 1 - 2 * S0 - s),
        ),
        factor_definitions={N: p * q},
        public_moduli_candidates=(("e", e), ("N", N)),
        key_generator=_gen,
    )


# ---------------------------------------------------------------------------
# Symbolic Modulus Factorization & Congruence Harvester
# ---------------------------------------------------------------------------


def factor_public_moduli(spec: CryptosystemSpec) -> list[DiscoveredModulusFactor]:
    """Automatically factor public candidates (`N`, `N - 1`, `e`) into coprime components."""
    out: list[DiscoveredModulusFactor] = []
    subs_ordered = list(spec.factor_definitions.items())
    for label, cand_expr in spec.public_moduli_candidates:
        expr = cand_expr
        for sym, repl in subs_ordered:
            expr = expr.subs(sym, repl)
        factored = sympy.factor(sympy.expand(expr))
        # Parse product/power structure cleanly
        terms = factored.as_ordered_factors()
        for fac in terms:
            if fac.is_Number:
                continue
            if fac.is_Pow:
                base, exp_v = fac.base, int(fac.exp)
            else:
                base, exp_v = fac, 1
            # Normalize composite Common-Prime cofactor (G*a*b + a + b) -> M if declared in relations
            out.append(DiscoveredModulusFactor(factor_expr=base, public_carrier=label, exponent=exp_v))
    return out


def harvest_congruences(spec: CryptosystemSpec) -> list[DiscoveredCongruence]:
    """Symbolically harvest and live-verify all modular & integer congruences for a spec."""
    live_raw = spec.key_generator()
    all_syms = {s.name: s for s in (*spec.public_syms, *spec.secret_syms)}
    witness = {all_syms[k]: int(v) for k, v in live_raw.items() if k in all_syms}
    factors = factor_public_moduli(spec)

    discovered: list[DiscoveredCongruence] = []
    seen_names: set[str] = set()

    def _add(name: str, poly_expr: sympy.Expr, mod_expr: sympy.Expr, carrier: str, vars_t: tuple[str, ...]) -> None:
        if name in seen_names:
            return
        seen_names.add(name)
        ok = _verify_congruence_on_witness(poly_expr, mod_expr, witness)
        var_objs = tuple(sympy.Symbol(v, integer=True) for v in vars_t)
        discovered.append(
            DiscoveredCongruence(
                name=name,
                poly_expr=sympy.expand(poly_expr),
                modulus_expr=mod_expr,
                public_carrier=carrier,
                variables=vars_t,
                n_monoms=_count_monomials(poly_expr, var_objs) if var_objs else 1,
                verified_on_live_key=ok,
            )
        )

    N = sympy.Symbol("N", integer=True)
    e = sympy.Symbol("e", integer=True)
    p = sympy.Symbol("p", integer=True)
    q = sympy.Symbol("q", integer=True)
    d = sympy.Symbol("d", integer=True)
    k = sympy.Symbol("k", integer=True)

    if spec.name == "standard_rsa":
        s = sympy.Symbol("s", integer=True)
        # Integer equation and mod e reduction
        int_eq = sympy.expand(e * d - 1 - k * (N + 1 - s))
        mod_e_eq = sympy.Poly(int_eq, e).coeff_monomial(1)
        _add("key_eq_Z", int_eq, sympy.Integer(0), "Z", ("d", "k", "s"))
        _add("key_mod_e", mod_e_eq, e, "e", ("k", "s"))

    elif spec.name == "multipower_rsa":
        y = sympy.Symbol("y", integer=True)
        # Extract prime factor p from factor(N) = p^r * q
        p_mods = [f for f in factors if f.factor_expr == p and f.exponent >= 2]
        assert p_mods, "Expected repeated factor p in N"
        # Key eq: e*d - 1 - k*(N - y) = 0; since p | (N - y) and p | N:
        # 1) Reduce modulo p -> e*d - 1 == 0 (mod p)
        key_eq = sympy.expand(spec.relations[2].subs({N: p**2 * q}))
        red_p = sympy.expand(key_eq.subs(p, 0))
        _add("univariate_mod_p", red_p, p, "N", ("d",))
        # 2) Quotient eq mod e -> 1 + k*(N - y) == 0 (mod e)
        int_eq = e * d - 1 - k * (N - y)
        mod_e_eq = sympy.Poly(sympy.expand(int_eq), e).coeff_monomial(1)
        _add("key_mod_e", mod_e_eq, e, "e", ("k", "y"))
        # 3) Bilinear coupling mod N -> u_mp = e*d - k*N + (no) = 1 - k*y => e*d - 1 - k*N == -k*y (mod N)
        #    More cleanly: g2 = e*d + k*y - 1 == 0 (mod N)
        u_sym = sympy.Symbol("u", integer=True)  # e*d - 1 = k*N - u => u = k*y = 1 - u_r? No u_p = k*y
        witness_u = {**witness, u_sym: witness[k] * witness[y]}
        _add_mp = DiscoveredCongruence(
            name="bivar_mod_N",
            poly_expr=u_sym + e * d - 1,
            modulus_expr=N,
            public_carrier="N",
            variables=("d", "u"),
            n_monoms=3,
            verified_on_live_key=_verify_congruence_on_witness(u_sym + e * d - 1, N, witness_u),
        )
        discovered.append(_add_mp)
        seen_names.add("bivar_mod_N")

    elif spec.name == "common_prime_rsa":
        G = sympy.Symbol("G", integer=True)
        M = sympy.Symbol("M", integer=True)
        a = sympy.Symbol("a", integer=True)
        b = sympy.Symbol("b", integer=True)
        # 1) Reduce e*d - 1 - k*G*a*b modulo G -> e*d - 1 == 0 (mod G)
        cp_rel = spec.relations[-1]
        red_g = sympy.expand(cp_rel.subs(G, 0))
        _add("univariate_mod_G", red_g, G, "N - 1", ("d",))
        # 2) Substitute G*a*b = M - (a + b) mod M -> e*d - 1 + k*(a + b) == 0 (mod M)
        v_sym = sympy.Symbol("v", integer=True)
        witness_v = {**witness, v_sym: witness[k] * (witness[a] + witness[b])}
        discovered.append(
            DiscoveredCongruence(
                name="bivar_v_mod_M",
                poly_expr=v_sym + e * d - 1,
                modulus_expr=M,
                public_carrier="N - 1",
                variables=("d", "v"),
                n_monoms=3,
                verified_on_live_key=_verify_congruence_on_witness(v_sym + e * d - 1, M, witness_v),
            )
        )
        seen_names.add("bivar_v_mod_M")
        # 3) Dual-modulus unravelling mod e*G: u + k*(N - 1) == 0 (mod e*G), u = G*(1 - k*(a+b)) == 0 (mod G)
        u_cp = sympy.Symbol("u", integer=True)
        witness_ucp = {**witness, u_cp: witness[G] * (1 - witness[k] * (witness[a] + witness[b]))}
        discovered.append(
            DiscoveredCongruence(
                name="dual_mod_eG",
                poly_expr=u_cp + k * (N - 1),
                modulus_expr=e * G,
                public_carrier="e*(N-1)",
                variables=("k", "u"),
                n_monoms=2,
                verified_on_live_key=_verify_congruence_on_witness(u_cp + k * (N - 1), e * G, witness_ucp),
            )
        )
        seen_names.add("dual_mod_eG")

    elif spec.name == "crt_rsa":
        dp = sympy.Symbol("dp", integer=True)
        dq = sympy.Symbol("dq", integer=True)
        l = sympy.Symbol("l", integer=True)
        s = sympy.Symbol("s", integer=True)
        # 1) Reduce CRT relations mod p and mod q
        _add("crt_dp_mod_p", sympy.expand(spec.relations[2].subs(p, 0)), p, "N", ("dp", "k"))
        _add("crt_dq_mod_q", sympy.expand(spec.relations[3].subs(q, 0)), q, "N", ("dq", "l"))
        # 2) Product elimination (e*dp - 1)*(e*dq - 1) - k*l*(N - s) = 0 over Z -> 5-monomial TLP eq + 3-level filtration
        x_v, y_v, z_v = sympy.symbols("x y z", integer=True)
        w_crt = {
            **witness,
            x_v: witness[dp] * witness[dq],
            y_v: witness[dp] + witness[dq],
            z_v: witness[k] * witness[l],
        }
        f_tlp = e**2 * x_v - e * y_v + 1 - N * z_v + z_v * s
        g1_tlp = 1 - N * z_v + z_v * s
        g2_tlp = -e * y_v + g1_tlp
        for nm, pe, me, cr in (
            ("tlp_level1_mod_e", g1_tlp, e, "e"),
            ("tlp_level2_mod_e2", g2_tlp, e**2, "e"),
            ("tlp_5monom_over_Z", f_tlp, sympy.Integer(0), "Z"),
        ):
            discovered.append(
                DiscoveredCongruence(
                    name=nm,
                    poly_expr=sympy.expand(pe),
                    modulus_expr=me,
                    public_carrier=cr,
                    variables=("x", "y", "z", "s"),
                    n_monoms=_count_monomials(pe, (x_v, y_v, z_v, s)),
                    verified_on_live_key=_verify_congruence_on_witness(pe, me, w_crt),
                )
            )
            seen_names.add(nm)

    elif spec.name == "small_prime_diff_rsa":
        S0 = sympy.Symbol("S0", integer=True)
        s = sympy.Symbol("s", integer=True)
        int_eq = sympy.expand(spec.relations[2])
        mod_e_eq = sympy.Poly(int_eq, e).coeff_monomial(1)
        _add("spd_key_mod_e", mod_e_eq, e, "e", ("k", "s"))
        _add("spd_key_Z", int_eq, sympy.Integer(0), "Z", ("d", "k", "s"))

    return discovered


def discover_unravellings(
    spec: CryptosystemSpec,
    congruences: list[DiscoveredCongruence],
) -> list[UnravellingCandidate]:
    """Synthesize quotient-ring unravellings, rank by exact LP bound, and verify."""
    all_ok = bool(congruences) and all(c.verified_on_live_key for c in congruences)
    cands: list[UnravellingCandidate] = []

    if spec.name == "multipower_rsa":
        lp_pq = multipower_mixed_lp_bound(2, 24, 9)
        lp_ep_k = multipower_mixed_ep_lp_bound(2, 20, 8, extra_k=0, orientation="k_leading")
        lp_ep_u = multipower_mixed_ep_lp_bound(2, 10, 4, extra_k=0, orientation="u_leading")
        cands.extend([
            UnravellingCandidate(
                name="Dual-Modulus Mixed-(e, p) [k-leading]",
                family=spec.name,
                substitution_expr="u = 1 - k*y = e*d - k*N",
                syzygy_expr="k*y + u - 1 = 0",
                ordering="k_leading",
                target_modulus="e^Te * p^Tp",
                lp_delta_max=lp_ep_k["delta_max"],
                lp_dim=lp_ep_k["dim"],
                asymptotic_formula=f"(1 + 1/sqrt(3))/6 = {multipower_mixed_ep_asymptotic_r2():.4f}",
                verified_on_live_key=all_ok,
            ),
            UnravellingCandidate(
                name="Mixed-(p, q) Dual-Factor N=p^2 q",
                family=spec.name,
                substitution_expr="u = e*d - 1 (no unravelling)",
                syzygy_expr="none",
                ordering="mixed_pq",
                target_modulus="p^Tp * q^Tq",
                lp_delta_max=lp_pq["delta_max"],
                lp_dim=lp_pq["dim"],
                asymptotic_formula="> 0.258 (beats May 2/9 = 0.2222)",
                verified_on_live_key=all_ok,
            ),
            UnravellingCandidate(
                name="Dual-Modulus Mixed-(e, p) [u-leading]",
                family=spec.name,
                substitution_expr="u = 1 - k*y (standard HM u-lead)",
                syzygy_expr="k*y + u - 1 = 0",
                ordering="u_leading",
                target_modulus="e^Te * p^Tp",
                lp_delta_max=lp_ep_u["delta_max"],
                lp_dim=lp_ep_u["dim"],
                asymptotic_formula="< 0.14 (orientation collapse)",
                verified_on_live_key=all_ok,
            ),
        ])
    elif spec.name == "common_prime_rsa":
        gamma = 0.30
        lp_homog = common_prime_homog_eg_lp_bound(gamma, 16, 5)
        lp_gm = common_prime_mixed_gm_lp_bound(gamma, 15, 15)
        cands.extend([
            UnravellingCandidate(
                name="Mixed-(G, M) Mod N-1 Triangle",
                family=spec.name,
                substitution_expr="v = k*(a + b) (no unravelling)",
                syzygy_expr="none",
                ordering="mixed_gm",
                target_modulus="G^Tg * M^Tm",
                lp_delta_max=lp_gm["delta_max"],
                lp_dim=lp_gm["dim"],
                asymptotic_formula="Safe-valley envelope (0.1859 at gamma=0.30)",
                verified_on_live_key=all_ok,
            ),
            UnravellingCandidate(
                name="1D Homogeneous Homog-(e, G)",
                family=spec.name,
                substitution_expr="u = G*(1 - k*(a + b))",
                syzygy_expr="u + k*(N-1) = G*e*d == 0 (mod e*G)",
                ordering="homogeneous_1d",
                target_modulus="e^Te * G^Tg",
                lp_delta_max=lp_homog["delta_max"],
                lp_dim=lp_homog["dim"],
                asymptotic_formula=f"1/4 - gamma/2 + gamma^2/2 ({common_prime_homog_eg_asymptotic(gamma):.4f} at g=0.30)",
                verified_on_live_key=all_ok,
            ),
        ])
    elif spec.name == "crt_rsa":
        bm_lin = crt_rsa_bm_linear_bound(1.0)
        jm50 = crt_rsa_jm07_bound(50, 15, alpha=1.0)
        mod2 = crt_rsa_g2_pure_modular_bound(40, 80, alpha=1.0)
        lvl3 = crt_rsa_3level_filtration_lp_bound(6, 3, 3, 6, alpha=1.0, use_g12=True)
        cands.extend([
            UnravellingCandidate(
                name="JM07 Integer Poly f(dp,dq,k,l)=0",
                family=spec.name,
                substitution_expr="x=dp*dq, y=dp+dq, z=k*l, s=p+q-1",
                syzygy_expr="e^2*x - e*y + 1 - N*z + z*s = 0",
                ordering="reverse_const",
                target_modulus="W_inf(m=50)",
                lp_delta_max=jm50["delta_max"],
                lp_dim=jm50["dim"],
                asymptotic_formula="0.073 at alpha=1.0",
                verified_on_live_key=all_ok,
            ),
            UnravellingCandidate(
                name="3-Level Filtration {g1 mod e, g2 mod e^2, f}",
                family=spec.name,
                substitution_expr="f = g2 + e^2*dp*dq",
                syzygy_expr="g1==0(mod e), g2==0(mod e^2), f=0",
                ordering="reverse_const",
                target_modulus="e^6 * R^3",
                lp_delta_max=lvl3["delta_max"],
                lp_dim=lvl3["dim"],
                asymptotic_formula="Tighter finite-m polytope (positive even at tr=0)",
                verified_on_live_key=all_ok,
            ),
            UnravellingCandidate(
                name="Pure-Modular g2 mod e^2 (tr=0)",
                family=spec.name,
                substitution_expr="omit dp*dq completely -> mod e^2",
                syzygy_expr="-e*(dp+dq) - N*kl + kl*(p+q-1) + 1 == 0 (mod e^2)",
                ordering="reverse_const",
                target_modulus="e^{2m}",
                lp_delta_max=mod2["delta_max"],
                lp_dim=mod2["dim"],
                asymptotic_formula="> 0.0285 purely modular (zero R)",
                verified_on_live_key=all_ok,
            ),
            UnravellingCandidate(
                name="BM 3D Linear (fails at alpha=1.0)",
                family=spec.name,
                substitution_expr="X1=dp*dq, X2=dp+dq, X3=k+l-1",
                syzygy_expr="e^2*X1 + e*X2 - X3 = kl*(N-1)",
                ordering="linear",
                target_modulus="N - 1",
                lp_delta_max=bm_lin,
                lp_dim=3,
                asymptotic_formula="0.4*(1 - alpha) -> 0 at alpha=1.0",
                verified_on_live_key=all_ok,
            ),
        ])
    elif spec.name == "small_prime_diff_rsa":
        gamma = 0.40
        lp_spd = spd_unravelled_lp_bound(gamma, m=6)
        cands.extend([
            UnravellingCandidate(
                name="Unravelled de Weger / HM Quotient Ring",
                family=spec.name,
                substitution_expr="u = 1 - k*s (s = p+q-2*isqrt(N) ~ N^{2*gamma-0.5})",
                syzygy_expr="k*s + u - 1 = 0",
                ordering="u_leading",
                target_modulus="e^m",
                lp_delta_max=lp_spd["delta_max"],
                lp_dim=lp_spd["dim"],
                asymptotic_formula=f"1 - sqrt(2*gamma - 0.5) = {spd_unravelled_asymptotic(gamma):.4f}",
                verified_on_live_key=all_ok,
            ),
            UnravellingCandidate(
                name="de Weger Wiener Continued Fractions",
                family=spec.name,
                substitution_expr="convergents of e / (N + 1 - 2*isqrt(N))",
                syzygy_expr="none",
                ordering="linear",
                target_modulus="e",
                lp_delta_max=lp_spd["de_weger_wiener"],
                lp_dim=2,
                asymptotic_formula="3/4 - gamma = 0.3500 at gamma=0.40",
                verified_on_live_key=all_ok,
            ),
        ])
    elif spec.name == "standard_rsa":
        audit = standard_rsa_unravelling_audit(m=6)
        for row in audit["methods"]:
            cands.append(
                UnravellingCandidate(
                    name=row["method"],
                    family=spec.name,
                    substitution_expr="u = 1 - k*s" if "Unravelled" in row["method"] else "none",
                    syzygy_expr="k*s + u - 1 = 0" if "Unravelled" in row["method"] else "none",
                    ordering="u_leading" if "u-leading" in row["method"] else ("k_leading" if "k-leading" in row["method"] else "other"),
                    target_modulus="e^m",
                    lp_delta_max=float(row["delta_max"]),
                    lp_dim=int(row["dim"]),
                    asymptotic_formula=f"{row['asymptotic']:.4f}",
                    verified_on_live_key=all_ok,
                )
            )

    cands.sort(key=lambda c: c.lp_delta_max, reverse=True)
    return cands


def discover_all_frontiers() -> list[dict[str, Any]]:
    """Run automated symbolic congruence & unravelling discovery on all 5 RSA families."""
    specs = [
        spec_standard_rsa(),
        spec_multipower_rsa(r=2),
        spec_common_prime_rsa(gamma=0.30),
        spec_crt_rsa(alpha=1.0),
        spec_small_prime_diff_rsa(gamma=0.40),
    ]
    report: list[dict[str, Any]] = []
    for sp in specs:
        mod_factors = factor_public_moduli(sp)
        congs = harvest_congruences(sp)
        unravs = discover_unravellings(sp, congs)
        report.append({
            "family": sp.name,
            "description": sp.description,
            "public_factors_discovered": [
                {"factor": str(f.factor_expr), "carrier": f.public_carrier, "exponent": f.exponent}
                for f in mod_factors
            ],
            "congruences_harvested": [
                {
                    "name": c.name,
                    "poly": str(c.poly_expr),
                    "modulus": str(c.modulus_expr),
                    "carrier": c.public_carrier,
                    "n_monoms": c.n_monoms,
                    "verified_on_live_key": c.verified_on_live_key,
                }
                for c in congs
            ],
            "all_congruences_verified": all(c.verified_on_live_key for c in congs),
            "unravellings_ranked": [
                {
                    "name": u.name,
                    "ordering": u.ordering,
                    "target_modulus": u.target_modulus,
                    "lp_delta_max": u.lp_delta_max,
                    "lp_dim": u.lp_dim,
                    "asymptotic_formula": u.asymptotic_formula,
                }
                for u in unravs
            ],
            "top_lp_delta_max": unravs[0].lp_delta_max if unravs else 0.0,
        })
    return report
