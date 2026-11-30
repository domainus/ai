# Independent Adversarial Audit & Remediation Record: Multivariate Cryptanalysis (UOV, MAYO, SNOVA)

**Date:** 2026-11-29  
**Auditor:** Independent Adversarial Cryptanalysis Auditor (`a6bde9a6-c828-410c-96ab-4f77ab37dde3`)  
**Target Codebase:** `research/multivariate_cryptanalysis/`, `results/multivariate_cryptanalysis_results.json`, `tests/test_multivariate_cryptanalysis.py`

---

## Findings & Remediation Status

| ID | Severity | Finding Summary | Remediation Applied | Regression Verification |
| :--- | :---: | :--- | :--- | :--- |
| **C1** | CRITICAL | Char-2 `symmetric_F=True` SNOVA generated nonzero diagonal in `schemes.py` (leaking $m$ linear equations $\sum_a \sqrt{(M_i^{(r,r)})_{aa}} u_a = 0$ on $\mathcal{O}_r$), while `snova_eigenspace.py` yielded `diag_2forms=0` and `complexity.py` assumed `m_diag=m`. | Enforced alternating (zero-diagonal) symmetric $F_i$ for char 2 in `schemes.py`; extracted `B_rr = M_rr` directly for alternating char-2 blocks in `snova_eigenspace.py`; documented the Char-2 Diagonal Linear-Leak Lemma. | `test_audit_c1_char2_symmetric_snova_is_alternating_and_consistent` (PASS) |
| **C2** | CRITICAL | `eval_rectangular_minrank_uov` returned `null` on all 12 NIST UOV/MAYO sets due to `o_prime <= 4`, `max_b = 6`, single orientation, wrong `K = k(v+1)` (instead of `K = kv+1`), and inconsistent gate shift in `support_minors_complexity`. | Corrected `K = kv+1`, evaluated both row-support and column-support orientations up to `max_b=25`, unified NIST gate overhead (`2*(log2 q)^2 + log2 q`), and flagged `char2_alternating_syzygy_caveat`. | `test_audit_c2_rectangular_minrank_non_null_on_nist_uov_and_mayo` (PASS) |
| **C3** | CRITICAL | Unbalanced projection (`project_coords`) in `snova_eigenspace.py` failed on rectangular blocks in `bipartite_minor_form`, misreported `expected_oil_kernel_dim`, crashed in `extract_snova_oil_from_multieigenspace_kernel`, and lacked polarization lifting. | Generalized `bipartite_minor_form` to rectangular `(nrows, ncols)` blocks, tracked exact `o_proj`, added `coord_sets` support to extraction, and implemented `lift_snova_oil_by_linear_polarization`. | `test_audit_c3_snova_unbalanced_projection_and_polarization_lift` (PASS) |
| **C4** | CRITICAL | Naive `frob_R4_b2` series `H_{R2}[d] + n' H_{R2}[d-2]` underestimated nullity past $d_{\text{reg}}(R^{(2)})+2$ via negative $H_{R2}[d-2]$; `frob_R4_b2` never beats global best on NIST sets. | Implemented Snake-Lemma floored $J$-component series in `complexity.py` and framed `frob_R4_b2` honestly as an intermediate small-oil construction (beating full $R^{(4)}$, never beating optimal wedge on NIST). | Re-verified across all 12 NIST UOV/MAYO sets in `results/multivariate_cryptanalysis_results.json` |
| **M1** | MODERATE | Naive all-rows average weight overpenalized char-2 divided powers (`div_wedge_2` & SNOVA `c2+div2`) vs odd-char `odd_ns`; SNOVA odd-char paradox requires $p \ge 5, 2p > d$ and reverses under Strassen ($\omega=2.807$) for $q=19 > 16$. | Implemented exact optimal minimal-subset row weighting (`f4 = (H_pure - oil) / N_cols`), reported both optimal-subset and all-rows Wiedemann + Strassen gates, and qualified the theorem explicitly. | `test_nist_complexity_invariants` (PASS: verifies both Wiedemann `odd_ns < c2+div2` and Strassen `odd_ns > c2+div2`) |
| **M2** | MODERATE | `_find_irreducible_companion` did not test irreducibility; `mayo_whipping.py` docstring inaccurately suggested literal $C_E(a,b)=0$ for irreducible $E$. | Implemented Rabin's exact irreducibility test in `schemes.py` and updated `mayo_whipping.py` docstring to Ostuzzi's exact quotient-projection / binary-descent mechanism. | `test_audit_m2_mayo_companion_matrix_is_genuinely_irreducible` (PASS) |
| **M3** | MODERATE | `complexity.py` used `2 if q & (q-1) == 0 else q` (wrong characteristic for odd prime powers $q = p^e$). | Replaced with `_factor_prime_power(q)[0]` everywhere. | Verified in `complexity.py` |
| **M4** | MODERATE | `eval_snova_multieigenspace_attack` pre-filter omitted deg-4 rows and broke on first solving `md`; lacked `eagon_northcott_safe` flag. | Added deg-4 terms to pre-filter, checked margin of top candidates, and emitted `eagon_northcott_safe = (sum(md) < v + 2)`. | Re-verified across all 19 NIST SNOVA entries |
| **M5** | MODERATE | Degree-6 divided-power rank and toy $R^{(8)}$ ring were untested live. | Added unsaturated degree-6 divided-power test (`n=11, m=1`: `186` pure vs `132` div2) and toy $R^{(8)}$ exact-rank test. | `test_audit_target2_divided_power_hilbert_series_exact_at_degree_6`, `test_audit_m5_toy_R8_truncated_ring_exact_rank` (PASS) |
| **M6** | MODERATE | `finite_field.py` `frobenius()` risked `int32` overflow near `q = 65536`. | Cast `self._log[A[nz]]` to `np.int64` before exponent multiplication. | `test_finite_field_axioms_and_linalg` (PASS) |

---

## Final Verification Gate
- Full pytest run: `.venv/bin/pytest tests/test_multivariate_cryptanalysis.py -v` -> **41 passed in 0.69s** (0 failures, 0 warnings).
- JSON artifact regenerated cleanly after all fixes: `results/multivariate_cryptanalysis_results.json`.
