# All six gains with the strong matcher survive removal of proof feedback

**Cycle 8B · public 6401 diagnostic** · [forecast](DEPENDENCIES.md)
at `2f43fde` · [record](preplan-6401.json) · [paired origin](foundry-6401.json).
No new model or private requests. This qualifies the interpretation of
[Cycle 8A](FOUNDRY_RESULT.md).

| Matcher | Distinct facts, fixed / live | Hits, fixed / live | Fixed @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|---:|
| Full | 82 / 82 | 737 / 737 | 54.84 | 56.79 | 57.14 | 5 |
| One, order and size | 45 / 53 | 379 / 404 | 28.20 | 32.33 | 33.33 | 1 |
| One, sorted degrees | 78 / 78 | 714 / 714 | 53.12 | 54.96 | 55.95 | 5 |
| One, neighbor degrees | 82 / 82 | 737 / 737 | 54.84 | 56.79 | 57.14 | 5 |

All 84 Full job proof hashes, the resulting library hash, deployment
attempts and proof digest match Active. The first plan builder stopped
at duplicate statements in round 1 before measuring any new result.
Jobs 7 and 9 relabel jobs 2 and 3 respectively, one-based. Coalesced
the two slots in the index and preserved all job charges. Full proved
all 84 jobs, explaining the exact equality by induction. It lost no
parent, falsifying the first forecast despite recovering the entire
margin. Two further forecasts held. The degree shortfall was
23/737 = 3.12%. The stricter shortlist rejected no offer using just
1,382 deployment map attempts vs 3,049 in Full.

Feedback mattered with an inaccurate proposal rule. Eighteen of
65 provisional One successes depended on missing proofs. Active
bought 25 extra successful starts but remained 32 below Pool.
A fixed filter removed this observed benefit of feedback completely.
There is no demonstrated need for a learned index in this population.
For any learned challenger, move only the index to a new problem,
clear every proof, and require comparison to the simple fixed filter.

## Checks prompted by independent review

* Every first-through-sixth attached problem exposed its expected
  parent among all recorded practice matches. Added a proof-digest
  equality assertion for future no-match panels. Added colorable
  single-edge-deletion counterexamples to the checker tests.
* Pooled pass@4 and 16 measure conditional reliability. At 16 starts
  amortizing one study, Active gets at most 5,712 split slots and
  Pool up to 10,752. Pool receives the discovery allowance again on
  every start. The split budget matches a single deployment.
* Fixed a separate order dependence in the [7B](PREFIX_RESULT.md)
  replay. Reset labels follow an explicit column list. Recomputed
  the student fits in both original and alphabetically sorted JSON.
  Both equal the archived coefficients. The union remains 1,173.
