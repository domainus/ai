# Correction to the public 34D recipient comparison

Independent review of 5c1b5b12 found a contract mismatch in
[the reset](effect_reset.py). The common [practice helper](effect_panel.py)
used the donor default (36 streams, cost 14) when training the new
recipient on 16 installations. The intended [plan](EFFECT.md)
specified 40 streams and cost 16. Keep the 36-stream data and the
[range diagnostic](effect_range.py) as off-plan evidence.

Run [only the recipient comparison](effect_repair.py) once with the
specified size and cost, verify them in each receipt and check that
the **unedited** control is identical to the first run. Keep the original
frozen trajectories, variant assignments, role keys, algorithm order,
16 public recipient cases, SQL deployment tapes, direct results,
endpoints and vetoes. Use the existing evaluator. This correction
follows inspection of the original results on the same public data.
It cannot be treated as an independent test. No private access.

The [selection bound](effect_bound.py) covers only the procedures
actually deployed in the reset. It allows one choice per recipient
across all eight sizes. It does not include intermediate full controls,
untried procedures or a fresh choice at each size. Report that last
relaxation separately to show the cost of pooling.
