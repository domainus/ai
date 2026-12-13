# Can a fixed direction explain this result?

Additional public negative control. On 5601, only four of 18 final
query menus have different winners for different students. Even
a large benefit over shuffled labels may come from learning the sign
of a familiar preference. State the test before reading 5602.

Fit the final questions on all six original practice blocks by
summing their one-step updates. Take this vector as a fixed reference
direction. Record two policies on each query menu.

* **Frozen** always uses the reference direction, ignoring all new
  labels. Repeat its choices for the three student slots.
* **One bit** uses only the sign of the dot product between the new
  student's update and the reference. A nonnegative sign selects
  Frozen and a negative sign selects its reverse.

These controls retain teacher state that the double reset discarded.
They are diagnostics for the necessity of learning a *new direction*.
They are ineligible for the double-reset competition. Use no query
feedback for their choices. Compare realized rates, agreement with
the actual choices, and sign counts. Predict at least 75% agreement
and at most two points pass@1 difference from Frozen on 5602.
