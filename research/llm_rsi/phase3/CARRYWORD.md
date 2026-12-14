# 43C · Credit for making the next edit possible

Public development. Keep 43B closed. A useful compiler builder should
know when to accept an edit with no immediate payoff. There is a
particularly direct way to get a training signal for this question.
Both policies can complete the very same interrupted simplification.

## Exact example with either sign

Use the adjacent XOR gates and the left-to-right stack reducer of
[43A](REWRITE.md). A digit is twice a zero-based wire index plus the
gate index in `ab`. Let τ add two to every digit. Use three-wire
lookup plus all distant commutations as the starter. On four wires
we have the following four minimal obstructions. Each right side is
its shortest, lexicographically first equivalent.

```
3420453  →  2453205
3531204  →  2453105
3532014  →  2045315
3542014  →  2420315
```

Write these as c Aᵢ → Bᵢ τc where c is 3. For a string s of h tile
indices let A(s) concatenate its A blocks, with block j shifted by
τʲ from j=0. Similarly define B(s). A switch is the valid rule
c A(s) → B(s) τʰc. This follows by applying the displayed equations
left to right. The first digit decreases, length is unchanged, and
the rule stays inside the input span.

**Theorem.** For any k≥1 take h≥1 with 4ʰ≥k. Select k distinct
h-tile strings and concatenate them into w, L=kh. Offer just those k
switches above the starter. On input c A(w) τᴸc the extra saving from
any subset S is exactly 2 times the indicator that S contains every
switch. Change only the last digit, replacing it with a duplicate of
the preceding digit. Now the extra saving is **minus** twice that
indicator.

Proof. The following short finite checks are in `carryword.compatibility`.
For every ordered tile pair i,j, these words have no starter pattern
and no displayed left side, at any offset.

* Aᵢ τAⱼ and Bᵢ τBⱼ
* Bᵢ τc followed by the first five digits of τAⱼ
* Aᵢ τc, Bᵢ τc, and Bᵢ τc followed by the last digit of Aᵢ

All starter patterns and displayed left sides have length at most
seven. Thus, in a tape of processed B blocks followed by a carrier c
and unprocessed A blocks (each translated to its position), the
only possible displayed left side starts at the carrier. At that
position its proper prefixes are starter-normal by minimality. The
starter cannot match the full seven digits there either. The checks
cover every other window, since a block has six digits. They also
cover the intermediates while the right side of a switch is pushed.
Every switch begins with a displayed left side, so exactly the next
enabled switch can move the carrier. A missing switch stops motion.
The positive ending cancels just when the carrier arrives. The
negative ending cancels just when it does not. In the latter case
the stack returns to a previously irreducible prefix. This proves
the claim.

Consequently even every proper-subset length measurement relative
to the starter can carry zero evidence about the sign. At independent
inclusion rate p the expected marginal saving of any one switch is
±2p^(k−1). A probe of which switches *could fire* instead exposes
exactly the first missing switch on each pass from the empty set.
This is a statement about the offered edits. The four short rules
solve the positive family at all widths. Grouped switches for h>1
are derived shortcuts, and there is no lower bound here against
using a better representation. The mathematical family has
unbounded width. Executable checks stop at 32 wires.

## Two paths through exactly the same decision

Let S be the starter or another partial bank and F the full extension.
At each input push the policies resolve a suffix, possibly taking no
action. Replacements go back on the input stack. V_F at the resulting
state is the final length on completing from there with F. **Do not
re-read the output stack**. Initial V_F is length under F. Along S,
V_F stays unchanged whenever S agrees with F. At a disagreement
charge the optional rule that F wanted the increment in V_F. These
signed charges sum to length(S) − length(F). Dually, along F charge
each optional firing the *decrement* in V_S. This gives the same
total, usually with a different allocation. Either scan needs just
one initial value and one suffix continuation per disagreement.

On the tapes above the S-path allocates everything to the first
switch. The F-path allocates everything to the last. Thus an exact
total need not give an accurate forecast of any isolated edit's
return. Charges depend on the continuation and on the reference
path. They are neither Shapley values nor independent effects.

A second identity needs no suffix continuations. Add every rule that
could win a suffix along S, recompile and repeat. The first difference
from the F path must be among those additions. Until the paths agree,
each pass installs at least one more rule used on that F trace.
Alternatively, record **only** the rules used by F in a single pass.
Keeping those plus S already reproduces that trace by induction. Both
methods can exceed the slot limit. Neither has to improve length
monotonically as rules arrive.

## Fast public check

Use key 9204 on 96 uniform 13-wire programs of 288 gates and 96
walking 19-wire programs of 480 gates per instruction set, all six
43B alphabets. Compare starter S to four-wire F. Count events that
use an optional rule invisible anywhere on that *same program* under
S. Separately measure how much the *panel-wide* first wave of all
visible rules leaves undone. Expect more than half the F-path events
to be invisible on the same program for walks, but less than a
quarter of total gate savings to be missing after a panel-wide first
wave. Check actual products and both telescopes. Other public
development programs influenced these expectations.

Use 9205 to build and 9206 to grade 96-slot tables on the three 43B
targets. Compare pooled profiles to six fresh adaptive profiles of
identical combined size. Also give fixed search exact isolated trial
gain, both continuation credits and full lookup frequencies. A
full-table rollout costs more than a frequency count. Record
replays, work and timing separately. Report mean savings and the
previous 6% threshold on the same two public shifts plus a practice
panel, with 16 independent table draws for the retry statistic.
These are static algorithms. No model is promoted by this check.
