# 46B · Which choice cost an extra addition?

[46A](FACTORS.md) pays every stochastic choice the whole program's
outcome. Here a second program is a witness. For two complete
programs one scan in reverse produces exact labels for the first
time, second time and so on that the author closed off a cheaper
rewrite. The labels are relative to a specific class of rewrites.

## Paired test

9239–41 were public development. Two exploratory runs often gave
useful recombinations. With two strong runs there was less room.
Penalizing proved losses looked better than copying replacements
on 36 reused jobs at widths 12, 16, 20. Test the following on new
draws. One chain. This is a fixed new teaching procedure. It must
first work before we try to learn how to use it.

* 9242. Use 64 new batches of 32 jobs each, eight tries per job.
  Same problem law, common tapes, adapter, updates and rates as in
  46A for Qwen, Blend (Qwen changes from Both24) and Direct (table
  changes from Both24). Reward uses 46A's length gradient. Avoid
  uses the proof below against the shortest attempt, earliest tie.
  Compare all seven other attempts including ties. Minimize the sum
  of log action probabilities at charged steps, divided by eight,
  averaged over jobs. Verify each attempted and each merged program.
* Random and Early use the **same count per trajectory** on their own
  data. Take a random subset or the earliest choices respectively
  among unforced pairs missing from the rival. For both hand starts
  include Late and Next. Next uses Avoid against the paired attempt
  (index XOR 1) in both directions. On Blend also include Rejected
  (all nonshared free choices on paths with a charge), and Replace.
  Replace takes the chosen pair's score minus logsumexp of the
  replacement scores at this prefix, with Avoid for empty replies.
  These surrogate gradients can be biased.
* 9243. Reuse the 46A evaluation recipe on 192 fresh public jobs.
  Include the two starts and the best 46A fixed rules at one and
  sixteen attempts. No exchanges at deployment. Count attempts,
  steps, choices and elapsed time. Matching adds training work.
  See [the exact roster](factor_merge_trial.py).
* Predict Avoid beats Reward in mean length and pass@1 for at
  least two of three learners. Predict it beats both Random and
  Early on pass@1 for at least two, and Blend Replace loses to
  Blend Avoid. Check retries and the 50% frontier too. This is
  a fast first-order signal check, with no promotion rule.

## A prefix theorem with simultaneous repairs

Let $A,B$ be the ordered pair lists. Keep every common pair
in $C$ and discard the rows they already cover. For each other row
keep its **first** owner in each list. Draw an edge between these
owners. An admissible rewrite takes $C$ and a vertex cover of this
bipartite graph on $A\setminus C,B\setminus C$. We may lose better
programs that use another owner or drop a common pair. Every
admissible rewrite computes every requested sum.

Let $V_t$ be the minimum admissible number of pairs with the
first $t$ choices of $A$ irrevocably committed. We count
committed choices even if they become redundant. If $a_t$ is
common, $V_t=V_{t-1}$. Otherwise delete the previous left choices
and their edges. In either case

$$
 V_t=|C|+|\{i\le t:a_i\notin C\}|+\nu_t,
$$

where $\nu_t$ is the maximum matching size on the remaining
graph. The algorithm below proves this formula without a cover
oracle. Adding one left vertex in reverse changes $\nu$ by zero
or one. Charge a choice exactly when $V_t-V_{t-1}=1$.

**Theorem.** One reverse scan gives every charge. For each charge
$t$ there is a set $X_t$ of choices of $A$ starting at $t$ and
a set $Y_t$ of choices of $B$ with $|X_t|=1+|Y_t|$. For **any**
subset $S$ of charges, remove the union of their $X$ sets and
insert the union of their $Y$ sets. This saves exactly $|S|$
additions, even with overlapping repairs. All charges occur at
unforced steps and every pair in $Y_t$ was available at $t$.
These last two statements use the 46A choice and peeling rules.

**Proof.** Start with an empty matching. Add unshared left choices
in reverse order. Search from the new vertex to all its neighbors,
and from each reached right vertex to its mate if any. If we reach
a free right vertex, flip the alternating path. Otherwise record
the charge and the reached sets $X_t,Y_t$. All neighbors of $X_t$
lie in $Y_t$. All of $X_t$ except the root are matched bijectively
to $Y_t$. In every later matching the already matched left vertices
stay matched, hence they still exhaust $Y_t$. The unmatched root
stays unmatched because flips start only at newly inserted roots.

For any collection of failures so far, the current matching thus
pairs the union of the right sets bijectively with the union of the
left sets less those roots. Replacing these left vertices covers
every incident edge and saves one per root. With *all* failures the
remaining cover costs exactly the number of matched edges. No
cover costs less, since these edges have disjoint endpoints. Apply
this at each suffix, adding the committed vertices and $C$, for
the displayed formula. Only the charged indices are intrinsic to
the prefix values. The proof does not require disjoint repairs.

For availability, every right vertex reached owns some row whose
first left owner has index at least $t$. That row was unfinished
at $t$. Suppose a nonshared forced choice $p$ covered a row with
both alternatives of remaining count one. Neither alternative can
belong to $A$. The row is unserved and after $p$ neither alternative
could cover anything new. Its right owner therefore has no later
left neighbor, is free when $p$ is added, and prevents a charge.
This also proves there are enough unforced nonshared choices for
the equal-count controls. $\square$

[Implementation](factor_merge.py) · [training signal](factor_blame.py)
· [exhaustive checks](../../../tests/test_rsi_phase3_factor_merge.py).

The 512 bipartite graphs through three choices per side include
isolated vertices. The test enumerates all covers of each graph
at every prefix and tests every subset of the proposed repairs.
The numerical check on 64 actual programs reconstructs the
likelihood gradient from individual steps. A witness is a
statement about completing an ordered prefix as a **set**.
It makes no promise about the learner's next sampled completion.
