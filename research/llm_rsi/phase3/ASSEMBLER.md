# 27B · Can a solver learn to assemble its own training rule?

[Compiler](assembler.py) · [teaching](assembler_fit.py) ·
[reset and controls](assembler_reset.py) · [score split](ROTATION.md)

Public exploration. One Qwen3-4B-Instruct-2507 trajectory (8211).
No sealed questions or real-world claim. The six stages *within*
a solve are distinct from the six *revisions* of the algorithm.
Erase every solver and every proposal between training and transfer
(8212). Retain only sixteen numbers per version. Test all versions
against the same new proposals.

### What changes

The practice and client laws are [26C](TWIN_RULES.md). On each new
world collect six successive waves of 32 practice searches. The
current solver ranks options using its current estimate, then
trains on every result. Feasible answers supply the centered
chosen direction as before. For timeouts, four message operations
produce normalized weights on the descriptors. Remove the component
of the weighted sum parallel to the current prediction before
normalizing the evidence vector. Add .35 times the resulting skew
update for all rows, successes included. Keep the spectral filter
fixed. Scratch key 8249 favored this correction on C4. It had
little effect on the chosen 26C program.

At each revision Qwen writes six programs with the same prompts
as 26C. Treat the resulting 24 pairs of inverse temperature and
gain as the menu for this revision. A compiler builds the four
steps anew for each wave. It sees only that menu and an observable
agreement between scores and graph. For scores $X$ and option
degrees $d$ sum the products of within-site centered scores and
degrees, divide by $k(k-1)(1-p)$, then average over boards, giving
$D$. Use $h=\mathrm{clip}((D-.94)/.55,-1.5,1.5)$. In the ideal
model at correlation $r$, $\mathbb E D=r\mu_m$ where $\mu_m$ is
the mean maximum of $m$ independent standard normals. Given the
descriptors, mean degree is a site constant plus $(k-1)(1-p)$
on the preferred option. Centering cancels the constant. Given
the true scores the preferred option has expected observed score
$r$ times the true maximum, and the unconditional site mean is
zero.

For each step two 2-vectors define a center $u+hv$. Average the
offered pairs $a_i$ with weights proportional to
$\exp(-\|a_i-u-hv\|^2/(2\cdot .65^2))$. Start all steps with
$u=(.85,1)$ and $v=0$. The compiler can reuse pairs, ignores their
order and stays in their convex hull. Differentiating the weights
gives probability times pair deviation divided by $.65^2$.
Consequently the Jacobian of the average is the weighted covariance
divided by $.65^2$. All sixteen derivatives through the four message
operations have central-difference tests. Qwen and the outside
optimizer are fixed. The self-modifying part is how a fresh solver
learns from its own failures. It alters which scores are available
to train and grade the next compiler.

### Teaching a revision

Use six fit worlds and two fresh selection worlds per revision.
Each has two independent streams with the same coordinate law.
Before each wave retain the producing teacher's predictions $H$.
Always present $X=.96H+.28Z$ with independent standard normal
$Z$ and the graph. Compile using $X$ alone with that graph. Grade
the normalized message coefficients on every row, including
successes, before seeing any client questions. The proxy leaves
a real possibility of overfitting or learning an irrelevant rule.

* **Exact** uses the unit residual of true scores after regression
  on $X$. This is the strong reference.
* **Split** uses $.28H-.96Z$. No target, descriptor apart from
  the scores, or second opinion goes into this grade. [27A](ROTATION.md)
  gives its slope for each fixed teacher and source before the wave.
  Negative and heterogeneous correlations can harm this signal.
* **Peer** uses a separate solver on the other stream in the same
  world and its final scores on these descriptors. Remove the
  component explained by $X$, using .96 times the actual dot
  product of the two prediction directions as the regression
  coefficient. This can help even at equal strength.
* **Simulator** avoids training a teacher. Generate scores $H$
  directly at correlations .25, .40, .55, .70, .80, .90 by
  mixing true scores with independent noise. Use the same split
  input and exact grade. Uses the public generator targets on
  the same boards. This tests a privileged shortcut when one can
  simulate lessons of increasing quality cheaply.

Use the average dot product of message coefficients with the grade.
The teacher and lessons are fixed during one revision. Take twelve
Adam ascent steps, one per fit stream (all waves together).
Reset moments each revision, rates .85 and .95 with bias correction,
step .10, stabilizer 1e−6 and coordinates clipped to [−3,3]. Keep
the change only on strict proxy gain over the incumbent on the
four selection streams. Select before any reset work. No parameter,
noise, graph, score or accept flag from the reset can influence
training.

### What would count

Self uses its current compiler to generate its lessons. Static
generates all lessons with G0. First fixes the teaching compiler
after G1. All three continue training and selecting independently.
Random replaces every offered step with independent uniform letter
and digit draws, including at reset. Also switch the teacher to G0
or G1 **only for the current change to Self**, using exactly the
same incumbent as Self. Both interventions train and can veto.
Call a revision productive if it improves both @1 and @4 strictly
and beats both interventions strictly on both measures.

After the training lock, use 64 fresh worlds with eight new Qwen
menus in rotation, one menu per eight worlds. Same client
distribution as 26C. Widths 12–64, 16 starts each, 64 branches,
independent certificate scan. The client accepts any feasible
solution. Also count preferred words, compute the gap, and record
cosine on 128 independent sources. D* is the maximum width with
mean @1 at least .5. Count successful subsets exactly.

Also measure G0 and Qwen D3 D8 C5 F4 both with and without the
projection. Include the switching schedule C4 twice, Qwen twice
and F4 twice (C4 and F4 here mean the corresponding constant
programs). Tuned uses six fixed schedules from privileged scratch
gradient fits at the simulator profile (8251, 120 steps of 64
each, rounded to two decimals). A 16-world scratch check on 8252
gave .955 mean cosine with Tuned versus .937 with projected Qwen.
These extra competitors received prior research. They are explicit
stress tests of whether simpler procedures suffice.

Each main lineage has six revisions with 16 practice streams each,
including selection, at 49,152 branches per stream. Each fit stream
gets six quadruple message evaluations plus reverse steps on top
of collection. Selection scores two sets of six. Static and First
have the same menu and data budgets. Identical paired forward
results may be shared. Charge 36 proposals during teaching, then
48 fresh proposals for the transfer bank, 512 padded inputs and
ten constrained tokens per proposal with fresh cache per call.
Random and the fixed baselines do not require the language model.
Direct reallocates all calibration branches to client search from
the raw source. Long uses the initial compiler, plus an even
allocation of the 96 offline branch caps among 64 worlds (remainder
to earlier widths). These are search and message caps. Record
actual branch counts and time. No claim of FLOP or wall parity.

Apply the 26C screen to each of Exact, Split and Peer. Require at
least three strict joint gains, two productive changes among G3–G6,
and a final two-point gain at @1 and @4 versus **each** control
(including Simulator, Tuned, Long and Random), no @16 loss and a
strict D* win. Any invalid client acceptance aborts. Require Exact
and at least one of the other two to pass before considering a
new public replication. No promotion or private trial on this run.
