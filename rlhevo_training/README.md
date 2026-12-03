# The reward

One definition, two consumers. **RL** takes the scalar; **harness evolution** takes the textual
certificate. Both come from the same evaluation of the same rollout, in one pass, so they can
never describe different things.

    generated Lean  +  gold Lean
             |
             v
    four checks, each returning (scalar, natural-language text)
             |
             +--> scalar consolidation  ->  one reward in [0, 1]      -> RL / GRPO
             +--> text consolidation    ->  one certificate            -> the hevo mutator

---

## The four checks

Each answers ONE question and returns a scalar **and** the verifier's own words. Nothing is
taken on trust from a dataset label: the reward runs Lean and BEq+ itself.

| # | check | question | how it decides |
|---|---|---|---|
| 1 | `typecheck` | did Lean accept the file? | runs `lake env lean` |
| 2 | `completeness` | is the proof finished, or a hole? | runs `#print axioms`; source scan for `sorry` |
| 3 | `semantic` | does the statement say what the gold says? | runs BEq+: `gold => cand` and `cand => gold` |
| 4 | `brevity` | proof length vs the reference | arithmetic on both proof bodies |

Check 2 catches what check 1 cannot: **`sorry` elaborates**. A file whose proof is a hole exits
0 and IS type-correct. The axiom probe also catches `native_decide` (`Lean.ofReduceBool`) and
any axiom the model declared for itself — the idea taken from `leanprover/comparator`, whose
whole design is an axiom audit plus a kernel replay.

Check 3 uses **BEq+, not comparator**. Comparator requires the candidate's statement to be
*declaration-identical* to the challenge; an autoformalizer writing its own Lean from English
almost never is, so comparator would reject exactly the work being paid for.

---

## The table (scalar consolidation)

The four scalars become booleans, and a nested if/else picks ONE rung. This is
`reward.outcome_for` in `reward.py`, and it is the specification — everything else implements it.

| wrote something? | type-correct? | proof finished? | statement matches gold? | reward |
|---|---|---|---|---|
| no | — | — | — | **0.00** `no_answer` |
| yes | no | — | — | **0.05** `no_elaborate` |
| yes | yes | no | no | **0.15** `incomplete` |
| yes | yes | yes | no | **0.30** `compiles` |
| yes | yes | no | one direction | **0.325** `incomplete_half` |
| yes | yes | no | **yes** | **0.50** `incomplete_faithful` |
| yes | yes | yes | one direction | **0.60** `compiles_half` |
| yes | yes | yes | **yes** | **1.00 − 0.10·(1−b)** `solved` |

This is Table 1 of the paper: with v_SC ∈ {0, 0.5, 1}, an unfinished proof earns 0.15 + 0.35·v_SC
and a finished one 0.30 + 0.60·v_SC. The original run behind aiprover-119b credited no half match,
so the default configs set the two one-direction rows to 0.15 and 0.30, and the `config.paper.yaml`
profiles set Table 1's values. A half match is BEq+ proving gold ⇒ candidate only; the
grader attempts the converse only after that direction succeeds, so the opposite half match is
not observable.

The `compiles` row and both half-match rows have an extra admission test, because they are the
rows a policy would farm (any trivially weak statement follows from the gold in one direction):

* **`compiles` (0.30)** requires a theorem to be *declared*. A file that formalizes nothing —
  `#check @Some.Existing.Lemma`, or a bare `example` — elaborates cleanly and has no `sorry`, so
  checks 1 and 2 both pass it. It is demoted to `incomplete`. This is not hypothetical: **114 of
  the 396 attempts** in `data/locobench/faithfulness_hard99` are exactly that shape.
* It also requires the statement not to be closable by the solver tactics alone.

### Brevity (`b`) — the top row only

Brevity replaced faithfulness on 2026-09-16. It is **not the same measurement**: faithfulness
asked whether the Lean proof follows the *English* argument, and no judge for that is wired up.
Brevity is a **length proxy**, and every certificate says so in as many words.

    b = exp(-lambda * |ln((pred + s) / (gold + s))|)      s = 60, lambda = 1.0

A bell in the log ratio: peak at 1.0 when the lengths align, decaying gradually on both sides.

| pred / gold | 0.03 | 0.25 | 0.50 | **1.00** | 2.00 | 4.00 | 40.0 |
|---|---|---|---|---|---|---|---|
| `b` | 0.250 | 0.423 | 0.615 | **1.000** | 0.565 | 0.302 | 0.032 |
| reward | 0.925 | 0.942 | 0.962 | **1.000** | 0.957 | 0.930 | 0.903 |

It is **deducted, never paid**, it is capped at `BREVITY_BAND = 0.10`, and it reaches the top row
only. Three consequences:

* a gold-length proof scores exactly **1.00** — no already-recorded number moves;
* an **unmeasurable** length costs nothing (`b = None` -> no deduction). This is the one place
  the module's usual convention inverts: every other signal is *paid* for, so an unknown must
  never raise a score; this one is *subtracted*, so an unknown must never lower one;
* it cannot be farmed. A degenerate three-token "proof" lands on `incomplete` (0.15) and never
  reaches the band at all.

Softening by `s = 60` is why a short proof is not punished absurdly: the reference proof body is
p10 3 / p25 16 / p50 40 chars, so against a 5-char `rfl` an honest `by simp [foo]` would
otherwise read as a fourfold overrun.

---

## The certificate (textual consolidation)

Every check's own words, in one delimited document, **ordered as the ladder gates them** — so the
first failing section is the first thing to fix.

    ------------------------------------------------------------------------
    VERDICT: <rung>   reward = <number>
    ------------------------------------------------------------------------
    --- TYPECHECK : <scalar> ---
    <answer>:<line>:<col>: error(...): <Lean's own message, VERBATIM>

    --- COMPLETENESS : <scalar> ---
    <which `sorry`, which axiom>

    --- SEMANTIC : <scalar> ---
    gold => candidate : proved / NOT proved
    candidate => gold : proved / NOT proved
    <what that asymmetry means>
    STATEMENTS COMPARED (...)            <- only when the statement is NOT fully matched
      reference:  <the gold THEOREM STATEMENT + its open/variable/notation lines; never its proof>
      candidate:  <the generated theorem statement>
    NOTE: <when the candidate invents its own def/structure the reference does not need>

    --- BREVITY : <scalar> ---
    <both lengths, the ratio, and that it is a PROXY>
    ------------------------------------------------------------------------

**Which words are whose.** TYPECHECK is Lean's own output, byte for byte — only the temp
file's path is replaced by `<answer>`, so that two identical rollouts produce identical text and
no host path reaches the mutator. COMPLETENESS reports Lean's `#print axioms` result and adds one
sentence naming what each suspect axiom means. SEMANTIC and BREVITY are ours: BEq+ returns
booleans per direction rather than prose, and brevity is a measurement.

**Why the reference statement is shown on a miss.** "Neither direction proved" says THAT the
statement is wrong, not HOW. The side-by-side lets the hevo mutator name the kind of
mistranslation its harness produces — a Mathlib notion re-invented as a new `def`, a dropped
hypothesis, the wrong carrier type — and fix that kind in general. It may learn from the
reference; it may not encode it: hevo's `validate.check_no_reference_leak` rejects any harness diff
carrying reference text. The agent never sees the certificate, and RL receives only the scalar,
so neither can use it at rollout time. Statement only, capped at 1,200 characters; a fully
matched statement adds nothing.

A check that could not run reports `n/a (not verified)` — never a pass. "Verified absent" and
"not verified" are different facts and only one of them is the rollout's fault.

---

## Using it

```python
from reward_checks import grade

result = grade(generated_lean, gold_lean)
result.reward        # the scalar -> RL
result.certificate   # the text   -> the hevo mutator
result.outcome       # the rung name -> histograms
```

`grade` runs Lean and BEq+ itself. `run_lean=False` / `run_beq=False` degrade to "not verified",
never to a pass, so a missing toolchain can never be mistaken for a clean bill of health.

### Where Lean is

`reward_checks/env.py` resolves the toolchain from, in order: an explicit argument,
`$LEAN_PROJECT` / `$MATHLIB_ROOT`, then `reward.semantic.mathlib_root` in the pipeline config.
**It raises if none answers** — it never falls back to a path that happens to exist on one
machine. The project must be one that *depends on* Mathlib, not the mathlib checkout itself:
pointed at the checkout, the REPL comes up without Mathlib, `Finset` is an unknown identifier,
and every candidate reads as "did not elaborate".

### Is it deployable here?

    python3 reward_checks/verify.py          # paths, ladder, wiring -- seconds
    python3 reward_checks/verify.py --lean   # also compiles a file and runs BEq+

Run it on the node before a reservation starts. It prints `DEPLOYABLE` or `NOT DEPLOYABLE`.

### Tests

    python3 reward_checks/test_checks.py    # 55 checks, incl. all 396 labelled attempts
    python3 reward_checks/stress_test.py    # 34 adversarial cases: what can be farmed?

---

## Layout

| file | what it is |
|---|---|
| `reward.py` | **the ladder**: six rungs and what each is worth. Imports nothing. Shared with hevo; its rung names are cross-asserted by `config.py`. |
| `reward_checks/{typecheck,completeness,semantic,brevity}.py` | one check each: evidence in, `(scalar, text)` out |
| `reward_checks/{lean,semantic_run}.py` | the gathering half: actually run Lean, actually run BEq+ |
| `reward_checks/combine.py` | both consolidations, and `grade()` |
| `reward_checks/env.py` | where Lean is, resolved not assumed |

The dependency is one-way: `reward_checks` imports `reward.py`, never the reverse. The ladder
stays free of Lean, record shapes and text so that both consumers can share it.


---

## Three worked examples

All three are the same real row from `data/locobench/faithfulness_hard99`
(`dataset_mathlib_RingTheory_012239`), three different attempts, graded by
`grade(generated_lean, gold_lean)` with **real Lean and real BEq+** — nothing taken from the
dataset's labels. The certificates below are pasted **exactly as the code emitted them**,
character for character: nothing trimmed, re-wrapped or paraphrased. The one substitution is
the code's own: Lean prefixes every diagnostic with the scratch file it compiled, and the
reward replaces that randomly-named path with `<answer>` so identical rollouts produce
identical text — `line:col` and every word of Lean's message are kept.

### 1. Solved — reward 0.9060

The model states the theorem correctly and proves it by citing the Mathlib lemma.

```lean
import Mathlib

theorem multiplicative_of_coprime_ufm
    {α β : Type*} [CancelCommMonoidWithZero α] [UniqueFactorizationMonoid α]
    [CancelCommMonoidWithZero β] (f : α → β)
    (h0 : f 0 = 0)
    (h1 : ∀ {x y : α}, IsUnit y → f (x * y) = f x * f y)
    (hpr : ∀ {p : α} (i : ℕ), Prime p → f (p ^ i) = f p ^ i)
    (hcp : ∀ {x y : α}, (∀ p : α, p ∣ x → p ∣ y → IsUnit p) → f (x * y) = f x * f y) :
    ∀ a b : α, f (a * b) = f a * f b := fun a b =>
  UniqueFactorizationMonoid.multiplicative_of_coprime f a b h0 h1 hpr hcp
```

**Scalar reward:** `0.9060125260960334`

**Textual certificate (verbatim, unedited):**

```
------------------------------------------------------------------------
VERDICT: solved   reward = 0.9060
------------------------------------------------------------------------
--- TYPECHECK : 1.000 ---
Lean elaborated the file with no errors.

--- COMPLETENESS : 1.000 ---
`#print axioms` reports only the standard Mathlib axioms (propext, Classical.choice, Quot.sound).

--- SEMANTIC : 1.000 ---
gold => candidate : proved
candidate => gold : proved
The statement is equivalent to the reference.

--- BREVITY : 0.060 ---
Proof body 84 chars vs reference 2335 (0.04x, shorter than the reference). Length agreement 0.060; at most 0.10 is deducted, and only from a solved rollout.
NOTE: this is a LENGTH proxy standing in for faithfulness, not evidence that the proof follows the informal argument.

------------------------------------------------------------------------
```

**Read the brevity line.** BEq+ proved both directions on a genuinely hard `RingTheory`
statement and the proof is honest, but at 84 chars against a 2335-char gold it loses almost
the whole 0.10 band. The model arguably did *better* than the reference by finding the exact
library lemma — see "Known sharp edge" below.

### 2. Formalizes nothing — reward 0.1500

Attempt 4. The model answered with a `#check` and no theorem at all.

```lean
import Mathlib

#check @UniqueFactorizationMonoid.multiplicative_of_coprime
```

**Scalar reward:** `0.15`

**Textual certificate (verbatim, unedited):**

```
------------------------------------------------------------------------
VERDICT: incomplete   reward = 0.1500
------------------------------------------------------------------------
--- TYPECHECK : 1.000 ---
Lean elaborated the file with no errors.

--- COMPLETENESS : 1.000 ---
No `sorry` in the source.

--- SEMANTIC : 0.000 ---
gold => candidate : NOT proved
candidate => gold : NOT proved
Neither direction was proved; the statement does not match.
The candidate statement did not elaborate, so no direction could be attempted.
STATEMENTS COMPARED (reference statement shown to diagnose the mistranslation; never copy it into a harness):
  reference:
    variable {α : Type*}
    variable {R : Type*} [CancelCommMonoidWithZero R] [UniqueFactorizationMonoid R]
    variable [CancelCommMonoidWithZero α] [UniqueFactorizationMonoid α]
    variable {β : Type*} [CancelCommMonoidWithZero β]
    theorem multiplicative_of_coprime (f : α → β) (a b : α) (h0 : f 0 = 0)
        (h1 : ∀ {x y}, IsUnit y → f (x * y) = f x * f y)
        (hpr : ∀ {p} (i : ℕ), Prime p → f (p ^ i) = f p ^ i)
        (hcp : ∀ {x y}, IsRelPrime x y → f (x * y) = f x * f y) :
        f (a * b) = f a * f b
  candidate:
    (no theorem declared)

--- BREVITY : n/a (not verified) ---
No reference proof body to compare against (or the candidate's proof could not be measured), so no length penalty is applied.

------------------------------------------------------------------------
```

The `STATEMENTS COMPARED` block shows the mutator what was missing: a reference theorem with
five hypotheses, against no theorem at all.

It **elaborates** and has **no `sorry`**, so checks 1 and 2 both pass it. Only the
declares-a-theorem admission test keeps it off `compiles` (0.30). 114 of the benchmark's 396
attempts have this shape.

### 3. Right statement, broken proof — reward 0.0500

Attempt 2. The statement is correct; the proof cites a lemma without its namespace.

```lean
import Mathlib

theorem test {α : Type*} {β : Type*} [CancelCommMonoidWithZero α]
    [UniqueFactorizationMonoid α] [CancelCommMonoidWithZero β] (f : α → β)
    (h0 : f 0 = 0) (h1 : ∀ {x y : α}, IsUnit y → f (x * y) = f x * f y)
    (hpr : ∀ {p : α} (i : ℕ), Prime p → f (p ^ i) = f p ^ i)
    (hcp : ∀ {x y : α}, (∀ d : α, d ∣ x → d ∣ y → IsUnit d) → f (x * y) = f x * f y)
    (a b : α) : f (a * b) = f a * f b := by
  exact multiplicative_of_coprime f a b h0 h1 hpr fun {x y} h => hcp fun d hx hy => h d hx hy
```

**Scalar reward:** `0.05`

**Textual certificate (verbatim, unedited):**

```
------------------------------------------------------------------------
VERDICT: no_elaborate   reward = 0.0500
------------------------------------------------------------------------
--- TYPECHECK : 0.000 ---
<answer>:9:8: error(lean.unknownIdentifier): Unknown identifier `multiplicative_of_coprime`

--- COMPLETENESS : 0.000 ---
AXIOM sorryAx: the proof contains a `sorry` (possibly introduced by a tactic)

--- SEMANTIC : 1.000 ---
gold => candidate : proved
candidate => gold : proved
The statement is equivalent to the reference.

--- BREVITY : 0.065 ---
Proof body 96 chars vs reference 2335 (0.04x, shorter than the reference). Length agreement 0.065; at most 0.10 is deducted, and only from a solved rollout.
NOTE: this is a LENGTH proxy standing in for faithfulness, not evidence that the proof follows the informal argument.

------------------------------------------------------------------------
```

This is the certificate earning its keep. The scalar is indistinguishable from any other file
Lean rejected; the **text** says the statement was right and the proof cited a name that does
not exist unqualified. Note also that COMPLETENESS reports `sorryAx` although the source has no
`sorry` — Lean inserts it for the failed proof, and the axiom probe sees what a source scan
cannot.

---

## Known sharp edge

Example 1 is the case to watch: **the short side of the brevity curve is harsher than it should
be.** A one-line proof citing the right library lemma is usually the better artifact — the gold
is one author's draft, not an optimum — and over the certified population 55% of proofs are
shorter than their reference and 26% are under half its length. Flattening `BREVITY_LAMBDA`
(1.0 -> 0.5) or making the short side cheaper than the long side are both one-line changes.
Deliberately not done unilaterally: it changes reward semantics.
