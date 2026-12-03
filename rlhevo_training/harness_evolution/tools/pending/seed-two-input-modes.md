# PENDING SEED-HARNESS CHANGE — two input modes

**Apply before the next fresh `evolve.py init`. Do NOT apply mid-run.**
`seed_harness` is part of the grading fingerprint (`provenance.grading_provenance`), and
`check_grading_drift` compares it against the baseline recorded at `init` — so editing it while
a run is in flight aborts the next round with "GRADING CODE HAS CHANGED". That check is doing
its job; this file exists so the change is not lost in the meantime.

The requirement is already enforced for the *evolved* harnesses, which are what actually get
deployed: `prompts/MUTATOR_GUIDE.md` §3b and `prompts/round_prompt.md.tmpl` §7 state it as a
standing requirement, so every child from round 4 of the 2026-08-22 run onwards carries it.

## The requirement

`problem.txt` holds one input with two tagged blocks. The proof block may be empty.

| input | task | is `sorry` acceptable at exit? |
|---|---|---|
| `<informal_theorem>` + non-empty `<informal_proof>` | full autoformalization | no — unfinished |
| `<informal_theorem>` + **empty** `<informal_proof>` | statement autoformalization | **yes — complete** |

"Empty" means empty after whitespace removal, so a block holding only newlines counts as empty.

## The edit, concretely

Add the mode probe next to the other `problem.txt` readers:

```python
_PROOF_BLOCK = re.compile(r"<informal_proof>(.*?)</informal_proof>", re.S)

def proof_block_present(work: Path = WORK) -> bool:
    """True when the input carries a non-empty <informal_proof>.

    Whitespace-stripped: a block holding only newlines is empty. Absent tag counts as absent
    proof. Fails OPEN (returns True) if problem.txt cannot be read, because the full-proof
    task is the stricter of the two and mis-detecting it costs less than the reverse.
    """
    try:
        text = (work / "problem.txt").read_text(errors="replace")
    except OSError:
        return True
    m = _PROOF_BLOCK.search(text)
    return bool(m and re.sub(r"\s+", "", m.group(1)))
```

Then branch the task text, and — this is the part that is easy to miss — make every
`sorry`-hostile mechanism mode-aware:

* `TASK` / `CONTRACT`: in statement-only mode, say that a faithful statement with `sorry` is a
  complete answer, and drop the "remove the `sorry` once the proof works" instruction.
* any pre-delivery verify gate, triviality probe, or refuse-to-deliver hook: must not deny an
  answer for containing `sorry` when the proof block is empty.
* any "keep repairing" retry prompt: in statement-only mode there is nothing to repair once the
  statement elaborates.

## Note on scoring

This does not change how the grader scores anything — `grade_type_correctness` already treats a
`sorry` as `has_sorry` and the fitness ladder already pays `incomplete` / `incomplete_faithful`
for it. The change is entirely about not wasting the run, and not telling the agent something
false about its own reward.
