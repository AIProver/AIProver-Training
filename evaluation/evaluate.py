import json
import sys
import os
import argparse
import re
from pathlib import Path

# Add the directory containing checkLEAN.py to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../lean_interaction')))


def _load_checkLEAN():
    """Import the Lean harness lazily (syntax mode only).

    checkLEAN uses 3.10+ type syntax at import time; importing it eagerly would
    break --eval_mode=semantic on a 3.9 interpreter, even though semantic mode
    never touches Lean. Import it only when the syntax path actually needs it.
    """
    from checkLEAN import (  # noqa: F401
        ensure_lean_project,
        write_basic_lean,
        check_repl,
    )
    return ensure_lean_project, write_basic_lean, check_repl

JUDGE_SYSTEM_PROMPT = (
    "You are an expert in formal mathematics, Lean 4 theorem proving, the Mizar "
    "proof system, and informal mathematical reasoning. Follow the user's judging "
    "instructions precisely."
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Lean4 outputs on a dataset")
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="../results_miniF2F/Kimina-Prover-RL-1-7B-OffTheShelfWithoutEgv2_output.jsonl",
        help="Path to the input JSONL file. Step2a: inference *_output.jsonl. "
             "Step2c: combined *_eval.jsonl from step2b.",
    )
    parser.add_argument(
        "--startRow",
        type=int,
        default=1,
        help="Starting index in result jsonl (inclusive)",
    )
    parser.add_argument(
        "--endRow",
        type=int,
        default=4,
        help="Ending index in result jsonl (inclusive)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="../results_miniF2F",
        help="Directory to store evaluation results",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="",
        help="Root of the source dataset (used to resolve 'raw_source_path' "
             "for Mizar-backed rows, e.g. ../data/locobench/val).",
    )
    parser.add_argument(
        "--eval_mode",
        type=str,
        choices=("syntax", "semantic"),
        required=True,
        help="syntax: Lean REPL syntax check only (step2a). "
             "semantic: LLM semantic judges only (step2c).",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="claude-opus-4-8",
        help="Judge1 (Anthropic API, claude) model id for --eval_mode=semantic (step2c). "
             "Used when an Anthropic credential resolves (ANTHROPIC_API_KEY or an "
             "`ant auth login` profile); see --judge_claude_model for the fallback.",
    )
    parser.add_argument(
        "--judge_claude_model",
        type=str,
        default="claude-opus-4-8",
        help="Judge1 fallback model id for --eval_mode=semantic (step2c), used "
             "instead of the Anthropic API when no API credential is found but "
             "CLAUDE_CODE_OAUTH_TOKEN is set in the environment (cached "
             "`claude login` subscription auth via claude-agent-sdk, same as "
             "step1's claude_chat backend).",
    )
    parser.add_argument(
        "--judge2_model",
        type=str,
        default="gpt-5.5",
        help="Judge2 (OpenAI Responses API) model id for --eval_mode=semantic. "
             "Empty runs Judge1 alone.",
    )
    parser.add_argument(
        "--judge2_reasoning_effort",
        type=str,
        default="medium",
        help="reasoning.effort for the Judge2 OpenAI judge (none|low|medium|high|xhigh).",
    )
    return parser.parse_args()


def get_outputFileName(input_file_name, indx_padded_str, eval_dir):
    """Syntax (step2a) output path: <stem>_syntaxEval-<NNNNNN>.jsonl shards.

    Historically this also handled semantic mode by writing back to the same
    *_eval.jsonl it read (in-place), which is exactly what let a mid-run API
    failure clobber the syntax baseline. Semantic mode now computes its own
    separate output path via get_semanticOutputFileName and never calls this.
    """
    base = os.path.basename(input_file_name)
    if base.endswith("_output.jsonl"):
        base_name = base.replace("_output.jsonl", "")
    elif re.match(r".+_syntaxEval-\d+\.jsonl$", base):
        base_name = re.sub(r"_syntaxEval-\d+\.jsonl$", "", base)
    else:
        base_name = os.path.splitext(base)[0]
    return os.path.join(eval_dir, f"{base_name}_syntaxEval-{indx_padded_str}.jsonl")


def get_semanticOutputFileName(input_file_name, eval_dir):
    """Semantic (step2c) output path, ALWAYS distinct from the input.

    Input is the combined syntax baseline (<stem>_syntaxEval.jsonl, or the
    legacy <stem>_eval.jsonl). Output is <stem>_semanticEval.jsonl. Keeping the
    two files separate makes step2c resumable: a failed run can never corrupt
    the syntax baseline it reads, and the partially-written semantic file is the
    resume checkpoint for the next run.
    """
    base = os.path.basename(input_file_name)
    for suffix in ("_syntaxEval.jsonl", "_eval.jsonl", "_semanticEval.jsonl"):
        if base.endswith(suffix):
            stem = base[: -len(suffix)]
            break
    else:
        stem = os.path.splitext(base)[0]
    return os.path.join(eval_dir, f"{stem}_semanticEval.jsonl")


def saveJsonl(listOfDict, filePath):
    with open(filePath, "w", encoding="utf-8") as f:
        for dataInstance in listOfDict:
            f.write(json.dumps(dataInstance) + "\n")


def extract_text_between_tags(text, TAG):
    if text is not None:
        text = str(text)
    else:
        text = ""
    START_DELIMITER = "<{}>".format(TAG)
    END_DELIMITER = "</{}>".format(TAG)
    if (START_DELIMITER in text) and (END_DELIMITER in text):
        inner_str = (text.split(START_DELIMITER)[-1].split(END_DELIMITER)[0]).strip()
        return inner_str
    return ""


def load_mizar_source(rel_path: str, dataset_dir: str) -> str:
    """Read a .miz file and drop the environ block (everything before `begin`)."""
    if not rel_path or not dataset_dir:
        return ""
    path = os.path.join(dataset_dir, rel_path)
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except Exception:
        return ""
    begin_idx = text.find("\nbegin")
    if begin_idx != -1:
        text = text[begin_idx + 1:]
    return text


def nl_specification(obj: dict) -> str:
    """The original natural-language request given to the formalizer (for NL-NL).

    Prefers the dataset's `input_nl-thm-proof-pair` (the exact informal
    theorem/proof the model was asked to formalize). Falls back to assembling
    `informal_statement` (+ `informal_proof`) when that field is absent.
    Returns "" if no informal specification is available.
    """
    pair = str(obj.get("input_nl-thm-proof-pair", "")).strip()
    if pair:
        return pair
    inf_stmt = str(obj.get("informal_statement", "")).strip()
    if not inf_stmt:
        return ""
    spec = f"<informal_theorem>\n{inf_stmt}\n</informal_theorem>"
    inf_proof = str(obj.get("informal_proof", "")).strip()
    if inf_proof:
        spec += f"\n\n<informal_proof>\n{inf_proof}\n</informal_proof>"
    return spec


def parse_semantic_score(score_str: str) -> float:
    """Parse judge score: 1 (full), 0.5 (partial), -1 (fail), or 0 (unparseable)."""
    try:
        score = float(score_str.strip())
    except (ValueError, AttributeError):
        return 0.0
    if score in (1.0, 0.5, -1.0):
        return score
    return 0.0


def semantic_score_to_tier(score: float) -> str:
    if score == 1.0:
        return "full"
    if score == 0.5:
        return "partial"
    if score == -1.0:
        return "no"
    return "n/a"


def extract_lean_from_llm_output(llmOut) -> str:
    if llmOut is None:
        return ""
    if not isinstance(llmOut, str):
        llmOut = str(llmOut)
    # When the WHOLE output is a single lean4 block, close on the last fence, not the
    # first. Lean docstrings legitimately quote pseudo-code in bare ``` fences, and the
    # non-greedy scan below stops at the first of those and silently truncates the file
    # to a fragment that then fails syntax for the wrong reason. Kept deliberately
    # narrow -- multi-block prose outputs still take the last ```lean4 block -- so this
    # only ever fires where the alternative was a guaranteed truncation.
    stripped = llmOut.strip()
    if (
        stripped.startswith("```lean4")
        and stripped.endswith("```")
        and len(re.findall(r'```lean4', stripped)) == 1
    ):
        body = stripped[len("```lean4"):-3]
        # A model that doubles its closing fence would otherwise leave ``` in the Lean.
        while True:
            trimmed = re.sub(r'\s*```\s*$', '\n', body)
            if trimmed == body:
                break
            body = trimmed
        return body.lstrip("\n")
    llmOut_leanMatches = re.findall(r'```lean4\s*(.*?)```', llmOut, flags=re.DOTALL)
    if llmOut_leanMatches:
        return llmOut_leanMatches[-1]
    return "[PARSE ERROR: No Lean4 block in LLM output]"


def llm_output_keys(obj: dict) -> list[tuple[str, int]]:
    llmOut_keys = [
        (k, int(re.search(r"\d+$", k).group()))
        for k in obj.keys()
        if re.match(r"^LLM_Output#\d+$", k)
    ]
    return sorted(llmOut_keys, key=lambda x: x[1])


def build_semantic_prompt(generated_lean_file, gold_source, gold_lang):
    if gold_lang == "mizar":
        gold_block = (
            f"<gold_source language=\"mizar\">\n{gold_source}\n</gold_source>"
        )
        gold_description = (
            "The gold source above is a Mizar article excerpt (from `begin` onward). "
            "It may contain local definitions, one or more theorem statements, and "
            "Mizar proofs. Ignore Mizar proof bodies entirely — they are written in "
            "Mizar's procedural style and are irrelevant to semantic comparison. "
            "Compare only the theorem statement(s) (i.e. the propositions being asserted) "
            "in the Mizar source against the theorem statement(s) in the candidate Lean file. "
            "If the Mizar excerpt contains several theorems, the candidate Lean file is "
            "expected to formalize the same collective mathematical claims (typically as "
            "several Lean theorems or one combined statement). "
            "Pay careful attention to: type universes, carrier sets, algebraic structures, "
            "quantifier scoping, and side conditions (e.g. non-emptiness, finiteness)."
        )
    elif gold_lang == "natural_language":
        gold_block = (
            f"<gold_source language=\"natural_language\">\n{gold_source}\n</gold_source>"
        )
        gold_description = (
            "The gold source above is a natural-language (informal) mathematical theorem "
            "statement and proof. The informal proof establishes what the theorem actually "
            "claims and may clarify notation, definitions, or conventions used in the statement. "
            "Use BOTH the informal statement and the informal proof to understand the precise "
            "mathematical content being asserted. Then judge whether the candidate Lean "
            "theorem statement(s) faithfully formalize that same mathematical claim. "
            "Acceptable differences: naming of variables/hypotheses, choice of Lean type-class "
            "vs explicit carrier, and equivalent reformulations (e.g. contrapositive). "
            "Unacceptable differences: missing hypotheses, altered conclusions, wrong "
            "quantifier structure, missing cases, or different mathematical content."
        )
    else:
        gold_block = (
            "<gold_source language=\"lean4\">\n"
            "```lean4\n"
            f"{gold_source}\n"
            "```\n"
            "</gold_source>"
        )
        gold_description = (
            "The gold source above is a Lean 4 file or theorem block. Compare the "
            "theorem statement(s) in the candidate Lean file against the theorem "
            "statement(s) in the gold Lean source. Ignore gold proof bodies (whether "
            "`sorry`, tactic proofs, or term-mode proofs) — only the statement signature "
            "matters for semantic equivalence."
        )

    return f"""You are an expert in formal mathematics, Lean 4 theorem proving (version v4.23.0), and the Mizar proof system.

You are given a candidate Lean 4 file produced by an automated formalizer and a gold-standard source. Each side may contain multiple theorems, definitions, and proofs.

<candidate_lean_file>
```lean4
{generated_lean_file}
```
</candidate_lean_file>

{gold_block}

{gold_description}

Your tasks are:

A. Semantic equivalence of theorem statements (ignore proof correctness):
   - Determine whether the candidate Lean theorem statement(s) express the same mathematical claims as the gold source, modulo:
     * Notational differences (e.g. `ℕ` vs `Nat`, `→` vs `fun`, operator notation vs function application).
     * Harmless quantifier reordering that does not change the logical content.
     * Renaming of bound variables or hypothesis labels.
     * Equivalent reformulations (e.g. `¬P → Q` vs `¬Q → P`, set-builder vs predicate form).
   - Be rigorous. Minor-seeming differences can be semantically significant:
     * Sign conventions (e.g. `n - 1` in `ℕ` truncates vs `n - 1` in `ℤ`).
     * Missing or extra hypotheses (e.g. `0 < n` omitted).
     * Weaker/stronger conclusions (e.g. `≤` vs `<`, `∃` vs `∃!`).
     * Different algebraic structures (e.g. ring vs field, group vs monoid).
   - Do NOT compare proof correctness or proof strategy.
   - If the gold side has multiple theorems, the candidate should cover the same mathematical content (no missing or extraneous claims).
   - If theorem statements are NOT semantically equivalent, the score MUST be -1 regardless of proofs.

B. Placeholder-proof check (candidate Lean only):
   - After establishing theorem-statement equivalence, inspect each candidate Lean proof body.
   - A proof is a PLACEHOLDER if and only if it is one of: `sorry`, `admit`, `trivial`, an empty `by` block, `by sorry`, or `by admit`.
   - A proof is NOT a placeholder if it uses any genuine tactic (e.g. `by rfl`, `by decide`, `by norm_num`, `by simp`, `by omega`, `by linarith`, `by ring`, `by exact ...`, or any multi-tactic block) — even if the proof is a single line.
   - Do not judge whether a non-placeholder proof is correct or complete; only flag explicit placeholders.

C. Provide your reasoning inside justification tags:

   <justification>
   1. Identify the theorem statement(s) on each side and their mathematical content.
   2. Compare them point-by-point (hypotheses, conclusion, quantifiers, types).
   3. State whether they are semantically equivalent and why/why not.
   4. If equivalent, list each candidate proof and whether it is a placeholder.
   </justification>

D. Scoring — output exactly one of 1, 0.5, or -1 inside score tags:
   - 1: theorem statement(s) semantically equivalent AND no placeholder proofs.
   - 0.5: theorem statement(s) semantically equivalent BUT at least one proof is a placeholder.
   - -1: theorem statement(s) NOT semantically equivalent (regardless of proofs).

   <score>
   your numeric score (1, 0.5, or -1)
   </score>""".strip()


def build_nl_nl_prompt(generated_lean_file, nl_spec):
    """
    NL-NL check: the judge informalizes ONLY the candidate Lean theorem to
    natural language, then decides whether that informalization asserts the same
    mathematical claim as the GIVEN natural-language specification (the original
    informal theorem/proof the formalizer was asked to formalize).

    Deliberately NO formal gold (Mizar/Lean) is shown here: the judge must read
    what the candidate Lean *actually says* on its own terms and check it against
    the request, without being anchored/biased by the formal gold's phrasing.
    (FL-FL is the check that compares against the formal Mizar gold.)

    Single call so the informalization and the comparison happen together.
    """
    return f"""You are an expert in formal mathematics, Lean 4 theorem proving (version v4.23.0), and informal mathematical reasoning.

An automated formalizer was given the natural-language theorem/proof specification below and asked to formalize it in Lean 4. You are given that original specification and the candidate Lean 4 file it produced. Each may contain multiple theorems, definitions, and proofs.

<nl_specification>
{nl_spec}
</nl_specification>

The specification above is the ORIGINAL natural-language (informal) request: an informal theorem statement and possibly its informal proof. Use its statement as the reference claim; the informal proof, if present, only clarifies the intended meaning of the statement.

<candidate_lean_file>
```lean4
{generated_lean_file}
```
</candidate_lean_file>

Your tasks, performed strictly in this order:

A. Informalize the candidate Lean (statement only — ignore all proofs):
   - CANDIDATE informal statement: translate the candidate Lean theorem
     statement(s) into a precise, self-contained natural-language statement, in
     plain mathematical English. Do not reference Lean syntax. Read only what the
     Lean actually states — do NOT assume it matches the specification.

B. Compare the candidate informal statement against the specification's statement:
   - Judge whether they assert the SAME mathematical claim.
   - Acceptable differences: wording, variable names, equivalent reformulations
     (e.g. contrapositive), notational choices.
   - Unacceptable differences: missing/extra hypotheses, altered conclusions, wrong
     quantifier structure, missing cases, sign/structure changes, or different
     mathematical content.
   - Base the comparison on the meaning of the two statements, not on surface form.

C. Provide your work inside the following tags:

   <spec_statement>
   the reference claim, restated from the natural-language specification
   </spec_statement>

   <candidate_informal>
   your natural-language rendering of the candidate Lean theorem statement(s)
   </candidate_informal>

   <justification>
   point-by-point comparison (hypotheses, conclusion, quantifiers), then your
   verdict and why.
   </justification>

D. Verdict — output exactly one of yes or no inside equivalence tags:
   - yes: the candidate informal statement asserts the same claim as the specification.
   - no:  it does not.

   <equivalence>
   yes or no
   </equivalence>""".strip()


def claude_oauth_token_available() -> bool:
    """True if CLAUDE_CODE_OAUTH_TOKEN is set (Judge1's fallback when no API key resolves)."""
    return bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))


def _call_judge(prompt, judge, system_prompt=JUDGE_SYSTEM_PROMPT):
    """Dispatch a single judging call to the right backend for `judge`.

    `judge` is a dict: {"label","backend","model",["reasoning_effort"]}.
    backend is "anthropic_api" (claude, official SDK) / "claude_chat" (claude, subscription
    auth) / "openai_api" (OpenAI Responses API). Returns the response text, or an
    "ERROR [...]" string / "" on failure.
    """
    if judge["backend"] == "openai_api":
        from openai_api_utils import query_openai
        return query_openai(
            prompt,
            judge["model"],
            system_prompt,
            n_samples=1,
            reasoning_effort=judge.get("reasoning_effort", "medium"),
        )[0]
    if judge["backend"] == "claude_chat":
        from claude_sdk_utils import build_claude_chat_options, query_claude
        options = build_claude_chat_options(judge["model"], system_prompt)
        return query_claude(prompt, options, n_samples=1)[0]
    from anthropic_api_utils import query_anthropic
    return query_anthropic(prompt, judge["model"], system_prompt, n_samples=1)[0]


def judge_fl_fl(generated_lean_file, gold_source, gold_lang, judge):
    """
    FL-FL check: ask the judge whether the candidate Lean theorem statement(s)
    are semantically equivalent to the gold formal source at the statement level,
    and whether Lean proofs are placeholders.

    Returns (score, justification) where score is 1 / 0.5 / -1, or 0 if the
    judge call failed / produced no parseable score.
    """
    prompt = build_semantic_prompt(generated_lean_file, gold_source, gold_lang)

    print("\n", "-" * 25, f"FL-FL PROMPT [{judge['label']}]", "-" * 25)
    print(prompt)
    print("-" * 25, f"FL-FL PROMPT [{judge['label']}]", "-" * 25, "\n")

    score, justification = 0, ""
    for tryNum in range(5):
        try:
            response = _call_judge(prompt, judge)
            if not response:
                justification = (
                    "FL-FL EQUIVALENCE NOT ATTEMPTED: "
                    f"{judge['label']} returned an empty response"
                )
                score = 0
                break
            if response.startswith("ERROR ["):
                # Real API/credential failure (expired token, throttling, 5xx).
                # Abort the whole run so nothing is overwritten with junk; the
                # next run resumes from the rows already written.
                raise JudgeAPIError(
                    f"FL-FL {judge['label']} judge call failed: {response}"
                )

            score_str = extract_text_between_tags(response, "score").strip()
            score = parse_semantic_score(score_str)
            justification = extract_text_between_tags(response, "justification").strip()
            if not justification:
                justification = response.strip()
            print(f"FL-FL RESPONSE [{judge['label']}]:", response)
            print(f"FL-FL SCORE [{judge['label']}]:", score)
        except JudgeAPIError:
            raise
        except BaseException as e:
            print(f"FL-FL attempt {tryNum + 1} failed [{judge['label']}]: {e}")
            continue
        if score in (1.0, 0.5, -1.0):
            break

    return score, justification


def judge_nl_nl(generated_lean_file, nl_spec, judge):
    """
    NL-NL check: ask the judge to informalize the candidate Lean and compare it
    against the given natural-language specification (single call). No formal
    gold is shown, so the judge is not biased by the Mizar/Lean phrasing.

    Returns (verdict, justification) where verdict is "yes" / "no", or "" if the
    judge call failed / produced no parseable verdict.
    """
    prompt = build_nl_nl_prompt(generated_lean_file, nl_spec)

    print("\n", "-" * 25, f"NL-NL PROMPT [{judge['label']}]", "-" * 25)
    print(prompt)
    print("-" * 25, f"NL-NL PROMPT [{judge['label']}]", "-" * 25, "\n")

    verdict, justification = "", ""
    for tryNum in range(5):
        try:
            response = _call_judge(prompt, judge)
            if not response:
                justification = (
                    "NL-NL EQUIVALENCE NOT ATTEMPTED: "
                    f"{judge['label']} returned an empty response"
                )
                verdict = ""
                break
            if response.startswith("ERROR ["):
                raise JudgeAPIError(
                    f"NL-NL {judge['label']} judge call failed: {response}"
                )

            raw = extract_text_between_tags(response, "equivalence").strip().lower()
            verdict = "yes" if raw == "yes" else ("no" if raw == "no" else "")
            spec_stmt = extract_text_between_tags(response, "spec_statement").strip()
            cand_inf = extract_text_between_tags(response, "candidate_informal").strip()
            reasoning = extract_text_between_tags(response, "justification").strip()
            justification = (
                f"<spec_statement>{spec_stmt}</spec_statement>\n"
                f"<candidate_informal>{cand_inf}</candidate_informal>\n"
                f"<justification>{reasoning}</justification>"
            )
            if not (spec_stmt or cand_inf or reasoning):
                justification = response.strip()
            print(f"NL-NL RESPONSE [{judge['label']}]:", response)
            print(f"NL-NL VERDICT [{judge['label']}]:", verdict)
        except JudgeAPIError:
            raise
        except BaseException as e:
            print(f"NL-NL attempt {tryNum + 1} failed [{judge['label']}]: {e}")
            continue
        if verdict in ("yes", "no"):
            break

    return verdict, justification


# --- New per-judge semantic field names -----------------------------------
# For judge index J (1-based) and sample num:
#   LLM_Judge{J}-FL-FL?#{num}          tier: full / partial / no / n/a
#   LLM_Judge{J}-FL-FL-Reasoning#{num} justification text
#   LLM_Judge{J}-NL-NL?#{num}          yes / no / n/a
#   LLM_Judge{J}-NL-NL-Reasoning#{num} justification text
# The FL-FL tier already encodes the 3-level score (full=1, partial=0.5, no=-1)
# plus the placeholder distinction, so no separate numeric -Score field is kept.
_OLD_SEMANTIC_PREFIXES = (
    "LLM_SemanticsScore#",
    "LLM_Semantics?#",
    "LLM_SemanticsError#",
    "LLM_SemanticsJudge?#",
    # earlier dual-judge revision had a separate numeric score; strip it too
    *[f"LLM_Judge{j}-FL-FL-Score#" for j in (1, 2, 3, 4)],
)


def judge_field_names(j, num):
    return {
        "fl_tier": f"LLM_Judge{j}-FL-FL?#{num}",
        "fl_reason": f"LLM_Judge{j}-FL-FL-Reasoning#{num}",
        "nl_verdict": f"LLM_Judge{j}-NL-NL?#{num}",
        "nl_reason": f"LLM_Judge{j}-NL-NL-Reasoning#{num}",
    }


def strip_semantic_fields(obj, num, num_judges):
    """Remove any pre-existing semantic fields for this sample (old + new)."""
    for prefix in _OLD_SEMANTIC_PREFIXES:
        obj.pop(f"{prefix}{num}", None)
    for j in range(1, num_judges + 1):
        for key in judge_field_names(j, num).values():
            obj.pop(key, None)


def set_semantic_fields_for_syntax_fail(obj, num, num_judges):
    strip_semantic_fields(obj, num, num_judges)
    for j in range(1, num_judges + 1):
        f = judge_field_names(j, num)
        obj[f["fl_tier"]] = "no"
        obj[f["fl_reason"]] = "N/A (syntax check failed)"
        obj[f["nl_verdict"]] = "no"
        obj[f["nl_reason"]] = "N/A (syntax check failed)"


def set_semantic_fields_no_gold(obj, num, num_judges):
    strip_semantic_fields(obj, num, num_judges)
    no_gold = (
        "n/a (no gold formal_statement, no Mizar source, and no informal statement available)"
    )
    for j in range(1, num_judges + 1):
        f = judge_field_names(j, num)
        obj[f["fl_tier"]] = "n/a"
        obj[f["fl_reason"]] = no_gold
        obj[f["nl_verdict"]] = "n/a"
        obj[f["nl_reason"]] = no_gold


class JudgeAPIError(Exception):
    """Raised when a judge call fails because of an API/credential error.

    The judge utils (anthropic_api_utils / openai_api_utils) never raise — they convert
    failures (expired token, throttling, 5xx, stream resets) into a response
    string starting with "ERROR [". The semantic loop wraps the judge call and
    raises this so step2c terminates immediately, leaving every already-written
    row intact for the next (resumed) run.
    """


def _judgement_value_failed(value) -> bool:
    """True if a stored judge field still carries a failure/not-attempted marker.

    Used to decide whether a previously-written semantic field needs to be
    redone on resume. Matches both the live API-error string and the
    "...NOT ATTEMPTED..." placeholder the judges write when a call fails.
    """
    if not isinstance(value, str):
        return False
    v = value
    return ("judge call failed" in v) or ("NOT ATTEMPTED" in v) or ("ERROR [" in v)


def judge_done_for_sample(obj, j, num) -> bool:
    """True iff judge j already has a COMPLETE, non-failed verdict for sample num.

    A sample is resumable at (judge, sample) granularity: a judge is "done" only
    if all four of its fields exist for this sample and none of them carry a
    failure marker. Anything else (missing field, or an "ERROR ["/"NOT
    ATTEMPTED" reason from a prior aborted run) means redo this judge.
    """
    f = judge_field_names(j, num)
    for key in f.values():
        if key not in obj:
            return False
    if _judgement_value_failed(obj.get(f["fl_reason"])):
        return False
    if _judgement_value_failed(obj.get(f["nl_reason"])):
        return False
    if str(obj.get(f["fl_tier"], "")).strip() == "":
        return False
    if str(obj.get(f["nl_verdict"], "")).strip() == "":
        return False
    return True


def load_resume_rows(output_jsonl_file):
    """Read an existing semantic-output file (the resume checkpoint).

    Returns (rows, complete_count): the list of already-written row dicts (in
    order) and the count of leading rows. The semantic loop re-emits these
    verbatim and only computes judges that are missing/failed, so partial work
    from a previous (aborted) run is preserved exactly.
    """
    rows = []
    if not os.path.isfile(output_jsonl_file):
        return rows
    with open(output_jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A truncated final line (killed mid-write) — stop here; that
                # row will simply be recomputed from the syntax baseline.
                break
    return rows


def run_syntax_eval(
    input_jsonl_file,
    startingRowNum,
    endingRowNum,
    offset,
    runDir,
    projectDir,
    srcDir,
    evalDir,
    write_basic_lean,
    check_repl,
):
    leanFile_indx = ((startingRowNum - 1) // (endingRowNum - startingRowNum + 1)) * 1000 + offset
    leanFile_indx_padded = f"{leanFile_indx:06d}"
    output_jsonl_file = get_outputFileName(input_jsonl_file, leanFile_indx_padded, evalDir)
    lean_file_path = srcDir / f"Basic_{leanFile_indx_padded}.lean"
    print(lean_file_path)
    assert os.path.exists(lean_file_path)

    listOfDictToWrite = []
    with open(input_jsonl_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            print("=" * 40, f"row{idx}", "=" * 40)
            if idx < startingRowNum:
                continue
            if idx > endingRowNum:
                break
            line = line.strip()
            obj = json.loads(line)
            if obj.get("INFERENCE_DONE") == "no":
                print("Skipping row, as llm inference was not done on this instance!!!")
                listOfDictToWrite.append(obj)
                saveJsonl(listOfDictToWrite, output_jsonl_file)
                continue

            for key, num in llm_output_keys(obj):
                llmOut = obj.get(key)
                print("llmOut", llmOut)
                if llmOut is None:
                    print(f"Skipping k, as {key} is null")
                    obj[f"LLM_Syntax?#{num}"] = "no"
                    obj[f"LLM_SyntaxError#{num}"] = "null LLM output"
                    continue
                llmOut_lean = extract_lean_from_llm_output(llmOut)
                if len(llmOut_lean.strip()) == 0:
                    print(f"Skipping k, as {key} empty!!!")
                    obj[f"LLM_Syntax?#{num}"] = "no"
                    obj[f"LLM_SyntaxError#{num}"] = "empty LLM output"
                    continue
                print("llmOut_lean", llmOut_lean)
                print("-" * 20)
                print(f"Key={key}")
                print(f"Value={llmOut_lean}")
                write_basic_lean("", llmOut_lean, lean_file_path)
                ok_repl, out_repl = check_repl(lean_file_path, projectDir)

                obj[f"LLM_Syntax?#{num}"] = "yes" if ok_repl else "no"
                print(f"Syntax? --> {obj[f'LLM_Syntax?#{num}']}")
                print(f"REPL out --> {out_repl}")
                obj[f"LLM_SyntaxError#{num}"] = out_repl if (not ok_repl) else ""
                print("-" * 20)

            listOfDictToWrite.append(obj)
            saveJsonl(listOfDictToWrite, output_jsonl_file)


def judge_one_sample(obj, key, num, judge, j, gold_source, gold_lang, nl_spec):
    """Run one judge's FL-FL + NL-NL checks for one sample, writing into obj.

    Raises JudgeAPIError (out of judge_fl_fl / judge_nl_nl) if the underlying
    API call fails, so the caller can checkpoint and abort. Any fields written
    before the raise stay on obj; on resume judge_done_for_sample sees this
    judge as incomplete and redoes it.
    """
    f = judge_field_names(j, num)

    # FL-FL: formal Mizar/Lean gold vs candidate Lean (3-level + placeholder)
    if gold_source:
        llmOut_lean = extract_lean_from_llm_output(obj.get(key))
        fl_score, fl_just = judge_fl_fl(llmOut_lean, gold_source, gold_lang, judge)
        obj[f["fl_tier"]] = semantic_score_to_tier(fl_score)
        obj[f["fl_reason"]] = (
            f"<judge>{judge['label']}</judge>\n"
            f"<gold_lang>{gold_lang}</gold_lang>\n"
            f"<score>{fl_score}</score>\n"
            f"<justification>{fl_just}</justification>"
        )
    else:
        fl_score = None
        obj[f["fl_tier"]] = "n/a"
        obj[f["fl_reason"]] = "n/a (no formal gold source available)"

    # NL-NL: candidate Lean (informalized) vs the NL specification
    if nl_spec:
        llmOut_lean = extract_lean_from_llm_output(obj.get(key))
        nl_verdict, nl_just = judge_nl_nl(llmOut_lean, nl_spec, judge)
        obj[f["nl_verdict"]] = nl_verdict if nl_verdict else "n/a"
        obj[f["nl_reason"]] = f"<judge>{judge['label']}</judge>\n{nl_just}"
    else:
        obj[f["nl_verdict"]] = "n/a"
        obj[f["nl_reason"]] = "n/a (no natural-language specification available)"

    print(f"Judge{j} ({judge['label']}) FL-FL? --> {obj[f['fl_tier']]} (score {fl_score})")
    print(f"Judge{j} ({judge['label']}) NL-NL? --> {obj[f['nl_verdict']]}")


def resolve_gold_and_spec(obj, dataset_dir):
    """Return (gold_source, gold_lang, nl_spec) for a row (judge inputs)."""
    gold_FL_stmt = str(obj.get("formal_statement", "")).strip()
    if gold_FL_stmt:
        gold_source, gold_lang = gold_FL_stmt, "lean4"
    elif str(obj.get("source_name", "")).strip() == "JiatuBook":
        inf_stmt = str(obj.get("informal_statement", "")).strip()
        inf_proof = str(obj.get("informal_proof", "")).strip()
        if inf_stmt:
            gold_source = f"<informal_statement>\n{inf_stmt}\n</informal_statement>"
            if inf_proof:
                gold_source += f"\n\n<informal_proof>\n{inf_proof}\n</informal_proof>"
            gold_lang = "natural_language"
        else:
            gold_source, gold_lang = "", ""
    else:
        rsp = str(obj.get("raw_source_path", "")).strip()
        gold_source = load_mizar_source(rsp, dataset_dir)
        gold_lang = "mizar" if gold_source else ""

    # NL-NL spec: the ORIGINAL natural-language request the formalizer was given.
    nl_spec = nl_specification(obj)
    return gold_source, gold_lang, nl_spec


def run_semantic_eval(
    input_jsonl_file,
    startingRowNum,
    endingRowNum,
    offset,
    evalDir,
    dataset_dir,
    judges,
):
    # Output is a SEPARATE file (<stem>_semanticEval.jsonl) from the syntax
    # baseline input, and doubles as the resume checkpoint.
    output_jsonl_file = get_semanticOutputFileName(input_jsonl_file, evalDir)
    if not os.path.isfile(input_jsonl_file):
        raise FileNotFoundError(
            f"Semantic eval input not found: {input_jsonl_file}. "
            "Run step2a (syntax) and step2b (concat) first."
        )

    with open(input_jsonl_file, "r", encoding="utf-8") as f:
        all_lines = f.readlines()

    # Resume: rows already written to the semantic output (in order). Each is a
    # full row carrying syntax fields + whatever semantic fields a prior run
    # completed. We re-seed from these so finished judges are never re-billed.
    resume_rows = load_resume_rows(output_jsonl_file)
    if resume_rows:
        print(f"[resume] {len(resume_rows)} row(s) already in {output_jsonl_file}; "
              "completed judges will be skipped.")

    num_judges = len(judges)
    listOfDictToWrite = []
    aborted = False
    for idx, line in enumerate(all_lines, start=1):
        print("=" * 40, f"row{idx}", "=" * 40)
        if idx < startingRowNum:
            continue
        if idx > endingRowNum:
            break
        line = line.strip()
        baseline_obj = json.loads(line)

        # Seed from the resume checkpoint when this row was already (partly)
        # written; positions line up 1:1 since we write rows in input order.
        obj = baseline_obj
        ridx = idx - startingRowNum
        if 0 <= ridx < len(resume_rows):
            cand = resume_rows[ridx]
            if cand.get("uuid") == baseline_obj.get("uuid"):
                obj = cand  # carries completed judge fields
            else:
                print(f"[resume] uuid mismatch at row {idx}; recomputing from baseline")

        if obj.get("INFERENCE_DONE") == "no":
            print("Skipping row, as llm inference was not done on this instance!!!")
            listOfDictToWrite.append(obj)
            saveJsonl(listOfDictToWrite, output_jsonl_file)
            continue

        try:
            for key, num in llm_output_keys(obj):
                syntax_ok = str(obj.get(f"LLM_Syntax?#{num}", "")).lower() == "yes"
                if not syntax_ok:
                    set_semantic_fields_for_syntax_fail(obj, num, num_judges)
                    print(f"Semantics skipped for {key}: syntax not ok")
                    continue

                llmOut = obj.get(key)
                llmOut_lean = extract_lean_from_llm_output(llmOut)
                if llmOut is None or len(llmOut_lean.strip()) == 0:
                    print(f"Skipping k, as {key} empty or null!!!")
                    continue

                gold_source, gold_lang, nl_spec = resolve_gold_and_spec(obj, dataset_dir)

                if not gold_source and not nl_spec:
                    set_semantic_fields_no_gold(obj, num, num_judges)
                    continue

                for j, judge in enumerate(judges, start=1):
                    if judge_done_for_sample(obj, j, num):
                        print(f"[resume] Judge{j} ({judge['label']}) already "
                              f"done for {key}; skipping")
                        continue
                    judge_one_sample(
                        obj, key, num, judge, j, gold_source, gold_lang, nl_spec
                    )
                print("-" * 20)
        except JudgeAPIError as e:
            # Credential/API failure (e.g. an expired token). Persist this
            # row with whatever judges finished, then stop cleanly so the next
            # run resumes here. Everything before this row is already on disk.
            print(f"\n[ABORT] {e}")
            print("[ABORT] Saving completed work and terminating; re-run to resume.")
            listOfDictToWrite.append(obj)
            saveJsonl(listOfDictToWrite, output_jsonl_file)
            aborted = True
            break

        listOfDictToWrite.append(obj)
        saveJsonl(listOfDictToWrite, output_jsonl_file)

    if aborted:
        raise SystemExit(3)


if __name__ == "__main__":
    args = parse_args()
    print("startRow, endRow, offset:", args.startRow, args.endRow, args.offset)
    print(f"eval_mode={args.eval_mode}")

    if args.eval_mode == "syntax":
        ensure_lean_project, write_basic_lean, check_repl = _load_checkLEAN()
        run_dir, project_dir, src_dir = ensure_lean_project()
        print(f"[lean] run_dir={run_dir}")
        print(f"[lean] project_dir={project_dir}")
        run_syntax_eval(
            args.input_jsonl,
            args.startRow,
            args.endRow,
            args.offset,
            run_dir,
            project_dir,
            src_dir,
            args.eval_dir,
            write_basic_lean,
            check_repl,
        )
    else:
        # Judge1 prefers the Anthropic API (official SDK); if no API credential resolves,
        # fall back to the Claude subscription judge when CLAUDE_CODE_OAUTH_TOKEN is set
        # (the same auth step1's claude_chat backend uses). Judge2 is the OpenAI API.
        from anthropic_api_utils import anthropic_credentials_available
        if anthropic_credentials_available():
            judge1 = {
                "label": "Judge1-claude",
                "backend": "anthropic_api",
                "model": args.judge_model,
            }
        elif claude_oauth_token_available():
            from claude_sdk_utils import ensure_claude_backend_ready
            ensure_claude_backend_ready()
            print(
                "[judge1] No Anthropic API credential found; falling back to the "
                f"Claude subscription judge (model={args.judge_claude_model})."
            )
            judge1 = {
                "label": "Judge1-claude",
                "backend": "claude_chat",
                "model": args.judge_claude_model,
            }
        else:
            sys.exit(
                "ERROR: Judge1 needs either ANTHROPIC_API_KEY (or an `ant auth login` "
                "profile) or CLAUDE_CODE_OAUTH_TOKEN set in the environment; neither "
                "was found."
            )

        judges = [judge1]
        # An empty --judge2_model runs Judge1 alone. metrics.py derives the judge count
        # from the fields actually present (detect_num_judges), and both of its scorers
        # degrade to the single judge, so a Judge1-only pass needs no step3 change --
        # it just is not directly comparable to the dual-judged baselines.
        if args.judge2_model:
            if not os.environ.get("OPENAI_API_KEY"):
                sys.exit("ERROR: Judge2 needs OPENAI_API_KEY in the environment "
                         "(or pass an empty --judge2_model to run Judge1 alone).")
            judges.append({
                "label": "Judge2-gpt",
                "backend": "openai_api",
                "model": args.judge2_model,
                "reasoning_effort": args.judge2_reasoning_effort,
            })
        else:
            print("[judge2] --judge2_model empty; running Judge1 only.")
        print("Semantic judges:")
        for j, judge in enumerate(judges, start=1):
            print(
                f"  Judge{j} [{judge['label']}] backend={judge['backend']} "
                f"model={judge['model']}"
                + (f" reasoning_effort={judge['reasoning_effort']}"
                   if 'reasoning_effort' in judge else "")
            )
        run_semantic_eval(
            args.input_jsonl,
            args.startRow,
            args.endRow,
            args.offset,
            args.eval_dir,
            args.dataset_dir,
            judges,
        )
