"""Informalize Mizar (.miz) files via OpenRouter (OpenAI-compatible API).

Companion to ``generateInformalization_mizar.py`` (Claude Agent SDK + subscription
OAuth) and ``locobench/train/informalization/generateInformalization.py``
(Lean 4 via OpenRouter). Same discovery, prompt, output layout, and resumption
as the Claude SDK script; only the LLM backend differs.

Scope: every .miz file classified in val/train ``*_unlabelled.jsonl`` with
``source_name == "mizar"``. Output: sibling ``.txt`` per ``.miz``.

Processing order: all pending files from ``val_*_unlabelled.jsonl`` first, then
pending files from ``train_*_unlabelled.jsonl``. ``--limit`` applies across
both phases (validation consumes the quota first).

Setup
-----

    export OPENROUTER_API_KEY=sk-or-...
    pip install openai

Run
---

    python locobench/val/informalization/generateInformalization_mizar_openrouter.py

Useful flags::

    --dry-run
    --limit 20
    --concurrency 4
    --model openai/gpt-oss-120b

"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

from openai import APIStatusError, AuthenticationError, OpenAI

VAL_LIB_ROOT = Path(__file__).resolve().parents[3] / "data" / "locobench" / "val"
TRAIN_LIB_ROOT = Path(__file__).resolve().parents[3] / "data" / "locobench" / "train"

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_CONCURRENCY = 4
NUM_LLM_RETRIES = 5
# Upper bound on completion tokens per request (actual value is reduced to fit context).
DEFAULT_MAX_TOKENS = 16384
DEFAULT_CONTEXT_LIMIT = 131072
MIN_COMPLETION_TOKENS = 4096
CHARS_PER_TOKEN_ESTIMATE = 4
CONTEXT_SAFETY_MARGIN = 2048

VAL_UNL_FILES = [
    VAL_LIB_ROOT / "val_algebraic_structures_unlabelled.jsonl",
    VAL_LIB_ROOT / "val_foundations_logic_unlabelled.jsonl",
    VAL_LIB_ROOT / "val_number_theory_unlabelled.jsonl",
]
TRAIN_UNL_FILES = [
    TRAIN_LIB_ROOT / "train_algebraic_structures_unlabelled_part1.jsonl",
    TRAIN_LIB_ROOT / "train_algebraic_structures_unlabelled_part2.jsonl",
    TRAIN_LIB_ROOT / "train_foundations_logic_unlabelled.jsonl",
    TRAIN_LIB_ROOT / "train_number_theory_unlabelled.jsonl",
]

PROMPT_TEMPLATE = r"""You are an expert in formal mathematics, the Mizar proof system, and mathematical exposition.

Your task is to translate a Mizar source file into precise, **self-contained** natural-language mathematics.

The input Mizar source is wrapped inside:
<mizar_article>
...
</mizar_article>

### Mizar file structure (what to read, what to ignore)

A Mizar source file is laid out as follows:

1. **Header comments** — lines starting with `::`. These contain the article title, authors, license. **Ignore the license/copyright entirely.** The title can be used for context but **must not appear** in the output.

2. **`environ` block** — lists of `vocabularies`, `notations`, `constructors`, `registrations`, `requirements`, `definitions`, `equalities`, `expansions`, `theorems`, `schemes`. This is purely the *import / library* section. **Completely ignore it.** Do not describe, list, or refer to any of those names anywhere in your output.

3. **`begin` section** — the actual mathematics. It typically contains:
   * `reserve x, y for SomeType;` — type reservations (free declarations that fix the types of identifiers used later).
   * `definition ... end;` — local definitions of functors, predicates, modes, attributes, structures.
   * `theorem [LABEL:] STATEMENT proof ... end;` — one or more theorems with proofs. The keyword `proof` separates the statement from the proof; the proof ends at the matching `end;`.
   * Proof-structuring constructs: `now ... end;`, `consider ... such that ...`, `let`, `assume`, `take`, `hence`, `thesis`, labels like `A1:`, `:LblName:`. These are **proof-engine syntax**, not mathematics.

### What to include vs. exclude in the natural-language output

* **Exclude** the entire `environ` block and the header beyond what you need to understand the math.
* **Exclude** any local `definition`, `reserve`, or auxiliary lemma that is **not actually used** by any of the theorems/proofs you are informalizing. Do not waste prose on unused machinery.
* **Include** any local `definition`, `reserve`, or notational convention that **is used** by the theorem statement(s) or their proof(s). When you include one, **state its meaning in plain mathematical English** inside the natural-language theorem (or, when more natural, at the start of the proof). The reader of the natural-language output must NOT need to consult the Mizar file: treat the output as a fully self-contained mathematical excerpt.
* **Multiple theorems in one file:** if the `begin` section contains more than one `theorem ... proof ... end;` block, treat them collectively as the content to informalize. Merge them into **one coherent natural-language theorem statement** — as a conjunction, an enumerated list of claims, or a single result with several parts, whichever reads most naturally. Produce **one matching natural-language proof** that establishes all the claims in the same order they appear in the source.
* **Do not invent** mathematical facts that are not present in the Mizar source. Faithfulness first, elegance second.

### Output format

First a short structured plan (plain prose):

<proof_plan>
- One or two sentences summarising what is proved.
- The main proof strategy and any case analysis.
- Which local definitions / reservations need to be carried over into the natural-language output, and how each will be phrased.
</proof_plan>

Then the theorem — English mathematical prose, with LaTeX-style math `\( ... \)` inline and `\[ ... \]` for display. Do NOT use Markdown `$...$` delimiters and do NOT emit `\begin{document}` or any full LaTeX preamble:

<natural_language_theorem>
...
</natural_language_theorem>

Then the proof, same conventions (English + LaTeX math):

<natural_language_proof>
...
</natural_language_proof>

Do not wrap any of these sections in markdown code fences.

### Style and faithfulness constraints

* Write like a textbook author: rigorous, complete, but readable. Use standard mathematical phrasing.
* **Never** reference Mizar identifiers, MML article filenames (e.g. `MATRIX_3`, `XBOOLE_0`, `NUMBERS`, `XREAL_1`), Mizar label tags (`A1:`, `Th20`, `Lm5`), Mizar scheme names, or Mizar keywords (`thesis`, `consider`, `hence`, `assume`, `take`, `now ... end`, `by`, `from`, `reconsider`, `let ... be`, `func`, `mode`, `attr`, `pred`, `cluster`, `synonym`, `antonym`, `registration`, `theorem`, `definition`, `proof`, `end`) anywhere in the natural-language output. The output must read as pure mathematics, with no trace of the formal system or its file names.
* When the formal proof invokes an external lemma (e.g. `by MATRIX_3:2`, `by FUNCT_1:def 5`), describe **what the lemma says** in plain English (e.g. "by the associativity of matrix addition" or "using the standard identity for the additive inverse"). Never quote the lemma name, theorem number, or article reference.
* Preserve the proof order and the logical structure of the Mizar proof. Make every intermediate step explicit.
* If a `reserve` declaration (e.g. `reserve K for Ring; reserve M1, M2 for Matrix of K;`) introduces type conventions used by the theorem, state those conventions inline in natural language ("Let \( K \) be a ring and \( M_1, M_2 \) matrices over \( K \) ..."), instead of assuming the reader knows them.
* If a local `definition` block introduces a new operation/predicate that is used in the theorem (e.g. `func M1-M2 -> Matrix of K equals M1+(-M2);`), state the definition explicitly inside the natural-language theorem ("Define matrix subtraction by \( M_1 - M_2 := M_1 + (-M_2) \) ...") and then state the theorem.
* If a `definition` block is followed by a `theorem` that depends on it, integrate the definition into the natural-language theorem statement rather than presenting them as two unrelated items.
* The natural-language statement and proof together must be **self-contained**: a competent mathematician reading them, with no access to the Mizar source, should be able to (i) understand the statement unambiguously and (ii) reconstruct a correct mathematical proof.

### Actual input

<mizar_article>
{mizar_source}
</mizar_article>
"""

_MIZAR_SOURCE_PLACEHOLDER = "{mizar_source}"


def build_prompt(mizar_source: str) -> str:
    """Insert Mizar source without str.format (prompt mentions \\begin{document})."""
    if _MIZAR_SOURCE_PLACEHOLDER not in PROMPT_TEMPLATE:
        raise RuntimeError(
            f"PROMPT_TEMPLATE missing {_MIZAR_SOURCE_PLACEHOLDER!r} placeholder"
        )
    return PROMPT_TEMPLATE.replace(_MIZAR_SOURCE_PLACEHOLDER, mizar_source)


def informalization_txt_path(miz_path: Path) -> Path:
    return miz_path.with_suffix(".txt")


def has_informalization(miz_path: Path) -> bool:
    return informalization_txt_path(miz_path).is_file()


def extract_between_tags(text: str, tag: str) -> str:
    if not text:
        return ""
    pattern = re.compile(
        rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", re.DOTALL
    )
    m = pattern.search(text)
    return m.group(1).strip() if m else ""


def _load_openrouter_api_key() -> str:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        sys.exit(
            "OPENROUTER_API_KEY is not set.\n"
            "Create a key at https://openrouter.ai/keys then run:\n"
            "  export OPENROUTER_API_KEY='sk-or-v1-...'"
        )
    if not api_key.startswith("sk-or-"):
        print(
            "[auth] warning: key does not start with 'sk-or-' — "
            "use an OpenRouter key, not Anthropic/OpenAI",
            file=sys.stderr,
        )
    print(f"[auth] OPENROUTER_API_KEY is set (length={len(api_key)})")
    return api_key


def assert_openrouter_auth() -> OpenAI:
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=_load_openrouter_api_key(),
    )


def verify_openrouter_auth(client: OpenAI, model: str) -> None:
    """One cheap completion so bad keys fail before a large batch."""
    print(f"[auth] verifying credentials (model={model}) ...")
    try:
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=16,
        )
    except AuthenticationError as e:
        sys.exit(
            "OpenRouter authentication failed (401 — often shown as 'User not found').\n"
            f"  API response: {e}\n\n"
            "Your OPENROUTER_API_KEY is wrong, expired, or not an OpenRouter key.\n"
            "  1. Open https://openrouter.ai/keys and create/copy a key (sk-or-v1-...)\n"
            "  2. In the same shell you run the script:\n"
            "       export OPENROUTER_API_KEY='sk-or-v1-...'\n"
            "  3. Confirm: python -c \"import os; k=os.getenv('OPENROUTER_API_KEY',''); "
            "print(k[:12], '...', len(k))\"\n"
            "Do not paste keys into source files or commit them."
        )
    except Exception as e:
        sys.exit(f"OpenRouter verification failed: {type(e).__name__}: {e}")
    print("[auth] OpenRouter credentials OK")


def _read_mizar_paths_from_jsonl(p: Path) -> list[str]:
    rel_paths: list[str] = []
    if not p.is_file():
        return rel_paths
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("source_name") != "mizar":
                continue
            rsp = obj.get("raw_source_path", "")
            if rsp:
                rel_paths.append(rsp)
    return rel_paths


def discover_targets(
    val_lib_root: Path,
    jsonl_paths: list[Path],
) -> list[Path]:
    rel_paths: set[str] = set()
    per_file: dict[str, int] = {}
    for jp in jsonl_paths:
        rows = _read_mizar_paths_from_jsonl(jp)
        per_file[str(jp)] = len(rows)
        rel_paths.update(rows)

    print("[discover] mizar rows per source JSONL:")
    for jp, n in per_file.items():
        present = "OK" if Path(jp).is_file() else "MISSING"
        print(f"    {present:8s} {n:6d}  {jp}")

    print(f"[discover] unique relative paths after dedup: {len(rel_paths)}")

    out: list[Path] = []
    missing_on_disk = 0
    for rel in sorted(rel_paths):
        abs_p = (val_lib_root / rel).resolve()
        if not abs_p.is_file():
            missing_on_disk += 1
            continue
        out.append(abs_p)
    if missing_on_disk:
        print(
            f"[discover] {missing_on_disk} relative paths could not be resolved "
            f"to an existing .miz file under {val_lib_root}"
        )
    return out


def collect_pending_for_phase(
    jsonl_paths: list[Path],
    phase_label: str,
) -> tuple[list[Path], int, int]:
    """Discover classified .miz paths for one phase; return pending, skipped, total."""
    print(f"\n[phase] {phase_label}")
    miz_files = discover_targets(VAL_LIB_ROOT, jsonl_paths)
    print(f"[discover] {len(miz_files)} classified .miz files on disk ({phase_label})")

    todo: list[Path] = []
    skipped_existing = 0
    for p in miz_files:
        if has_informalization(p):
            skipped_existing += 1
            continue
        todo.append(p)
    print(
        f"[discover] {skipped_existing} already informalized (.txt present, skip) "
        f"({phase_label})"
    )
    print(f"[discover] {len(todo)} pending ({phase_label})")
    return todo, skipped_existing, len(miz_files)


def estimate_tokens(text: str) -> int:
    """Rough token count for context budgeting (conservative)."""
    return max(1, len(text) // CHARS_PER_TOKEN_ESTIMATE)


def completion_token_budget(
    prompt: str,
    *,
    max_tokens_cap: int,
    context_limit: int,
) -> int | None:
    """Max completion tokens that fit in context_limit, or None if input is too large."""
    input_tokens = estimate_tokens(prompt)
    available = context_limit - input_tokens - CONTEXT_SAFETY_MARGIN
    if available < MIN_COMPLETION_TOKENS:
        return None
    return min(max_tokens_cap, available)


def _is_non_retryable_api_error(exc: BaseException) -> bool:
    if isinstance(exc, AuthenticationError):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code == 400:
        msg = str(exc).lower()
        return "context length" in msg or "maximum context" in msg
    return False


def _extract_completion_text(completion) -> str:
    """Parse chat completion; raise ValueError if the response has no usable text."""
    choices = getattr(completion, "choices", None) or []
    if not choices:
        raise ValueError("OpenRouter returned no choices")

    first = choices[0]
    message = getattr(first, "message", None)
    if message is None:
        raise ValueError("OpenRouter choice has no message")

    content = getattr(message, "content", None)
    if content:
        return str(content).strip()

    refusal = getattr(message, "refusal", None)
    if refusal:
        raise ValueError(f"OpenRouter refusal: {refusal}")

    finish = getattr(first, "finish_reason", None)
    raise ValueError(
        f"OpenRouter returned empty message content (finish_reason={finish!r})"
    )


def _query_openrouter(
    client: OpenAI, prompt: str, model: str, max_tokens: int
) -> str:
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    return _extract_completion_text(completion)


async def informalize_one(
    miz_path: Path,
    mizar_source: str,
    client: OpenAI,
    model: str,
    sem: asyncio.Semaphore,
    max_tokens_cap: int,
    context_limit: int,
) -> dict:
    rel_path = str(miz_path.relative_to(VAL_LIB_ROOT))
    async with sem:
        if has_informalization(miz_path):
            return {
                "rel_path": rel_path,
                "nl_theorem": "",
                "nl_proof": "",
                "ok": True,
                "skipped": True,
                "error": "",
                "attempts": 0,
            }

        try:
            prompt = build_prompt(mizar_source)
        except BaseException as e:
            return {
                "rel_path": rel_path,
                "nl_theorem": "",
                "nl_proof": "",
                "ok": False,
                "skipped": False,
                "error": f"{type(e).__name__}: {e}",
                "attempts": 0,
            }

        max_tokens = completion_token_budget(
            prompt,
            max_tokens_cap=max_tokens_cap,
            context_limit=context_limit,
        )
        if max_tokens is None:
            est_in = estimate_tokens(prompt)
            return {
                "rel_path": rel_path,
                "nl_theorem": "",
                "nl_proof": "",
                "ok": False,
                "skipped": False,
                "error": (
                    f"input too large (~{est_in} tokens est.), exceeds "
                    f"context_limit={context_limit} (need room for "
                    f">={MIN_COMPLETION_TOKENS} completion tokens)"
                ),
                "attempts": 0,
            }

        last_err = ""
        attempts = 0
        for attempt in range(1, NUM_LLM_RETRIES + 1):
            attempts = attempt
            try:
                text = await asyncio.to_thread(
                    _query_openrouter, client, prompt, model, max_tokens
                )
                nl_thm = extract_between_tags(text, "natural_language_theorem")
                nl_prf = extract_between_tags(text, "natural_language_proof")
                if nl_thm and nl_prf:
                    return {
                        "rel_path": rel_path,
                        "nl_theorem": nl_thm,
                        "nl_proof": nl_prf,
                        "ok": True,
                        "skipped": False,
                        "error": "",
                        "attempts": attempt,
                    }
                last_err = (
                    f"missing tags after attempt {attempt} "
                    f"(thm_len={len(nl_thm)}, prf_len={len(nl_prf)})"
                )
            except BaseException as e:
                last_err = f"{type(e).__name__}: {e}"
                if _is_non_retryable_api_error(e):
                    break

        return {
            "rel_path": rel_path,
            "nl_theorem": "",
            "nl_proof": "",
            "ok": False,
            "skipped": False,
            "error": last_err,
            "attempts": attempts,
        }


async def run_batch(
    todo: list[Path],
    client: OpenAI,
    model: str,
    concurrency: int,
    max_tokens_cap: int,
    context_limit: int,
) -> tuple[int, int, int]:
    sem = asyncio.Semaphore(concurrency)
    tasks: list[asyncio.Task[dict]] = []

    for p in todo:
        if has_informalization(p):
            continue
        try:
            source = p.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"!! could not read {p}: {e}")
            continue
        tasks.append(
            asyncio.create_task(
                informalize_one(
                    p,
                    source,
                    client,
                    model,
                    sem,
                    max_tokens_cap,
                    context_limit,
                )
            )
        )

    ok = skipped = err = 0
    for coro in asyncio.as_completed(tasks):
        try:
            result = await coro
        except BaseException as e:
            err += 1
            print(f"!! exception: {e!r}")
            continue

        rel = result["rel_path"]
        if result.get("skipped"):
            skipped += 1
            print(f"   {rel}  SKIP  (.txt already exists)")
            continue

        if not result["ok"]:
            err += 1
            print(
                f"!! {rel}  FAIL  attempts={result['attempts']}  "
                f"err={result['error']}"
            )
            continue

        miz_path = (VAL_LIB_ROOT / rel).resolve()
        if has_informalization(miz_path):
            skipped += 1
            print(f"   {rel}  SKIP  (.txt appeared during run)")
            continue
        out_path = informalization_txt_path(miz_path)

        out_str = (
            f"<informal_theorem>\n{result['nl_theorem']}\n</informal_theorem>\n\n"
            f"<informal_proof>\n{result['nl_proof']}\n</informal_proof>\n"
        )
        out_path.write_text(out_str, encoding="utf-8")
        ok += 1
        print(f"   {rel}  ->  {out_path.name}  (attempts={result['attempts']})")

    return ok, skipped, err


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Informalize classified Mizar files via OpenRouter."
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"max parallel OpenRouter calls (default {DEFAULT_CONCURRENCY})",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenRouter model id (default {DEFAULT_MODEL})",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "if > 0, process at most this many pending files total; "
            "validation unlabelled JSONLs are filled first, then training"
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="list pending files and exit without calling the LLM",
    )
    p.add_argument(
        "--skip-auth-check",
        action="store_true",
        help="skip the startup OpenRouter test request (not recommended)",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=(
            f"max completion tokens per request (default {DEFAULT_MAX_TOKENS}); "
            "automatically reduced when the prompt is large"
        ),
    )
    p.add_argument(
        "--context-limit",
        type=int,
        default=DEFAULT_CONTEXT_LIMIT,
        help=(
            f"model context window in tokens (default {DEFAULT_CONTEXT_LIMIT}); "
            "used to cap --max-tokens for large .miz files"
        ),
    )
    return p.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass

    args = parse_args()
    client = assert_openrouter_auth()
    if not args.dry_run and not args.skip_auth_check:
        verify_openrouter_auth(client, args.model)

    print(f"[main] val_lib_root   = {VAL_LIB_ROOT}")
    print(f"[main] train_lib_root = {TRAIN_LIB_ROOT}")
    print(
        f"[main] model={args.model}  concurrency={args.concurrency}  "
        f"max_tokens={args.max_tokens}  context_limit={args.context_limit}  "
        f"limit={args.limit}  dry_run={args.dry_run}"
    )
    print("[main] phase order: validation unlabelled JSONLs, then training")

    phases: list[tuple[str, list[Path]]] = [
        ("validation (val_*_unlabelled.jsonl)", VAL_UNL_FILES),
        ("training (train_*_unlabelled.jsonl)", TRAIN_UNL_FILES),
    ]

    limit_remaining: int | None = args.limit if args.limit > 0 else None
    any_work = False
    total_ok = total_skipped = total_err = 0

    for phase_label, jsonl_paths in phases:
        todo, _, _ = collect_pending_for_phase(jsonl_paths, phase_label)

        if limit_remaining is not None:
            if limit_remaining <= 0:
                print(f"[discover] --limit exhausted; skipping {phase_label}")
                continue
            if len(todo) > limit_remaining:
                print(
                    f"[discover] --limit: taking {limit_remaining} of {len(todo)} "
                    f"pending ({phase_label})"
                )
                todo = todo[:limit_remaining]

        if not todo:
            continue
        any_work = True

        if args.dry_run:
            print(f"[dry-run] pending files ({phase_label}):")
            for p in todo[:50]:
                print("  ", p.relative_to(VAL_LIB_ROOT))
            more = len(todo) - 50
            if more > 0:
                print(f"   ... (+{more} more)")
            if limit_remaining is not None:
                limit_remaining -= len(todo)
            continue

        ok, skipped, err = asyncio.run(
            run_batch(
                todo,
                client,
                args.model,
                args.concurrency,
                args.max_tokens,
                args.context_limit,
            )
        )
        total_ok += ok
        total_skipped += skipped
        total_err += err
        print(
            f"[phase done] {phase_label}: ok={ok}  skipped={skipped}  err={err}"
        )
        if limit_remaining is not None:
            limit_remaining -= len(todo)

    if not any_work:
        print("[main] nothing to do.")
        return

    if args.dry_run:
        return

    print()
    print(
        f"[done] ok={total_ok}  skipped={total_skipped}  err={total_err}  "
        f"total={total_ok + total_skipped + total_err}"
    )


if __name__ == "__main__":
    main()
