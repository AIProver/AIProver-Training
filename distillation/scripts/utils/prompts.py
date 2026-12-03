"""Prompt construction and teacher output parsing."""

from __future__ import annotations

import re
from pathlib import Path

from loguru import logger

from .constants import (
    TEACHER_USER_PROMPT_FALLBACK_PAIR,
    TEACHER_USER_PROMPT_PREFIX,
    TEACHER_USER_PROMPT_SUFFIX,
)


# ── Output parsing helpers ────────────────────────────────────────────────────

def _extract_tagged_block(text: str, tag: str) -> str:
    if not text:
        return ""
    m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _normalize_token_artifacts(text: str) -> str:
    """Normalize tokenizer artifact glyphs seen in local model output."""
    if not text:
        return ""
    return (
        text.replace("\u010a", "\n")   # Ċ -> newline
            .replace("\u0120", " ")    # Ġ -> space
            .replace("\r\n", "\n")
    )


def _strip_leading_language_token(text: str) -> str:
    """Remove fence language labels (e.g. 'lean4 ') that leak into proof text."""
    if not text:
        return ""
    return re.sub(r"^\s*(?:lean4?|tactics|python|text)\s+", "", text, count=1, flags=re.IGNORECASE)


def _extract_fenced_lean_block(text: str) -> str:
    if not text:
        return ""
    for block in text.split("```"):
        b = block.strip()
        if not b:
            continue
        lower = b.lower()
        if lower.startswith("lean4") or lower.startswith("lean"):
            code = b.split("\n", 1)[1] if "\n" in b else _strip_leading_language_token(b)
            return code.strip()
    return ""


def _extract_first_fenced_block(text: str) -> str:
    if not text:
        return ""
    parts = text.split("```")
    for i, block in enumerate(parts):
        if i % 2 == 1:
            b = block.strip()
            if b:
                if "\n" in b:
                    first, rest = b.split("\n", 1)
                    if first.strip().lower() in {"lean", "lean4", "tactics", "python", "text"}:
                        return rest.strip()
                else:
                    for lang in ("lean4", "lean", "tactics", "python", "text"):
                        if b.strip().lower().startswith(lang + " "):
                            return b[len(lang):].strip()
                return b
    return ""


def _extract_formal_statement_from_text(text: str) -> str:
    if not text:
        return ""
    m = re.search(r"(?m)^\s*(theorem|lemma|example)\s+.+?(?::=\s*by|:=|:)\s*$", text)
    return m.group(0).strip() if m else ""


def parse_teacher_output(full_output: str) -> dict[str, str]:
    """Parse teacher output into structured fields.

    Tries structured tag extraction first (<think>, <formal_proof>);
    falls back to fenced-block heuristics for unstructured output.
    """
    text = _normalize_token_artifacts((full_output or "").strip())
    cot = _extract_tagged_block(text, "think")
    formal_statement = _extract_tagged_block(text, "formal_statement")
    formal_proof_block = _extract_tagged_block(text, "formal_proof")

    if cot or formal_statement or formal_proof_block:
        # Structured path
        parsed_proof = (
            _extract_fenced_lean_block(formal_proof_block)
            or _extract_first_fenced_block(formal_proof_block)
            or formal_proof_block.strip()
        )
        parsed_proof = _strip_leading_language_token(parsed_proof)
    else:
        # Fallback path for unstructured output
        parsed_proof = (
            _extract_fenced_lean_block(text)
            or _extract_first_fenced_block(text)
            or text
        )
        parsed_proof = _strip_leading_language_token(parsed_proof)
        if not formal_statement:
            formal_statement = (
                _extract_formal_statement_from_text(parsed_proof)
                or _extract_formal_statement_from_text(text)
            )
        if not cot:
            pre_code = text.split("```", 1)[0].strip()
            if pre_code and "<formal_statement>" not in pre_code and "<formal_proof>" not in pre_code:
                cot = pre_code

    formal_pair = ""
    if formal_statement or parsed_proof:
        formal_pair = (
            f"<formal_statement>\n{formal_statement}\n</formal_statement>\n\n"
            f"<formal_proof>\n{parsed_proof}\n</formal_proof>"
        )

    return {
        "chain_of_thought": cot,
        "formal_statement": formal_statement,
        "formal_proof": parsed_proof,
        "formal_pair": formal_pair,
    }


# ── Prompt builders ───────────────────────────────────────────────────────────

def build_teacher_prompt(entry: dict, state: str, few_shot_examples: str = "") -> str:
    raw_pair = (entry.get("input_nl-thm-proof-pair") or "").strip()
    pair_block = raw_pair if raw_pair else TEACHER_USER_PROMPT_FALLBACK_PAIR.format(
        informal_statement=state,
        informal_proof=(entry.get("informal_proof") or "").strip(),
    )
    if raw_pair and not pair_block.endswith("\n"):
        pair_block += "\n"

    return (
        TEACHER_USER_PROMPT_PREFIX.format(exampleInPrompt=few_shot_examples)
        + pair_block
        + "\n"
        + TEACHER_USER_PROMPT_SUFFIX
    )


def build_repair_prompt(
    original_user_prompt: str,
    first_formal_proof: str,
    lean_error_output: str,
) -> str:
    """Build a repair prompt from the first attempt's proof and verifier error.

    Few-shot examples are stripped before adding repair context — the model
    already saw them on the first pass and they account for ~70% of prompt
    tokens.
    """
    stripped = re.sub(
        r"<few_shot_examples>.*?</few_shot_examples>\n*",
        "",
        original_user_prompt,
        flags=re.DOTALL,
    ).strip()
    return (
        f"{stripped}\n\n"
        "Your previous attempt failed Lean verification.\n"
        "Repair the code and return the same required format.\n"
        "Keep the <think> block concise and include a complete, compilable Lean code block in <formal_proof>.\n\n"
        f"<previous_formal_proof>\n{(first_formal_proof or '').strip()}\n</previous_formal_proof>\n\n"
        f"<lean_error>\n{(lean_error_output or '').strip()}\n</lean_error>\n"
    )


def load_few_shot_examples(examples_path: Path | None, max_examples: int = 0) -> str:
    """Load few-shot examples and format them for prompt injection.

    Supports plain text files and files wrapping content in a Python-style
    triple-quoted assignment (``examples = ''' ... '''``).
    """
    if examples_path is None:
        return ""
    if not examples_path.exists():
        logger.warning(f"Few-shot file not found: {examples_path}")
        return ""

    raw = examples_path.read_text().strip()
    if not raw:
        return ""

    m = re.search(r"examples\s*=\s*([\"']{3})(.*?)\1", raw, flags=re.DOTALL)
    content = (m.group(2) if m else raw).strip()
    if not content:
        return ""

    if max_examples > 0:
        blocks = re.findall(
            r"(?ms)^\s*###\s+Example\s+\d+\s*\n.*?(?=^\s*###\s+Example\s+\d+\s*$|\Z)",
            content,
        )
        if blocks:
            content = "\n\n".join(blocks[:max_examples]).strip()

    if not content:
        return ""

    return (
        "Few-shot examples (use for naming, imports, and proof style only; do not copy theorem names):\n"
        "<few_shot_examples>\n"
        f"{content}\n"
        "</few_shot_examples>"
    )
