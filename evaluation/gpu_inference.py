from openai import OpenAI
from tqdm import tqdm
import os
import asyncio
import tarfile
import tempfile
from pathlib import Path
import argparse
import json, re
import shutil
from datetime import datetime

# torch / transformers / pandas are heavy, GPU-oriented dependencies that are
# not actually used by this module (every backend talks to an API or CLI). They
# are imported lazily/optionally so API-only backends (openrouter, anthropic_api,
# openai_api, claude_*, codex_code, opengauss, modal) run on a machine without the
# multi-GB GPU stack installed. Only an in-process HuggingFace path would need
# them, and there is none here.
try:  # pragma: no cover - optional heavy deps
    import torch  # noqa: F401
    from transformers import (  # noqa: F401
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
except Exception:  # noqa: BLE001
    torch = None  # type: ignore
try:  # pragma: no cover - optional
    import pandas as pd  # noqa: F401
except Exception:  # noqa: BLE001
    pd = None  # type: ignore

from claude_sdk_utils import (
    CLAUDE_CODE_EFFORT,
    build_claude_chat_options,
    build_claude_code_options,
    ensure_claude_backend_ready,
    query_claude,
)
from codex_sdk_utils import (
    SANDBOX_PRESETS as CODEX_SANDBOX_PRESETS,
    ensure_codex_backend_ready,
    query_codex,
)
from opengauss_utils import (
    ensure_opengauss_backend_ready,
    query_opengauss,
)

def _usage_row_context(dataset_stem, row, model_id, method_tag):
    """Stamp the row identity onto the per-sample usage records, if enabled.

    Only the two agentic backends call this: they are the ones whose cost was
    unrecoverable after the fact. See usage_accounting.py.
    """
    import usage_accounting as UA

    if UA.enabled():
        UA.set_context(
            dataset=dataset_stem,
            row=row,
            model=model_id,
            method_tag=method_tag,
            worker=os.getenv("USAGE_WORKER") or None,
        )


INFERENCE_LOG_START_MARKER = "INFERENCE_RUN_START:"
INFERENCE_LOG_END_MARKER = "INFERENCE_RUN_END:"
INFERENCE_LOG_RUN_SEPARATOR = "=" * 60 + " (new step1 run) " + "=" * 60

CLAUDE_SYSTEM_PROMPT = (
    "You are an expert in mathematics. Your task is to convert an informal, "
    "natural-language theorem and proof pair into a correct Lean 4 formalization."
)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference with an OpenAI-compatible LLM backend, "
                    "Aristotle, Claude (chat / Claude Code), the Anthropic API, or the OpenAI API."
    )

    parser.add_argument(
        "--num_samples_per_task",
        type=int,
        default=32,
        help="Number of samples to generate per task"
    )

    parser.add_argument(
        "--max_output_tokens",
        type=int,
        default=6000,
        help="Maximum number of tokens to generate"
    )

    parser.add_argument(
        "--model_id",
        type=str,
        default="AI-MO/Kimina-Prover-RL-1.7B",
        help="Model identifier. HuggingFace repo for vLLM; provider/model for "
             "OpenRouter; Claude model id for claude_chat/claude_code; "
             "Anthropic model id for anthropic_api (e.g. claude-opus-4-8); OpenAI model id for openai_api."
    )

    parser.add_argument(
        "--api_model_id",
        type=str,
        default="",
        help="Model name sent to the OpenAI-compatible API (vLLM --served-model-name). "
             "If empty, uses --model_id. For Modal, step1 sets this from GET /v1/models.",
    )

    parser.add_argument(
        "--method_tag",
        type=str,
        default="OffTheShelfWithEg",
        help="Tag to identify evaluation method"
    )

    parser.add_argument(
        "--eval_dir",
        type=str,
        default="results_miniF2F",
        help="Directory to store evaluation results"
    )

    parser.add_argument(
        "--dataset_path",
        type=str,
        default="./data/locobench/val/val_number_theory_unlabelled.jsonl",
        help="Path to the dataset file"
    )

    parser.add_argument(
        "--use_examples_in_prompt",
        type=int,
        choices=[0, 1],
        default=1,
        help="Set 1 to use examples in prompt, 0 to disable"
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature for --inference_backend=openai (local_gpu/modal). "
             "Default 0.6 matches the pipeline's existing baselines; override per-model "
             "when the model card recommends a different value (e.g. Leanstral: 1.0)."
    )

    parser.add_argument(
        "--reasoning_effort",
        type=str,
        default="",
        help="Optional reasoning_effort passed through to --inference_backend=openai "
             "requests (e.g. Mistral's 'none'/'high'). Empty = omit the field entirely "
             "(existing models are unaffected). Requires the vLLM server to be launched "
             "with a matching --reasoning-parser so reasoning tokens are split out of "
             "message.content rather than leaking into it."
    )

    # --- Backend selection -------------------------------------------------
    parser.add_argument(
        "--inference_backend",
        type=str,
        choices=["openai", "aristotle", "claude_chat", "claude_code", "anthropic_api", "openai_api", "codex_code", "numina_code", "opengauss"],
        default="openai",
        help='Inference backend. "openai": OpenAI-compatible chat API. '
             '"aristotle": Harmonic Aristotle API. '
             '"claude_chat": plain Claude completion, no tools (tools=[]). '
             '"claude_code": full Claude Code agent with tools. '
             '"anthropic_api": Anthropic Messages API (official SDK, ANTHROPIC_API_KEY). '
             '"openai_api": OpenAI Responses API (official SDK, OPENAI_API_KEY). '
             '"codex_code": OpenAI Codex agent SDK with tools (provider configured '
             'in ~/.codex/config.toml). '
             '"numina_code": Numina-Lean-Agent (Claude Code + Lean skills) editing a '
             '.lean file inside a built Lake project (NUMINA_* env knobs). '
             '"opengauss": math-inc/OpenGauss managed Lean autoformalize workflow '
             '(OPENGAUSS_* env knobs).'
    )

    parser.add_argument(
        "--output_model_name",
        type=str,
        default="",
        help="Prefix for output/LOG filenames (step2/step3 must use the same value). "
             "If empty, derived from --model_id. CONFIG.conf sets this for claude_chat "
             "(-chat suffix) and claude_code (-code suffix)."
    )

    parser.add_argument(
        "--claude_max_turns",
        type=int,
        default=15,
        help="Max agent turns for --inference_backend=claude_code only."
    )

    parser.add_argument(
        "--openai_reasoning_effort",
        type=str,
        choices=["none", "low", "medium", "high", "xhigh"],
        default="medium",
        help="reasoning.effort for --inference_backend=openai_api.",
    )

    parser.add_argument(
        "--codex_sandbox",
        type=str,
        choices=list(CODEX_SANDBOX_PRESETS),
        default="workspace_write",
        help="Sandbox preset for --inference_backend=codex_code.",
    )

    parser.add_argument(
        "--codex_workspace_dir",
        type=str,
        default="",
        help="Parent directory for per-sample Codex agent workspaces "
             "(--inference_backend=codex_code only). Each sample runs in a "
             "fresh empty subdirectory of this path. If empty, uses a system "
             "temp dir.",
    )

    parser.add_argument(
        "--codex_keep_workspaces",
        type=int,
        choices=[0, 1],
        default=0,
        help="If 1, do not delete per-sample Codex workspaces after each "
             "sample (useful for debugging).",
    )

    parser.add_argument(
        "--api_base",
        type=str,
        default="",
        help="OpenAI-compatible base URL (required when --inference_backend=openai)."
    )

    parser.add_argument(
        "--api_key",
        type=str,
        default="EMPTY",
        help='API key for the backend. Use "EMPTY" for local/Modal vLLM, the '
             "OpenRouter key for OpenRouter."
    )

    parser.add_argument(
        "--samples_strategy",
        type=str,
        choices=["n_param", "loop_calls"],
        default="n_param",
        help='How to obtain --num_samples_per_task samples per row. '
             '"n_param": single call with n=K (efficient on vLLM). '
             '"loop_calls": K sequential calls with n=1 (compatible with '
             'OpenRouter providers like Gemini/Anthropic that do not '
             'support n>1).'
    )

    # Optional row-range sharding (for parallel workers). Both default to 0
    # (= disabled, identical to the unsharded behavior). When set, only rows
    # in the 1-based inclusive range [start_row, end_row] are processed, and
    # the output/LOG filenames get a "-rows{S}to{E}" suffix so concurrent
    # workers never clobber each other or the canonical file. The shard's
    # output file is seeded from the canonical "..._output.jsonl" slice when it
    # exists (so already-done rows are inherited and skipped). step2b-style
    # concat then merges the shards back into the canonical file.
    parser.add_argument(
        "--start_row",
        type=int,
        default=0,
        help="1-based inclusive first row to process (0 = no sharding). "
             "Used by the parallel sharded runner; unsharded runs ignore it.",
    )
    parser.add_argument(
        "--end_row",
        type=int,
        default=0,
        help="1-based inclusive last row to process (0 = through the end). "
             "Used by the parallel sharded runner; unsharded runs ignore it.",
    )

    return parser.parse_args()

#-----------------Examples-----------------
examples = '''
### Example 1
<informal_statement>
Find the sum of all positive integers $n$ such that $\sqrt{n^2+85n+2017}$ is an integer.
</informal_statement>

<informal_proof>
We are looking for all positive integers $n$ such that $\sqrt{n^2+85n+2017}$ is an integer. Let this integer be $k$. Thus, we have the equation $k^2 = n^2+85n+2017$.

To find the values of $n$, we algebraically manipulate the equation. We aim to express it in a form that allows us to use factorization. The key step, as performed by the `ring_nf` and `linarith` tactics in the Lean proof, is to transform this equation into:
$(2k - 2n - 85)(2k + 2n + 85) = 843$

To verify this transformation:
Start with $k^2 = n^2 + 85n + 2017$.
Multiply by 4: $4k^2 = 4n^2 + 340n + 8068$.
Rearrange terms to complete the square for $n$:
$4k^2 = (4n^2 + 340n + 2809) - 2809 + 8068$
$4k^2 = (2n + 85)^2 + 5259$. This is not the expression yielding 843.

Let's use the structure derived from the Lean proof's `wkw` lemma:
Let $a = 2k - 2n - 85$ and $b = 2k + 2n + 85$.
Then $ab = 843$.
Adding these two expressions gives $a + b = (2k - 2n - 85) + (2k + 2n + 85) = 4k$.
Subtracting the first from the second gives $b - a = (2k + 2n + 85) - (2k - 2n - 85) = 4n + 170$.

Since $n$ is a positive integer, $4n+170$ must be a positive integer, which implies $b-a > 0$, or $b > a$.
Also, for $k$ and $n$ to be integers, $a+b$ must be divisible by 4, and $b-a-170$ must be divisible by 4.

The Lean proof uses a helper lemma `ta` which enumerates all integer divisors of 843. These divisors are $\{1, 3, 281, 843, -1, -3, -281, -843\}$.
We consider pairs of factors $(a, b)$ of 843 such that $ab = 843$. We also require $b > a$.

We check each relevant pair $(a, b)$:

1.  **Pair $(1, 843)$:**
    $a=1, b=843$.
    $b-a = 843-1 = 842$.
    We set $4n+170 = 842$, which gives $4n = 672$, so $n=168$.
    Since $n=168$ is positive, this is a valid solution.
    (Also, $a+b=844$, so $4k=844$, $k=211$, which is an integer).

2.  **Pair $(3, 281)$:**
    $a=3, b=281$.
    $b-a = 281-3 = 278$.
    We set $4n+170 = 278$, which gives $4n = 108$, so $n=27$.
    Since $n=27$ is positive, this is a valid solution.
    (Also, $a+b=284$, so $4k=284$, $k=71$, which is an integer).

The other pairs of factors for $ab=843$ where $b>a$ would involve negative numbers.

3.  **Pair $(-843, -1)$:**
    $a=-843, b=-1$.
    $b-a = -1 - (-843) = 842$.
    Setting $4n+170 = 842$, we get $4n=672$, so $n=168$. This is the same solution as case 1.

4.  **Pair $(-281, -3)$:**
    $a=-281, b=-3$.
    $b-a = -3 - (-281) = 278$.
    Setting $4n+170 = 278$, we get $4n=108$, so $n=27$. This is the same solution as case 2.

The pairs where $a>b$ (e.g., $(843, 1)$ or $(281, 3)$) would yield negative values for $n$, which are not considered.
Thus, the only positive integers $n$ that satisfy the condition are $168$ and $27$.

The problem asks for the sum of these values of $n$.
Sum $= 168 + 27 = 195$.
The Lean proof concludes by summing the elements of the finite set $\{168, 27\}$ to arrive at $195$.
</informal_proof>

<formal_proof>
```lean4
import Mathlib
/-- Find the sum of all positive integers $n$ such that $\sqrt{n^2+85n+2017}$ is an integer. -/
theorem algebra_53827 :
∑ᶠ n ∈ {n : ℕ | 0 < n ∧ ∃ k, k^2 = (↑n^2 : ℤ) + 85 * n + 2017}, n = 195 := by
  -- list all divisors
  have ta {a b : ℤ} (h : a * b = 843) :
      a = 1 ∨ a = 3 ∨ a = 281 ∨ a = 843 ∨ a = -1 ∨ a = -3 ∨ a = -281 ∨ a = -843 := by
    have ha : a.natAbs ∈ (843).divisors := by
      simp; use b.natAbs; rw [←Int.natAbs_mul, h]; rfl
    simp only [(by native_decide : (843 : ℕ).divisors = { 1, 3, 281, 843 }), Finset.mem_insert,
      Finset.mem_singleton] at ha
    omega
  have enum : {n : ℕ | 0 < n ∧ ∃ k, k^2 = (↑n^2 : ℤ) + 85 * n + 2017} = ↑({168, 27} : Finset ℕ) := by
    ext n
    simp only [Set.mem_setOf_eq, Finset.coe_insert, Finset.coe_singleton, Set.mem_insert_iff,
      Set.mem_singleton_iff]
    constructor <;> intro h
    · obtain ⟨a, k, s⟩ := h
      -- have something to factor
      have wkw : (2 * k - 2 * n - 85) * (2 * k + 2 * n + 85) = 843 := by ring_nf; linarith
      obtain ald | ald | ald | ald | ald | ald | ald | ald := ta wkw
      all_goals zify at *
      all_goals rw [ald] at wkw
      all_goals omega
    · obtain rfl | rfl | rfl | rfl := h
      all_goals norm_num
      exists 211
      exists 71
  -- calculate sum
  rw [enum, finsum_mem_coe_finset]
  decide
```
</formal_proof>

### Example 2
<informal_statement>
Prove that for each positive integer $k$ there exists a number base $b$ along with $k$ triples of Fibonacci numbers $(F_u,F_v,F_w)$ such that when they are written in base $b$, their concatenation is also a Fibonacci number written in base $b$. (Fibonacci numbers are defined by $F_1 = F_2 = 1$ and $F_{n+2} = F_{n+1} + F_n$ for all positive integers $n$.)
</informal_statement>

<informal_proof>
We want to prove that for any positive integer $k$, there exists a number base $b$ and $k$ triples of Fibonacci numbers $(F_u, F_v, F_w)$ such that their concatenation in base $b$ results in another Fibonacci number. The Fibonacci sequence is defined by $F_1 = 1$, $F_2 = 1$, and $F_{n+2} = F_{n+1} + F_n$ for $n \ge 1$. The specific condition relating these numbers is $F_{u+v+w} = F_u \cdot b^{F_v} + F_v \cdot b^{F_w}$.

To establish the existence of such $b, u, v, w$, we can provide explicit witnesses.
Let us choose the base $b = 1$.

Now, we need to select indices $u, v, w$ such that the conditions are met. Let's choose $u = 1$, $v = 1$, and $w = 1$.

We must first verify that the Fibonacci numbers for these indices are positive.
By definition, $F_1 = 1$.
Thus, $F_u = F_1 = 1$, $F_v = F_1 = 1$, and $F_w = F_1 = 1$.
Since $1 > 0$, the conditions $F_u > 0$, $F_v > 0$, and $F_w > 0$ are satisfied.

Next, we must verify the main equality: $F_{u+v+w} = F_u \cdot b^{F_v} + F_v \cdot b^{F_w}$.
Substituting our chosen values:
The left-hand side is $F_{1+1+1} = F_3$. By definition, $F_3 = F_2 + F_1 = 1 + 1 = 2$.
The right-hand side is $F_1 \cdot 1^{F_1} + F_1 \cdot 1^{F_1}$.
Substituting $F_1 = 1$, this becomes $1 \cdot 1^1 + 1 \cdot 1^1 = 1 \cdot 1 + 1 \cdot 1 = 1 + 1 = 2$.

Since the left-hand side ($2$) equals the right-hand side ($2$), the equality holds for these choices of $b, u, v, w$.
The problem requires that for a given $k$, we can find $k$ such triples. Our chosen values $b=1, u=1, v=1, w=1$ are constant and satisfy the condition regardless of the specific index $i$ (from $0$ to $k-1$) being considered. Therefore, we can use this single set of values $(b, u, v, w)$ to satisfy the condition for all $k$ required triples.

This construction demonstrates the existence of the required base $b$ and the $k$ triples of Fibonacci numbers.
</informal_proof>

<formal_proof>
```lean4
import Mathlib

theorem number_theory_62389 (k : ℕ) (hk : 0 < k) :
    ∃ b : ℕ, ∀ i ∈ Finset.range k, ∃ u v w : ℕ,
      Nat.fib u > 0 ∧ Nat.fib v > 0 ∧ Nat.fib w > 0 ∧
      Nat.fib (u + v + w) = Nat.fib u * b ^ (Nat.fib v) + Nat.fib v * b ^ (Nat.fib w) := by 
  use 1
  intro i hi
  use 1
  use 1
  use 1
  aesop
```
</formal_proof>

### Example 3
<informal_statement>
Find prime numbers $p , q , r$  such that $p+q^2+r^3=200$. Give all the possibilities.
Remember that the number $1$ is not prime.
</informal_statement>

<informal_proof>
We aim to prove the equivalence: \(p, q, r\) are prime numbers and \(p + q^2 + r^3 = 200\) if and only if \((p, q, r)\) is one of the tuples \((167, 5, 2)\), \((71, 11, 2)\), \((23, 13, 2)\), or \((71, 2, 5)\).

We prove this in both directions.

**Forward Direction: \(p, q, r\) are prime and \(p + q^2 + r^3 = 200 \implies (p, q, r) \in \{\dots\}\)**

First, we establish some bounds. Since \(p, q, r\) are prime, they are all greater than or equal to 2. From \(p + q^2 + r^3 = 200\):
*   \(p \leq 200\).
*   Since \(q \geq 2\) and \(r \geq 2\), we have \(q^2 \geq 4\) and \(r^3 \geq 8\). Thus, \(q^2 < 200 - p - r^3 \leq 200 - 2 - 8 = 190\). This implies \(q \leq \sqrt{190}\). As \(13^2 = 169\) and \(14^2 = 196\), we conclude \(q \leq 13\).
*   Similarly, \(r^3 < 200 - p - q^2 \leq 200 - 2 - 4 = 194\). This implies \(r \leq \sqrt[3]{194}\). As \(5^3 = 125\) and \(6^3 = 216\), we conclude \(r \leq 5\).

Next, we consider the parity of the primes. The sum \(p + q^2 + r^3 = 200\) is even. If \(p, q, r\) were all odd primes, then \(q^2\) would be odd and \(r^3\) would be odd. The sum \(p + q^2 + r^3\) would then be odd + odd + odd, which is odd. This contradicts the sum being 200 (even). Therefore, at least one of \(p, q, r\) must be an even prime. Since 2 is the only even prime, one of \(p, q, r\) must be equal to 2.

We now analyze these three cases:

1.  **If \(p = 2\):** The equation becomes \(2 + q^2 + r^3 = 200\), or \(q^2 + r^3 = 198\). We know \(q\) is prime and \(q \leq 13\), and \(r\) is prime and \(r \leq 5\). Also, \(q\) and \(r\) cannot both be 2 simultaneously. If \(r=2\), \(q^2+8=198 \implies q^2=190\) (not a square). If \(q=2\), \(4+r^3=198 \implies r^3=194\) (not a cube). Thus, \(q, r\) must be odd primes.
    *   For \(r=3\), \(q^2 + 3^3 = 198 \implies q^2 + 27 = 198 \implies q^2 = 171\), which is not a square.
    *   For \(r=5\), \(q^2 + 5^3 = 198 \implies q^2 + 125 = 198 \implies q^2 = 73\), which is not a square.
    There are no solutions when \(p=2\).

2.  **If \(q = 2\):** The equation becomes \(p + 2^2 + r^3 = 200\), or \(p + 4 + r^3 = 200\), simplifying to \(p + r^3 = 196\). We know \(p\) is prime and \(p \leq 200\), and \(r\) is prime and \(r \leq 5\). \(p\) and \(r\) cannot both be 2. If \(r=2\), \(p+8=196 \implies p=188\) (not prime). If \(p=2\), \(2+r^3=196 \implies r^3=194\) (not a cube). Thus, \(p, r\) must be odd primes.
    *   For \(r=3\), \(p + 3^3 = 196 \implies p + 27 = 196 \implies p = 169 = 13^2\), which is not prime.
    *   For \(r=5\), \(p + 5^3 = 196 \implies p + 125 = 196 \implies p = 71\). \(71\) is prime.
    This yields the solution \((p, q, r) = (71, 2, 5)\).

3.  **If \(r = 2\):** The equation becomes \(p + q^2 + 2^3 = 200\), or \(p + q^2 + 8 = 200\), simplifying to \(p + q^2 = 192\). We know \(p\) is prime and \(p \leq 200\), and \(q\) is prime and \(q \leq 13\). \(p\) and \(q\) cannot both be 2. If \(q=2\), \(p+4=192 \implies p=188\) (not prime). If \(p=2\), \(2+q^2=192 \implies q^2=190\) (not a square). Thus, \(p, q\) must be odd primes.
    *   For \(q=3\), \(p + 3^2 = 192 \implies p + 9 = 192 \implies p = 183 = 3 \times 61\), not prime.
    *   For \(q=5\), \(p + 5^2 = 192 \implies p + 25 = 192 \implies p = 167\). \(167\) is prime. This yields \((p, q, r) = (167, 5, 2)\).
    *   For \(q=7\), \(p + 7^2 = 192 \implies p + 49 = 192 \implies p = 143 = 11 \times 13\), not prime.
    *   For \(q=11\), \(p + 11^2 = 192 \implies p + 121 = 192 \implies p = 71\). \(71\) is prime. This yields \((p, q, r) = (71, 11, 2)\).
    *   For \(q=13\), \(p + 13^2 = 192 \implies p + 169 = 192 \implies p = 23\). \(23\) is prime. This yields \((p, q, r) = (23, 13, 2)\).

In summary, the solutions are \((71, 2, 5)\), \((167, 5, 2)\), \((71, 11, 2)\), and \((23, 13, 2)\).

**Backward Direction: \((p, q, r) \in \{\dots\} \implies p, q, r\) are prime and \(p + q^2 + r^3 = 200\)**

We verify each of the four possible tuples:
1.  \((167, 5, 2)\): \(167\), \(5\), and \(2\) are prime. \(167 + 5^2 + 2^3 = 167 + 25 + 8 = 200\).
2.  \((71, 11, 2)\): \(71\), \(11\), and \(2\) are prime. \(71 + 11^2 + 2^3 = 71 + 121 + 8 = 200\).
3.  \((23, 13, 2)\): \(23\), \(13\), and \(2\) are prime. \(23 + 13^2 + 2^3 = 23 + 169 + 8 = 200\).
4.  \((71, 2, 5)\): \(71\), \(2\), and \(5\) are prime. \(71 + 2^2 + 5^3 = 71 + 4 + 125 = 200\).

All four tuples satisfy the given conditions.

Thus, the equivalence is established.
</informal_proof>

<formal_proof>
```lean4
import Mathlib

theorem number_theory_54583 (p q r : ℕ) :
    p.Prime ∧ q.Prime ∧ r.Prime ∧ (p + q ^ 2 + r ^ 3 = 200) ↔
    (p = 167 ∧ q = 5 ∧ r = 2) ∨ (p = 71 ∧ q = 11 ∧ r = 2) ∨
    (p = 23 ∧ q = 13 ∧ r = 2) ∨ (p = 71 ∧ q = 2 ∧ r = 5) := by
  constructor
  · intro ⟨pp, qp, rp, h⟩
    have pge2 : 2 ≤ p := Nat.Prime.two_le pp
    have qge2 : 2 ≤ q := Nat.Prime.two_le qp
    have rge2 : 2 ≤ r := Nat.Prime.two_le rp
    have ple200 : p ≤ 200 := by omega
    have qle15 : q ≤ 15 := by
      by_contra qg15
      push_neg at qg15
      have : 15 ^ 2 < q ^ 2 := by nlinarith
      omega
    have rle6 : r ≤ 6 := by
      by_contra rg6
      push_neg at rg6
      have : 6 ^ 3 < r ^ 3 := Nat.pow_lt_pow_left rg6 (by norm_num)
      omega
    have parity : Even p ∨ Even q ∨ Even r := by
      by_contra allodd
      push_neg at allodd
      rcases allodd with ⟨hpne, hqne, hrne⟩
      have op : Odd p := (Nat.not_even_iff_odd.mp hpne)
      have oq : Odd q := (Nat.not_even_iff_odd.mp hqne)
      have or_ : Odd r := (Nat.not_even_iff_odd.mp hrne)
      have t1 : Odd (q ^ 2) := by rw [pow_two]; exact Odd.mul oq oq
      have hr2 : Odd (r ^ 2) := by rw [pow_two]; exact Odd.mul or_ or_
      have t2 : Odd (r ^ 3) := by rw [pow_succ]; exact Odd.mul hr2 or_
      have t3 : Even (p + q ^ 2) := Odd.add_odd op t1
      have t4 : Odd (p + q ^ 2 + r ^ 3) := Even.add_odd t3 t2
      rw [h] at t4
      have ev200 : Even 200 := by decide
      have not_odd_200 : ¬Odd 200 := Nat.not_odd_iff_even.mpr ev200
      exact not_odd_200 t4
    obtain ep | eq | er := parity
    -- p = 2: impossible
    · have pe : p = 2 := (Nat.Prime.even_iff pp).mp ep
      subst pe
      have hqr : q ^ 2 + r ^ 3 = 198 := by omega
      have rle5 : r ≤ 5 := by
        have hq4 : q ^ 2 ≥ 4 := by nlinarith [qge2]
        have hr3 : r ^ 3 ≤ 194 := by linarith [hqr, hq4]
        by_contra hr
        push_neg at hr
        have r6 : 6 ≤ r := hr
        have r216 : r ^ 3 ≥ 216 := by
          have h6 : (6 : ℕ) ^ 3 ≤ r ^ 3 := Nat.pow_le_pow_left r6 3
          simpa [Nat.pow_succ, Nat.pow_zero, mul_one] using h6
        linarith [hr3, r216]
      have r235 : r = 2 ∨ r = 3 ∨ r = 5 := by
        have r4 : r = 2 ∨ r = 3 ∨ r = 4 ∨ r = 5 := by omega
        rcases r4 with rfl | rfl | rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr (Or.inl rfl)
        · norm_num [Nat.Prime] at rp
        · exact Or.inr (Or.inr rfl)
      rcases r235 with rfl | rfl | rfl
      · have q14 : q ≤ 14 := by nlinarith [hqr]
        interval_cases q <;> omega
      · have q14 : q ≤ 14 := by nlinarith [hqr]
        interval_cases q <;> omega
      · have q10 : q ≤ 9 := by nlinarith [hqr]
        interval_cases q <;> omega
    -- q = 2 → (71, 2, 5)
    · have qe : q = 2 := (Nat.Prime.even_iff qp).mp eq
      subst qe
      have hpr : p + r ^ 3 = 196 := by omega
      have rle5 : r ≤ 5 := by
        have hp2 : p ≥ 2 := pge2
        have hr3 : r ^ 3 ≤ 194 := by linarith [hpr, hp2]
        by_contra hr
        push_neg at hr
        have r6 : 6 ≤ r := hr
        have r216 : r ^ 3 ≥ 216 := by
          have h6 : (6 : ℕ) ^ 3 ≤ r ^ 3 := Nat.pow_le_pow_left r6 3
          simpa [Nat.pow_succ, Nat.pow_zero, mul_one] using h6
        linarith [hr3, r216]
      have r235 : r = 2 ∨ r = 3 ∨ r = 5 := by
        have r4 : r = 2 ∨ r = 3 ∨ r = 4 ∨ r = 5 := by omega
        rcases r4 with rfl | rfl | rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr (Or.inl rfl)
        · norm_num [Nat.Prime] at rp
        · exact Or.inr (Or.inr rfl)
      rcases r235 with rfl | rfl | rfl
      · have hp : p = 188 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have hp : p = 169 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have p71 : p = 71 := by omega
        subst p71
        exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl⟩))
    -- r = 2 → three solutions
    · have re : r = 2 := (Nat.Prime.even_iff rp).mp er
      subst re
      have hpq : p + q ^ 2 = 192 := by omega
      have qcases : q = 2 ∨ q = 3 ∨ q = 5 ∨ q = 7 ∨ q = 11 ∨ q = 13 := by
        have qle13 : q ≤ 13 := by nlinarith [hpq, pge2]
        have q12 : q = 2 ∨ q = 3 ∨ q = 4 ∨ q = 5 ∨ q = 6 ∨ q = 7 ∨ q = 8 ∨ q = 9 ∨ q = 10 ∨ q = 11 ∨ q = 12 ∨ q = 13 := by omega
        rcases q12 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr (Or.inl rfl)
        · norm_num [Nat.Prime] at qp
        · exact Or.inr (Or.inr (Or.inl rfl))
        · norm_num [Nat.Prime] at qp
        · exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
        · norm_num [Nat.Prime] at qp
        · norm_num [Nat.Prime] at qp
        · norm_num [Nat.Prime] at qp
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))
        · norm_num [Nat.Prime] at qp
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))
      rcases qcases with rfl | rfl | rfl | rfl | rfl | rfl
      · have hp : p = 188 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have hp : p = 183 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have hp : p = 167 := by omega
        subst hp
        exact Or.inl ⟨rfl, rfl, rfl⟩
      · have hp : p = 143 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have hp : p = 71 := by omega
        subst hp
        exact Or.inr (Or.inl ⟨rfl, rfl, rfl⟩)
      · have hp : p = 23 := by omega
        subst hp
        exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl⟩))
  · rintro (⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩)
    all_goals
      refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num
```
</formal_proof>
'''
#-----------------Examples-----------------

def _init_inference_columns(dataInstance):
    """Add the empty INFERENCE_DONE + per-sample LLM_* columns to a raw dataset
    row (idempotent: only sets keys that are missing)."""
    global NUM_SAMPLES_PER_TASK
    dataInstance.setdefault("INFERENCE_DONE", "no")
    for i in range(1, NUM_SAMPLES_PER_TASK + 1):
        for col_base in [
            "LLM_Output#",
            "LLM_Syntax?#",
            "LLM_SyntaxError#",
            "LLM_Semantics?#",
            "LLM_SemanticsScore#",
            "LLM_SemanticsError#",
        ]:
            dataInstance.setdefault(col_base + str(i), "")


def _shard_suffix(start_row=0, end_row=0):
    """Filename suffix for a row-range shard, or "" when not sharding.
    Both 0 -> unsharded (canonical filenames, unchanged behavior)."""
    if start_row <= 0 and end_row <= 0:
        return ""
    s = start_row if start_row > 0 else 1
    e = end_row if end_row > 0 else 0
    return f"-rows{s}to{e if e else 'end'}"


def prepare_jsonl_to_evaluation(dataset_jsonl_path, eval_path, model_name,
                                start_row=0, end_row=0):
    global NUM_SAMPLES_PER_TASK, methodTag
    dataset_stem = Path(dataset_jsonl_path).stem
    canonical_filename = f"{model_name}-{methodTag}-{dataset_stem}_output.jsonl"
    canonical_path = os.path.join(eval_path, canonical_filename)

    suffix = _shard_suffix(start_row, end_row)
    # Unsharded: write/resume the canonical file exactly as before.
    if not suffix:
        eval_file_path = canonical_path
        if os.path.exists(eval_file_path):
            with open(eval_file_path, "r", encoding="utf-8") as f:
                data = [json.loads(line) for line in f]
            print("Output file already exists, resuming!")
            return data, eval_file_path

        with open(dataset_jsonl_path, "r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f]
        for dataInstance in data:
            _init_inference_columns(dataInstance)
        with open(eval_file_path, "w", encoding="utf-8") as f:
            for dataInstance in data:
                f.write(json.dumps(dataInstance) + "\n")
        print(f"Modified file saved to {eval_file_path}")
        return data, eval_file_path

    # --- Sharded: this worker owns the 1-based inclusive slice [start, end]. ---
    eval_file_path = os.path.join(
        eval_path, f"{model_name}-{methodTag}-{dataset_stem}_output{suffix}.jsonl"
    )
    # Resume this shard if it already exists.
    if os.path.exists(eval_file_path):
        with open(eval_file_path, "r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f]
        print(f"Shard output file already exists, resuming shard {suffix}!")
        return data, eval_file_path

    # Seed the shard from the canonical output file when present (so rows
    # already completed by an earlier run are inherited and skipped), else from
    # the raw dataset.
    source_path = canonical_path if os.path.exists(canonical_path) else dataset_jsonl_path
    with open(source_path, "r", encoding="utf-8") as f:
        full = [json.loads(line) for line in f]
    for dataInstance in full:
        _init_inference_columns(dataInstance)

    s = start_row if start_row > 0 else 1
    e = end_row if end_row > 0 else len(full)
    data = full[s - 1:e]  # 1-based inclusive slice

    with open(eval_file_path, "w", encoding="utf-8") as f:
        for dataInstance in data:
            f.write(json.dumps(dataInstance) + "\n")
    print(f"Shard {suffix} seeded from {os.path.basename(source_path)} "
          f"({len(data)} rows) -> {eval_file_path}")
    return data, eval_file_path

def saveJsonl(listOfDict, filePath):
    with open(filePath, "w", encoding="utf-8") as f:
        for dataInstance in listOfDict:
            f.write(json.dumps(dataInstance) + "\n")    

def extract_fl_proof_betweenTags(text, TAG):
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

def _strip_fences(text: str) -> str:
    """Remove a single wrapping ``` ... ``` fence (with optional language
    label) if present, otherwise return the text unchanged."""
    m = re.search(r"```[^\S\n]*\w*[^\n]*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()

def extract_fl_proof(text: str) -> str:
    """
    Extracts the Lean 4 proof from a model response, tolerant of the model
    not following the prompt format exactly.

    Resolution order (first non-empty wins):
      1. The last ```lean / ```lean4 fenced block.
      2. The last generic ``` ... ``` fenced block (any/no language label).
      3. The content inside <formal_proof> ... </formal_proof>, with any
         stray inner fences stripped.

    Returns the match as a string (newlines preserved), or "" if none found.
    """
    if not text:
        return ""
    text = str(text)

    # 1. Prefer an explicitly Lean-labelled fenced block (last one).
    lean_blocks = re.findall(r"```(?:lean4|lean)\b[^\n]*\n(.*?)```", text, re.DOTALL)
    if lean_blocks:
        return lean_blocks[-1].strip()

    # 2. Any fenced block, regardless of (or missing) language label.
    any_blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    if any_blocks:
        return any_blocks[-1].strip()

    # 3. Fall back to the <formal_proof> tag content (no fences inside).
    tagged = extract_fl_proof_betweenTags(text, "formal_proof")
    if tagged:
        return _strip_fences(tagged)

    return ""


def wrapPromptInQuery(input_nl_thm_proof_pair, inContextEg = False):
    """Build the Lean-4 autoformalization prompt around a pre-tagged
    natural-language theorem-and-proof block (the dataset's
    `input_nl-thm-proof-pair` field, which already contains the
    <informal_theorem> ... </informal_theorem> and <informal_proof> ...
    </informal_proof> wrappers)."""
    global examples, useExamplesInPrompt
    inContextEg = useExamplesInPrompt
    if inContextEg:
        exampleInPrompt = "Here are a few examples:\n" + examples + "\n"
    else:
        exampleInPrompt = ""
    input_query_template = f'''
You task is to take as input an informal theorem and proof in natural language and autoformalize it in Lean 4.

Produce ONLY the final Lean 4 theorem and proof that compiles under Lean 4 (version 4.23.0). DO NOT include explanations, intermediate reasoning, comments, or step-by-step thoughts. Include all necessary imports/header. Use standard Mathlib conventions when needed.

{exampleInPrompt}

Here is the **actual** informal theorem and proof in natural language:
{input_nl_thm_proof_pair}

Return the corresponding Lean 4 theorem and proof strictly in this format, and NOTHING else:

<formal_proof>
```lean4
(Provide the complete Lean 4 code here)
```
</formal_proof>

Formatting rules (follow exactly):
- Open the code block with ```lean4 (not ```lean, not a bare ```), and close it with a single ```.
- Emit exactly one <formal_proof> block and exactly one code fence inside it. Do not add extra ``` fences or nest code blocks.
- Put nothing before <formal_proof> or after </formal_proof>.
'''

    return input_query_template


def query_model(client, model_id, messages, max_tokens, n_samples, strategy,
                temperature=0.6, top_p=0.95, reasoning_effort=None):
    """
    Return a list of n_samples completion strings from the backend.

    strategy:
      "n_param"    -> single create() call with n=n_samples (good for vLLM).
      "loop_calls" -> n_samples sequential create() calls with n=1 each
                      (compatible with OpenRouter providers that ignore/reject n>1,
                      e.g. Gemini and Anthropic).
    reasoning_effort: when set (e.g. "high"/"none" for Mistral models), forwarded
      as-is to create() — mirrors the vendor's own documented usage. Omitted
      entirely when None/empty so existing models/backends are unaffected. The
      vLLM server must be launched with a matching --reasoning-parser so the
      model's reasoning tokens land in message.reasoning, not message.content.
    Errors from the backend are caught per call; failed slots become
    "ERROR [API call failed: ...]" strings so the rest of the pipeline can
    treat them as parse failures.
    """
    extra_kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    if strategy == "n_param":
        try:
            resp = client.chat.completions.create(
                model=model_id,
                messages=messages,
                n=n_samples,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                **extra_kwargs,
            )
            outs = [c.message.content for c in resp.choices]
            # Pad in case the backend returned fewer than requested.
            while len(outs) < n_samples:
                outs.append("ERROR [Backend returned fewer samples than requested]")
            return outs[:n_samples]
        except Exception as e:
            print("Exception in n_param call:", e)
            return [f"ERROR [API call failed: {e}]" for _ in range(n_samples)]
    elif strategy == "loop_calls":
        outs = []
        for i in range(n_samples):
            try:
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    n=1,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    **extra_kwargs,
                )
                outs.append(resp.choices[0].message.content)
            except Exception as e:
                print(f"Exception in loop sample {i+1}:", e)
                outs.append(f"ERROR [API call failed: {e}]")
        return outs
    else:
        raise ValueError(f"unknown samples_strategy: {strategy!r}")


def is_api_call_failure(model_out) -> bool:
    """True when the backend call itself failed (not a parse/tag error)."""
    if model_out is None:
        return True
    s = str(model_out)
    if not s.startswith("ERROR ["):
        return False
    return any(
        marker in s
        for marker in (
            "API call failed",
            "Backend returned fewer samples",
            "Aristotle API call failed",
            "Claude call failed",
            "Claude returned empty",
            "Anthropic call failed",
            "Anthropic returned no text",
            "OpenAI call failed",
            "Codex call failed",
            "Codex returned empty",
            # OpenGauss native agent: the ENDPOINT failed (connection refused /
            # reset / 5xx), as opposed to the agent running and producing no
            # Lean. Only the former may skip the row; the latter is a real miss
            # and burns its pass@k slot. See opengauss_native_utils.INFRA_MARKER.
            "opengauss-native call failed",
        )
    )


def build_aristotle_prompt(input_nl_thm_proof_pair: str) -> str:
    """Build the Aristotle project prompt; informal.txt holds the NL content."""
    global examples, useExamplesInPrompt
    if useExamplesInPrompt:
        example_block = (
            "Here are reference examples of informal-to-Lean formalizations:\n"
            + examples
            + "\n"
        )
    else:
        example_block = ""
    return f"""Formalize the mathematical content in informal.txt into Lean 4 (version 4.23.0).

{example_block}Produce complete Lean 4 theorem statement(s) and proof(s) with all necessary imports. Use standard Mathlib conventions when needed. Return the formalization as Lean source file(s) in the project output."""


def extract_lean_from_aristotle_tar(tar_path: Path) -> str:
    """Collect Lean code from an Aristotle result archive."""
    lean_parts = []
    with tarfile.open(tar_path, "r:*") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith(".lean"):
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            lean_parts.append(extracted.read().decode("utf-8", errors="replace"))
    return "\n\n".join(lean_parts).strip()


def wrap_lean_as_model_output(lean_code: str) -> str:
    if not lean_code.strip():
        return "ERROR [Aristotle returned no Lean files]"
    return (
        "<formal_proof>\n"
        "```lean4\n"
        f"{lean_code.strip()}\n"
        "```\n"
        "</formal_proof>"
    )


async def _aristotle_formalize_once(informal_content: str, prompt: str) -> str:
    from aristotlelib.project import Project

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        informal_file = temp_path / "informal.txt"
        informal_file.write_text(informal_content, encoding="utf-8")

        tar_path = temp_path / "informal.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(informal_file, arcname="informal.txt")

        project = await Project.create(
            prompt=prompt,
            tar_file_path=tar_path,
            public_file_path="informal.tar.gz",
        )
        tasks, _ = await project.get_tasks(limit=1)
        if not tasks:
            raise RuntimeError("Aristotle returned no tasks for the project")
        task = tasks[0]
        await task.wait_for_completion()
        await project.refresh()

        result_tar = temp_path / "result.tar.gz"
        await project.get_files(destination=result_tar)
        return extract_lean_from_aristotle_tar(result_tar)


async def _query_aristotle_async(
    informal_content: str, prompt: str, n_samples: int
) -> list[str]:
    outs = []
    for i in range(n_samples):
        try:
            lean_code = await _aristotle_formalize_once(informal_content, prompt)
            outs.append(wrap_lean_as_model_output(lean_code))
        except Exception as e:
            print(f"Exception in Aristotle sample {i + 1}:", e)
            outs.append(f"ERROR [Aristotle API call failed: {e}]")
    return outs


def query_aristotle(informal_content: str, prompt: str, n_samples: int) -> list[str]:
    """Run n_samples sequential Aristotle formalization jobs."""
    return asyncio.run(_query_aristotle_async(informal_content, prompt, n_samples))


def inference_on_dataset():
    global eval_dir, model_id, api_model_id, output_model_name, methodTag, datasetPath
    global MAX_OUTPUT_TOKENS, NUM_SAMPLES_PER_TASK
    global API_BASE, API_KEY, SAMPLES_STRATEGY, INFERENCE_BACKEND, CLAUDE_MAX_TURNS
    global CODEX_SANDBOX, CODEX_WORKSPACE_DIR, CODEX_KEEP_WORKSPACES
    global OPENAI_REASONING_EFFORT
    global START_ROW, END_ROW
    if not os.path.exists(eval_dir):
        os.makedirs(eval_dir)

    if output_model_name:
        file_prefix = output_model_name
    else:
        file_prefix = model_id.split("/")[-1].replace(".", "-")
    dataset_stem = Path(datasetPath).stem
    shard_suffix = _shard_suffix(START_ROW, END_ROW)
    LOGFile = os.path.join(
        eval_dir, f"{file_prefix}-{methodTag}-{dataset_stem}_LOG{shard_suffix}.txt"
    )
    inference_run_start = datetime.now().isoformat(timespec="seconds")
    log_exists = os.path.isfile(LOGFile) and os.path.getsize(LOGFile) > 0
    with open(LOGFile, "a" if log_exists else "w", encoding="utf-8") as f:
        if log_exists:
            f.write(f"\n{INFERENCE_LOG_RUN_SEPARATOR}\n")
        f.write(f"{INFERENCE_LOG_START_MARKER} {inference_run_start}\n")

    listOfDataDict, final_save_path = prepare_jsonl_to_evaluation(
        datasetPath, eval_dir, model_name=file_prefix,
        start_row=START_ROW, end_row=END_ROW,
    )
    # NUM markers in the LOG reflect the GLOBAL 1-based row number, so a shard's
    # log lines line up with the canonical dataset even though it holds a slice.
    row_offset = (START_ROW - 1) if START_ROW > 0 else 0

    client = None
    claude_options = None
    if INFERENCE_BACKEND == "openai":
        print(f"[inference] backend=openai api_base={API_BASE} strategy={SAMPLES_STRATEGY}")
        print(f"[inference] api model id: {api_model_id}")
        # The SDK default read timeout is 600s. A single row here is one request with
        # n=4 completions at reasoning_effort=high, which takes ~460s on an idle server
        # and longer whenever anything else shares the GPUs -- so 600s was being crossed
        # and the row failed outright ("All API calls failed for row N"), with 8
        # consecutive failures abandoning the whole dataset. Env-overridable; the default
        # is generous because a slow row is still useful whereas a timed-out one is lost.
        _api_timeout = float(os.environ.get("INFERENCE_TIMEOUT_SEC", "1800"))
        client = OpenAI(api_key=API_KEY, base_url=API_BASE, timeout=_api_timeout)
        print(f"[inference] request timeout: {_api_timeout:.0f}s", flush=True)
    elif INFERENCE_BACKEND == "aristotle":
        print(f"[inference] backend=aristotle model={model_id} samples={NUM_SAMPLES_PER_TASK}")
    elif INFERENCE_BACKEND == "claude_chat":
        print(f"[inference] backend=claude_chat model={model_id} samples={NUM_SAMPLES_PER_TASK}")
        claude_options = build_claude_chat_options(model_id, CLAUDE_SYSTEM_PROMPT)
    elif INFERENCE_BACKEND == "claude_code":
        print(
            f"[inference] backend=claude_code model={model_id} "
            f"max_turns={CLAUDE_MAX_TURNS} effort={CLAUDE_CODE_EFFORT} "
            f"samples={NUM_SAMPLES_PER_TASK}"
        )
        claude_options = build_claude_code_options(
            model_id, CLAUDE_MAX_TURNS, CLAUDE_SYSTEM_PROMPT
        )
    elif INFERENCE_BACKEND == "anthropic_api":
        print(
            f"[inference] backend=anthropic_api model={model_id} "
            f"samples={NUM_SAMPLES_PER_TASK}"
        )
    elif INFERENCE_BACKEND == "openai_api":
        print(
            f"[inference] backend=openai_api model={model_id} "
            f"effort={OPENAI_REASONING_EFFORT} samples={NUM_SAMPLES_PER_TASK}"
        )
    elif INFERENCE_BACKEND == "codex_code":
        print(
            f"[inference] backend=codex_code model={model_id} "
            f"sandbox={CODEX_SANDBOX} workspace_dir={CODEX_WORKSPACE_DIR or '(tempdir)'} "
            f"keep_workspaces={CODEX_KEEP_WORKSPACES} samples={NUM_SAMPLES_PER_TASK}"
        )
    elif INFERENCE_BACKEND == "numina_code":
        print(
            f"[inference] backend=numina_code model={model_id} "
            f"repo={os.getenv('NUMINA_REPO', str(Path.home() / 'numina-lean-agent'))} "
            f"lean_project={os.getenv('NUMINA_LEAN_PROJECT', '(repo)/projects/locolib')} "
            f"max_rounds={os.getenv('NUMINA_MAX_ROUNDS', '6')} "
            f"samples={NUM_SAMPLES_PER_TASK}"
        )
    elif INFERENCE_BACKEND == "opengauss":
        print(
            f"[inference] backend=opengauss managed={os.getenv('OPENGAUSS_BACKEND', 'codex')} "
            f"workflow={os.getenv('OPENGAUSS_WORKFLOW', 'autoformalize')} "
            f"project={os.getenv('OPENGAUSS_PROJECT_DIR', '../opengauss_project')} "
            f"samples={NUM_SAMPLES_PER_TASK}"
        )

    dataNum = row_offset
    # Consecutive-failure circuit breaker: a single row with a transient
    # (e.g. content=None) failure across all N samples should NOT abort the
    # rest of the dataset -- just skip that one row and keep going (it stays
    # INFERENCE_DONE="no" so a later resubmit retries it). Only bail out
    # early if MANY rows in a row fail back-to-back, which is a real signal
    # the backend itself is down rather than one bad/unlucky row.
    consecutive_row_failures = 0
    MAX_CONSECUTIVE_ROW_FAILURES = 8
    for dataItem in tqdm(listOfDataDict):
        dataNum += 1
        if dataItem.get("INFERENCE_DONE") == "yes":
            with open(LOGFile, "a") as f:
                f.write(f"==================NUM{dataNum}==================\n\n")
            continue
        input_nl_thm_proof_pair = str(dataItem.get('input_nl-thm-proof-pair', '')).strip()
        with open(LOGFile, "a") as f:
            f.write(f"==================NUM{dataNum}==================\n\n")
            f.write("input_nl-thm-proof-pair: \n" + input_nl_thm_proof_pair + "\n")

        if INFERENCE_BACKEND == "aristotle":
            aristotle_prompt = build_aristotle_prompt(input_nl_thm_proof_pair)
            modelOuts = query_aristotle(
                informal_content=input_nl_thm_proof_pair,
                prompt=aristotle_prompt,
                n_samples=NUM_SAMPLES_PER_TASK,
            )
        elif INFERENCE_BACKEND in ("claude_chat", "claude_code"):
            _usage_row_context(dataset_stem, dataNum, model_id, methodTag)
            prompt = wrapPromptInQuery(input_nl_thm_proof_pair)
            modelOuts = query_claude(
                prompt=prompt,
                options=claude_options,
                n_samples=NUM_SAMPLES_PER_TASK,
            )
        elif INFERENCE_BACKEND == "anthropic_api":
            from anthropic_api_utils import query_anthropic

            prompt = wrapPromptInQuery(input_nl_thm_proof_pair)
            modelOuts = query_anthropic(
                prompt,
                model_id,
                CLAUDE_SYSTEM_PROMPT,
                n_samples=NUM_SAMPLES_PER_TASK,
                max_tokens=MAX_OUTPUT_TOKENS,
            )
        elif INFERENCE_BACKEND == "openai_api":
            from openai_api_utils import query_openai

            prompt = wrapPromptInQuery(input_nl_thm_proof_pair)
            modelOuts = query_openai(
                prompt,
                model_id,
                CLAUDE_SYSTEM_PROMPT,
                n_samples=NUM_SAMPLES_PER_TASK,
                max_tokens=None,
                reasoning_effort=OPENAI_REASONING_EFFORT,
            )
        elif INFERENCE_BACKEND == "codex_code":
            _usage_row_context(dataset_stem, dataNum, model_id, methodTag)
            prompt = wrapPromptInQuery(input_nl_thm_proof_pair)
            modelOuts = query_codex(
                prompt=prompt,
                model=model_id,
                sandbox=CODEX_SANDBOX,
                n_samples=NUM_SAMPLES_PER_TASK,
                system_prompt=CLAUDE_SYSTEM_PROMPT,
                workspace_root=CODEX_WORKSPACE_DIR or None,
                keep_workspaces=bool(CODEX_KEEP_WORKSPACES),
            )
        elif INFERENCE_BACKEND == "numina_code":
            from numina_sdk_utils import query_numina

            _usage_row_context(dataset_stem, dataNum, model_id, methodTag)
            # No wrapPromptInQuery here: Numina is a file-editing agent, so the
            # task prompt tells it to write into a .lean file rather than to
            # return a fenced block. query_numina re-wraps the harvested file in
            # the <formal_proof> envelope the parser below expects.
            modelOuts = query_numina(
                nl_pair=input_nl_thm_proof_pair,
                model=model_id,
                n_samples=NUM_SAMPLES_PER_TASK,
                keep_workspaces=bool(int(os.getenv("NUMINA_KEEP_WORKSPACES", "0"))),
                row_tag=f"{dataset_stem}_r{dataNum}",
            )
        elif INFERENCE_BACKEND == "opengauss":
            prompt = wrapPromptInQuery(input_nl_thm_proof_pair)
            modelOuts = query_opengauss(
                prompt=prompt,
                n_samples=NUM_SAMPLES_PER_TASK,
            )
        else:
            input_text = wrapPromptInQuery(input_nl_thm_proof_pair)
            messages = [
                {"role": "system", "content": "You are an expert in mathematics. Your task is to convert informal, natural-language proofs into correct Lean 4 formalizations."},
                {"role": "user", "content": input_text},
            ]
            modelOuts = query_model(
                client=client,
                model_id=api_model_id,
                messages=messages,
                max_tokens=MAX_OUTPUT_TOKENS,
                n_samples=NUM_SAMPLES_PER_TASK,
                strategy=SAMPLES_STRATEGY,
                temperature=TEMPERATURE,
                reasoning_effort=REASONING_EFFORT or None,
            )
        assert len(modelOuts) == NUM_SAMPLES_PER_TASK
        responses = []
        for modelOutIndx, modelOut in enumerate(modelOuts):
            if modelOut is not None:
                parsedModelOut = extract_fl_proof(modelOut)
                if len(parsedModelOut.strip()) == 0:
                    parsedModelOut = "ERROR [No text within tags]"
            else:
                parsedModelOut = "ERROR [No output returned]"
            responses.append(modelOut)
            with open(LOGFile, "a") as f:
                f.write(f"Generated output# {modelOutIndx}/{NUM_SAMPLES_PER_TASK}:" + "\n")
                #f.write(f"modelOut: {modelOut}" + "\n")
                f.write(f"modelOut: {str(modelOut)}" + "\n\n")
                f.write("-------------------------------------\n")
                f.write(f"parsedModelOut: {parsedModelOut}" + "\n\n")

        assert len(responses) == NUM_SAMPLES_PER_TASK

        if all(is_api_call_failure(r) for r in responses):
            consecutive_row_failures += 1
            with open(LOGFile, "a") as f:
                f.write(
                    f"All {NUM_SAMPLES_PER_TASK} API calls failed for row {dataNum}; "
                    f"skipping this row only (consecutive_row_failures="
                    f"{consecutive_row_failures}/{MAX_CONSECUTIVE_ROW_FAILURES}).\n"
                )
                f.write("=====================================\n\n")
            print(
                f"All API calls failed for row {dataNum}; skipping this row "
                f"only (consecutive_row_failures={consecutive_row_failures}/"
                f"{MAX_CONSECUTIVE_ROW_FAILURES})."
            )
            if consecutive_row_failures >= MAX_CONSECUTIVE_ROW_FAILURES:
                print(
                    f"{MAX_CONSECUTIVE_ROW_FAILURES} consecutive rows failed "
                    "-- backend likely down; stopping inference for this dataset."
                )
                break
            continue

        consecutive_row_failures = 0
        # Fill only EMPTY slots. ~25% of individual completions come back empty (with
        # reasoning_effort=high a sample can spend its whole budget on reasoning and
        # return no content), so a retry must not clobber samples that already worked --
        # overwriting could take a row from 3 good samples down to 2.
        for trialNum in range(1, NUM_SAMPLES_PER_TASK+1):
            fresh = responses[trialNum - 1] if trialNum - 1 < len(responses) else ""
            if not (dataItem.get(f"LLM_Output#{trialNum}") or "").strip():
                dataItem[f"LLM_Output#{trialNum}"] = fresh
        # INFERENCE_DONE must mean DONE. Marking a row complete with 1 of 4 samples made
        # resume skip it forever, so pass@4 was silently computed over rows that only had
        # pass@1 data. 103 of 211 rows were in that state before this fix.
        n_filled = sum(1 for k in range(1, NUM_SAMPLES_PER_TASK+1)
                       if (dataItem.get(f"LLM_Output#{k}") or "").strip())
        dataItem["INFERENCE_DONE"] = "yes" if n_filled >= NUM_SAMPLES_PER_TASK else "partial"
        dataItem["INFERENCE_SAMPLES"] = n_filled

        saveJsonl(listOfDataDict, final_save_path)

        with open(LOGFile, "a") as f:
            f.write("Wrote all LLM outputs!!\n")
            f.write("=====================================\n\n")

    inference_run_end = datetime.now().isoformat(timespec="seconds")
    with open(LOGFile, "a") as f:
        f.write(f"{INFERENCE_LOG_END_MARKER} {inference_run_end}\n")

    print("Inference and saving complete.")
    return


if __name__ == "__main__":
    args = parse_args()
    NUM_SAMPLES_PER_TASK = args.num_samples_per_task
    MAX_OUTPUT_TOKENS = args.max_output_tokens
    TEMPERATURE = args.temperature
    REASONING_EFFORT = args.reasoning_effort.strip()
    model_id = args.model_id
    api_model_id = (args.api_model_id or args.model_id).strip()
    output_model_name = args.output_model_name.strip()
    methodTag = args.method_tag
    eval_dir = args.eval_dir
    datasetPath = args.dataset_path
    useExamplesInPrompt = bool(args.use_examples_in_prompt)
    INFERENCE_BACKEND = args.inference_backend
    CLAUDE_MAX_TURNS = args.claude_max_turns
    OPENAI_REASONING_EFFORT = args.openai_reasoning_effort
    CODEX_SANDBOX = args.codex_sandbox
    CODEX_WORKSPACE_DIR = args.codex_workspace_dir.strip()
    CODEX_KEEP_WORKSPACES = bool(args.codex_keep_workspaces)
    API_BASE = args.api_base
    API_KEY = args.api_key
    SAMPLES_STRATEGY = args.samples_strategy
    START_ROW = args.start_row
    END_ROW = args.end_row

    if INFERENCE_BACKEND == "openai" and not API_BASE:
        raise SystemExit("ERROR: --api_base is required when --inference_backend=openai")
    if INFERENCE_BACKEND == "aristotle":
        api_key = os.getenv("ARISTOTLE_API_KEY")
        if not api_key:
            raise SystemExit("ERROR: ARISTOTLE_API_KEY is not set in the environment")
        try:
            import aristotlelib  # noqa: F401
        except ImportError:
            raise SystemExit(
                "ERROR: aristotlelib is not installed. Run: pip install aristotlelib"
            ) from None
        aristotlelib.set_api_key(api_key)
    if INFERENCE_BACKEND in ("claude_chat", "claude_code"):
        ensure_claude_backend_ready()
    if INFERENCE_BACKEND == "codex_code":
        ensure_codex_backend_ready()
    if INFERENCE_BACKEND == "numina_code":
        from numina_sdk_utils import ensure_numina_backend_ready

        ensure_numina_backend_ready()
    if INFERENCE_BACKEND == "opengauss":
        ensure_opengauss_backend_ready()

    print(f"Samples: {NUM_SAMPLES_PER_TASK}, Model: {model_id}")
    if api_model_id != model_id:
        print(f"API model id: {api_model_id}")
    if output_model_name:
        print(f"Output file prefix: {output_model_name}")
    print(f"Eval dir: {eval_dir}, Dataset: {datasetPath}, Use examples: {useExamplesInPrompt}")
    print(f"Inference backend: {INFERENCE_BACKEND}")
    if INFERENCE_BACKEND == "openai":
        print(f"API base: {API_BASE}, Samples strategy: {SAMPLES_STRATEGY}")
    if INFERENCE_BACKEND == "claude_code":
        print(f"Claude max turns: {CLAUDE_MAX_TURNS}")
    if INFERENCE_BACKEND == "openai_api":
        print(f"OpenAI reasoning effort: {OPENAI_REASONING_EFFORT}")
    if INFERENCE_BACKEND == "codex_code":
        print(
            f"Codex sandbox: {CODEX_SANDBOX} "
            f"workspace_dir: {CODEX_WORKSPACE_DIR or '(tempdir)'} "
            f"keep_workspaces: {CODEX_KEEP_WORKSPACES}"
        )

    inference_on_dataset()