"""Shared constants for distillation: model IDs, API config, and prompt templates."""

DEFAULT_LOCAL_MODEL = "AI-MO/Kimina-Prover-Distill-8B"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_REQUEST_TIMEOUT_S = 240
OPENROUTER_MAX_RETRIES = 0
DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v3.2"
OPENROUTER_MODEL_PRESETS = {
    "deepseek-v3.2": "deepseek/deepseek-v3.2",
    "deepseek-prover-v2": "deepseek/deepseek-prover-v2",
    "gpt-5.3-codex": "openai/gpt-5.3-codex",
    "claude-sonnet-4.6": "anthropic/claude-sonnet-4.6",
    "gemini-3-flash-preview": "google/gemini-3-flash-preview",
    "gemini-3.1-pro-preview": "google/gemini-3.1-pro-preview",
    "nemotron": "nvidia/nemotron-3-super-120b-a12b:free",
}
OPENROUTER_RATE_LIMIT_BACKOFF_S = [10, 30, 60, 120]

# Self-hosted vLLM endpoint: the per-request HTTP timeout scales with the output
# cap rather than being flat, so raising MAX_OUTPUT_TOKENS cannot silently push
# worst-case generation past the timeout. See pipeline._vllm_timeout_s.
VLLM_REQUEST_TIMEOUT_FLOOR_S = 900.0
VLLM_SECONDS_PER_OUTPUT_TOKEN = 0.22

# Claude CLI teacher: shells out to the local `claude` binary, authenticated via
# a Claude subscription (Max/Pro OAuth session from `claude login`/`claude setup-token`)
# instead of a billed API key.
DEFAULT_CLAUDE_CLI_MODEL = "opus"
CLAUDE_CLI_REQUEST_TIMEOUT_S = 900

# Reasoning effort for the claude_cli teacher. Empty = don't pass --effort at all,
# leaving the CLI's built-in default. That is what the original claude_opus traces
# were generated with, so it stays the default here for run-to-run comparability.
# Setting "low" is far cheaper (~10k -> ~600 output tokens/example, since ~95% of
# default-effort output is invisible thinking) but changes generation behaviour, so
# it must not be mixed into an existing result set.
DEFAULT_CLAUDE_CLI_EFFORT = ""
CLAUDE_CLI_EFFORT_LEVELS = ["default", "low", "medium", "high", "xhigh", "max"]

# Retry/backoff for transient `claude` CLI failures (rate limits, overload, 5xx).
# Subscription rate limits refill on a rolling window, so waits are minutes not seconds.
CLAUDE_CLI_MAX_RETRIES = 5
CLAUDE_CLI_RETRY_BACKOFF_S = [30, 60, 180, 300, 600]
# A 5-hour/weekly *usage limit* (as opposed to a short rate limit) reports a reset time.
# Waiting that out can take hours, so cap how long a single call is willing to sleep.
CLAUDE_CLI_MAX_USAGE_LIMIT_WAIT_S = 3600
# Substrings identifying a retryable failure in the CLI's error text (lowercased).
CLAUDE_CLI_RETRYABLE_MARKERS = (
    "rate limit",
    "rate_limit",
    "usage limit",
    "429",
    "overloaded",
    "server error",
    "internal server error",
    "500",
    "502",
    "503",
    "529",
    "timeout",
    "timed out",
    "connection error",
    "econnreset",
    "network",
    "temporarily unavailable",
)

TEACHER_SYSTEM_PROMPT = "You are an expert in mathematics and proving theorems in Lean 4."

TEACHER_USER_PROMPT_PREFIX = (
    "Your task is to take as input an informal theorem-proof pair in natural language and "
    "produce a formal Lean 4 theorem-proof pair.\n\n"
    "You MUST begin your response with a <think> block containing your chain-of-thought reasoning. "
    "This block is required for every response — do not skip it or leave it empty. "
    "Use it to reason about the appropriate Mathlib definitions, proof strategy, and name choices "
    "before writing the Lean code. Then produce the final Lean 4 theorem and proof that compiles "
    "under Lean 4 (version 4.23.0). Include all necessary imports/header. "
    "Use standard Mathlib conventions when needed.\n\n"
    "Name hygiene requirements:\n"
    "- Prefer canonical Mathlib names exactly as declared in imported modules.\n"
    "- Do not invent namespace prefixes or theorem names.\n"
    "- Use fully qualified names for predicates when needed (e.g., IsPrimePow n, not n.IsPrimePow).\n"
    "- Use dot notation only when you are certain the declaration is in that namespace.\n"
    "- If unsure, avoid dot notation and use the exact constant name plus suitable imports/open statements.\n\n"
    "{exampleInPrompt}\n\n"
    "Here is the actual informal theorem and proof in natural language:\n"
)

TEACHER_USER_PROMPT_FALLBACK_PAIR = (
    "<informal_statement>\n"
    "{informal_statement}\n"
    "</informal_statement>\n\n"
    "<informal_proof>\n"
    "{informal_proof}\n"
    "</informal_proof>\n\n"
)

TEACHER_USER_PROMPT_SUFFIX = (
    "Return the corresponding Lean 4 theorem-proof pair strictly in this format:\n\n"
    "The <think> block is required and must not be omitted.\n\n"
    "<think>\n"
    "(Concise chain-of-thought for formalization)\n"
    "</think>\n"
    "<formal_proof>\n"
    "```lean4\n"
    "(Provide the complete Lean 4 code here including all necessary imports/header)\n"
    "```\n"
    "</formal_proof>"
)

# Mathlib package dependency names used when constructing LEAN_PATH.
MATHLIB_DEPS = [
    "batteries",
    "Qq",
    "aesop",
    "proofwidgets",
    "importGraph",
    "LeanSearchClient",
    "plausible",
    "Cli",
]
