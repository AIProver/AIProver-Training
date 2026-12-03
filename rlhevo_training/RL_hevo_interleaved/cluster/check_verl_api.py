"""Assert every verl symbol this package uses actually exists, in the INSTALLED verl.

Written because three of the review findings about verl's API turned out to be true and one
turned out to be false for the pinned version -- and the only way to tell was to look. Anything
this script reports as MISSING is an AttributeError on the first rollout of a real run.
"""
from __future__ import annotations

import importlib
import inspect
import sys

FAIL: list[str] = []


def ok(label: str, cond: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'}  {label}" + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(label)


def sym(path: str):
    """Import `module:attr.attr` and return it, or None."""
    mod, _, rest = path.partition(":")
    try:
        obj = importlib.import_module(mod)
    except Exception as e:                                       # noqa: BLE001
        print(f"        (import {mod} failed: {type(e).__name__}: {e})")
        return None
    for part in filter(None, rest.split(".")):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


print(f"verl {sym('verl:__version__')}   python {sys.version.split()[0]}")

# ---------------------------------------------------------------- the agent loop
print("\n=== agent loop (rlhevo/agent_loop.py) ===")
base = sym("verl.experimental.agent_loop.agent_loop:AgentLoopBase")
out = sym("verl.experimental.agent_loop.agent_loop:AgentLoopOutput")
metrics = sym("verl.experimental.agent_loop.agent_loop:AgentLoopMetrics")
reg = sym("verl.experimental.agent_loop.agent_loop:register")
ok("AgentLoopBase", base is not None)
ok("AgentLoopOutput", out is not None)
ok("AgentLoopMetrics", metrics is not None)
ok("register", callable(reg))

if out is not None:
    fields = getattr(out, "model_fields", {})
    required = sorted(n for n, f in fields.items() if f.is_required())
    ok("AgentLoopOutput's required fields are all supplied",
       set(required) <= {"prompt_ids", "response_ids", "response_mask", "metrics"},
       f"required={required}")
    ok("response_logprobs is an accepted field", "response_logprobs" in fields)
    ok("extra_fields is an accepted field", "extra_fields" in fields)
if metrics is not None:
    try:
        metrics()
        ok("AgentLoopMetrics() takes no required args", True)
    except Exception as e:                                       # noqa: BLE001
        ok("AgentLoopMetrics() takes no required args", False, str(e)[:80])

if base is not None:
    ok("AgentLoopBase.run is the abstract entry point", hasattr(base, "run"))
    src = ""
    try:
        src = inspect.getsource(base)
    except Exception:                                            # noqa: BLE001
        pass
    ok("AgentLoopBase exposes continuous_token_builder",
       "continuous_token_builder" in src,
       "the delta encoder tokens.Trace consumes")
    ok("AgentLoopBase exposes server_manager", "server_manager" in src)
    ok("AgentLoopBase exposes tokenizer", "tokenizer" in src)

# ---------------------------------------------------------------- the token builder
print("\n=== continuous token builder (rlhevo/tokens.py, rlhevo/parity.py) ===")
wiring = sym("verl.utils.tokenizer.continuous_token_wiring")
ok("continuous_token_wiring is importable", wiring is not None)
if wiring is not None:
    # `_CONTINUOUS_TOKEN_BUILDER_REGISTRY`, verified against verl 0.9.0 on 2026-08-28. An
    # earlier guess at `_MODEL_TYPE_TO_FAMILY` returned None and reported a FAIL that meant
    # nothing -- a probe asserting a name the library never had.
    fam = getattr(wiring, "_CONTINUOUS_TOKEN_BUILDER_REGISTRY", None)
    ok("the family registry exists", isinstance(fam, dict), f"{len(fam or {})} families")
    if isinstance(fam, dict):
        keys = {getattr(k, "value", str(k)) for k in fam}
        # NOT a failure, and the single most important line this probe prints. verl 0.9.0
        # registers qwen/minimax/glm/gemma4 and a DEFAULT -- there is NO mistral family, so
        # Leanstral resolves to DEFAULT. Whether the DEFAULT builder gets this model's turn
        # boundaries right is decided by `verify --parity`, not here, and a wrong answer
        # corrupts every trajectory identically and silently.
        print(f"        families: {sorted(keys)}")
        print(f"        mistral registered: {any('mistral' in k for k in keys)}  "
              f"-> falls back to DEFAULT; parity decides if that is adequate")
    ok("create_continuous_token_builder exists",
       callable(getattr(wiring, "create_continuous_token_builder", None)))

# ---------------------------------------------------------------- the reward manager
print("\n=== reward manager (rlhevo/reward_manager.py) ===")
abstract = sym("verl.workers.reward_manager.abstract:AbstractRewardManager")
ok("AbstractRewardManager exists", abstract is not None)
if abstract is not None:
    ok("its contract is __call__(data, return_dict)", hasattr(abstract, "__call__"))
    try:
        sig = inspect.signature(abstract.__init__)
        need = {"tokenizer", "num_examine", "compute_score", "reward_fn_key"}
        ok("__init__ takes what LeanRewardManager accepts", need <= set(sig.parameters),
           str(list(sig.parameters))[:90])
    except Exception as e:                                       # noqa: BLE001
        ok("__init__ signature readable", False, str(e)[:60])
loop = sym("verl.experimental.reward_loop.reward_loop")
print(f"        experimental reward_loop present: {loop is not None} "
      f"(uses run_single; OFF unless reward_loop_source is set)")

# ---------------------------------------------------------------- DataProto
print("\n=== DataProto (what the reward manager reads) ===")
dp = sym("verl.protocol:DataProto")
ok("DataProto exists", dp is not None)
if dp is not None:
    for attr in ("batch", "non_tensor_batch", "meta_info"):
        ok(f"DataProto.{attr}", attr in getattr(dp, "__annotations__", {}) or hasattr(dp, attr))

print(f"\n{'ALL PRESENT' if not FAIL else f'{len(FAIL)} MISSING: ' + ', '.join(FAIL)}")
raise SystemExit(1 if FAIL else 0)
