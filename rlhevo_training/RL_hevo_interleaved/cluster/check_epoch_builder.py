#!/usr/bin/env python3
"""Prove the agent loop encodes with the builder `verify --parity` measured.

verl resolves `mistral4` to no family, logs "falling back to the default
ContinuousTokenBuilder", and hands the agent loop one that raises on the first user turn --
or hands it None, when `data.continuous_token.enable` is off. `verify --parity` measures
`MistralContinuousTokenBuilder` instead, so without the override in
`agent_loop._continuous_token_builder` the parity result is a statement about a builder the
run never uses. This checks the seam itself, on the real tokenizer.
"""
import os
import sys

# The package is on PYTHONPATH at its real, mirrored path -- NOT bound to /pkg, because
# `config.REPO` is `parents[3]` and only resolves at the right depth.


def main() -> int:
    from transformers import AutoTokenizer
    from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder

    from rlhevo import agent_loop

    tok = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"])

    class Stub:
        """What verl hands the agent loop for a model matching no registered family."""
        tokenizer = tok
        apply_chat_template_kwargs: dict = {}
        continuous_token_builder = None

    rc = 0
    for label, have in (("None (switch off)", None),
                        ("verl's DEFAULT builder", ContinuousTokenBuilder(tok))):
        stub = Stub()
        stub.continuous_token_builder = have
        got = type(agent_loop._continuous_token_builder(stub)).__name__
        ok = got == "MistralContinuousTokenBuilder"
        rc += 0 if ok else 1
        print(f"  {'OK  ' if ok else 'FAIL'} given {label:24s} -> {got}")

    # A subclass means verl grew a real family for this model; ours must then step aside.
    class Sub(ContinuousTokenBuilder):
        pass
    stub = Stub()
    stub.continuous_token_builder = Sub(tok)
    got = type(agent_loop._continuous_token_builder(stub)).__name__
    ok = got == "Sub"
    rc += 0 if ok else 1
    print(f"  {'OK  ' if ok else 'FAIL'} given {'a real verl subclass':24s} -> {got}"
          f"{'' if ok else '   <- must defer to verl, not override it'}")

    # And it has to ENCODE. This is where verl's default raises.
    msgs = [{"role": "system", "content": "You prove Lean theorems."},
            {"role": "user", "content": "Prove 2 + 2 = 4."}]
    builder = agent_loop._continuous_token_builder(Stub())
    try:
        ids = builder.build_initial_tokens(msgs, tools=None)
        print(f"  OK   build_initial_tokens -> {len(ids)} ids")
    except Exception as e:                                          # noqa: BLE001
        rc += 1
        print(f"  FAIL build_initial_tokens: {type(e).__name__}: {e}")

    try:
        default = ContinuousTokenBuilder(tok)
        default.build_initial_tokens(msgs, tools=None)
        default.tokenize_non_assistant_incremental_messages(
            msgs, [{"role": "user", "content": "Continue."}])
        print("  NOTE verl's default did not raise on this conversation; the override is "
              "still right, but this job documents the contrast less sharply than recorded")
    except Exception as e:                                          # noqa: BLE001
        print(f"  OK   verl's default raises as recorded: {type(e).__name__}: {str(e)[:110]}")

    print(f"[epochcfg] builder failures: {rc}")
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())
