#!/usr/bin/env python3
"""Let `_verl_strip_modules` be set from the HF CONFIG, not only as a model attribute.

THE PROBLEM. `Mistral3ForConditionalGeneration` carries a Pixtral vision tower and a
multimodal projector that this run never executes: every prompt is text, and the rollout
engine is started with `limit_mm_per_prompt: {"image": 0}` precisely so vLLM does not profile
with a dummy image. The parameters are still there, still wrapped by FSDP2 -- and FSDP2
creates a parameter's `_unsharded_param` lazily, when its group is all-gathered during the
FORWARD. A group that never runs never gets one, and the backward callback then walks every
group unconditionally:

    File "torch/distributed/fsdp/_fully_shard/_fsdp_param.py", line 807,
      in to_accumulated_grad_if_needed
        or self._unsharded_param.grad is None
    AttributeError: 'FSDPParam' object has no attribute '_unsharded_param'

which fails the whole `update_actor`, not one sample. Measured, job 955413 -- the first run
that ever reached backprop.

THE FIX IS verl's OWN. `transformer_impl.py:266` already deletes sub-modules named by
`_verl_strip_modules` ("e.g. talker / code2wav for Qwen3-Omni Thinker-only training") --
exactly this situation, for a different model. It only looks on the MODEL OBJECT, and nothing
in a checkpoint or a config can put an attribute there, so the mechanism is unreachable for a
model verl does not special-case. Reading the HF config as well makes it reachable through
`model.override_config`, which is the one channel this project already has into it.

WHY STRIPPING IS SAFE HERE, and not merely convenient:
  * the LoRA target regex already excludes `vision_tower`, so no adapter is attached to it
  * `limit_mm_per_prompt: {"image": 0}` means no image ever reaches the model
  * the trainer and the rollout engine do not have to agree on it: vLLM loads the checkpoint
    from disk (or receives weights through the sync) and keeps its own vision tower; this only
    removes the modules from the FSDP-wrapped ACTOR
It also saves the memory and the wrap-policy entries the tower would otherwise occupy.

IDEMPOTENT; `--check` reports without writing so `verify` can assert it before a reservation.
"""
import argparse
import pathlib
import sys

MARKER = "# [rlhevo] also honour _verl_strip_modules from the HF config"

OLD = """                _strip_list = getattr(module, "_verl_strip_modules", [])
                for attr in _strip_list:
                    if hasattr(module, attr):
                        delattr(module, attr)
                        logger.info(f"Stripped unused sub-module '{attr}' to reduce memory")
"""

# A PLAIN string with a placeholder, deliberately NOT an f-string: the replacement CONTAINS
# f-strings of its own (`f"...{attr}..."`), and interpolating this one would consume their
# braces and fail with `NameError: name 'attr' is not defined`.
NEW = """                __MARKER__, and resolve DOTTED paths.
                # Two gaps upstream. First, the attribute can only be set by verl itself, so a
                # model it does not special-case cannot reach this mechanism at all; the HF
                # config CAN be set, through `model.override_config`. Second, the loop does a
                # flat `hasattr(module, attr)` and SILENTLY SKIPS anything nested -- for
                # `Mistral3ForConditionalGeneration` the tower is at `model.vision_tower`, not
                # `vision_tower`, so a correct-looking entry stripped nothing and the FSDP2
                # backward failure it exists to prevent came back unchanged (job 955427).
                _strip_list = list(getattr(module, "_verl_strip_modules", []) or [])
                _strip_list += [
                    m for m in (getattr(self.model_config.hf_config, "_verl_strip_modules", []) or [])
                    if m not in _strip_list
                ]
                for attr in _strip_list:
                    _owner, _, _leaf = attr.rpartition(".")
                    _parent = module
                    for _part in (_owner.split(".") if _owner else []):
                        _parent = getattr(_parent, _part, None)
                        if _parent is None:
                            break
                    if _parent is not None and hasattr(_parent, _leaf):
                        delattr(_parent, _leaf)
                        logger.info(f"Stripped unused sub-module '{attr}' to reduce memory")
                    else:
                        logger.warning(f"_verl_strip_modules names '{attr}', which this model "
                                       f"does not have; nothing stripped")
""".replace("__MARKER__", MARKER)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="path to verl/workers/engine/fsdp/transformer_impl.py")
    ap.add_argument("--check", action="store_true", help="report only; change nothing")
    a = ap.parse_args()

    p = pathlib.Path(a.path)
    if not p.is_file():
        print(f"FAIL transformer_impl.py not found: {p}")
        return 2
    s = p.read_text()

    if MARKER in s:
        print(f"OK   already patched: {p}")
        return 0
    if a.check:
        print(f"FAIL NOT patched: {p}\n"
              f"     the unused vision tower will break FSDP2's backward with "
              f"\"'FSDPParam' object has no attribute '_unsharded_param'\"")
        return 1
    if s.count(OLD) != 1:
        print(f"FAIL anchor not found exactly once in {p} -- verl's source has moved.")
        return 3

    p.with_suffix(".py.rlhevo-orig-strip").write_text(s)
    p.write_text(s.replace(OLD, NEW))
    print(f"OK   patched {p}  (original kept beside it as .py.rlhevo-orig-strip)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
