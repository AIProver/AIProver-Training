"""Shared in-process HF chat generation for the LLM-judge comparison columns.

Both judge scripts (`scripts/judge_formalrx.py`, `scripts/judge_roundtrip.py`) load a
local instruct model and sample greedily. Factored here so the loading, chat-template
and truncation behaviour is identical across columns — a judge comparison is only
meaningful if the only thing that differs between them is the prompt.

Mirrors the loader in `scripts/beq/run_grader.py` (bf16, `device_map="auto"`).
"""
from __future__ import annotations

from typing import Callable


def build_chat_generate(model_id: str, max_new_tokens: int = 1024,
                        enable_thinking: bool = False,
                        max_input_tokens: int = 8192) -> Callable[[list[dict]], str]:
    """Return ``gen(messages) -> text`` for a local HF instruct model.

    ``enable_thinking=False`` matters for Qwen3-family models (FormalRx-8B is one):
    their chat template defaults to emitting a reasoning block, and FormalRx's own
    evaluation protocol puts all models in "standard output mode" so the structured
    answer can be parsed reliably. Older templates reject the kwarg, so it is applied
    defensively.

    Greedy decoding (``do_sample=False``) keeps the column reproducible; a judge that
    changes its mind between runs cannot be cross-tabbed against a kernel certificate.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    # LARK-Lab/FormalRx-8b ships no chat_template despite being a Qwen3-8B SFT with the
    # ChatML special tokens (`<|im_start|>` / `<|im_end|>`). Without this, the first
    # apply_chat_template call raises and the whole judge shard dies on record 0. Fall
    # back to the plain ChatML layout the model's tokens imply.
    if not getattr(tok, "chat_template", None):
        tok.chat_template = (
            "{% for message in messages %}"
            "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + "
            "'<|im_end|>' + '\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()

    def gen(messages: list[dict]) -> str:
        try:
            text = tok.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True,
                                           enable_thinking=enable_thinking)
        except TypeError:
            text = tok.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True)
        enc = tok(text, return_tensors="pt", truncation=True,
                  max_length=max_input_tokens).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

    return gen
