"""Frozen base + LoRA + projection head + a trainable [PRED] embedding.

Trainable: LoRA A/B on the MLA attention projections, the [PRED] row, and g. Everything
else, including 116B of experts, is frozen. `build`, `load_base`, `ATTN_TARGETS`, the
`adapter/` directory and `heads.pt` are used by the RL merge; keep their names and signatures.
"""

import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Leanstral's MLA projections, as suffixes: the default, which the paper's SAM used.
ATTN_TARGETS = ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"]

# Anchored form for the canonical checkpoint, which ships a Pixtral vision tower: bare
# `o_proj` also matches 24 vision modules, and RL strips model.vision_tower before sharding,
# so an adapter naming them would reference modules that do not exist there. PEFT treats
# target_modules as a regex ONLY when it is a str.
ATTN_PATTERN = r"(?!.*vision_tower).*\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)"

# The attention projections of any architecture: the standard q/k/v/o names and the MLA names,
# never a vision tower. Passed as SAM_TARGETS for a model other than Leanstral (e.g. Nemotron).
ANY_ATTN_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", *ATTN_TARGETS[:4]]
ANY_ATTN_PATTERN = r"(?!.*(vision_tower|visual)).*\.(" + "|".join(ANY_ATTN_TARGETS) + ")"

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def lora_targets(targets):
    """-> what PEFT should receive: a regex str, or a list of name suffixes. argparse
    nargs='*' always yields a list, so a lone pattern is passed through as a string.
    The default is the anchored pattern: bare suffixes would put LoRA on 24 vision-tower
    `o_proj` modules that the RL side strips, and the adapter would then name modules
    that do not exist there."""
    if isinstance(targets, str):
        return targets
    if not targets:
        return ATTN_PATTERN          # the anchored default: never the vision tower
    if len(targets) == 1 and not _IDENT.match(targets[0]):
        return targets[0]
    return list(targets)


class Projection(nn.Module):
    """g: hidden -> proj_dim. Shared by both views -- one space, not two towers.

    depth=2 (the SAM recipe): hidden -> hidden -> GELU -> dim, ~19M free parameters whose only
    job is the InfoNCE term. Measured: it solves in-batch InfoNCE (pool 31) by step ~30, before
    LR warm-up ends, so little alignment gradient reaches the LoRA. depth=1: one Linear, so the
    alignment signal has to be carried by the backbone -- the exploratory arm.
    """

    def __init__(self, hidden, dim, depth=2):
        super().__init__()
        if depth == 1:
            self.net = nn.Sequential(nn.Linear(hidden, dim))
        elif depth == 2:
            self.net = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, dim))
        else:
            raise ValueError(f"proj depth must be 1 or 2, got {depth}")

    def forward(self, h):
        return self.net(h)


def text_config(cfg):
    """The text sub-config, or `cfg` itself. A composite config (Mistral3Config) keeps
    hidden_size, the MoE keys and the special-token ids under text_config and does not
    forward attribute lookups into it."""
    get = getattr(cfg, "get_text_config", None)
    return get() if callable(get) else cfg


class SAM(nn.Module):
    def __init__(self, base, tok, pred_id, proj_dim=512, proj_depth=2):
        super().__init__()
        self.base = base
        self.tok = tok
        self.pred_id = pred_id
        hidden = text_config(base.config).hidden_size
        # Pinned to the embedding device: under device_map the last hidden state can
        # surface on any card, so the head gets one fixed home and pooled vectors travel.
        self.proj = Projection(hidden, proj_dim, proj_depth).to(base.dtype).to(
            base.get_input_embeddings().weight.device)
        # The [PRED] row as a free parameter, initialised from its slot in the frozen
        # embedding matrix (a reserved token's row, or the row `pred_token_id` added).
        row = base.get_input_embeddings().weight[pred_id].detach().clone()
        self.pred_embed = nn.Parameter(row)

    @torch.no_grad()
    def materialize_pred(self):
        """Write the trained [PRED] vector into the embedding table. Training reaches
        pred_embed through a substitution; generate() looks the row up in the table, which
        otherwise still holds the untrained vector."""
        emb = self.base.get_input_embeddings().weight
        row = self.pred_embed.detach()
        try:
            from torch.distributed.tensor import DTensor, distribute_tensor
        except ImportError:
            DTensor = ()
        if isinstance(emb, DTensor):
            # Sharded table and a replicated row: an index_put_ across mixed specs raises,
            # and would be wrong anyway since the row lives on exactly one rank's shard.
            # Gather, edit, redistribute -- a COLLECTIVE, so every rank must reach it.
            if isinstance(row, DTensor):
                row = row.full_tensor()
            full = emb.full_tensor()
            full[self.pred_id] = row.to(full.dtype).to(full.device)
            new = distribute_tensor(full, emb.device_mesh, emb.placements)
            emb.to_local().copy_(new.to_local())
            del full, new
        else:
            emb[self.pred_id] = row.to(emb.dtype).to(emb.device)

    @property
    def decoder(self):
        """The text transformer, past the PEFT wrapper and any multimodal wrapper."""
        return self.base.get_base_model().get_decoder()

    @property
    def lm_head(self):
        return self.base.get_output_embeddings()

    @property
    def head_device(self):
        return self.proj.net[0].weight.device

    def _ce_on_span(self, hidden, labels):
        """Cross entropy on SUPERVISED positions only. The full-sequence logits tensor
        (B x S x |V| in fp32, ~20 GB at S=8192) is what capped max_len; only the Lean span
        is supervised, so the unembedding runs on those positions alone. Same value as the
        full-sequence mean."""
        shift_h = hidden[:, :-1, :]                     # position p predicts token p+1
        shift_y = labels[:, 1:]
        mask = shift_y != -100
        if not mask.any():
            return hidden.sum() * 0.0
        logits = self.lm_head(shift_h[mask]).float()   # (N, |V|): the only large tensor
        return F.cross_entropy(logits, shift_y[mask].to(logits.device))

    def _embed(self, input_ids, pred_idx=None):
        e = self.base.get_input_embeddings()(input_ids)
        if pred_idx is not None:
            e = e.clone()
            rows = torch.arange(e.size(0), device=e.device)
            e[rows, pred_idx.to(e.device)] = self.pred_embed.to(e.dtype)
        return e

    def _pool(self, h, idx):
        rows = torch.arange(h.size(0), device=h.device)
        return h[rows, idx.to(h.device)].to(self.head_device)

    def forward(self, batch, need_fl=True):
        """-> (ce_loss, z_nl, z_fl). Two passes. `need_fl=False` (the lambda=0 control)
        skips the FL pass entirely."""
        emb = self._embed(batch["input_ids"], batch["pred_idx"])
        hidden = self.decoder(inputs_embeds=emb, attention_mask=batch["attention_mask"],
                              use_cache=False).last_hidden_state
        ce = self._ce_on_span(hidden, batch["labels"])
        z_nl = self.proj(self._pool(hidden, batch["pred_idx"]))
        if not need_fl:
            return ce, z_nl, None
        # FL alone, no LM head: taken from the CE forward it would attend to the NL, and
        # InfoNCE would be solvable by copying context instead of aligning meaning.
        fl_h = self.decoder(input_ids=batch["fl_ids"], attention_mask=batch["fl_mask"],
                            use_cache=False).last_hidden_state
        z_fl = self.proj(self._pool(fl_h, batch["fl_last_idx"]))
        return ce, z_nl, z_fl

    @torch.no_grad()
    def embed_nl(self, texts, max_len=2048, device="cuda", instruction="", batch_size=32,
                 append_pred=True, head=True):
        """z_NL for retrieval: the SAME prompt as training, then [PRED], take its state.
        Batched and left-padded, so the pooled position is the last one of every row.

        append_pred=False: the untrained base never saw [PRED]; pool its last prompt token
        instead. head=False: return the pooled hidden state itself, not g(.), so the base, a
        lambda=0 arm (whose head receives no gradient) and the lambda>0 arms are compared in
        one space."""
        from .collate import prompt_ids
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        out = []
        for i in range(0, len(texts), batch_size):
            rows = [prompt_ids(self.tok, t, instruction, max_len - 1)[0] + ([self.pred_id] if append_pred else [])
                    for t in texts[i:i + batch_size]]
            n = max(len(r) for r in rows)
            ids = torch.tensor([[pad] * (n - len(r)) + r for r in rows], device=device)
            att = torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows], device=device)
            e = self._embed(ids, torch.full((len(rows),), n - 1, device=device) if append_pred else None)
            h = self.decoder(inputs_embeds=e, attention_mask=att, use_cache=False).last_hidden_state
            z = h[:, -1].to(self.head_device)
            out.append(self.proj(z) if head else z)
        return torch.cat(out)

    @torch.no_grad()
    def embed_fl(self, texts, max_len=2048, device="cuda", batch_size=32, head=True):
        """z_FL: the last real token of the Lean alone. Batched, right-padded, pooled at
        each row's own last index -- exactly what the training pass does. head=False returns
        the pooled hidden state (see embed_nl)."""
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        out = []
        for i in range(0, len(texts), batch_size):
            rows = [self.tok(t, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
                    for t in texts[i:i + batch_size]]
            n = max(len(r) for r in rows)
            ids = torch.tensor([r + [pad] * (n - len(r)) for r in rows], device=device)
            att = torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows], device=device)
            last = torch.tensor([len(r) - 1 for r in rows], device=device)
            h = self.decoder(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            z = self._pool(h, last)
            out.append(self.proj(z) if head else z)
        return torch.cat(out)


def max_memory_map(gpu_mem=None, cpu_mem=None):
    """accelerate's `max_memory` for `device_map="auto"`.

    One process: every visible GPU up to `gpu_mem`, the rest of the base in host RAM up to
    `cpu_mem`, streamed to the GPU layer by layer. Under data parallelism each rank owns
    exactly one GPU, so the map names only that device; without this, two ranks on one node
    would each spread
    their copy of the base over both GPUs. None = no limit (single process only)."""
    from . import dist as D
    if not torch.cuda.is_available():
        return {"cpu": cpu_mem} if cpu_mem else None
    if D.world() > 1:
        dev = torch.cuda.current_device()
        gpu_mem = gpu_mem or f"{int(torch.cuda.mem_get_info(dev)[1] / 2**30) - 8}GiB"
        return {dev: gpu_mem, "cpu": cpu_mem or "1024GiB"}
    if not gpu_mem and not cpu_mem:
        return None
    mm = {i: gpu_mem for i in range(torch.cuda.device_count())} if gpu_mem else {}
    if cpu_mem:
        mm["cpu"] = cpu_mem
    return mm


def placement(model):
    """Where the layers landed: {'gpu': n, 'cpu': n, 'disk': n}. Disk means max_memory was
    too small and accelerate silently spilled to disk offload -- refuse to train on that."""
    dm = getattr(model, "hf_device_map", None) or {}
    out = {"gpu": 0, "cpu": 0, "disk": 0}
    for dev in dm.values():
        out["disk" if dev == "disk" else "cpu" if dev == "cpu" else "gpu"] += 1
    return out


def drop_page_cache(path):
    """Drop the page cache of the checkpoint shards after load, so it is not evicted later
    under GPU memory pressure (on GH200 the HBM is a NUMA node)."""
    import os
    for f in Path(path).glob("*.safetensors"):
        try:
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass


def load_base(path, dtype=torch.bfloat16, device_map=None, experts_impl=None, max_memory=None,
              tp_plan=None):
    """The base model, by AutoModel or by the config's own architecture class.

    The MoE kernel is NOT selected here: the composite Mistral3 wrapper hard-raises on an
    `experts_implementation` kwarg, so it is set post-load on the DeepseekV3 text sub-model
    instead (train.py, via set_experts_implementation). `experts_impl` is
    accepted for signature compatibility but ignored. `max_memory` (see max_memory_map)
    lets the base overflow into host RAM.
    """
    kw = {"dtype": dtype}
    if tp_plan:
        # Tensor parallelism, and NOT alongside device_map/max_memory: transformers shards
        # the model over the process group itself and every rank holds its own slice
        # resident. The config's base_model_tp_plan covers the 116B of routed experts
        # (packed_colwise / rowwise / moe_tp_experts); MLA attention, the embeddings and
        # lm_head stay replicated -- which is where LoRA goes, so adapters stay plain
        # tensors and save/merge are unchanged.
        kw["tp_plan"] = tp_plan
    else:
        if device_map:
            kw["device_map"] = device_map
        if max_memory:
            kw["max_memory"] = max_memory
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
    except ValueError:
        cfg = AutoConfig.from_pretrained(path)
        names = cfg.architectures or []
        cls = getattr(transformers, names[0], None) if names else None
        if cls is None:
            raise
        model = cls.from_pretrained(path, **kw)
    if tp_plan:
        return model
    if placement(model)["disk"]:
        raise RuntimeError(f"accelerate spilled {placement(model)['disk']} modules to DISK offload; "
                           "raise --cpu-mem / --gpu-mem, the base must live in GPU + host RAM")
    return model


_EOS_NAMES = ("</s>", "<|endoftext|>", "<|im_end|>", "<eos>")
_BOS_NAMES = ("<s>", "<|startoftext|>", "<bos>")
_PAD_NAMES = ("<pad>", "<|pad|>", "[PAD]")


def resolve_special_ids(tok, config=None):
    """Ensure tok.bos/eos/pad ids are set. -> (eos, pad, bos).

    Tekken loaded through AutoTokenizer sets NONE of them. Without EOS the model never
    learns to stop; without BOS the chat template's `{{ bos_token }}` renders EMPTY and
    every prompt starts one token off from how the model was trained and how vLLM
    (mistral tokenizer mode, on the RL side) serves it.
    """
    # Only a CONTROL token counts: in a byte-level vocabulary such as Qwen's, `<s>` is ordinary
    # text, and taking it as BOS would prepend a word to every prompt. A tokenizer that lists no
    # special or added tokens at all keeps the plain lookup.
    control = set(getattr(tok, "all_special_tokens", []) or []) | set(
        (tok.get_added_vocab() if hasattr(tok, "get_added_vocab") else {}) or {})

    def by_name(names):
        for n in names:
            if control and n not in control:
                continue
            i = tok.convert_tokens_to_ids(n)
            if i is not None and i >= 0:
                return i
        return None

    def from_config(attr):
        v = getattr(config, attr, None) if config is not None else None
        return v[0] if isinstance(v, (list, tuple)) and v else v

    # Order: the tokenizer's attribute, then the token NAMES in its vocabulary, then the
    # config. The vocabulary is ground truth; a converted checkpoint's config can carry
    # someone else's defaults (the fused HF Leanstral config says bos=0, eos=1, while its
    # own tekken vocabulary has <s>=1, </s>=2 -- training on that eos would teach the model
    # to end every answer with BOS, and generation would never stop).
    eos = tok.eos_token_id
    if eos is None:
        eos = by_name(_EOS_NAMES)
    if eos is None:
        eos = from_config("eos_token_id")
    if eos is None:
        raise ValueError("cannot resolve an EOS id for this tokenizer")

    bos = tok.bos_token_id
    if bos is None:
        bos = by_name(_BOS_NAMES)
    if bos is None:
        bos = from_config("bos_token_id")

    pad = tok.pad_token_id
    if pad is None:
        pad = by_name(_PAD_NAMES)
    if pad is None:
        pad = from_config("pad_token_id")
    if pad is None:
        pad = eos                       # masked out anyway; only consistency matters

    for name, got in (("eos_token_id", eos), ("bos_token_id", bos)):
        want = from_config(name)
        if want is not None and got is not None and want != got:
            print(f"[sam] WARNING config.{name}={want} disagrees with the tokenizer ({got}); "
                  "using the tokenizer", flush=True)

    tok.eos_token = tok.convert_ids_to_tokens(eos)
    tok.pad_token = tok.convert_ids_to_tokens(pad)
    if bos is not None:
        tok.bos_token = tok.convert_ids_to_tokens(bos)
    tok.eos_token_id, tok.pad_token_id, tok.bos_token_id = eos, pad, bos
    return eos, pad, bos


def pred_token_id(tok, base, pred_token):
    """The [PRED] anchor's id. A reserved token of the vocabulary is used as is; otherwise the
    token is added as a special token, and the embedding tables grow only if its id falls
    outside them. Deterministic, so `build` and `load` agree on the id."""
    pid = tok.convert_tokens_to_ids(pred_token)
    if pid is None or pid == tok.unk_token_id:
        tok.add_special_tokens({"additional_special_tokens": [pred_token]})
        pid = tok.convert_tokens_to_ids(pred_token)
    if pid >= base.get_input_embeddings().weight.shape[0]:
        base.resize_token_embeddings(pid + 1)
    return pid


def build(model_path, pred_token, lora_r=32, lora_alpha=64, lora_dropout=0.05,
          targets=None, proj_dim=512, dtype=torch.bfloat16, device_map=None,
          experts_impl=None, max_memory=None, tp_plan=None, grad_checkpoint=True, proj_depth=2):
    """-> (SAM, n_lora_params). Signature is used by the RL merge."""
    tok = AutoTokenizer.from_pretrained(model_path)
    base = load_base(model_path, dtype, device_map, experts_impl, max_memory, tp_plan)
    pred_id = pred_token_id(tok, base, pred_token)
    resolve_special_ids(tok, text_config(base.config))
    text_config(base.config).use_cache = False
    # Gradient checkpointing trades memory for a REPLAYED forward in the backward. Under
    # tensor parallelism that replay is not free compute, it is a second full set of the
    # per-expert collectives -- thousands of cross-node round-trips per micro-batch. With
    # the base sharded there is memory to spare (measured: 32 GiB resident, ~60 GiB free,
    # ~6 GiB of activations), so the trade is the wrong way round and this turns it off.
    if grad_checkpoint:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    resolved = lora_targets(targets)
    cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                     target_modules=resolved, bias="none", task_type="CAUSAL_LM")
    base = get_peft_model(base, cfg)
    materialize_offloaded_adapters(base)
    n_lora = sum(p.numel() for p in base.parameters() if p.requires_grad)
    if n_lora == 0:
        names = {n.split(".")[-1] for n, _ in base.named_modules()}
        raise ValueError(f"LoRA matched no modules for {resolved!r}; leaf names include "
                         f"{sorted(names)[:40]}")
    return SAM(base, tok, pred_id, proj_dim, proj_depth), n_lora


def materialize_offloaded_adapters(peft_model, device=None):
    """LoRA matrices injected into layers that accelerate offloads to host RAM are created
    on those layers' 'meta' device (PEFT moves each adapter to its base layer's device),
    so the first backward fails with "expected device meta but got cuda". The hooks only
    manage the frozen base weights; the trainable adapters must live on the GPU
    permanently. Allocate them there and re-run PEFT's own initialisation (A kaiming,
    B zeros). A no-op when nothing is offloaded."""
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    fixed = 0
    for name, module in peft_model.named_modules():
        if not hasattr(module, "lora_A"):
            continue
        for adapter in list(module.lora_A.keys()):
            subs = [module.lora_A[adapter], module.lora_B[adapter]]
            if any(p.device.type == "meta" for sub in subs for p in sub.parameters()):
                for sub in subs:
                    sub.to_empty(device=device)
                module.reset_lora_parameters(adapter, True)
                fixed += 1
    if fixed:
        print(f"[sam] materialized {fixed} LoRA adapters on {device} (their base layers are "
              "offloaded to host RAM)", flush=True)
    return fixed


def save_trainable(sam, out_dir):
    """adapter/ (standard PEFT) + heads.pt ({'proj', 'pred_embed'}). Both are required by
    the RL merge: the [PRED] row is part of the tuning and is not inside the adapter.

    Atomic: each artefact is written beside its target and renamed into place, so a job
    killed mid-write (a walltime, a watchdog) leaves the previous complete checkpoint, never
    a truncated one -- which a dependency-chained resume would otherwise load and die on.
    """
    import os
    import shutil
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_adapter = out_dir / "adapter.tmp"
    shutil.rmtree(tmp_adapter, ignore_errors=True)
    sam.base.save_pretrained(tmp_adapter)
    final_adapter = out_dir / "adapter"
    if final_adapter.exists():
        old = out_dir / "adapter.old"
        shutil.rmtree(old, ignore_errors=True)
        os.rename(final_adapter, old)
        os.rename(tmp_adapter, final_adapter)
        shutil.rmtree(old, ignore_errors=True)
    else:
        os.rename(tmp_adapter, final_adapter)
    tmp_heads = out_dir / "heads.pt.tmp"
    torch.save({"proj": {k: v.detach().cpu() for k, v in sam.proj.state_dict().items()},
                "pred_embed": sam.pred_embed.detach().cpu()}, tmp_heads)
    os.replace(tmp_heads, out_dir / "heads.pt")
    return out_dir


def load(ckpt_dir, model_path, pred_token, proj_dim=512, dtype=torch.bfloat16,
         device_map=None, experts_impl=None, max_memory=None, tp_plan=None, proj_depth=2,
         require_trained=True):
    """Reattach a trained checkpoint (adapter/ + heads.pt) to its base, ready to generate.
    Both halves are required: an adapter without its heads gives random z_NL/z_FL.

    REFUSES a partial or foreign adapter. PEFT loads with strict=False and only warns on
    missing keys; because LoRA B is zero-initialised, a missing module degrades silently to
    the base model -- an eval that would read as "the adapter did not help" with no error
    anywhere. So the load result is checked and every tensor must be finite. With
    `require_trained` (the default, and what every eval uses) at least one lora_B must also be
    non-zero -- proof the weights were trained, not initialised; a round-trip test of an
    untrained adapter passes False.
    """
    from peft import PeftConfig
    ckpt_dir = Path(ckpt_dir)
    tok = AutoTokenizer.from_pretrained(model_path)
    base = load_base(model_path, dtype, device_map, experts_impl, max_memory, tp_plan)
    pred_id = pred_token_id(tok, base, pred_token)
    resolve_special_ids(tok, text_config(base.config))
    text_config(base.config).use_cache = True
    adapter_dir = ckpt_dir / "adapter"
    cfg = PeftConfig.from_pretrained(adapter_dir)
    base = PeftModel(base, cfg, adapter_name="default")
    res = base.load_adapter(str(adapter_dir), adapter_name="default")
    missing = [k for k in getattr(res, "missing_keys", []) if "lora_" in k]
    unexpected = list(getattr(res, "unexpected_keys", []))
    if missing or unexpected:
        raise RuntimeError(f"adapter at {adapter_dir} does not match this base: "
                           f"{len(missing)} missing lora keys (e.g. {missing[:3]}), "
                           f"{len(unexpected)} unexpected (e.g. {unexpected[:3]})")
    lora_b = [p for n, p in base.named_parameters() if "lora_B" in n]
    if not lora_b:
        raise RuntimeError(f"adapter at {adapter_dir} attached no LoRA modules")
    if require_trained and not any(bool(p.detach().abs().sum() > 0) for p in lora_b):
        raise RuntimeError(f"adapter at {adapter_dir}: every lora_B is zero -- untrained weights "
                           "(pass require_trained=False only for an untrained round-trip)")
    for n, p in base.named_parameters():
        if "lora_" in n and not torch.isfinite(p.detach()).all():
            raise RuntimeError(f"adapter at {adapter_dir}: non-finite values in {n}")
    sam = SAM(base, tok, pred_id, proj_dim, proj_depth)
    heads = torch.load(ckpt_dir / "heads.pt", map_location="cpu")
    sam.proj.load_state_dict(heads["proj"])                 # strict: shape/depth mismatch raises
    pe = heads["pred_embed"]
    if tuple(pe.shape) != tuple(sam.pred_embed.shape) or not torch.isfinite(pe).all():
        raise RuntimeError(f"heads.pt pred_embed is {tuple(pe.shape)}/finite={bool(torch.isfinite(pe).all())}, "
                           f"expected {tuple(sam.pred_embed.shape)}")
    sam.pred_embed.data.copy_(pe)
    sam.materialize_pred()
    return sam


def load_untrained(model_path, pred_token, proj_dim=512, dtype=torch.bfloat16,
                   device_map=None, experts_impl=None, max_memory=None, tp_plan=None,
                   proj_depth=2):
    """The base under the identical prompt: the bar every trained arm is measured against.
    LoRA B is zero-initialised, so the adapter is the identity; [PRED] is the stock row."""
    sam, _ = build(model_path, pred_token, proj_dim=proj_dim, dtype=dtype,
                   device_map=device_map, experts_impl=experts_impl, max_memory=max_memory,
                   tp_plan=tp_plan, proj_depth=proj_depth)
    text_config(sam.base.config).use_cache = True
    return sam


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def active_params(model):
    """Params touched per token -- the denominator for MoE FLOPs and MFU. Expert weights
    are scaled by the routing ratio; everything else counts in full."""
    cfg = text_config(getattr(model, "config", None) or model.base.config)
    n_exp = next((getattr(cfg, a) for a in ("n_routed_experts", "num_local_experts", "num_experts")
                  if getattr(cfg, a, None)), None)
    k = getattr(cfg, "num_experts_per_tok", None)
    total = expert = 0
    for name, p in model.named_parameters():
        total += p.numel()
        if "expert" in name and "shared" not in name:
            expert += p.numel()
    if not (n_exp and k) or expert == 0:
        return total
    return total - expert + expert * k / n_exp
