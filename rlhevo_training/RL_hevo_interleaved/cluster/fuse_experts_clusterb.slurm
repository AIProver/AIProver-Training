#!/bin/bash
#SBATCH -J rlhevo_fuse_x86
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p icx
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 03:00:00
#
# `--exclusive` AND `--mem=0`, because a one-task job on a CPU partition is given a per-core
# share of the node's memory by default, and this needs the whole node's. It builds a
# [128, 4096, 4096] bf16 tensor per layer -- 4 GiB in one allocation -- and the first attempt
# died on exactly that:
#     DefaultCPUAllocator: can't allocate memory: you tried to allocate 4294967296 bytes
# (job 3452742, after two shards had already been written). The gh partition does not need this
# because it hands over whole nodes.
#
# THE x86 TWIN of fuse_experts.slurm, on a CPU partition.
#     The work is pure host-side tensor rearrangement -- read per-expert slices, stack, write
#     -- so it needs no GPU, and `icx` schedules in minutes where `h100` is 22-of-24 allocated
#     with a queue behind it. The output must live on THIS machine's scratch because scratch is
#     per-cluster; see `policy.path_by_system`.
#
# PER-EXPERT TENSORS -> PACKED 3-D MoE EXPERTS. The inverse of `unpack_experts.slurm`, and the
# thing that makes a 213 GB ClusterA node able to train this model at all.
#
# WHY. Every memory wall this run has hit traces to ONE choice -- the per-expert layout on
# disk, made to satisfy vLLM's native loader:
#
#   host RAM   transformers wants the experts FUSED, so it re-packs 128 per layer at load.
#              `torch.stack` allocates ANONYMOUS memory, which cannot be evicted, so rank 0
#              peaks at 220.3 GB (measured, job 3451927) against a gh node's 212.75.
#   GPU        the same re-pack asks for one contiguous 93.8 GiB block, which OOMs a 95 GiB
#              GH200 even at 4-bit (job 955351).
#   ClusterB   4 ranks/node exhausted 1007 GB and reported
#              `We encountered some issues during automatic conversion of the weights`
#              alongside `DefaultCPUAllocator: can't allocate 2147483648 bytes` (job 3452098).
#
# FUSED IS transformers' NATIVE LAYOUT: no stack, no merge, so the safetensors stay mmap'd and
# FILE-BACKED -- pages the kernel can drop under pressure rather than anonymous copies. That
# is the hypothesis this checkpoint exists to test, and it is testable in one probe once built.
#
# vLLM does not lose anything: under `rollout.load_format: dummy` it never reads this directory
# at all and receives weights through the FSDP sync, which `patch_verl_merge_unfuse.py` now
# converts back to the per-expert keys its loader places.
#
# ON $SCRATCH, NOT /work. Scratch is unquota'd on both machines (686 GB used of no limit on
# ClusterA, 4.5 PB free on the filesystem), while /work has 243 GB of a 1000 GB quota left and
# already holds the per-expert copy. Scratch is per-cluster and purge-eligible, which is why
# `policy.path_by_system` exists rather than one shared path.
#
# THE LAYOUT IS TAKEN FROM THE MODELLING CODE, exactly as the unpack direction was:
#     self.gate_up_proj = nn.Parameter(torch.empty(E, 2 * I, H))
#     self.down_proj    = nn.Parameter(torch.empty(E, H, I))
#     gate, up = nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
# `F.linear(x, W)` wants W as [out, in], and `.chunk(2, dim=-1)` on the OUTPUT means rows
# [0:I] are gate and rows [I:2I] are up. So gate_up_proj[e] = cat([gate.weight, up.weight], 0).
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clusterb.env

SRC=${SRC:-/work/PROJECT/USER/leanstral_hf_pe}
DST=${DST:-/scratch/PROJECT/USER/leanstral_hf_fused}
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec "${BIND[@]}" --env PYTHONPATH="$VERLENV" "$CONTAINER")

echo "[fuse] src=$SRC"
echo "[fuse] dst=$DST"
df -h /scratch | tail -1

"${RUN[@]}" python3 -u - "$SRC" "$DST" <<'PY'
import json, shutil, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)

cfg = json.loads((src / "config.json").read_text())
tc = cfg.get("text_config", cfg)
E, I, H = int(tc["n_routed_experts"]), int(tc["moe_intermediate_size"]), int(tc["hidden_size"])
print(f"[fuse] experts={E} moe_intermediate={I} hidden={H}", flush=True)

index = json.loads((src / "model.safetensors.index.json").read_text())
wmap = index["weight_map"]
print(f"[fuse] {len(wmap)} source tensors", flush=True)

# Open every shard once and keep the handles: a layer's 384 expert tensors are spread over
# several shards, and reopening per tensor would re-read the whole checkpoint many times.
handles = {}
def _get(name):
    shard = wmap[name]
    if shard not in handles:
        handles[shard] = safe_open(str(src / shard), framework="pt")
    return handles[shard].get_tensor(name)

# Group the expert tensors by their owning module, e.g.
# `model.language_model.layers.7.mlp.experts`.
prefixes, passthrough = set(), []
for name in wmap:
    if ".mlp.experts." in name:
        prefixes.add(name.split(".mlp.experts.")[0] + ".mlp.experts")
    else:
        passthrough.append(name)
prefixes = sorted(prefixes, key=lambda p: int(p.split(".layers.")[1].split(".")[0]))
print(f"[fuse] {len(prefixes)} expert modules, {len(passthrough)} other tensors", flush=True)

t0 = time.time()
shard_no, out, out_bytes, new_map = 0, {}, 0, {}
SHARD_BYTES = 6 * 1024**3          # ~6 GiB: one layer's gate_up + down, so a layer is never split

def flush():
    global shard_no, out, out_bytes
    if not out:
        return
    shard_no += 1
    fn = f"model-{shard_no:05d}.safetensors"
    save_file(out, str(dst / fn), metadata={"format": "pt"})
    for k in out:
        new_map[k] = fn
    print(f"[fuse]   wrote {fn}  {len(out)} tensors  {out_bytes/2**30:.1f} GiB  "
          f"({time.time()-t0:.0f}s)", flush=True)
    out, out_bytes = {}, 0

def add(name, tensor):
    global out_bytes
    out[name] = tensor
    out_bytes += tensor.numel() * tensor.element_size()
    if out_bytes >= SHARD_BYTES:
        flush()

# The non-expert tensors first, unchanged.
for name in passthrough:
    add(name, _get(name))
flush()

for p in prefixes:
    gate_up = torch.empty(E, 2 * I, H, dtype=torch.bfloat16)
    down = torch.empty(E, H, I, dtype=torch.bfloat16)
    for e in range(E):
        g = _get(f"{p}.{e}.gate_proj.weight")     # [I, H]
        u = _get(f"{p}.{e}.up_proj.weight")       # [I, H]
        d = _get(f"{p}.{e}.down_proj.weight")     # [H, I]
        assert g.shape == (I, H) and u.shape == (I, H) and d.shape == (H, I), \
            f"{p}.{e}: unexpected shapes {tuple(g.shape)} {tuple(u.shape)} {tuple(d.shape)}"
        # gate rows THEN up rows -- `.chunk(2, dim=-1)` on the output splits it that way.
        gate_up[e, :I] = g
        gate_up[e, I:] = u
        down[e] = d
    add(f"{p}.gate_up_proj", gate_up)
    add(f"{p}.down_proj", down)
    flush()                                        # one layer per shard boundary
    print(f"[fuse] {p} done ({time.time()-t0:.0f}s)", flush=True)

flush()
total = sum(1 for _ in new_map)
(dst / "model.safetensors.index.json").write_text(json.dumps(
    {"metadata": {"total_size": sum(
        # recompute rather than track: cheap, and a wrong total_size breaks `from_pretrained`
        0 for _ in ())}, "weight_map": new_map}, indent=1))
# total_size must be real; safetensors headers carry the truth, so read it back.
size = 0
for fn in sorted(set(new_map.values())):
    with safe_open(str(dst / fn), framework="pt") as f:
        for k in f.keys():
            t = f.get_slice(k)
            n = 1
            for d_ in t.get_shape():
                n *= d_
            size += n * 2
(dst / "model.safetensors.index.json").write_text(json.dumps(
    {"metadata": {"total_size": size}, "weight_map": new_map}, indent=1))

for f in ("config.json", "generation_config.json", "tekken.json", "params.json",
          "preprocessor_config.json", "chat_template.jinja", "tokenizer_config.json"):
    s = src / f
    if s.is_file():
        shutil.copy2(s, dst / f)

print(f"[fuse] DONE {total} tensors in {shard_no} shards, {size/2**30:.1f} GiB, "
      f"{time.time()-t0:.0f}s", flush=True)
packed = [k for k in new_map if k.endswith(("gate_up_proj", "down_proj")) and ".experts." not in k]
print(f"[fuse]   packed expert tensors: {len(packed)} (expect {2*len(prefixes)})", flush=True)
print(f"[fuse]   any per-expert left: "
      f"{[k for k in new_map if '.experts.0.' in k][:2]}", flush=True)
PY
echo "[fuse] exit=$?"
