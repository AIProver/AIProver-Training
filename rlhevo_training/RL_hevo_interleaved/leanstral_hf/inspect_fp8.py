"""Read safetensors HEADERS only, to learn this checkpoint's fp8 quantization layout.

No safetensors library and no GPU: the format is an 8-byte little-endian header length
followed by that many bytes of JSON. Reading it costs one seek, not 133 GB off Lustre.

The question this answers: is `qscale_weight` per-tensor (a scalar), per-output-channel (a
vector), or blockwise (2-D)? That single fact decides the dequantization formula, and getting
it wrong produces weights that are uniformly mis-scaled -- a model that runs and is wrong.
"""
import collections
import glob
import json
import struct
import sys

MODEL = sys.argv[1] if len(sys.argv) > 1 else \
    "/work/PROJECT/USER/clusterb/leanstral_training/model"


def header(path):
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        return json.loads(h.read(n))


shards = sorted(glob.glob(f"{MODEL}/consolidated-*.safetensors"))
hdr = header(shards[0])
print(f"shard: {shards[0].split('/')[-1]}   tensors: {len(hdr) - ('__metadata__' in hdr)}")

probe = ["layers.0.attention.wq_a", "layers.0.attention.wkv_a_with_mqa", "layers.0.attention.wo",
         "layers.0.experts.0.w1", "layers.0.experts.0.w2", "layers.0.shared_experts.w1",
         "layers.0.gate", "tok_embeddings", "layers.0.attention_norm"]
print("\n--- probe tensors ---")
for base in probe:
    for suf in ("weight", "qscale_weight", "qscale_act"):
        k = f"{base}.{suf}"
        if k in hdr:
            m = hdr[k]
            print("  {:50s} dtype={:10s} shape={}".format(k, m["dtype"], m["shape"]))

print("\n--- layout census over this shard ---")
c = collections.Counter()
for k, m in hdr.items():
    if k == "__metadata__":
        continue
    kind = ("qscale_act" if k.endswith("qscale_act") else
            "qscale_weight" if k.endswith("qscale_weight") else "weight")
    shp = tuple(m["shape"])
    c[(kind, m["dtype"], shp if len(shp) < 2 else f"{len(shp)}-D")] += 1
for key, n in sorted(c.items(), key=lambda x: -x[1]):
    print("   {:14s} {:10s} {!s:12s} x{}".format(key[0], key[1], key[2], n))

print("\n--- __metadata__ ---")
print(json.dumps(hdr.get("__metadata__", {}), indent=2)[:600])
