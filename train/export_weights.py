"""
@file    export_weights.py
         Export a Qwen3 model for fine-tuning in DCP sandboxes. The embedding (and the output head of untied models) stays on the host as float16. Frozen
         layers are stored as float16, or as 4-bit blocks (--bits 4: one fp32 scale per 64 input rows, unpacked on
         the GPU at use). The top --top layers, where LoRA trains, are float32 (or 4-bit with --top-bits 4). Linear
         weights are transposed to [in, out]. Reads the checkpoint one tensor at a time, so an 8 GB machine can
         export an 8B model. Writes work/weights.json and the weights in 10 MiB pieces to work/serve/model/.
         Usage: python3 train/export_weights.py [--top 4] [--bits 16|4] [--top-bits 32|4] [--base work/base]
@author  Dan Desjardins
@date    2026-12-03
"""
import argparse, glob, json, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from common import BASE, WORK  # noqa: E402
from pieces import PieceWriter  # noqa: E402

GROUP = 64

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=4, help="layers that carry LoRA")
ap.add_argument("--bits", type=int, default=16, choices=[16, 4], help="frozen layers")
ap.add_argument("--top-bits", type=int, default=32, choices=[32, 4], help="LoRA layers")
ap.add_argument("--base", default=BASE)
ap.add_argument("--out", default=WORK, help="weights.json goes here, pieces under <out>/serve/model")
a = ap.parse_args()


class Checkpoint:
    """Tensors of a (possibly sharded) safetensors checkpoint, read one at a time through a memory map."""

    def __init__(self, folder):
        self.where = {}
        for f in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = json.loads(fh.read(n))
            mm = np.memmap(f, dtype=np.uint8, mode="r")
            for k, v in head.items():
                if k != "__metadata__":
                    self.where[k] = (mm, 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1], v["dtype"], v["shape"])

    def __contains__(self, k):
        return k in self.where

    def get(self, k, rows=None):
        """Tensor k as float32; rows=(r0, r1) reads only those rows of a 2-D tensor."""
        mm, s, e, dt, shape = self.where[k]
        if rows:
            row = (e - s) // shape[0]
            s, e, shape = s + rows[0] * row, s + rows[1] * row, [rows[1] - rows[0]] + shape[1:]
        raw = np.asarray(mm[s:e])
        if dt == "BF16":
            x = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            x = raw.view(np.float16).astype(np.float32)
        elif dt == "F32":
            x = raw.view(np.float32)
        else:
            raise ValueError(f"{k}: unsupported dtype {dt}")
        return x.reshape(shape)


def quantize4(w):
    """[in, out] float32 -> packed uint32 [in/8, out] (nibble k = row 8i+k, value q-8) and scales [in/64, out]."""
    n_in, n_out = w.shape
    g = w.reshape(n_in // GROUP, GROUP, n_out)
    scale = np.maximum(np.abs(g).max(axis=1), 1e-12) / 7.0
    q = np.clip(np.rint(g / scale[:, None, :]) + 8, 0, 15).astype(np.uint32).reshape(n_in // 8, 8, n_out)
    packed = np.zeros((n_in // 8, n_out), dtype=np.uint32)
    for k in range(8):
        packed |= q[:, k, :] << np.uint32(4 * k)
    return packed, scale.astype(np.float32)


ck = Checkpoint(a.base)
cfg = json.load(open(os.path.join(a.base, "config.json")))
L = cfg["num_hidden_layers"]
PROJ = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
NORMS = {"input_layernorm": "input_layernorm", "post_attention_layernorm": "post_attention_layernorm",
         "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm"}

man, off = {}, 0
out = PieceWriter(os.path.join(a.out, "serve", "model"))


def put(name, arr, dtype):
    global off
    b = np.ascontiguousarray(arr).tobytes()
    pad = (-off) % 8                       # 8-byte alignment so typed-array views are legal
    out.write(b"\0" * pad)
    off += pad
    man[name] = {"shape": list(arr.shape), "dtype": dtype, "offset": off, "bytes": len(b)}
    out.write(b)
    off += len(b)


def fp16_rows(k, step=8192):
    n = ck.where[k][4][0]
    return np.concatenate([ck.get(k, (r, min(r + step, n))).astype(np.float16) for r in range(0, n, step)])


# The embedding and output head stay on the host as float16; untied models (8B) need the head for the code scores
tied = bool(cfg.get("tie_word_embeddings", True))
put("embed", fp16_rows("model.embed_tokens.weight"), "float16")
if not tied:
    put("head", fp16_rows("lm_head.weight"), "float16")
put("final_norm", ck.get("model.norm.weight").astype(np.float32), "float32")
for i in range(L):
    top = i >= L - a.top
    bits = a.top_bits if top else a.bits
    for n, key in PROJ.items():
        w = ck.get(f"model.layers.{i}.{key}.weight").T
        if bits == 4:
            p, s = quantize4(np.ascontiguousarray(w))
            put(f"L{i}.W_{n}", p, "q4")
            put(f"L{i}.S_{n}", s, "float32")
        else:
            put(f"L{i}.W_{n}", w.astype(np.float32 if bits == 32 else np.float16), "float32" if bits == 32 else "float16")
    for n, key in NORMS.items():
        put(f"L{i}.norm_{n}", ck.get(f"model.layers.{i}.{key}.weight").astype(np.float32), "float32")
    print(f"layer {i + 1}/{L}", end="\r", flush=True)
total, n = out.close()
json.dump({"layers": L, "top": a.top, "hidden": cfg["hidden_size"], "heads": cfg["num_attention_heads"],
           "kvHeads": cfg["num_key_value_heads"], "headDim": cfg["head_dim"], "ffn": cfg["intermediate_size"],
           "eps": cfg["rms_norm_eps"], "ropeTheta": cfg["rope_theta"], "rank": 16, "scale": 2.0,
           "tieEmbed": tied, "tensors": man, "total": total},
          open(os.path.join(a.out, "weights.json"), "w"), indent=1)
print(f"wrote {n} pieces, {total / 1e6:.0f} MB ({len(man)} tensors), frozen {a.bits}-bit, top {a.top} layers {a.top_bits}-bit")
