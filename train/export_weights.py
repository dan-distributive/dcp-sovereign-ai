"""
@file    export_weights.py
         Export Qwen3-0.6B for fine-tuning in DCP sandboxes. The embedding and lower layers are frozen and stored
         as float16; the top layers (where LoRA trains) and the final norm stay float32. Linear weights are
         transposed to [in, out]. Writes work/weights.json and the weights in 10 MiB pieces to work/serve/model/.
         Usage: python3 train/export_weights.py [--top 4]
@author  Dan Desjardins
@date    2026-12-03
"""
import argparse, json, os, sys
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from common import BASE, SERVE, WORK  # noqa: E402
from pieces import PieceWriter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=4, help="layers that carry LoRA")
a = ap.parse_args()
cfg = json.load(open(os.path.join(BASE, "config.json")))
sd = load_file(os.path.join(BASE, "model.safetensors"))
L = cfg["num_hidden_layers"]
PROJ = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
NORMS = {"input_layernorm": "input_layernorm", "post_attention_layernorm": "post_attention_layernorm",
         "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm"}

tensors = {"embed": sd["model.embed_tokens.weight"].to(torch.float16),
           "final_norm": sd["model.norm.weight"].float()}
for i in range(L):
    dt = torch.float32 if i >= L - a.top else torch.float16
    for n, key in PROJ.items():
        tensors[f"L{i}.W_{n}"] = sd[f"model.layers.{i}.{key}.weight"].T.contiguous().to(dt)
    for n, key in NORMS.items():
        tensors[f"L{i}.norm_{n}"] = sd[f"model.layers.{i}.{key}.weight"].float()

man, off = {}, 0
out = PieceWriter(os.path.join(SERVE, "model"))
for k, t in tensors.items():
    b = t.contiguous().numpy().tobytes()
    pad = (-off) % 8                       # 8-byte alignment so typed-array views are legal
    out.write(b"\0" * pad); off += pad
    man[k] = {"shape": list(t.shape), "dtype": "float16" if t.dtype == torch.float16 else "float32",
              "offset": off, "bytes": len(b)}
    out.write(b); off += len(b)
total, n = out.close()
json.dump({"layers": L, "top": a.top, "hidden": cfg["hidden_size"], "heads": cfg["num_attention_heads"],
           "kvHeads": cfg["num_key_value_heads"], "headDim": cfg["head_dim"], "ffn": cfg["intermediate_size"],
           "eps": cfg["rms_norm_eps"], "ropeTheta": cfg["rope_theta"], "rank": 16, "scale": 2.0,
           "tensors": man, "total": total}, open(os.path.join(WORK, "weights.json"), "w"), indent=1)
print(f"wrote {n} pieces, {total / 1e6:.0f} MB ({len(man)} tensors), top {a.top} layers float32")
