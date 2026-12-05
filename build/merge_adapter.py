"""
@file    merge_adapter.py
         Merge the LoRA adapter trained on DCP into the base Qwen3 model and save it as a Hugging Face model for
         the ONNX build. For projection n of top layer j the work function computes x @ W + (x @ A) @ B * scale,
         so the weight [out, in] gains scale * (A @ B)^T.
         Usage: python3 build/merge_adapter.py work/adapters/round-3.json [--out work/merged]
@author  Dan Desjardins
@date    2026-12-04
"""
import argparse, json, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from common import BASE, WORK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("adapter")
ap.add_argument("--out", default=os.path.join(WORK, "merged"))
a = ap.parse_args()

man = json.load(open(os.path.join(WORK, "weights.json")))
TOP, R, SCALE = man["top"], man["rank"], man["scale"]
PROJ = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
ad = json.load(open(a.adapter))
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
L = model.config.num_hidden_layers
with torch.no_grad():
    for j in range(TOP):
        layer = model.model.layers[L - TOP + j]
        for n, name in PROJ.items():
            lin = layer.get_submodule(name)
            dout, din = lin.weight.shape
            A = torch.tensor(ad[f"{j}.A_{n}"]).view(din, R)
            B = torch.tensor(ad[f"{j}.B_{n}"]).view(R, dout)
            lin.weight += (A @ B * SCALE).T
model.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(BASE).save_pretrained(a.out)
print(f"merged {TOP} layers x {len(PROJ)} projections -> {a.out}")
