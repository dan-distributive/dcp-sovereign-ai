"""
@file    eval_labels.py
         Score an ONNX model on held-out notes on the CPU: one forward pass per note, label = the most likely of the
         13 codes' first tokens (the same method the swarm uses). Prints accuracy, macro F1 and a per-code table.
         Usage: python3 build/eval_labels.py work/onnx [--split test] [--n 300]
@author  Dan Desjardins
@date    2026-12-03
"""
import argparse, json, os, random, sys
from collections import Counter
import numpy as np, onnxruntime as ort

ort.disable_telemetry_events()  # nothing about this run leaves the network

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from common import CODES, DATA, PROMPT, SUFFIX, read_jsonl, tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--split", default="test")
ap.add_argument("--n", type=int, default=300)
a = ap.parse_args()
enc = tokenizer(a.model_dir)
code_tok = [enc(c)[0] for c in CODES]
labels = {x["note_id"]: x["primary"] for x in read_jsonl(f"{DATA}/note_labels.hidden.jsonl")}
notes = [n for n in read_jsonl(f"{DATA}/notes.jsonl") if n["split"] == a.split]
random.Random(7).shuffle(notes)
notes = notes[: a.n]

s = ort.InferenceSession(os.path.join(a.model_dir, "model.onnx"), providers=["CPUExecutionProvider"])
names = [i.name for i in s.get_inputs()]
kv = [n for n in names if n.startswith("past_key_values")]
g = json.load(open(os.path.join(a.model_dir, "genai_config.json")))["model"]["decoder"]
prefix, suffix = enc(PROMPT), enc(SUFFIX)
preds = []
for n in notes:
    ids = prefix + enc(n["text"]) + suffix
    feed = {"input_ids": np.array([ids], dtype=np.int64), "attention_mask": np.ones((1, len(ids)), dtype=np.int64)}
    if "position_ids" in names:
        feed["position_ids"] = np.arange(len(ids), dtype=np.int64)[None]
    feed.update({k: np.zeros((1, g["num_key_value_heads"], 0, g["head_size"]), dtype=np.float32) for k in kv})
    logits = s.run(["logits"], feed)[0][0, -1]
    preds.append(CODES[int(np.argmax([logits[t] for t in code_tok]))])

gold = [labels[n["note_id"]] for n in notes]
rows, f1s = [], []
for c in CODES:
    tp = sum(p == c and t == c for p, t in zip(preds, gold))
    fp = sum(p == c and t != c for p, t in zip(preds, gold))
    fn = sum(p != c and t == c for p, t in zip(preds, gold))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    if tp + fn:
        f1s.append(f1)
    rows.append((c, tp + fn, prec, rec, f1))
print(f"{len(notes)} {a.split} notes: accuracy {np.mean([p == t for p, t in zip(preds, gold)]):.3f}, macro F1 {np.mean(f1s):.3f}")
print("code         n  prec   rec    f1")
for c, n, p, r, f in rows:
    print(f"{c:<10}{n:>4}  {p:.2f}  {r:.2f}  {f:.2f}")
print("predicted:", dict(Counter(preds).most_common()))
