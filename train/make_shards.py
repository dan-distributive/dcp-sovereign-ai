"""
@file    make_shards.py
         Training data for the federated fine-tune: one shard per site (or group of sites) from that site's own
         training notes, plus a dev set across sites. Each shard takes up to --per-code notes per barrier code,
         repeating a rare code at most 4 times, so shards are uneven, as real site data is.
         Writes work/serve/data/fl-data.json (tokenized prompts and labels; it stays on the internal data server).
         Usage: python3 train/make_shards.py [--sites A,B,C+D] [--per-code 70] [--dev 300]
@author  Dan Desjardins
@date    2026-12-03
"""
import argparse, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from common import CODES, DATA, PROMPT, SERVE, SUFFIX, read_jsonl, tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sites", default="A,B,C+D", help="one shard per comma-separated group; + joins sites")
ap.add_argument("--per-code", type=int, default=70)
ap.add_argument("--dev", type=int, default=300)
a = ap.parse_args()
rng = random.Random(3)
enc = tokenizer()
labels = {x["note_id"]: x["primary"] for x in read_jsonl(f"{DATA}/note_labels.hidden.jsonl")}
notes = read_jsonl(f"{DATA}/notes.jsonl")
prefix, suffix = enc(PROMPT), enc(SUFFIX)
example = lambda n: {"ids": prefix + enc(n["text"]) + suffix, "y": CODES.index(labels[n["note_id"]])}

sites = a.sites.split(",")
shards = []
for group in sites:
    members = group.split("+")
    part = []
    for c in CODES:
        xs = [n for n in notes if n["split"] == "train" and n["site"] in members and labels[n["note_id"]] == c]
        rng.shuffle(xs)
        part += [xs[i % len(xs)] for i in range(min(a.per_code, 4 * len(xs)))]
    rng.shuffle(part)
    shards.append([example(n) for n in part])
dev = [n for n in notes if n["split"] == "dev"]
rng.shuffle(dev)

os.makedirs(os.path.join(SERVE, "data"), exist_ok=True)
json.dump({"codes": CODES, "codeTokens": [enc(c)[0] for c in CODES], "sites": sites, "shards": shards,
           "dev": [example(n) for n in dev[: a.dev]]}, open(os.path.join(SERVE, "data", "fl-data.json"), "w"))
lens = sorted(len(e["ids"]) for s in shards for e in s)
print(f"shards {dict(zip(sites, map(len, shards)))}, dev {min(a.dev, len(dev))}, prompt lengths {lens[0]}..{lens[-1]} tokens")
