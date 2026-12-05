"""
@file    common.py
         Paths and the labelling prompt shared by the Python steps. Everything the pipeline makes goes under work/.
@author  Dan Desjardins
@date    2026-12-05
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")
DATA = os.path.join(WORK, "data")
BASE = os.path.join(WORK, "base")           # Qwen/Qwen3-0.6B from Hugging Face
SERVE = os.path.join(WORK, "serve")         # what the internal data server serves to workers

_p = json.load(open(os.path.join(ROOT, "lib", "prompt.json")))
PROMPT, SUFFIX, CODES = _p["prompt"], _p["suffix"], _p["codes"]


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def tokenizer(model_dir=BASE):
    """Token ids for a string, without special tokens (the prompt carries its own)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    return lambda s: tok.encode(s, add_special_tokens=False).ids
