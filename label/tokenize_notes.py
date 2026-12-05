"""
@file    tokenize_notes.py
         Tokenize every ALC note for the swarm. The token ids go to work/serve/data/notes-tokens.json, which stays on
         the internal data server; work/prompt.json keeps what the job itself needs (prompt ids, code tokens, note
         order) and never contains note text.
         Usage: python3 label/tokenize_notes.py
@author  Dan Desjardins
@date    2026-12-05
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from common import CODES, DATA, PROMPT, SERVE, SUFFIX, WORK, read_jsonl, tokenizer  # noqa: E402

enc = tokenizer()
notes = read_jsonl(f"{DATA}/notes.jsonl")
os.makedirs(os.path.join(SERVE, "data"), exist_ok=True)
json.dump([enc(n["text"]) for n in notes], open(os.path.join(SERVE, "data", "notes-tokens.json"), "w"))
json.dump({"codes": CODES, "codeTokens": [enc(c)[0] for c in CODES], "prefixIds": enc(PROMPT), "suffixIds": enc(SUFFIX),
           "noteIds": [n["note_id"] for n in notes]}, open(os.path.join(WORK, "prompt.json"), "w"))
print(f"tokenized {len(notes)} notes")
