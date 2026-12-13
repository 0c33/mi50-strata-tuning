#!/usr/bin/env python3
"""Fixed prompts for the Strata/vLLM A/B, sized in tokens with the Qwen3.8 tokenizer (both models tokenize text alike:
same merges, same ids for every one of the 27B's 248,044 base and 33 added tokens).

Body = the vLLM checkout's Python files in sorted order (deterministic code text), cut to the target length; tail =
an instruction that makes the model write a long answer (decode runs need >= 256 output tokens; Strata has no
ignore_eos). Run in the vLLM image (transformers + the 27B tokenizer):
  make_prompts.py <tokenizer dir> <vllm checkout> <out dir> 4096 32768 131072 143360
Writes <out>/p<N>.json: {"target", "tokens" (user message, tokenized alone), "text"}.
"""
import glob
import json
import os
import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
src, out = sys.argv[2], sys.argv[3]
targets = [int(x) for x in sys.argv[4:]]
TAIL = ("\n\n---\nTask: explain in detail, step by step, what the last complete file above does: its classes, "
        "functions and how they work together. Write a long, thorough answer (at least 600 words).")
tail_ids = tok.encode(TAIL, add_special_tokens=False)

parts, n = [], 0
for path in sorted(glob.glob(f"{src}/vllm/**/*.py", recursive=True)):
    text = open(path, encoding="utf-8", errors="replace").read()
    parts.append(f"# file: {os.path.relpath(path, src)}\n{text}\n")
    n += len(text)
    if n > 6 * max(targets):          # code is ~3-4 chars/token: plenty
        break
ids = tok.encode("".join(parts), add_special_tokens=False)
os.makedirs(out, exist_ok=True)
for t in targets:
    body = t - len(tail_ids)
    for _ in range(8):                # decode -> encode can move a few tokens at the cut; converge on the target
        text = tok.decode(ids[:body]) + TAIL
        got = len(tok.encode(text, add_special_tokens=False))
        if got == t:
            break
        body += t - got
    json.dump({"target": t, "tokens": got, "text": text}, open(f"{out}/p{t}.json", "w"))
    print(f"p{t}: {got} tokens, {len(text)} chars", flush=True)
