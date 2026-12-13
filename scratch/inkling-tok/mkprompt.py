#!/usr/bin/env python3
"""Render the Inkling chat template (thinking on/off) and tokenize with the exported HF tokenizer."""
import json, sys, jinja2
from tokenizers import Tokenizer

TOK = "/scratch/inkling-tok/tokenizer.hf.json"
TPL = "/scratch/inkling-tok/chat_template.jinja"


def render(prompt, effort):
    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
    src = open(TPL).read().replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    tpl = env.from_string(src)
    txt = tpl.render(messages=[{"role": "user", "content": prompt}], reasoning_effort=effort)
    return txt + "<|message_model|>"


def ids_for(prompt, effort):
    tk = Tokenizer.from_file(TOK)
    return tk.encode(render(prompt, effort), add_special_tokens=False).ids


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "eval":
        n = int(sys.argv[2])
        tk = Tokenizer.from_file(TOK)
        txt = open("/strata/lab-configs/eval/eval.txt", encoding="utf-8", errors="replace").read()
        ids = tk.encode(txt, add_special_tokens=False).ids[:n]
        open("/scratch/inkling-tok/eval.ids", "w").write(",".join(map(str, ids)))
        print("eval tokens", len(ids), "chars", len(txt), "first", ids[:6])
    else:
        prompt = open(sys.argv[2]).read().strip()
        effort = sys.argv[3]
        try: effort = float(effort)
        except ValueError: pass
        ids = ids_for(prompt, effort)
        out = sys.argv[4]
        open(out, "w").write(",".join(map(str, ids)))
        print("effort", effort, "ids", len(ids), "first", ids[:4])
        print(render(prompt, effort)[:220].replace("\n", "\\n"))
