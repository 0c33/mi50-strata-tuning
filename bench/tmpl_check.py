#!/usr/bin/env python3
"""SEG_API=completions needs every raw segment ("<|im_start|>user\\n" + a prefix of the message, as abbench sends it)
to be an exact TOKEN prefix of the chat request vLLM renders for the whole message (thinking off). Checks that with
vLLM's /tokenize for every cut abbench would make (SEG, or SEG_CHARS from the environment).
Usage: tmpl_check.py <url> <model> <N> <SEG>
"""
import json
import os
import sys
import urllib.request

url, model, n, seg = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.argv = sys.argv[:1]
os.environ["SEG"] = str(seg)
here = os.path.dirname(os.path.abspath(__file__))
text = json.load(open(os.path.join(here, "prompts", f"p{n}.json")))["text"]


def tok(body):
    req = urllib.request.Request(f"{url}/tokenize", data=json.dumps({"model": model, **body}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["tokens"]


# abbench's own cut logic (stable_cut / segments), so the check covers exactly the requests it will send
_src = open(os.path.join(here, "abbench.py")).read()
_ns = {"os": os, "SEG": seg}
exec(_src[_src.index("SEG_CHARS = int"):_src.index("def read_prompt")], _ns)
segments = lambda text: _ns["segments"](text)[:-1]


for prefix_kind, body_text in (("decode prompt", text), ("prefill prompt", "Request 00000000-0000-0000-0000-000000000000\n\n" + text)):
    full = tok({"messages": [{"role": "user", "content": body_text}],
                "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True})
    ok = True
    for i, part in enumerate(segments(body_text)):
        raw = tok({"prompt": "<|im_start|>user\n" + part, "add_special_tokens": False})
        same = full[:len(raw)] == raw
        ok &= same
        print(f"{prefix_kind} seg {i + 1}: {len(raw)} tokens, prefix of the chat render: {same}", flush=True)
    print(f"{prefix_kind}: full chat render {len(full)} tokens -> {'OK' if ok else 'MISMATCH'}", flush=True)
