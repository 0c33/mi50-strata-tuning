#!/usr/bin/env python3
"""bench/vision/vision_probe.py - does the served model read pictures?  Stdlib only; run from the LXC after a restart.

  python3 bench/vision/vision_probe.py [--url http://127.0.0.1:8000] [--think]

Four requests, greedy, thinking off unless --think:
  1. shapes.png via OpenAI /v1/chat/completions (image_url data URL): shapes + colors + the text "STRATA 42"
  2. the same picture again: the server caches encodings by image hash, so this one skips the encoder
  3. code.png via Anthropic /v1/messages (base64 image block): small text in a dark screenshot
  4. a text-only control (no picture) so a broken image path cannot hide behind "the model answers something"
Prints each answer, the wall time, and PASS/FAIL per check.  Writes results to bench/vision/probe-<time>.json.
"""
import argparse, base64, json, re, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def post(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    return out, time.time() - t0


def b64(name):
    return base64.b64encode((HERE / name).read_bytes()).decode()


def check(text, pats):
    return {p: bool(re.search(p, text, re.I | re.S)) for p in pats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3s-abliterated")
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    extra = {} if a.think else {"chat_template_kwargs": {"enable_thinking": False}}
    results = []

    def openai(img, prompt, label, pats, max_tokens=400):
        content = ([{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64(img)}"}}] if img else []) + \
                  [{"type": "text", "text": prompt}]
        body = {"model": a.model, "messages": [{"role": "user", "content": content}], "temperature": 0,
                "max_tokens": max_tokens, **extra}
        out, dt = post(a.url + "/v1/chat/completions", body)
        text = out["choices"][0]["message"].get("content") or ""
        res = {"label": label, "api": "openai", "image": img, "seconds": round(dt, 2), "usage": out.get("usage"),
               "answer": text, "checks": check(text, pats)}
        results.append(res)
        return res

    def anthropic(img, prompt, label, pats, max_tokens=400):
        body = {"model": a.model, "max_tokens": max_tokens, "temperature": 0, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(img)}},
            {"type": "text", "text": prompt}]}]}
        if not a.think:
            body["thinking"] = {"type": "disabled"}
        out, dt = post(a.url + "/v1/messages", body, {"anthropic-version": "2023-06-01", "x-api-key": "none"})
        text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        res = {"label": label, "api": "anthropic", "image": img, "seconds": round(dt, 2), "usage": out.get("usage"),
               "answer": text, "checks": check(text, pats)}
        results.append(res)
        return res

    shapes_q = "List every shape in this picture with its color, then write the text that appears in it exactly."
    shapes_p = [r"red[^.\n]{0,40}circle|circle[^.\n]{0,40}red", r"blue[^.\n]{0,40}square|square[^.\n]{0,40}blue",
                r"green[^.\n]{0,40}triangle|triangle[^.\n]{0,40}green", r"STRATA\s*42"]
    openai("shapes.png", shapes_q, "shapes (cold encode)", shapes_p)
    openai("shapes.png", shapes_q, "shapes again (cached encode)", shapes_p)
    anthropic("code.png", "Transcribe the code in this screenshot exactly, then say which port number the error "
              "message mentions and which number the port is compared against.", "code screenshot",
              [r"parse_port", r"ValueError", r"8000", r"1024"], max_tokens=500)
    openai(None, "What is 17 * 23? Answer with the number only.", "text-only control", [r"\b391\b"], max_tokens=20)

    ok = True
    for r in results:
        passed = all(r["checks"].values())
        ok = ok and passed
        print(f"\n=== {r['label']} [{r['api']}] {r['seconds']} s  {'PASS' if passed else 'FAIL'}  usage={r['usage']}")
        print("   " + r["answer"].strip().replace("\n", "\n   ")[:1500])
        for p, v in r["checks"].items():
            print(f"   {'ok ' if v else 'MISSING'} {p}")
    out = HERE / f"probe-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"\n{'ALL PASS' if ok else 'SOME CHECKS FAILED'} -> {out}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
