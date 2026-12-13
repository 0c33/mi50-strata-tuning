#!/usr/bin/env python3
# Step 1 probe: EP-2GPU init line, per-card VRAM, KV card, auto KV dtype.
import json, os, subprocess, sys, time

B = "/scratch/build/next-73d4f4196-dirty/src/inkling2/strata-inkling"
M = "/scratch/models/inkling-2-mini-uncensored/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf"
OUT = "/scratch/inkling-tok/step1-out"
os.makedirs(OUT, exist_ok=True)
ENV = dict(os.environ, HSA_XNACK="0")


def vram():
    d = {}
    for c in (0, 1):
        p = "/sys/class/drm/card%d/device/" % c
        try:
            used = int(open(p + "mem_info_vram_used").read())
            tot = int(open(p + "mem_info_vram_total").read())
            d[c] = (round(used / 2**20), round((tot - used) / 2**20))
        except Exception as e:
            d[c] = ("err", str(e))
    return d


def run_selfcheck(split, tag):
    log = open(OUT + "/%s.err" % tag, "w")
    cmd = [B, "--native", M, "--devices", "0,1", "--ep-split", str(split), "--selfcheck"]
    t0 = time.time()
    r = subprocess.run(cmd, env=ENV, stdout=log, stderr=subprocess.STDOUT, timeout=900)
    log.close()
    txt = open(OUT + "/%s.err" % tag).read()
    print("=== %s rc=%d %.0fs" % (tag, r.returncode, time.time() - t0))
    for ln in txt.splitlines():
        if "ink-hip" in ln or "selfcheck" in ln or "EP2" in ln:
            print(ln)


def run_serve(split, ctx, slots, kv, tag, hold=0.0):
    log = open(OUT + "/%s.err" % tag, "w")
    cmd = [B, "--native", M, "--devices", "0,1", "--ep-split", str(split),
           "--max-context", str(ctx), "--parallel", str(slots), "--kv", kv, "--serve"]
    p = subprocess.Popen(cmd, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=log, text=True, bufsize=1)
    info, ready, lines = None, None, []
    t0 = time.time()
    while time.time() - t0 < 900:
        ln = p.stdout.readline()
        if not ln:
            break
        ln = ln.rstrip("\n")
        lines.append(ln)
        if ln.startswith("INFO"):
            info = ln
        elif ln.startswith("READY"):
            ready = ln
            break
        elif ln.startswith("ERR"):
            break
    time.sleep(hold)
    v = vram()
    try:
        p.stdin.write("QUIT\n"); p.stdin.flush()
    except Exception:
        pass
    try:
        p.wait(timeout=120)
    except Exception:
        p.kill()
    log.close()
    txt = open(OUT + "/%s.err" % tag).read()
    print("=== %s rc=%s %.0fs" % (tag, p.returncode, time.time() - t0))
    print("INFO:", info)
    print("READY:", ready)
    print("VRAM used/free MiB per card:", v)
    for ln in txt.splitlines():
        if "ink-hip" in ln or "Dual-GPU" in ln or "Auto-selected" in ln or "Capped" in ln:
            print("LOG:", ln)
    return dict(tag=tag, split=split, ctx=ctx, slots=slots, kv=kv, info=info, ready=ready, vram=v,
                log=[l for l in txt.splitlines() if "ink-hip" in l or "Auto-selected" in l or "Capped" in l])


if __name__ == "__main__":
    mode = sys.argv[1]
    res = []
    if mode == "a":
        print("baseline VRAM:", vram())
        run_selfcheck(0.5, "a-selfcheck-05")
        res.append(run_serve(0.5, 32768, 1, "auto", "a-serve-05"))
        res.append(run_serve(0.9, 32768, 1, "auto", "a-serve-09"))
    if mode == "c":
        res.append(run_serve(0.9, 70000, 1, "fp16", "c-70000-1-fp16"))
    if mode == "b":
        res.append(run_serve(0.9, 113536, 3, "auto", "b-fp16-113536-3"))
        res.append(run_serve(0.9, 117760, 3, "auto", "b-over-117760-3"))
    json.dump(res, open(OUT + "/summary-%s.json" % mode, "w"), indent=1)
