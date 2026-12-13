#!/usr/bin/env python3
"""Drive strata-inkling --serve over its stdio protocol. Writes token ids; decoding happens on the host."""
import subprocess, sys, time

BIN = "/scratch/build/next-73d4f4196-dirty/src/inkling2/strata-inkling"
MODEL = "/scratch/models/inkling-2-mini-uncensored/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf"


def run(prompt_ids, max_new, out_ids, engine_extra=(), temp=0.0, label="req"):
    ids = open(prompt_ids).read().strip()
    cmd = [BIN, "--serve", "--native", MODEL, "--gpu", "1", *engine_extra]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    toks = []
    p.stdin.write(f"GEN {max_new} temperature={temp} top_p=0.95 top_k=40 {ids}\n")
    p.stdin.flush()
    for line in p.stdout:
        line = line.rstrip("\n")
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            print("DONE:", line, f"({time.time()-t0:.1f}s)", flush=True)
            break
        elif line.startswith("ERR") or line.startswith("INFO") or line.startswith("READY"):
            print(line, flush=True)
    p.stdin.write("STOP\n")
    p.stdin.close()
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
    open(out_ids, "w").write(",".join(map(str, toks)))
    print(f"[{label}] {len(toks)} ids -> {out_ids}", flush=True)
    return toks


if __name__ == "__main__":
    prompt_ids, max_new, out_ids = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    run(prompt_ids, max_new, out_ids, sys.argv[4:])
