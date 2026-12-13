#!/usr/bin/env python3
"""Part 6 step 1 + step 3: one 120k server, 4 requests (A/B/C/D), thinking off/on, 1024 tokens.
Also samples /proc/<pid>/stat of the server and the engine every second (step 3) and per leg."""
import json, os, sys, time, threading, subprocess
from pathlib import Path

sys.path.insert(0, "/work/lab/strata")
import bench  # noqa: E402

OUT = Path("/scratch/p6")
OUT.mkdir(parents=True, exist_ok=True)
CLK = os.sysconf("SC_CLK_TCK")


def pids_tree():
    """pid -> (comm, ticks, ppid) for every process on the box."""
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            data = Path(f"/proc/{d}/stat").read_bytes().decode("utf-8", "replace")
        except OSError:
            continue
        i = data.rfind(")")
        rest = data[i + 2:].split()
        try:
            ppid = int(rest[1]); ut = int(rest[11]); st = int(rest[12])
        except (IndexError, ValueError):
            continue
        out[int(d)] = (data[data.find("(") + 1:i], ut + st, ppid)
    return out


def subtree(root, tree):
    out, todo = {}, [root]
    while todo:
        p = todo.pop()
        for pid, (comm, ticks, ppid) in tree.items():
            if ppid == p and pid not in out:
                out[pid] = (comm, ticks)
                todo.append(pid)
    if root in tree:                       # include the server itself, not only its descendants
        out[root] = tree[root][:2]
    return out


class Sampler(threading.Thread):
    def __init__(self, root):
        super().__init__(daemon=True)
        self.root = root
        self.stop_ev = threading.Event()
        self.lines = []      # the 1 s series (reported)
        self.fast = []       # 0.2 s series (leg boundaries)
        self.lock = threading.Lock()

    def snap(self):
        tree = pids_tree()
        procs = subtree(self.root, tree)
        row = {"epoch": round(time.time(), 3), "proc": {}}
        for pid, (comm, ticks) in procs.items():
            row["proc"][str(pid)] = [comm, ticks]
        with self.lock:
            self.fast.append(row)
            if len(self.fast) % 5 == 0:
                self.lines.append(row)
                with open("/scratch/p6/cpu.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
        return row

    def run(self):
        while not self.stop_ev.wait(0.2):
            self.snap()

    def stop(self):
        self.stop_ev.set()
        self.join(timeout=3)


def read_appended(path, off):
    p = Path(path)
    if not p.is_file():
        return "", off
    sz = p.stat().st_size
    if sz <= off:
        return "", off
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        f.seek(off)
        return f.read(), sz


def stream(host, port, payload, timeout, marks):
    """Streaming client that records the first reasoning and first content delta times."""
    import http.client
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    body = json.dumps(payload).encode()
    text, reasoning, usage, timings, finish = [], [], None, None, None
    t0 = time.time()
    ttft = first_c = last = None
    try:
        conn.request("POST", "/v1/chat/completions", body,
                     {"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise SystemExit(f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:1500]}")
        for raw in resp:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            now = time.time()
            if data == "[DONE]":
                last = last or now
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if isinstance(chunk, dict) and chunk.get("error"):
                raise SystemExit(f"stream error: {chunk['error']}")
            for ch in chunk.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = delta.get("content") or ""
                think = delta.get("reasoning_content") or ""
                if piece or think:
                    if ttft is None:
                        ttft = now
                    last = now
                if think:
                    reasoning.append(think)
                if piece:
                    if first_c is None:
                        first_c = now
                    text.append(piece)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                    last = last or now
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
    finally:
        conn.close()
    if last is None:
        last = time.time()
    return {"text": "".join(text), "reasoning": "".join(reasoning), "usage": usage or {},
            "timings": timings or {}, "finish": finish, "t0": t0, "ttft": ttft or last,
            "first_content": first_c, "last": last}


def cpu_of(sample, pid):
    v = sample["proc"].get(str(pid))
    return (v[1] / CLK) if v else None


def find_engine(root):
    """The busiest non-python descendant (the strata engine); printed with its comm."""
    tree = pids_tree()
    best = None
    for pid, (comm, ticks) in subtree(root, tree).items():
        if pid == root or "python" in comm.lower():
            continue
        if best is None or ticks > best[1]:
            best = (pid, ticks, comm)
    if best is not None:
        print(f"== engine candidate pid {best[0]} comm {best[2]!r} ticks {best[1]}", flush=True)
    return best[0] if best else None


def cpu_at(series, t, pid):
    best = None
    for row in series:
        if row["epoch"] <= t + 0.25:
            best = row
        else:
            break
    return cpu_of(best, pid) if best else None


def main():
    argv = ["--build", "image", "--config", "/strata/lab-configs/flashnext-lab.json",
            "--cases", "long", "--long-tokens", "120000", "--max-tokens", "1024",
            "--env", "STRATA_VERIFY_PROFILE=1", "--env", "STRATA_PIPELINE_DEBUG=1",
            "--env", "STRATA_PIPELINE_TRACE=/scratch/p6/trace-legs.txt",
            "--out", str(OUT), "--label", "p6-legs"]
    args = bench.parse_args(argv)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    run_dir = OUT / "bench" / f"p6-legs-{stamp}"
    run_dir.mkdir(parents=True)
    args.run_dir = str(run_dir)
    print(f"== run dir {run_dir}", flush=True)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    tdir = Path(cfg.get("tokenizer") or "")
    tok = bench.load_tokenizer(tdir) if (tdir / "vocab.json").is_file() else None
    print(f"== tokenizer {tdir} ({tok is not None})", flush=True)

    server = bench.Server(args, run_dir)
    server.start()
    server.wait_ready(600)
    model = bench.pick_model(args.host, args.port)
    print(f"== model {model!r}", flush=True)
    time.sleep(1.0)

    prompt = bench.long_context(Path("/strata"), 120000, tok)
    msgs = [{"role": "user", "content": prompt}]
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    eng_pid = find_engine(server.proc.pid)
    print(f"== engine pid {eng_pid}", flush=True)
    samp = Sampler(server.proc.pid)
    samp.snap()
    samp.start()

    # The model card's "instruct" sampling adds presence_penalty 1.5 (server.py MODEL_CARD_SAMPLING), which the engine
    # turns into hist_n>0 and there decodes SERIALLY (generate.cpp:18259).  Zeroed here so A/D stay on the pipelined
    # path B/C use; C gets room for a 900-token first leg (server.py:6255 caps a budget at max_tokens - 512).
    legs = [("A", {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 1024},
             "thinking off, 1024 tok"),
            ("B", {"thinking_budget_tokens": 512, "max_tokens": 1024}, "normal: budget 512 + answer"),
            ("C", {"thinking_budget_tokens": 900, "max_tokens": 1536}, "thinking on: budget 900, max 1536"),
            ("D", {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 1024}, "A again"),
            # the conversation cache keeps one prompt (run 1: B evicted A's entry, so D re-read it): E is A with
            # D's entry hot, the warm twin of A.
            ("E", {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 1024}, "A again, warm")]

    rows, logoff = [], 0
    for name, extra, desc in legs:
        payload = {"messages": msgs, "stream": True, "temperature": 0, "max_tokens": 1024,
                   "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1.0,
                   "stream_options": {"include_usage": True}}
        if model:
            payload["model"] = model
        payload.update(extra)
        print(f"== {name}: {desc} start {time.strftime('%H:%M:%S')}", flush=True)
        got = stream(args.host, args.port, payload, args.read_timeout, {})
        t1 = got["first_content"] or got["last"]
        legs_ms = {}
        for tag, a, b in (("leg1", got["t0"], t1), ("leg2", t1, got["last"])):
            sv = (cpu_at(samp.fast, a, server.proc.pid), cpu_at(samp.fast, b, server.proc.pid))
            ev = (cpu_at(samp.fast, a, eng_pid), cpu_at(samp.fast, b, eng_pid)) if eng_pid else (None, None)
            legs_ms[tag] = {"wall_ms": round(1000 * (b - a), 1),
                            "server_ms": round(1000 * (sv[1] - sv[0]), 1) if None not in sv else None,
                            "engine_ms": round(1000 * (ev[1] - ev[0]), 1) if None not in ev else None}
        txt, logoff = read_appended(server.args.engine_log, logoff)
        blocks = bench.parse_engine_log(txt)
        u = got["usage"] or {}
        row = {"leg": name, "desc": desc, "extra": extra,
               "t0": round(got["t0"], 3), "ttft": round(got["ttft"], 3),
               "first_content": round(got["first_content"] or got["last"], 3),
               "end": round(got["last"], 3),
               "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
               "reasoning_chars": len(got["reasoning"]), "text_chars": len(got["text"]),
               "finish": got["finish"],
               "decode_tok_s": round((u.get("completion_tokens", 0) - 1) / max(1e-9, got["last"] - got["ttft"]), 1),
               "legs": legs_ms, "engine_pid": eng_pid,
               "blocks": blocks, "timings": bench.round_engine(got["timings"])}
        rows.append(row)
        with open(OUT / "legs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"== {name}: {row['completion_tokens']} tok, ttft {row['ttft'] - row['t0']:.1f} s, "
              f"{row['end'] - row['t0']:.1f} s wall, {row['decode_tok_s']} tok/s, "
              f"{len(blocks)} block(s) {legs_ms}", flush=True)

    samp.stop()
    with open(OUT / "cpu-samples.json", "w", encoding="utf-8") as f:
        json.dump(samp.lines, f)
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print("== stopping server", flush=True)
    print(f"== stop: {server.stop()}", flush=True)
    server.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
