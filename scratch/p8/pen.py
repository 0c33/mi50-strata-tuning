#!/usr/bin/env python3
"""Part 8 client: exactness (token ids) and speed for STRATA_PIPELINE_PENALTIES.

Runs INSIDE a `strata` job (GPU through the broker only).  Reuses lab/strata/bench.py's server launcher and SSE
client.  Two modes:

  pen.py exact --build /scratch/build/<id> ...    3 short prompts + a 61k prompt, presence_penalty 1.5, thinking off,
                                                  greedy: ids with penalties=0 vs 1, force_miss=3, and a seeded
                                                  temperature-0.7 request (ids read from the engine log's IDS lines,
                                                  STRATA_ECHO_IDS=1).
  pen.py speed --build ... --tokens 61000 ...     one server, switch file alternating off/on, 4 requests per arm,
                                                  1024 tokens, presence_penalty 1.5, thinking off.

Results: one JSON line per request on stdout and a results.jsonl in the run dir.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work/lab/strata")
import bench  # noqa: E402

ENGINE_SUMMARY = re.compile(
    r"prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ \d+(?: of \d+)? read in (?P<read>[\d.]+) ms "
    r"\((?P<pp>[\d.]+) tok/s\), (?P<gen>\d+) generated in (?P<gen_ms>[\d.]+) ms \((?P<tg>[\d.]+) tok/s\)")
IDS = re.compile(r"^IDS (-?\d+)$", re.M)


def say(m):
    print(f"pen: {m}", file=sys.stderr, flush=True)


class A:
    pass


def run_dir_arg(p):
    return Path(p)


def log_read(path, off):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(off)
            txt = f.read()
            return txt, f.tell()
    except OSError:
        return "", off


def log_size(path):
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def request(args, prompt, arm, switch, temperature=0.0, seed=None, max_tokens=None, thinking_off=True):
    """One streaming request; returns the row with the engine's own numbers from the appended log."""
    sw = Path(args.switch_file)
    sw.parent.mkdir(parents=True, exist_ok=True)
    sw.write_text(switch + "\n", encoding="utf-8")
    payload = {"messages": [{"role": "user", "content": prompt}], "stream": True,
               "temperature": temperature, "max_tokens": max_tokens or args.max_tokens,
               "presence_penalty": 1.5, "stream_options": {"include_usage": True}}
    if thinking_off:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if seed is not None:
        payload["seed"] = seed
    off = log_size(args.engine_log)
    got = bench.chat_stream(args.host, args.port, payload, read_timeout=args.read_timeout)
    usage = got["usage"] or {}
    ct = usage.get("completion_tokens")
    pt = usage.get("prompt_tokens")
    decode_s = (got["last_at"] - got["first_token_at"]) if got["first_token_at"] is not None else None
    time.sleep(0.05)
    txt, _ = log_read(args.engine_log, off)
    row = {"arm": arm, "switch": switch, "temperature": temperature, "seed": seed,
           "prompt_tokens": pt, "completion_tokens": ct,
           "ttft_s": round(got["ttft_s"], 3),
           "client_decode_tok_s": (round((ct - 1) / decode_s, 2) if ct and ct > 1 and decode_s else None),
           "wall_s": round(got["last_at"] - got["t0"], 3), "finish": got["finish"]}
    m = ENGINE_SUMMARY.search(txt)
    if m:
        row["engine_read_ms"] = float(m["read"])
        row["engine_gen_ms"] = float(m["gen_ms"])
        row["engine_decode_tok_s"] = float(m["tg"])
        row["engine_prefill_tok_s"] = float(m["pp"])
    blocks = bench.parse_engine_log(txt)
    if blocks:
        b = blocks[-1]
        for k in ("dt_ms_win", "dt_tok_win", "dt_T", "dt_windows", "windows", "ms_per_window", "on_path",
                  "spec_launches", "rolled_back", "below_gate", "fresh_ms", "spec_ms", "cache_pct"):
            if k in b:
                row[k] = b[k]
        if b.get("windows"):
            row["f_on"] = round(b.get("on_path", 0) / b["windows"], 3)
    ids = [int(x) for x in IDS.findall(txt)]
    if ids:
        row["ids"] = ids
        row["ids_n"] = len(ids)
    say(f"{arm}: {ct} tok, client {row.get('client_decode_tok_s')} tok/s, engine {row.get('engine_decode_tok_s')}, "
        f"ms/w {row.get('dt_ms_win') or row.get('ms_per_window')}, f_on {row.get('f_on')}, ids {len(ids)}")
    return row


def write_row(run_dir, row):
    with open(Path(run_dir) / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def cmp_ids(a, b):
    ia, ib = a.get("ids") or [], b.get("ids") or []
    n = min(len(ia), len(ib))
    first = next((i for i in range(n) if ia[i] != ib[i]), None)
    return {"n_a": len(ia), "n_b": len(ib), "same_n": len(ia) == len(ib),
            "first_diff": first, "equal": len(ia) == len(ib) and first is None}


def start_server(args, set_config=None):
    a = A()
    a.build = args.build
    a.src_root = Path("/strata")
    a.config = args.config
    a.cold = False
    a.env_pairs = dict(kv.split("=", 1) for kv in args.env)
    a.set_args = dict(kv.split("=", 1) for kv in args.set_arg)
    a.set_config = dict(set_config or {})
    a.engine_args = []
    a.host = args.host
    a.port = args.port
    a.run_dir = Path(args.run_dir)
    a.run_dir.mkdir(parents=True, exist_ok=True)
    srv = bench.Server(a, a.run_dir)
    srv.start()
    info = srv.wait_ready(args.timeout)
    args.engine_log = a.engine_log
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    return srv, a, cfg, info


def exact(args):
    srv, a, cfg, info = start_server(args)
    say(f"config {a.config}, engine log {args.engine_log}, max_context {info.get('max_context')}")
    if args.exact_force_miss:
        pass
    short = bench.short_cases(Path("/work/lab/strata/prompts"))
    out = {"config": str(a.config), "build": args.build, "prompts": [], "cmp": []}
    tok = bench.load_tokenizer(Path(cfg["tokenizer"]))
    long_prompt = bench.long_context(Path("/strata"), args.tokens, tok)
    cases = [(s["case"], s["prompt"]) for s in short] + [("long61k", long_prompt)]
    try:
        for case, prompt in cases:
            # warm the conversation cache with the same prompt, penalties off (discarded)
            request(args, prompt, "warm", "penalties=0", max_tokens=8)
            r_off = request(args, prompt, "greedy_off", "penalties=0")
            r_on = request(args, prompt, "greedy_on", "penalties=1")
            r_off2 = request(args, prompt, "greedy_off2", "penalties=0")
            r_on2 = request(args, prompt, "greedy_on2", "penalties=1")
            r_fm = request(args, prompt, "greedy_on_force_miss3", "penalties=1 force_miss=3")
            s_off = request(args, prompt, "sampled_off", "penalties=0", temperature=0.7, seed=42)
            s_on = request(args, prompt, "sampled_on", "penalties=1", temperature=0.7, seed=42)
            s_off2 = request(args, prompt, "sampled_off2", "penalties=0", temperature=0.7, seed=42)
            for r in (r_off, r_on, r_off2, r_on2, r_fm, s_off, s_on, s_off2):
                r["case"] = case
                write_row(a.run_dir, r)
            c = {"case": case,
                 "off_vs_off2": cmp_ids(r_off, r_off2),
                 "on_vs_on2": cmp_ids(r_on, r_on2),
                 "off_vs_on": cmp_ids(r_off, r_on),
                 "on_vs_on2_greedy": cmp_ids(r_on, r_on2),
                 "force_miss_vs_off": cmp_ids(r_off, r_fm),
                 "sampled_off_vs_off2": cmp_ids(s_off, s_off2),
                 "sampled_off_vs_on": cmp_ids(s_off, s_on),
                 "dedup": {"off2": r_off2.get("ids") == r_on.get("ids"),
                           "fm": r_fm.get("ids") == r_off.get("ids")}}
            out["cmp"].append(c)
            say(f"CMP {case}: {json.dumps(c)}")
    finally:
        how = srv.stop()
        srv.close()
        say(f"server stop: {how}")
    (a.run_dir / "exactness.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    allok = all(c["off_vs_off2"]["equal"] and c["on_vs_on2"]["equal"] and c["off_vs_on"]["equal"]
                and c["force_miss_vs_off"]["equal"] and
                (not c["sampled_off_vs_off2"]["equal"] or c["sampled_off_vs_on"]["equal"])
                for c in out["cmp"])
    say(f"EXACTNESS {'PASS' if allok else 'FAIL'}")
    return 0 if allok else 1


def speed(args):
    srv, a, cfg, info = start_server(args)
    say(f"config {a.config}, engine log {args.engine_log}")
    tok = bench.load_tokenizer(Path(cfg["tokenizer"]))
    prompt = bench.long_context(Path("/strata"), args.tokens, tok)
    rows = []
    try:
        for i in range(args.repeat * 2):
            arm = "off" if i % 2 == 0 else "on"
            r = request(args, prompt, arm, f"penalties={1 if arm == 'on' else 0}")
            r["order"] = i
            r["case"] = f"{args.tokens}"
            rows.append(r)
            write_row(a.run_dir, r)
    finally:
        how = srv.stop()
        srv.close()
        say(f"server stop: {how}")
    import statistics as st
    for arm in ("off", "on"):
        sel = [r for r in rows if r["arm"] == arm]
        sel2 = sel[1:] if len(sel) > 1 else sel
        for label, xs in (("all", sel), ("warm", sel2)):
            ct = [r["client_decode_tok_s"] for r in xs if r.get("client_decode_tok_s")]
            et = [r["engine_decode_tok_s"] for r in xs if r.get("engine_decode_tok_s")]
            mw = [r.get("dt_ms_win") or r.get("ms_per_window") for r in xs
                  if (r.get("dt_ms_win") or r.get("ms_per_window"))]
            fo = [r["f_on"] for r in xs if r.get("f_on") is not None]
            say(f"SPEED {args.tokens} {arm} {label}: n={len(xs)} client med {st.median(ct) if ct else None} "
                f"engine med {st.median(et) if et else None} ms/w med {st.median(mw) if mw else None} "
                f"f_on {st.median(fo) if fo else None}")
    (a.run_dir / "speed.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


def fresh(args):
    """One FRESH server per arm (one request each), so both arms start from the same expert-cache state.

    A reused server is not a valid exactness lane: the expert cache admits without eviction, so a request's
    rounding depends on every earlier request of the same engine (measured: two identical serial requests 200
    tokens apart diverge at token 87)."""
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    tok = bench.load_tokenizer(Path(json.loads(Path(args.config).read_text(encoding="utf-8-sig"))["tokenizer"]))
    cache = {}
    rows, out = [], {"plan": str(args.plan), "build": args.build, "runs": [], "cmp": []}
    for i, spec in enumerate(plan):
        case = spec["case"]
        if case not in cache:
            cache[case] = (bench.short_cases(Path("/work/lab/strata/prompts"))[0]["prompt"]
                           if case == "short1" else bench.long_context(Path("/strata"), spec.get("tokens", args.tokens), tok))
        rd = Path(args.run_dir) / f"r{i:02d}-{case}-{spec['arm']}"
        rd.mkdir(parents=True, exist_ok=True)
        args.run_dir = str(rd)
        # no learned-profile carry-over: the config's expert_profile_save makes the next start begin from the
        # previous arm's learned profile, which would break the "same starting state" of a fresh-server arm
        srv, a, cfg, info = start_server(args, set_config={"expert_profile_save": ""})
        try:
            arm = spec["arm"]
            sw = "penalties=1" if arm.startswith("on") or arm == "fm" else "penalties=0"
            if arm == "fm":
                sw += f" force_miss={spec.get('force_miss', 3)}"
            temp = 0.7 if spec.get("sampled") else 0.0
            seed = spec.get("seed", 42) if temp > 0 else None
            r = request(args, cache[case], arm, sw, temperature=temp, seed=seed,
                        max_tokens=spec.get("max_tokens", args.max_tokens))
            r["case"] = case
            r["server"] = i
            r["run_dir"] = str(rd)
            rows.append(r)
            write_row(rd, r)
            out["runs"].append({k: v for k, v in r.items() if k != "ids"} | {"ids_n": len(r.get("ids", []))})
            say(f"FRESH {i} {case} {arm}: {r.get('completion_tokens')} tok, engine {r.get('engine_decode_tok_s')}, "
                f"f_on {r.get('f_on')}, ids {len(r.get('ids', []))}")
        finally:
            say(f"server {i} stop: {srv.stop()}")
            srv.close()

    def by(case, arm, sampled=False):
        return [r for r in rows if r["case"] == case and r["arm"] == arm and bool(r.get("seed")) == sampled]

    for case in dict.fromkeys(r["case"] for r in rows):
        for arm, a2 in (("off", "off2"), ("on", "on2")):
            x, y = by(case, arm)[:1], by(case, a2)[:1]
            if x and y:
                out["cmp"].append({"case": case, "kind": f"{arm}_vs_{a2}_greedy", **cmp_ids(x[0], y[0])})
        o, n = by(case, "off")[:1], by(case, "on")[:1]
        if o and n:
            out["cmp"].append({"case": case, "kind": "greedy_off_vs_on", **cmp_ids(o[0], n[0])})
        fm = by(case, "fm")[:1]
        if o and fm:
            out["cmp"].append({"case": case, "kind": "greedy_force_miss_vs_off", **cmp_ids(o[0], fm[0])})
        so, so2, sn = by(case, "off", True)[:1], by(case, "off2", True)[:1], by(case, "on", True)[:1]
        if so and so2:
            out["cmp"].append({"case": case, "kind": "sampled_off_vs_off2", **cmp_ids(so[0], so2[0])})
        if so and sn:
            out["cmp"].append({"case": case, "kind": "sampled_off_vs_on", **cmp_ids(so[0], sn[0])})
    (Path(args.run_dir).parent / "fresh.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for c in out["cmp"]:
        say("CMP " + json.dumps(c))
    need = [c for c in out["cmp"] if c["kind"] in ("off_vs_off2_greedy", "on_vs_on2_greedy", "greedy_off_vs_on",
                                                   "greedy_force_miss_vs_off")]
    need += [c for c in out["cmp"] if c["kind"] == "sampled_off_vs_on"
             and next((x for x in out["cmp"] if x["case"] == c["case"] and x["kind"] == "sampled_off_vs_off2"),
                      {"equal": False})["equal"]]
    ok = all(c["equal"] for c in need)
    say(f"EXACTNESS {'PASS' if ok else 'FAIL'} ({len(need)} comparisons)")
    return 0 if ok else 1


def dump(args):
    """One server, a fixed request plan (switch / force_miss per request), everything dumped by STRATA_DUMP_HIST."""
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    srv, a, cfg, info = start_server(args)
    say(f"config {a.config}, engine log {args.engine_log}")
    tok = bench.load_tokenizer(Path(cfg["tokenizer"]))
    cache = {}
    try:
        for i, spec in enumerate(plan):
            case = spec["case"]
            if case not in cache:
                shorts = {x["case"]: x["prompt"] for x in bench.short_cases(Path("/work/lab/strata/prompts"))}
                cache[case] = (shorts[case] if case in shorts
                               else bench.long_context(Path("/strata"), spec.get("tokens", args.tokens), tok))
            r = request(args, cache[case], spec.get("arm", spec["switch"]), spec["switch"],
                        temperature=spec.get("temperature", 0.0),
                        seed=spec.get("seed") if spec.get("temperature") else None,
                        max_tokens=spec.get("max_tokens", args.max_tokens))
            r["case"] = case
            r["order"] = i
            write_row(a.run_dir, r)
            rows = (Path(a.run_dir) / "results.jsonl")
            say(f"DUMP {i} {case} switch='{spec['switch']}': {r.get('completion_tokens')} tok, "
                f"engine {r.get('engine_decode_tok_s')}, f_on {r.get('f_on')}")
    finally:
        say(f"server stop: {srv.stop()}")
        srv.close()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("exact", "speed", "fresh", "dump"))
    ap.add_argument("--build", required=True, help="a lab build dir, /scratch/build/<id>")
    ap.add_argument("--config", default="/strata/lab-configs/flashnext-lab.json")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=61000, help="long prompt tokens")
    ap.add_argument("--repeat", type=int, default=4, help="requests per arm (speed)")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--read-timeout", type=float, default=1800.0)
    ap.add_argument("--switch-file", default="/scratch/p8/switch.txt")
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--set-arg", action="append", default=[], metavar="FLAG=VALUE")
    ap.add_argument("--exact-force-miss", action="store_true")
    ap.add_argument("--plan", help="fresh: JSON list of {case, arm, tokens, sampled, seed, force_miss, max_tokens}")
    args = ap.parse_args(argv)
    return {"exact": exact, "speed": speed, "fresh": fresh, "dump": dump}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
