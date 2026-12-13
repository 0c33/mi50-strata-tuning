#!/usr/bin/env python3
"""Offline MTP/draft-head calibration from cached target hidden states + top-K logits.

    python3 mtp_calib.py fit --taps TAP.bin --logpos RUN.tsv --head head.safetensors \
        --out mtp_calib.safetensors --report report.json

    python3 mtp_calib.py verify --artifact mtp_calib.safetensors --taps TAP.bin \
        --logpos RUN.tsv --head head.safetensors --report recheck.json

    python3 mtp_calib.py selftest --out /tmp/mtp-calib-selftest

    python3 mtp_calib.py info --artifact mtp_calib.safetensors

Inputs are the artifacts the engine already writes:
  * STRATA_TAP_FILE (STAP magic): int32 pos, token, then nt x n_embd float32 taps
    (src/core/verify.cpp::tap_write, STRATA_TAP_LAYERS).
  * STRATA_LOGPOS with STRATA_LOGPOS_TOPK=K: TSV rows whose last K fields are
    'token_id:logprob' (src/core/verify.cpp::window_logprobs).
  * the draft head, a [V, d] F32/F16/BF16 tensor in safetensors or a raw plane.

The default fit is a rank-16 correction dW = B.A on top of that head: A is a
seeded sparse sign projection (so the GPU apply is one small matvec), B and the
per-token bias are fitted by ridge regression against the target top-K logits.
--mode scale-zp instead calibrates per-group int8 head scale/zero-point.

Verification re-reads the artifact from disk, checks its sha256/shapes, and
reports top-1 agreement, top-K recall, NLL, logit MSE and the expected number
of accepted draft tokens per window, before and after calibration.  The fit
holds out --eval-frac of the positions so the reported gain is out of sample.

Python stdlib only; no torch, numpy or GPU access.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import sys
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import artifact as art
import cache_io
import fitlib
from safetensors_io import write_safetensors, pack_f32


# --------------------------------------------------------------------- helpers
def eprint(*a):
    print(*a, file=sys.stderr)


def parse_common(ap):
    ap.add_argument("--taps", required=True, help="STRATA_TAP_FILE binary (STAP magic)")
    ap.add_argument("--logpos", required=True, help="STRATA_LOGPOS TSV with STRATA_LOGPOS_TOPK fields")
    ap.add_argument("--head", help="draft head: safetensors or raw f32/f16/bf16 [V,d] plane; '-' = none")
    ap.add_argument("--vocab", help="optional int32 draft token ids (rows of the head)")
    ap.add_argument("--head-tensor", help="head tensor name in the safetensors file")
    ap.add_argument("--head-dtype", default="f32", help="raw head dtype: f32|f16|bf16 (default f32)")
    ap.add_argument("--head-vocab", type=int, help="raw head row count")
    ap.add_argument("--head-dim", type=int, help="raw head column count")
    ap.add_argument("--tap-mode", default="last", choices=["last", "first", "mean", "concat", "index"])
    ap.add_argument("--tap-layer", type=int, help="0-based tap index for --tap-mode index")
    ap.add_argument("--max-samples", type=int, default=4096,
                    help="cap the positions read from the tap file, evenly spaced (default 4096; 0 = all)")
    ap.add_argument("--window", type=int, default=8, help="verify window width for acceptance estimate")
    ap.add_argument("--eval-samples", type=int, default=0, help="cap verification positions (0 = all)")


def load_inputs(a, need_head=True):
    taps = cache_io.read_taps(a.taps, a.tap_mode, a.tap_layer, a.max_samples)
    rows = cache_io.read_logpos(a.logpos)
    samples, nobs = cache_io.join(taps, rows, max_samples=a.max_samples)
    head = None
    if a.head and a.head != "-":
        head = cache_io.HeadReader(a.head, a.head_tensor, a.head_dtype, a.head_vocab, a.head_dim)
    elif need_head:
        raise SystemExit("fit/verify needs --head (use --head - only for a base-less check)")
    filt = set(cache_io.read_token_ids(a.vocab)) if a.vocab else None
    return taps, samples, nobs, head, filt


def fmt_metrics(m: dict) -> str:
    return (f"top1={m['top1_agreement']:.4f}  topk_recall={m['topk_recall']:.4f}  "
            f"nll={m['nll']:.4f}  mse={m['logit_mse']:.4f}  "
            f"accept/win={m['expected_accepted_per_window']:.3f}")


def report_json(path, data):
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")


# ---------------------------------------------------------------------- fit
def cmd_fit(a):
    mode = a.mode
    rank = a.rank if mode == "adapter" else 0
    group = a.group if mode == "scale-zp" else 0
    if os.path.dirname(os.path.abspath(a.out)):
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    taps, samples, nobs, head, filt = load_inputs(a)
    sources = {"source_tap_sha256": art.sha256_file(a.taps),
               "source_logpos_sha256": art.sha256_file(a.logpos)}
    if head:
        sources["source_head_sha256"] = art.sha256_file(head.path if head.reader is None else head.path)

    # hold out positions before fitting, so the reported gain is out of sample
    order = list(range(len(samples)))
    random.Random(a.seed ^ 0x5EED).shuffle(order)
    neval = int(len(order) * a.eval_frac) if 0.0 <= a.eval_frac <= 1.0 else 0
    eval_idx, fit_idx = order[:neval], order[neval:]
    if not fit_idx:
        fit_idx = eval_idx[:]
    fit_samples = [samples[i] for i in fit_idx]
    eval_samples = [samples[i] for i in eval_idx] or fit_samples
    eprint(f"mtp_calib: {len(samples)} positions, {nobs} observations, "
           f"{len(fit_samples)} fit / {len(eval_samples)} eval, dim={taps['dim']}")

    fit_scratch = mode == "scale-zp"
    prep, n_tok = fitlib.prepare(fit_samples, head, filt, a.weight, a.tau, scratch=fit_scratch)
    ev, _ = fitlib.prepare(eval_samples, head, set(prep.token_ids), a.weight, a.tau,
                           scratch=fit_scratch)
    fit_meta = {"rank": rank, "nnz": a.nnz, "seed": a.seed, "ridge": a.ridge,
                "weight": a.weight, "refine_steps": a.refine_steps, "group": group,
                "fit_samples": len(fit_samples), "eval_samples": len(eval_samples),
                "observations": prep.nobs, "eval_frac": a.eval_frac}

    if mode == "adapter":
        if a.fit_samples and a.fit_samples < len(prep.samples):
            idx = random.Random(a.seed).sample(range(len(prep.samples)), a.fit_samples)
            prep = fitlib.subset_prepared(prep, sorted(idx))
        pattern = fitlib.make_projection(rank, prep.dim, a.nnz, a.seed)
        feats = fitlib.features(prep, pattern, rank)
        B, bias = fitlib.fit_B(prep, feats, rank, a.ridge)
        for _ in range(a.refine_steps):
            fitlib.refine_A(prep, pattern, rank, B, bias, a.lr, a.seed, a.refine_samples)
            feats = fitlib.features(prep, pattern, rank)
            B, bias = fitlib.fit_B(prep, feats, rank, a.ridge)
        A = fitlib.dense_A(pattern, rank, prep.dim)
        out = art.Artifact("adapter", prep.dim, rank, n_tok, 0, prep.token_ids, {},
                           A=A, B=B, bias=bias)
    else:
        codes, scale, zp = fitlib.quantize_head(head, prep.token_ids, group)
        if a.fit_samples and a.fit_samples < len(prep.samples):
            idx = sorted(random.Random(a.seed).sample(range(len(prep.samples)), a.fit_samples))
            sub = fitlib.subset_prepared(prep, idx)
            scale, zp, zbias = fitlib.fit_scale_zp(sub, codes, scale, zp, prep.dim, group, a.ridge)
        else:
            scale, zp, zbias = fitlib.fit_scale_zp(prep, codes, scale, zp, prep.dim, group, a.ridge)
        out = art.Artifact("scale-zp", prep.dim, 0, n_tok, group, prep.token_ids, {},
                           codes=codes, scale=scale, zp=zp, bias=zbias)

    out.metadata.update(art.base_metadata(mode, rank, prep.dim, n_tok, group, sources, fit_meta))
    art.write(a.out, out, a.format)
    eprint(f"mtp_calib: wrote {a.out} ({os.path.getsize(a.out)} bytes, {a.format})")

    # verification pass: re-read the artifact from disk, never reuse fit objects
    got = art.read(a.out)
    if got.vocab != n_tok or got.dim != prep.dim or got.mode != mode:
        raise SystemExit("verify: artifact metadata disagrees with the fit")
    if a.check_sources:
        for key, path in (("source_tap_sha256", a.taps), ("source_logpos_sha256", a.logpos),
                          ("source_head_sha256", head.path if head else None)):
            want = got.metadata.get(key)
            if want and path and art.sha256_file(path) != want:
                raise SystemExit(f"verify: {path} changed since the artifact was fitted ({key})")

    def corrected(p):
        if mode == "adapter":
            return fitlib.adapted_logits(p, got.A, got.B, got.bias, got.token_ids, rank, p.dim)
        return fitlib.lowbit_logits(p, got.codes, got.scale, got.zp, got.bias, p.dim, group)

    def baseline(p):
        if mode == "adapter":
            return p.base
        return fitlib.head_logits(p, head)

    ev_fit = fitlib.metrics(prep, corrected(prep), a.window)
    ev_val = fitlib.metrics(ev, corrected(ev), a.window)
    base_val = fitlib.metrics(ev, baseline(ev), a.window)
    base_fit = fitlib.metrics(prep, baseline(prep), a.window)

    result = {"artifact": os.path.abspath(a.out), "format": a.format, "mode": mode,
              "rank": rank, "dim": prep.dim, "vocab": n_tok, "group": group,
              "samples_fit": len(prep.samples), "samples_eval": len(ev.samples),
              "observations": prep.nobs, "metadata": got.metadata,
              "baseline_eval": base_val, "calibrated_eval": ev_val,
              "baseline_fit": base_fit, "calibrated_fit": ev_fit}
    print(f"mode {mode}  rank {rank}  dim {prep.dim}  draft tokens {n_tok}  "
          f"window {a.window}")
    print("eval   BEFORE  " + fmt_metrics(base_val))
    print("eval   AFTER   " + fmt_metrics(ev_val))
    print("train  BEFORE  " + fmt_metrics(base_fit))
    print("train  AFTER   " + fmt_metrics(ev_fit))
    gain = ev_val["top1_agreement"] - base_val["top1_agreement"]
    print(f"out-of-sample top-1 gain: {gain:+.4f}")
    report_json(a.report, result)
    if a.require_gain and gain <= 0:
        eprint("mtp_calib: --require-gain: no out-of-sample improvement")
        return 2
    return 0


# ------------------------------------------------------------------- verify
def cmd_verify(a):
    arti = art.read(a.artifact)
    mode, rank, group, dim = arti.mode, arti.rank, arti.group, arti.dim
    taps, samples, nobs, head, filt = load_inputs(a, need_head=False)
    if head and head.dim != dim:
        raise SystemExit(f"verify: artifact dim {dim} != head dim {head.dim}")
    prep, _ = fitlib.prepare(samples, head, set(arti.token_ids), a.weight, a.tau,
                             scratch=(mode == "scale-zp"))
    if a.verify_samples and a.verify_samples < len(prep.samples):
        idx = sorted(random.Random(1127).sample(range(len(prep.samples)), a.verify_samples))
        prep = fitlib.subset_prepared(prep, idx)
    if a.check_sources:
        for key, path in (("source_tap_sha256", a.taps), ("source_logpos_sha256", a.logpos),
                          ("source_head_sha256", head.path if head else None)):
            want = arti.metadata.get(key)
            if want and path and art.sha256_file(path) != want:
                raise SystemExit(f"verify: {path} changed since fit ({key})")
    if mode == "adapter":
        got = fitlib.adapted_logits(prep, arti.A, arti.B, arti.bias, arti.token_ids, rank, dim)
        base = prep.base
    else:
        got = fitlib.lowbit_logits(prep, arti.codes, arti.scale, arti.zp, arti.bias, dim, group)
        base = fitlib.head_logits(prep, head) if head else [[0.0] * len(o) for o in prep.base]
    after = fitlib.metrics(prep, got, a.window)
    before = fitlib.metrics(prep, base, a.window)
    result = {"artifact": os.path.abspath(a.artifact), "mode": mode, "rank": rank,
              "dim": dim, "vocab": arti.vocab, "group": group, "metadata": arti.metadata,
              "baseline": before, "calibrated": after,
              "gain_top1": after["top1_agreement"] - before["top1_agreement"]}
    print(f"verify {a.artifact}: mode={mode} vocab={arti.vocab} dim={dim} "
          f"rank={rank} group={group}")
    print("BEFORE  " + fmt_metrics(before))
    print("AFTER   " + fmt_metrics(after))
    print(f"gain top-1: {result['gain_top1']:+.4f}")
    report_json(a.report, result)
    if a.require_gain and result["gain_top1"] <= 0:
        return 2
    return 0


# --------------------------------------------------------------------- info
def cmd_info(a):
    x = art.read(a.artifact)
    print(f"artifact: {a.artifact}")
    print(f"mode={x.mode} dim={x.dim} rank={x.rank} vocab={x.vocab} group={x.group}")
    print(f"token_ids: {x.token_ids[:12]}{' ...' if x.vocab > 12 else ''}")
    print("metadata:")
    for k in sorted(x.metadata):
        print(f"  {k}: {x.metadata[k]}")
    return 0


# ----------------------------------------------------------------- selftest
def _write_fixture(out, d=64, n=320, V=96, K=16, nt=2):
    os.makedirs(out, exist_ok=True)
    rng = random.Random(1127)
    rank, nnz, group = 16, 16, 32
    pat = fitlib.make_projection(rank, d, nnz, 1127)
    A = fitlib.dense_A(pat, rank, d)
    # A large constant component in h plus a spread-out bias direction makes the
    # target argmax stable; the rank-16 corruption is large enough to flip it.
    Wt = [[(V - v) * 0.02 if f == 0 else rng.gauss(0, 0.01) for f in range(d)] for v in range(V)]
    C = [[rng.gauss(0, 0.30) for _ in range(rank)] for _ in range(V)]
    Wd = [[Wt[v][f] - sum(C[v][k] * A[k * d + f] for k in range(rank)) for f in range(d)]
          for v in range(V)]
    samples = [[3.0] + [rng.gauss(0, 1.0 / math.sqrt(d)) for _ in range(d - 1)] for _ in range(n)]
    tap_path = os.path.join(out, "tap.bin")
    with open(tap_path, "wb") as f:
        f.write(struct.pack("<4i", cache_io.TAP_MAGIC, 1, d, nt))
        f.write(struct.pack("<%di" % nt, *[5, 11]))
        for i, h in enumerate(samples):
            f.write(struct.pack("<ii", i, rng.randrange(V)))
            arr = array("f", [x * 1.1 for x in h] + h)
            f.write(arr.tobytes())
    lp_path = os.path.join(out, "logpos.tsv")
    with open(lp_path, "w", encoding="utf-8") as f:
        for i, h in enumerate(samples):
            logits = [fitlib.dot(Wt[v], h) for v in range(V)]
            lse = fitlib.logsumexp(logits)
            lp = [z - lse for z in logits]
            order = sorted(range(V), key=lambda v: -logits[v])
            top = order[:K]
            target = top[0]
            fields = [str(i), str(target), f"{lp[target]:.9f}", str(top[0]), f"{lp[top[0]]:.9f}",
                      "1", "0.0", "0.0"] + [f"{v}:{lp[v]:.6f}" for v in top]
            f.write("\t".join(fields) + "\n")
    head_path = os.path.join(out, "head.safetensors")
    write_safetensors(head_path, {"draft_head.weight": ("F32", [V, d],
                                                        pack_f32(x for row in Wd for x in row))})
    # A second head with a per-group scale error, for the scale-zp smoke test.
    wz_path = os.path.join(out, "head_scale_bad.safetensors")
    Wz = [[Wt[v][f] * (1.5 if (v // group) % 2 else 0.7) for f in range(d)] for v in range(V)]
    write_safetensors(wz_path, {"draft_head.weight": ("F32", [V, d],
                                                     pack_f32(x for row in Wz for x in row))})
    return tap_path, lp_path, head_path, wz_path


def cmd_selftest(a):
    out = os.path.abspath(a.out)
    tap, lp, head, wz = _write_fixture(out, a.dim, a.samples, a.vocab, a.topk)
    print(f"selftest: fixture in {out}")
    fit_args = argparse.Namespace(taps=tap, logpos=lp, head=head, vocab=None, head_tensor=None,
                                  head_dtype="f32", head_vocab=None, head_dim=None,
                                  tap_mode="last", tap_layer=None, max_samples=0, window=8,
                                  eval_samples=0, mode="adapter", rank=16, group=32, nnz=16,
                                  seed=1127, ridge=1e-5, weight="flat", tau=2.0,
                                  refine_steps=0, refine_samples=512, lr=0.05, fit_samples=0,
                                  eval_frac=0.3, format="safetensors", report=None,
                                  require_gain=False, check_sources=True, out=os.path.join(out, "calib.safetensors"))
    rc = cmd_fit(fit_args)
    if rc:
        return rc
    ver = argparse.Namespace(artifact=fit_args.out, taps=tap, logpos=lp, head=head, vocab=None,
                             head_tensor=None, head_dtype="f32", head_vocab=None, head_dim=None,
                             tap_mode="last", tap_layer=None, max_samples=0, window=8,
                             eval_samples=0, verify_samples=0, weight="flat", tau=2.0, report=None,
                             require_gain=False, check_sources=True)
    rc = cmd_verify(ver)
    if rc:
        return rc
    obj = art.read(fit_args.out)
    base = cache_io.HeadReader(head)
    prep, _ = fitlib.prepare(cache_io.join(cache_io.read_taps(tap), cache_io.read_logpos(lp))[0], base)
    bm = fitlib.metrics(prep, prep.base, 8)
    m = fitlib.metrics(prep, fitlib.adapted_logits(prep, obj.A, obj.B, obj.bias,
                                                   obj.token_ids, 16, obj.dim), 8)
    gain = m["top1_agreement"] - bm["top1_agreement"]
    if gain < 0.5:
        eprint(f"selftest FAIL: adapter top-1 gain {gain:.3f} < 0.5")
        return 1
    # scale/zp path: binary artifact roundtrip + finite metrics
    sz = argparse.Namespace(**{**vars(fit_args), "head": wz,
                               "mode": "scale-zp", "rank": 0, "group": 32,
                               "fit_samples": 128, "format": "binary",
                               "out": os.path.join(out, "calib_scale_zp.bin"),
                               "eval_frac": 0.3})
    if cmd_fit(sz):
        return 1
    ver2 = argparse.Namespace(**{**vars(ver), "artifact": sz.out, "head": wz,
                                 "verify_samples": 128})
    if cmd_verify(ver2):
        return 1
    print(f"selftest PASS: adapter gain {gain:+.3f}, scale-zp binary verified")
    return 0


# ----------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fit", help="fit a calibration adapter and verify it")
    parse_common(p)
    p.add_argument("--out", required=True, help="output safetensors (or binary) artifact")
    p.add_argument("--mode", default="adapter", choices=["adapter", "scale-zp"])
    p.add_argument("--rank", type=int, default=16, help="adapter rank (default 16)")
    p.add_argument("--group", type=int, default=32, help="scale-zp group size in vocab rows")
    p.add_argument("--nnz", type=int, default=32, help="nonzeros per A row (default 32)")
    p.add_argument("--seed", type=int, default=1127)
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--weight", default="flat", choices=["flat", "rank", "exp"])
    p.add_argument("--tau", type=float, default=2.0, help="--weight exp decay")
    p.add_argument("--refine-steps", type=int, default=0, help="gradient steps on A (default 0)")
    p.add_argument("--refine-samples", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--fit-samples", type=int, default=0, help="cap samples used for the fit")
    p.add_argument("--eval-frac", type=float, default=0.3,
                   help="fraction of positions held out for verification (default 0.3)")
    p.add_argument("--format", default="safetensors", choices=["safetensors", "binary"])
    p.add_argument("--report", help="write the full metrics JSON here")
    p.add_argument("--require-gain", action="store_true", help="exit 2 if out-of-sample top-1 does not improve")
    p.add_argument("--check-sources", action="store_true", default=True)
    p.set_defaults(func=cmd_fit)

    v = sub.add_parser("verify", help="recheck a fitted artifact against cached data")
    parse_common(v)
    v.add_argument("--artifact", required=True)
    v.add_argument("--report")
    v.add_argument("--verify-samples", type=int, default=0,
                   help="cap verification positions (useful for the scale-zp path)")
    v.add_argument("--require-gain", action="store_true")
    v.add_argument("--check-sources", action="store_true", default=True)
    v.add_argument("--weight", default="flat", choices=["flat", "rank", "exp"])
    v.add_argument("--tau", type=float, default=2.0)
    v.set_defaults(func=cmd_verify)

    i = sub.add_parser("info", help="print artifact metadata")
    i.add_argument("--artifact", required=True)
    i.set_defaults(func=cmd_info)

    s = sub.add_parser("selftest", help="generate a synthetic cache, fit, verify, assert gain")
    s.add_argument("--out", default="/tmp/mtp-calib-selftest")
    s.add_argument("--dim", type=int, default=64)
    s.add_argument("--samples", type=int, default=320)
    s.add_argument("--vocab", type=int, default=96)
    s.add_argument("--topk", type=int, default=16)
    s.set_defaults(func=cmd_selftest)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
