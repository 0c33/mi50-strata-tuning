"""Readers for the cached workload artifacts Strata's engine already writes.

STRATA_TAP_FILE (src/core/verify.cpp, Verifier::tap_write)
----------------------------------------------------------
  int32 magic = 0x50415453 ('STAP'), int32 version = 1, int32 n_embd, int32 nt
  int32 tap_layers[nt]
  repeated: int32 pos, int32 input_token, float32 hidden[nt][n_embd]

STRATA_LOGPOS (src/core/verify.cpp, Verifier::window_logprobs; with
STRATA_LOGPOS_TOPK=K, see tools/quant_quality.py)
-----------------------------------------------------------------------------
  pos \t target_id \t logp(target) \t argmax_id \t logp(argmax) \t hit \t
  logp(extra) \t logp(target without extra) \t [token_id:logp] * K

The drafter's head is read either from a safetensors file (a [V, d] float
tensor) or from a raw little-endian f32/f16/bf16 plane of V rows by d columns.
"""
from __future__ import annotations

import os
import struct
from array import array
from collections import namedtuple

from safetensors_io import SafeTensorsReader, bf16_to_f32, half_to_f32

TAP_MAGIC = 0x50415453  # 'STAP' as little-endian bytes

LogRow = namedtuple("LogRow", "pos target logp_target argmax logp_argmax hit extra extra_no entries")
Sample = namedtuple("Sample", "pos target argmax h obs")


def read_taps(path: str, mode: str = "last", layer_index: int | None = None,
              max_samples: int = 0):
    """Return a TapCache with one hidden vector per recorded position.

    mode: last | first | mean | concat | index.  'index' needs layer_index
    (0-based within the tap_layers list, not the model layer id).
    """
    if mode not in ("last", "first", "mean", "concat", "index"):
        raise ValueError(f"--tap-mode {mode}: expected last, first, mean, concat or index")
    with open(path, "rb") as f:
        head = f.read(16)
        if len(head) != 16:
            raise ValueError(f"{path}: truncated TAP header")
        magic, version, d, nt = struct.unpack("<iiii", head)
        if magic != TAP_MAGIC or version != 1 or d <= 0 or nt <= 0:
            raise ValueError(f"{path}: bad TAP header (magic=0x{magic:08x}, version={version}, "
                             f"n_embd={d}, nt={nt})")
        layers = list(struct.unpack("<%di" % nt, f.read(4 * nt)))
        rec = 8 + 4 * nt * d
        total = os.path.getsize(path)
        if (total - 16 - 4 * nt) % rec:
            raise ValueError(f"{path}: file size {total} is not a whole number of TAP records of {rec} bytes")
        n = (total - 16 - 4 * nt) // rec
        if n == 0:
            raise ValueError(f"{path}: no TAP records")
        stride = 1
        if max_samples and max_samples < n:
            stride = max(1, (n + max_samples - 1) // max_samples)
        if mode == "index" and (layer_index is None or not 0 <= layer_index < nt):
            raise ValueError(f"--tap-layer {layer_index}: expected 0..{nt - 1} ({nt} taps)")
        out_d = nt * d if mode == "concat" else d
        positions, tokens, hidden = [], [], []
        for i in range(n):
            buf = f.read(rec)
            if len(buf) != rec:
                raise ValueError(f"{path}: short read at TAP record {i}")
            pos, tok = struct.unpack_from("<ii", buf, 0)
            if i % stride:
                continue
            vals = array("f")
            vals.frombytes(buf[8:])
            if mode == "concat":
                h = vals
            elif mode == "last":
                h = vals[(nt - 1) * d:nt * d]
            elif mode == "first":
                h = vals[:d]
            elif mode == "index":
                h = vals[layer_index * d:(layer_index + 1) * d]
            else:  # mean over taps: the quantity DFlash2's drafter was trained on
                h = array("f", vals[:d])
                for t in range(1, nt):
                    b = t * d
                    for j in range(d):
                        h[j] += vals[b + j]
                inv = 1.0 / nt
                for j in range(d):
                    h[j] *= inv
            if len(h) != out_d:
                raise ValueError(f"{path}: internal TAP slice error")
            positions.append(pos)
            tokens.append(tok)
            hidden.append(h)
    return {"positions": positions, "tokens": tokens, "hidden": hidden,
            "dim": out_d, "tap_layers": layers, "path": path, "mode": mode}


def read_logpos(path: str):
    """Parse STRATA_LOGPOS rows, keeping the top-K id:logp fields."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 8:
                continue  # a comment / header line, or a row written without TOPK
            try:
                pos = int(parts[0])
                target = int(parts[1])
                lpt = float(parts[2])
                argmax = int(parts[3])
                lpa = float(parts[4])
                hit = int(float(parts[5]))
                extra = float(parts[6])
                extra_no = float(parts[7])
                entries = []
                for p in parts[8:]:
                    if not p:
                        continue
                    tok_s, sep, lp_s = p.partition(":")
                    if not sep:
                        raise ValueError("no ':' in top-k field")
                    entries.append((int(tok_s), float(lp_s)))
            except (ValueError, IndexError) as e:
                raise ValueError(f"{path}:{lineno}: malformed STRATA_LOGPOS row: {e}") from e
            rows.append(LogRow(pos, target, lpt, argmax, lpa, hit, extra, extra_no, entries))
    if not rows:
        raise ValueError(f"{path}: no STRATA_LOGPOS rows")
    return rows


def join(taps, logrows, max_samples: int = 0, max_obs: int = 0):
    """Align TAP hidden states to logpos rows by position.  Returns list[Sample]."""
    by_pos = {p: i for i, p in enumerate(taps["positions"])}
    if len(by_pos) != len(taps["positions"]):
        raise ValueError("tap file has duplicate positions; cannot align to logpos")
    chosen = []
    seen = set()
    for r in logrows:
        if r.pos in seen or r.pos not in by_pos or not r.entries:
            continue
        seen.add(r.pos)
        chosen.append(r)
    if max_samples and max_samples < len(chosen):
        step = len(chosen) / max_samples
        chosen = [chosen[min(len(chosen) - 1, int(i * step))] for i in range(max_samples)]
    out = []
    nobs = 0
    for r in chosen:
        i = by_pos[r.pos]
        obs = list(r.entries)
        if max_obs and max_obs < len(obs):
            obs = obs[:max_obs]
        out.append(Sample(r.pos, r.target, r.argmax, taps["hidden"][i], obs))
        nobs += len(obs)
    if not out:
        raise ValueError("no overlap between the tap positions and the logpos positions")
    return out, nobs


# --------------------------------------------------------------------------- head
class HeadReader:
    """Random access to the draft head's rows; only rows actually used are decoded."""

    HEAD_NAMES = ("draft_head.weight", "mtp_head.weight", "head.weight",
                  "lm_head.weight", "output.weight")

    def __init__(self, path: str, tensor: str | None = None, dtype: str | None = None,
                 vocab: int | None = None, dim: int | None = None):
        self.path = path
        self._cache: dict[int, array] = {}
        self.dtype = dtype
        if path.lower().endswith((".safetensors", ".st")):
            r = SafeTensorsReader(path)
            if tensor is not None:
                name = tensor
            else:
                name = next((n for n in self.HEAD_NAMES if n in r.tensors), None)
                if name is None:
                    cands = [n for n, e in r.tensors.items()
                             if len(e["shape"]) == 2 and e["dtype"] in ("F32", "F16", "BF16")]
                    if len(cands) != 1:
                        raise ValueError(f"{path}: cannot pick a head tensor; pass --head-tensor "
                                         f"(candidates: {cands[:8]})")
                    name = cands[0]
            e = r.tensors[name]
            if len(e["shape"]) != 2 or e["dtype"] not in ("F32", "F16", "BF16", "F64"):
                raise ValueError(f"{path}: head tensor {name} is not a 2-D float matrix")
            self.vocab, self.dim = e["shape"]
            self.dtype = e["dtype"]  # the file decides; --head-dtype is for raw planes only
            self.reader, self.name = r, name
            self.raw = None
        else:
            if not dtype or not vocab or not dim:
                raise ValueError("a raw head needs --head-dtype and --head-vocab/--head-dim")
            dt = dtype.upper()
            if dt in ("FP32", "F32"):
                dt = "F32"
            elif dt in ("FP16", "F16"):
                dt = "F16"
            elif dt in ("BF16", "BFLOAT16"):
                dt = "BF16"
            else:
                raise ValueError(f"--head-dtype {dtype}: expected f32, f16 or bf16")
            self.dtype = dt
            self.vocab, self.dim = int(vocab), int(dim)
            self.reader, self.name, self.raw = None, None, path
            sz = {"F32": 4, "F16": 2, "BF16": 2}[dt] * self.vocab * self.dim
            if os.path.getsize(path) < sz:
                raise ValueError(f"{path}: raw head is shorter than {sz} bytes")
        self.row_bytes = self.dim * (8 if self.dtype == "F64" else (4 if self.dtype == "F32" else 2))

    def row(self, token: int) -> array | None:
        """One head row as array('f') of length dim, or None for an invalid token id."""
        if token < 0 or token >= self.vocab:
            return None
        if token in self._cache:
            return self._cache[token]
        if self.reader is not None:
            e = self.reader.tensors[self.name]
            raw = self.reader.tensor_bytes(self.name)[token * self.row_bytes:(token + 1) * self.row_bytes]
            dt = e["dtype"]
        else:
            with open(self.raw, "rb") as f:
                f.seek(token * self.row_bytes)
                raw = f.read(self.row_bytes)
            dt = self.dtype
        if len(raw) != self.row_bytes:
            raise ValueError(f"short head row for token {token} in {self.path}")
        if dt == "F32":
            a = array("f"); a.frombytes(raw)
        elif dt == "F64":
            a = array("f", (float(v) for v in array("d", raw)))
        elif dt == "F16":
            u = array("H"); u.frombytes(raw)
            a = array("f", (half_to_f32(v) for v in u))
        else:
            u = array("H"); u.frombytes(raw)
            a = array("f", (bf16_to_f32(v) for v in u))
        self._cache[token] = a
        return a


def read_token_ids(path: str | None) -> list[int] | None:
    if not path:
        return None
    a = array("i")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return list(a)
