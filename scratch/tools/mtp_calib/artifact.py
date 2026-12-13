"""The calibrated artifact: safetensors (default) or a self-describing binary.

adapter mode tensors
  token_ids   I32 [V]         draft-vocab token id for row v of B
  A           F32 [rank, dim] seeded rank-r hidden-state projection
  B           F16 [V, rank]   fitted token-to-rank weights
  bias        F32 [V]         fitted per-token intercept

scale-zp mode tensors (int8 head, per-group affine dequant: code*scale - zp)
  token_ids   I32 [V]
  codes       U8  [V, dim]    signed int8 stored as U8 (two's complement)
  scale       F32 [G]
  zero_point  F32 [G]         G = ceil(V / group)
  bias        F32 [V]         per-token logit bias (logsumexp offset)

Binary layout (magic 'MTC1'):
  magic u32, version u32, mode u32, rank u32, dim u32, vocab u32, group u32,
  reserved u32, metadata_len u32, metadata JSON (UTF-8), then the tensors in
  the order above.  The metadata carries sha256 of every input file and of the
  tensor payload, so `verify` can reject a truncated or swapped artifact.
"""
from __future__ import annotations

import hashlib
import json
import struct
import time
from array import array

from safetensors_io import (SafeTensorsReader, pack_f16, pack_f32, pack_i32,
                            pack_u8, write_safetensors, half_to_f32)

MAGIC = 0x3143544D  # 'MTC1' bytes in little-endian u32
VERSION = 1
MODES = ("adapter", "scale-zp")


class Artifact:
    def __init__(self, mode, dim, rank, vocab, group, token_ids, metadata,
                 A=None, B=None, bias=None, codes=None, scale=None, zp=None):
        self.mode, self.dim, self.rank, self.vocab, self.group = mode, dim, rank, vocab, group
        self.token_ids = list(token_ids)
        self.metadata = dict(metadata)
        self.A, self.B, self.bias = A, B, bias
        self.codes, self.scale, self.zp = codes, scale, zp

    def payload(self) -> bytes:
        if self.mode == "adapter":
            if self.A is None or self.B is None or self.bias is None:
                raise ValueError("incomplete adapter artifact")
            return b"".join((pack_i32(self.token_ids), self.A.tobytes(),
                             pack_f16(x for row in self.B for x in row), pack_f32(self.bias)))
        if self.codes is None or self.scale is None or self.zp is None or self.bias is None:
            raise ValueError("incomplete scale-zp artifact")
        return b"".join((pack_i32(self.token_ids), self.codes,
                         pack_f32(self.scale), pack_f32(self.zp), pack_f32(self.bias)))


def _payload_sha(a: Artifact) -> str:
    return hashlib.sha256(a.payload()).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def base_metadata(mode, rank, dim, vocab, group, sources, fit=None):
    md = {
        "format_version": str(VERSION),
        "generator": "strata-scratch/tools/mtp_calib",
        "mode": mode,
        "rank": str(rank),
        "dim": str(dim),
        "vocab": str(vocab),
        "group": str(group),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for k, v in (sources or {}).items():
        if v:
            md[k] = str(v)
    for k, v in (fit or {}).items():
        md["fit_" + k] = str(v)
    return md


def write(path: str, a: Artifact, fmt: str = "safetensors") -> None:
    fmt = fmt.lower()
    a.metadata["payload_sha256"] = _payload_sha(a)
    if fmt in ("safetensors", "st"):
        if a.mode == "adapter":
            tensors = {
                "token_ids": ("I32", [a.vocab], pack_i32(a.token_ids)),
                "A": ("F32", [a.rank, a.dim], a.A.tobytes()),
                "B": ("F16", [a.vocab, a.rank], pack_f16(x for row in a.B for x in row)),
                "bias": ("F32", [a.vocab], pack_f32(a.bias)),
            }
        else:
            tensors = {
                "token_ids": ("I32", [a.vocab], pack_i32(a.token_ids)),
                "codes": ("U8", [a.vocab, a.dim], a.codes),
                "scale": ("F32", [len(a.scale)], pack_f32(a.scale)),
                "zero_point": ("F32", [len(a.zp)], pack_f32(a.zp)),
                "bias": ("F32", [a.vocab], pack_f32(a.bias)),
            }
        write_safetensors(path, tensors, a.metadata)
    elif fmt in ("binary", "bin"):
        md = json.dumps(a.metadata, separators=(",", ":"), sort_keys=True).encode("utf-8")
        with open(path, "wb") as f:
            f.write(struct.pack("<8I", MAGIC, VERSION, MODES.index(a.mode), a.rank,
                                a.dim, a.vocab, a.group, 0))
            f.write(struct.pack("<I", len(md)))
            f.write(md)
            f.write(a.payload())
    else:
        raise ValueError(f"--format {fmt}: expected safetensors or binary")


def read(path: str) -> Artifact:
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == b"MTC1":
        return _read_binary(path)
    return _read_st(path)


def _read_binary(path: str) -> Artifact:
    with open(path, "rb") as f:
        hdr = f.read(36)
        if len(hdr) != 36:
            raise ValueError(f"{path}: truncated binary artifact header")
        magic, version, mode_i, rank, dim, vocab, group, res, mdlen = struct.unpack("<9I", hdr)
        if magic != MAGIC or version != VERSION or not 0 <= mode_i < len(MODES) or mdlen > 1 << 22:
            raise ValueError(f"{path}: bad binary artifact header")
        mode = MODES[mode_i]
        md = json.loads(f.read(mdlen).decode("utf-8"))
        payload = f.read()
    a = _from_payload(mode, rank, dim, vocab, group, md, payload)
    _check(a, path)
    return a


def _read_st(path: str) -> Artifact:
    r = SafeTensorsReader(path)
    md = dict(r.metadata)
    mode = md.get("mode")
    if mode not in MODES:
        raise ValueError(f"{path}: missing/invalid metadata mode {mode!r}")
    rank, dim, vocab, group = (int(md.get(k, 0)) for k in ("rank", "dim", "vocab", "group"))
    tids = list(r.as_i32("token_ids"))
    if len(tids) != vocab:
        raise ValueError(f"{path}: token_ids has {len(tids)} entries, metadata says {vocab}")
    if mode == "adapter":
        A = r.as_f32("A")
        if len(A) != rank * dim or r.shape("B") != [vocab, rank] or r.shape("bias") != [vocab]:
            raise ValueError(f"{path}: adapter tensor shapes disagree with metadata")
        Bv = r.tensor_bytes("B")
        B = [[half_to_f32(struct.unpack_from("<H", Bv, (v * rank + k) * 2)[0]) for k in range(rank)]
             for v in range(vocab)]
        a = Artifact(mode, dim, rank, vocab, group, tids, md, A=A, B=B, bias=list(r.as_f32("bias")))
    else:
        codes = r.as_u8("codes")
        if len(codes) != vocab * dim or r.shape("scale") != [len(r.as_f32("scale"))]:
            raise ValueError(f"{path}: scale-zp tensor shapes disagree with metadata")
        bias = list(r.as_f32("bias")) if "bias" in r.tensors else [0.0] * vocab
        a = Artifact(mode, dim, rank, vocab, group, tids, md, codes=codes,
                     scale=list(r.as_f32("scale")), zp=list(r.as_f32("zero_point")), bias=bias)
    _check(a, path)
    return a


def _from_payload(mode, rank, dim, vocab, group, md, payload: bytes) -> Artifact:
    pos = 0

    def take(n):
        nonlocal pos
        if pos + n > len(payload):
            raise ValueError("artifact payload is truncated")
        b = payload[pos:pos + n]
        pos += n
        return b

    tids = list(array("i", take(4 * vocab)))
    if mode == "adapter":
        A = array("f"); A.frombytes(take(4 * rank * dim))
        braw = take(2 * vocab * rank)
        B = [[half_to_f32(struct.unpack_from("<H", braw, (v * rank + k) * 2)[0]) for k in range(rank)]
             for v in range(vocab)]
        bias = array("f"); bias.frombytes(take(4 * vocab))
        a = Artifact(mode, dim, rank, vocab, group, tids, md, A=A, B=B, bias=bias)
    else:
        codes = take(vocab * dim)
        ng = (vocab + group - 1) // group
        scale = array("f"); scale.frombytes(take(4 * ng))
        zp = array("f"); zp.frombytes(take(4 * ng))
        bias = array("f"); bias.frombytes(take(4 * vocab))
        a = Artifact(mode, dim, rank, vocab, group, tids, md, codes=codes,
                     scale=scale, zp=zp, bias=bias)
    if pos != len(payload):
        raise ValueError(f"artifact payload has {len(payload) - pos} trailing bytes")
    return a


def _check(a: Artifact, path: str):
    if a.vocab <= 0 or a.dim <= 0 or len(a.token_ids) != a.vocab:
        raise ValueError(f"{path}: invalid artifact dimensions")
    if any(a.token_ids[i] >= a.token_ids[i + 1] for i in range(a.vocab - 1)):
        raise ValueError(f"{path}: token_ids are not strictly increasing")
    if a.mode == "adapter" and a.rank <= 0:
        raise ValueError(f"{path}: invalid rank")
    if a.mode == "scale-zp" and (a.group <= 0 or len(a.scale) != len(a.zp)
                                 or len(a.scale) != (a.vocab + a.group - 1) // a.group):
        raise ValueError(f"{path}: invalid scale/zero-point group count")
    want = a.metadata.get("payload_sha256")
    if want:
        got = _payload_sha(a)
        if got != want:
            raise ValueError(f"{path}: payload sha256 mismatch (artifact corrupt): {got} != {want}")
