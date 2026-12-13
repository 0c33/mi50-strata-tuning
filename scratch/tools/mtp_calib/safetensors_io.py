"""Minimal safetensors reader/writer (Python stdlib only).

safetensors is just: u64 LE header length, UTF-8 JSON header, raw tensor bytes.
The header maps a tensor name to {"dtype": str, "shape": [int, ...],
"data_offsets": [begin, end]} relative to the start of the data blob.  An
optional "__metadata__" object holds string -> string values.

Only the dtypes needed by the calibration artifact are implemented:
F32, F16, BF16, I32, U8.  Anything else raises ValueError.  No torch/numpy.
"""
from __future__ import annotations

import json
import os
import struct
from array import array

DTYPE_ITEMSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I32": 4, "I64": 8, "U8": 1}
FLOAT_DTYPES = ("F64", "F32", "F16", "BF16")


def _prod(shape) -> int:
    n = 1
    for x in shape:
        n *= int(x)
    return n


def _check_entry(name: str, e: dict) -> None:
    if not isinstance(e, dict) or "dtype" not in e or "shape" not in e or "data_offsets" not in e:
        raise ValueError(f"safetensors: tensor {name!r} has an incomplete header entry")
    if e["dtype"] not in DTYPE_ITEMSIZE:
        raise ValueError(f"safetensors: tensor {name!r} has unsupported dtype {e['dtype']!r}")
    shape = e["shape"]
    if not isinstance(shape, list) or any(not isinstance(x, int) or x < 0 for x in shape):
        raise ValueError(f"safetensors: tensor {name!r} has an invalid shape")
    off = e["data_offsets"]
    if not isinstance(off, list) or len(off) != 2 or off[0] < 0 or off[1] < off[0]:
        raise ValueError(f"safetensors: tensor {name!r} has invalid data_offsets")
    if off[1] - off[0] != _prod(shape) * DTYPE_ITEMSIZE[e["dtype"]]:
        raise ValueError(f"safetensors: tensor {name!r} byte range does not match its shape/dtype")


def half_to_f32(v: int) -> float:
    return struct.unpack("<e", struct.pack("<H", v & 0xFFFF))[0]


def f32_to_half(x: float) -> int:
    try:
        return struct.unpack("<H", struct.pack("<e", x))[0] & 0xFFFF
    except OverflowError:
        return 0x7C00 if x > 0 else 0xFC00


def bf16_to_f32(v: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (v & 0xFFFF) << 16))[0]


def f32_to_bf16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    # round-to-nearest-even on the discarded low 16 bits
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u & 0xFFFF


class SafeTensorsReader:
    """Reads tensor bytes by name without loading unrelated tensors into RAM."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"{path}: not a safetensors file (short header length)")
            n = struct.unpack("<Q", raw_len)[0]
            if n <= 0 or n > 100_000_000:
                raise ValueError(f"{path}: implausible header length {n}")
            header = json.loads(f.read(n).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"{path}: header is not a JSON object")
        self.header = header
        self.metadata = header.get("__metadata__", {})
        self.tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        for k, v in self.tensors.items():
            _check_entry(k, v)
        self.data_offset = 8 + n
        self.file_size = os.path.getsize(path)
        for k, v in self.tensors.items():
            if self.data_offset + v["data_offsets"][1] > self.file_size:
                raise ValueError(f"{path}: tensor {k!r} extends past end of file")
        self._cache: dict[str, bytes] = {}

    def keys(self):
        return sorted(self.tensors)

    def tensor_bytes(self, name: str) -> bytes:
        if name not in self.tensors:
            raise KeyError(f"{name}: no such tensor in {self.path}")
        if name not in self._cache:
            e = self.tensors[name]
            lo, hi = e["data_offsets"]
            with open(self.path, "rb") as f:
                f.seek(self.data_offset + lo)
                data = f.read(hi - lo)
            if len(data) != hi - lo:
                raise ValueError(f"{self.path}: short read for tensor {name!r}")
            self._cache[name] = data
        return self._cache[name]

    def shape(self, name: str) -> list[int]:
        return list(self.tensors[name]["shape"])

    def dtype(self, name: str) -> str:
        return self.tensors[name]["dtype"]

    def as_f32(self, name: str) -> array:
        """Return tensor elements as an array('f'), converting fp16/bf16/f64."""
        e = self.tensors[name]
        dt, shape = e["dtype"], e["shape"]
        raw = self.tensor_bytes(name)
        n = _prod(shape)
        if dt == "F32":
            a = array("f")
            a.frombytes(raw)
        elif dt == "F64":
            a = array("f", (float(v) for v in array("d", raw)))
        elif dt == "F16":
            u = array("H")
            u.frombytes(raw)
            a = array("f", (half_to_f32(v) for v in u))
        elif dt == "BF16":
            u = array("H")
            u.frombytes(raw)
            a = array("f", (bf16_to_f32(v) for v in u))
        else:
            raise ValueError(f"{name}: dtype {dt} is not a float tensor")
        if len(a) != n:
            raise ValueError(f"{name}: decoded {len(a)} values, expected {n}")
        return a

    def as_i32(self, name: str) -> array:
        e = self.tensors[name]
        if e["dtype"] != "I32":
            raise ValueError(f"{name}: expected I32, got {e['dtype']}")
        a = array("i")
        a.frombytes(self.tensor_bytes(name))
        return a

    def as_u8(self, name: str) -> bytes:
        if self.tensors[name]["dtype"] != "U8":
            raise ValueError(f"{name}: expected U8")
        return self.tensor_bytes(name)


def write_safetensors(path: str, tensors: dict, metadata: dict | None = None) -> None:
    """tensors: name -> (dtype, shape, bytes-like).  Metadata values must be strings."""
    if metadata is not None:
        if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
            raise ValueError("safetensors metadata values must be strings")
    header: dict[str, dict] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    blob = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        if dtype not in DTYPE_ITEMSIZE:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        if not isinstance(data, (bytes, bytearray, memoryview)):
            data = bytes(data)
        n = _prod(shape)
        if len(data) != n * DTYPE_ITEMSIZE[dtype]:
            raise ValueError(f"{name}: {len(data)} bytes for {shape} {dtype}")
        offset = len(blob)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        blob.extend(data)
        pad = (-len(blob)) % 8  # align the NEXT tensor; padding is not part of this tensor's range
        blob.extend(b"\0" * pad)
    json_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(json_bytes)))
        f.write(json_bytes)
        f.write(blob)
    return None


def pack_f16(values) -> bytes:
    return b"".join(struct.pack("<H", f32_to_half(float(v))) for v in values)


def pack_f32(values) -> bytes:
    a = array("f", (float(v) for v in values))
    if hasattr(a, "tobytes"):
        return a.tobytes()
    return a.tostring()


def pack_i32(values) -> bytes:
    a = array("i", (int(v) for v in values))
    return a.tobytes()


def pack_u8(values) -> bytes:
    return bytes(int(v) & 0xFF for v in values)
