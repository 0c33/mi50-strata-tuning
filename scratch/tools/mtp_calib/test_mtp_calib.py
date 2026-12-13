#!/usr/bin/env python3
"""stdlib unittest for the offline MTP calibration tool.  Run: python3 -m unittest -v test_mtp_calib"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import artifact as art
import cache_io
import fitlib
import mtp_calib
from safetensors_io import (SafeTensorsReader, f32_to_half, half_to_f32,
                            pack_f16, pack_f32, pack_i32, write_safetensors)


class TestSafeTensors(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.safetensors")
            write_safetensors(p, {
                "f": ("F32", [4], pack_f32([1.0, -2.5, 0.0, 3.25])),
                "h": ("F16", [3], pack_f16([1.0, -2.0, 0.5])),
                "i": ("I32", [2], pack_i32([7, 11])),
                "b": ("U8", [3], b"\x01\x80\xff"),
            }, {"hello": "world"})
            r = SafeTensorsReader(p)
            self.assertEqual(r.metadata, {"hello": "world"})
            self.assertEqual(list(r.as_f32("f")), [1.0, -2.5, 0.0, 3.25])
            self.assertEqual(list(r.as_f32("h")), [1.0, -2.0, 0.5])
            self.assertEqual(list(r.as_i32("i")), [7, 11])
            self.assertEqual(r.as_u8("b"), b"\x01\x80\xff")
            self.assertEqual(half_to_f32(f32_to_half(0.3333333)), half_to_f32(f32_to_half(0.3333333)))

    def test_reject_bad_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.safetensors")
            bad = b'{"x": {}}'
            with open(p, "wb") as f:
                f.write(struct.pack("<Q", len(bad)) + bad)
            with self.assertRaises(ValueError):
                SafeTensorsReader(p)


class TestCaches(unittest.TestCase):
    def test_tap_and_logpos(self):
        with tempfile.TemporaryDirectory() as d:
            tap, lp, head, _ = mtp_calib._write_fixture(d, d=32, n=24, V=16, K=4)
            t = cache_io.read_taps(tap)
            self.assertEqual(t["dim"], 32)
            self.assertEqual(t["tap_layers"], [5, 11])
            self.assertEqual(len(t["positions"]), 24)
            self.assertEqual(len(t["hidden"][0]), 32)
            rows = cache_io.read_logpos(lp)
            self.assertEqual(len(rows), 24)
            self.assertEqual(len(rows[0].entries), 4)
            self.assertLessEqual(sum(__import__("math").exp(x[1]) for x in rows[0].entries), 1.000001)
            samples, n = cache_io.join(t, rows)
            self.assertEqual(len(samples), 24)
            h = cache_io.HeadReader(head)
            self.assertEqual(h.dim, 32)
            self.assertEqual(len(h.row(0)), 32)
            self.assertIsNone(h.row(999))


class TestFitVerify(unittest.TestCase):
    def test_adapter_gain_and_artifact_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            tap, lp, head, _ = mtp_calib._write_fixture(d, d=32, n=80, V=24, K=8)
            out = os.path.join(d, "calib.safetensors")
            args = ["fit", "--taps", tap, "--logpos", lp, "--head", head,
                    "--out", out, "--rank", "16", "--nnz", "16", "--seed", "1127",
                    "--ridge", "1e-5", "--eval-frac", "0.3", "--require-gain"]
            self.assertEqual(mtp_calib.main(args), 0)
            got = art.read(out)
            self.assertEqual(got.mode, "adapter")
            self.assertEqual(got.rank, 16)
            self.assertEqual(got.dim, 32)
            self.assertEqual(len(got.A), 16 * 32)
            self.assertEqual(mtp_calib.main(["verify", "--artifact", out, "--taps", tap,
                                             "--logpos", lp, "--head", head, "--require-gain"]), 0)
            self.assertEqual(mtp_calib.main(["info", "--artifact", out]), 0)
            # a flipped byte must be caught by the payload sha256
            with open(out, "r+b") as f:
                f.seek(-40, os.SEEK_END)
                b = f.read(1)
                f.seek(-40, os.SEEK_END)
                f.write(bytes([b[0] ^ 0xFF]))
            with self.assertRaises(ValueError):
                art.read(out)

    def test_scale_zp_binary_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            tap, lp, head, wz = mtp_calib._write_fixture(d, d=32, n=48, V=16, K=8)
            out = os.path.join(d, "calib.bin")
            rc = mtp_calib.main(["fit", "--taps", tap, "--logpos", lp, "--head", wz,
                                 "--out", out, "--mode", "scale-zp", "--group", "8",
                                 "--fit-samples", "32", "--format", "binary",
                                 "--seed", "1127"])
            self.assertEqual(rc, 0)
            got = art.read(out)
            self.assertEqual(got.mode, "scale-zp")
            self.assertEqual(got.group, 8)
            self.assertEqual(len(got.codes), got.vocab * got.dim)
            self.assertEqual(len(got.scale), (got.vocab + got.group - 1) // got.group)
            self.assertEqual(mtp_calib.main(["verify", "--artifact", out, "--taps", tap,
                                             "--logpos", lp, "--head", wz,
                                             "--verify-samples", "32"]), 0)


class TestMath(unittest.TestCase):
    def test_solve(self):
        m = [[2.0, 1.0], [1.0, 3.0]]
        x = fitlib.solve(m, [5.0, 7.0])
        self.assertAlmostEqual(x[0], 1.6, places=6)
        self.assertAlmostEqual(x[1], 1.8, places=6)

    def test_projection(self):
        p = fitlib.make_projection(4, 32, 8, 7)
        self.assertEqual(len(p), 4)
        self.assertTrue(all(len(i) == 8 for i, _ in p))
        A = fitlib.dense_A(p, 4, 32)
        self.assertEqual(len(A), 128)
        self.assertEqual(len(fitlib.pattern_from_A(A, 4, 32)), 4)


if __name__ == "__main__":
    unittest.main()
