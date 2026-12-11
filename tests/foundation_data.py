from copy import deepcopy
from contextlib import closing
import hashlib
import json
from pathlib import Path
import pickle
import random
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from rgformer import data
from rgformer.config import load_training_config, resolve_stages, inference_config

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "examples/database/index.sqlite3"


def _geometry_with_split_number(doc, prefix, suffix, *, offset=0):
    """Put an unquoted numeric token across the real JSON read boundary."""
    pad_marker = "__ec314_padding__"
    number_marker = "__ec314_number__"
    encoded = json.dumps({"padding": pad_marker, **doc}, separators=(",", ":"))
    before, after = encoded.split(json.dumps(number_marker), 1)
    fixed = before.replace(pad_marker, "", 1)
    padding = data._GEOMETRY_JSON_READ_CHARS - len(fixed) - len(prefix) - offset
    if padding < 0:
        raise AssertionError("test prefix must fit in one production read block")
    before = before.replace(pad_marker, "x" * padding, 1)
    assert len(before) + len(prefix) + offset == data._GEOMETRY_JSON_READ_CHARS
    return before + prefix + suffix + after


class TestStrictData(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, content, suffix=".txt"):
        p = self.root / ("test" + suffix)
        p.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        return p

    def test_prepare_small_database_preserves_pairs_and_plate_weighted_median(self):
        from rgformer.small_database import prepare_small_database

        original = ROOT / "examples/database"
        pairs = [
            ("single", original / "scans/sample_004.txt",
             original / "references/sample_004.json"),
            ("double", original / "scans/sample_002.txt",
             original / "references/sample_002.json"),
        ]
        with patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 1):
            result = prepare_small_database(self.root / "真实 小库", pairs)
        self.assertEqual(result["sample_count"], 2)
        # Three equally weighted reference plates: .025, .04, .03.
        self.assertAlmostEqual(result["thickness_median_normalized"], .03)
        with data.SnapshotIndex(result["database"]) as index:
            self.assertEqual(index.metadata.database_id, result["database_id"])
            self.assertEqual(index.metadata.thickness_median_normalized, .03)
            self.assertEqual(len(index), 2)
            for i, (ident, scan, model) in enumerate(pairs):
                row = index.lookup(i)
                self.assertEqual(row.sample_id, ident)
                self.assertEqual(row.scan.read_bytes(), scan.read_bytes())
                self.assertEqual(row.model.read_bytes(), model.read_bytes())
        with self.assertRaises(FileExistsError):
            prepare_small_database(self.root / "真实 小库", pairs)

        # The statistic path must preserve original FP64 values and validate
        # every field, even though only thicknesses survive each block.
        doc = json.loads(pairs[0][2].read_text(encoding="utf-8"))
        first = dict(doc["patches"][0], patch_id=0, thickness=.02123456789012345)
        second = dict(first, patch_id=1, thickness=.03123456789012345)
        doc["patches"] = [first, second]
        path = self.write(json.dumps(doc), ".json")
        with patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 1):
            values = data.read_training_reference_thicknesses(path)
            np.testing.assert_array_equal(
                values, [first["thickness"], second["thickness"]])
            self.assertEqual(values.dtype, np.float64)
            even = prepare_small_database(self.root / "even", [
                ("even", pairs[0][1], path)])
            self.assertEqual(even["thickness_median_normalized"],
                             (first["thickness"] + second["thickness"]) / 2)
            second["center"] = [1e40, 0, 0]
            path = self.write(json.dumps(doc), ".json")
            bad = self.root / "bad_reference"
            with self.assertRaisesRegex(data.DataError, "non-finite FP32"):
                prepare_small_database(bad, [("bad", pairs[0][1], path)])
            self.assertFalse(bad.exists())
            # A late document error still takes precedence over FP32 failure.
            path = self.write(json.dumps(doc) + " trailing", ".json")
            with self.assertRaisesRegex(data.DataError, "extra data"):
                data.read_training_reference_thicknesses(path)
        with self.assertRaisesRegex(ValueError, "NUL"):
            prepare_small_database(self.root / "bad_id", [
                ("bad\x00id", pairs[0][1], pairs[0][2])])
        self.assertFalse((self.root / "bad_id").exists())

    def test_txt_valid_and_duplicate(self):
        p = self.write(b" -1.25e-1\t+2.0  .5 \r\n0 0 0\n0 0 0")
        x = data.read_xyz(p)
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(x.device.type, "cpu")
        self.assertTrue(x.is_contiguous())
        torch.testing.assert_close(x, torch.tensor([[-.125,2,.5],[0,0,0],[0,0,0]]),
                                   rtol=0, atol=0)
        # Training's cache-miss parser and the public path reader share the
        # exact same data contract, while the caller retains stream ownership.
        with p.open("rb") as stream:
            other = data._read_xyz_stream(stream, p)
            self.assertFalse(stream.closed)
        torch.testing.assert_close(other, x, rtol=0, atol=0)

    def test_txt_single_point(self):
        self.assertEqual(data.read_xyz(self.write(b"1 2 3\n")).shape, (1,3))

    def test_txt_invalid_grammar(self):
        for v in (b"", b"\xef\xbb\xbf1 2 3", b"1 2", b"1 2 3 4", b"1 2 3\n\n",
                  b"1 2 3\r", b"1 2 3 #x", b"nan 1 2", b"1e100 1 2", b"1_0 1 2",
                  b"1\v2 3", "1\u00a02 3", b"inf 0 0", b"1,0 2 3",
                  b"1 2 3\x00", b"1 2 3\r4 5 6", b"  \t\n", b"1 2 \xff"):
            with self.subTest(content=v), self.assertRaises(data.DataError):
                data.read_xyz(self.write(v))

    def test_txt_chinese_path_and_missing_file(self):
        directory = self.root / "扫描 数据"
        directory.mkdir()
        path = directory / "板件.txt"
        path.write_bytes(b"2.5 -3e-1 0\r\n1 2 3")
        actual = data.read_xyz(path)
        torch.testing.assert_close(actual, torch.tensor([[2.5, -.3, 0.], [1., 2., 3.]]))
        path.unlink()
        with self.assertRaises(data.DataError) as failure:
            data.read_xyz(path)
        self.assertIn(str(path), str(failure.exception))

    def test_streamed_xyz_order_and_late_error(self):
        # Cross the finite-check block boundary with real rows, duplicates,
        # mixed ASCII separators and a final record without a newline.
        pattern = [b"-1.25e-1\t+2.0 .5", b"0 0 0", b"0 0 0",
                   b"3.125 -4.25 6e-3"]
        repeats = data._XYZ_FINITE_BLOCK_ROWS // len(pattern) + 17
        lines = pattern * repeats
        raw = b"\r\n".join(lines)
        expected = np.tile(np.array([[-.125, 2., .5], [0., 0., 0.],
                                     [0., 0., 0.], [3.125, -4.25, .006]],
                                    dtype=np.float32), (repeats, 1))
        actual = data.read_xyz(self.write(raw))
        self.assertEqual(actual.shape, (len(lines), 3))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(actual.is_contiguous())
        np.testing.assert_array_equal(actual.numpy(), expected)

        # Neither a bad column nor a nonfinite conversion after a large
        # prefix may be silently ignored or returned as a partial scan.
        for suffix, message in (
                (b"1 2 invalid", "expected exactly three ASCII decimal fields"),
                (b"1 2 1e100", "number outside finite FP32 range")):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(
                    data.DataError, rf":{len(lines)+1}: {message}"):
                data.read_xyz(self.write(raw + b"\n" + suffix))

    def test_xyz_native_fp32_conversion(self):
        actual = data.read_xyz(self.write(b"+001.20E-3 1. -.5\n"
                                          b"-2.75 1.5e-3 3.25e4"))
        torch.testing.assert_close(actual, torch.tensor([[.0012, 1., -.5],
                                                        [-2.75, .0015, 32500.]]))
        for line in (b"3.5e38 0 0", b"0 -3.5e38 0", b"0 0 1e9999"):
            with self.subTest(line=line), self.assertRaisesRegex(
                    data.DataError, r":2: number outside finite FP32 range"):
                data.read_xyz(self.write(b"1 2 3\n" + line))

    def test_reference_precision(self):
        doc = json.loads((DB.parent/"references/sample_001.json").read_text())
        doc["patches"][0]["center"][0] = 0.123456789012345
        p = self.write(json.dumps(doc), ".json")
        g = data.read_geometry_json(p)
        self.assertEqual(g.parameters["center"].dtype, np.float64)
        self.assertEqual(g.parameters["center"][0,0], .123456789012345)
        tensors = g.training_tensors()
        self.assertEqual(tensors["center"].dtype, torch.float32)
        self.assertNotEqual(float(tensors["center"][0,0]), float(g.parameters["center"][0,0]))
        self.assertEqual(tensors["thickness"].shape, (1,1))

    def test_geometry_json_direct_arrays_and_compact_document(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base["patches"][0]
        base.update(generation="autoregressive", termination="eos",
                    custom_metadata={"name": "钢板", "tags": [1, "test"]})
        base["patches"] = [
            dict(template, patch_id=i-3, step=i+1, custom_patch={"note": "保留"},
                 center=[-0.0, 5e-324, -1e308] if i == 0 else
                        [i * .123456789012345, -5e-324, i],
                 rotation=[[0., -1., -0.0], [1., 0., 0.], [0., 0., 1.]],
                 length=1e308 if i == 0 else 2.0, width=5e-324 if i == 0 else 1.,
                 thickness=.123456789012345)
            for i in range(4097)]
        p = self.write(json.dumps(base, ensure_ascii=False), ".json")
        full = data.read_geometry_json(p, reference=False)
        compact = data.read_geometry_json(p, reference=False, retain_patches=False)
        self.assertEqual(full.document, base)
        self.assertEqual(compact.document, {k: v for k, v in base.items() if k != "patches"})
        patches = base["patches"]
        expected = {
            "center": np.array([p["center"] for p in patches], dtype=np.float64),
            "rotation": np.array([p["rotation"] for p in patches], dtype=np.float64),
            "extent": np.array([[p["length"], p["width"]] for p in patches], dtype=np.float64),
            "thickness": np.array([[p["thickness"]] for p in patches], dtype=np.float64),
        }
        for key, want in expected.items():
            self.assertEqual(full.parameters[key].tobytes(), want.tobytes())
            self.assertEqual(compact.parameters[key].tobytes(), want.tobytes())
            self.assertEqual(compact.parameters[key].shape, want.shape)
            self.assertEqual(compact.parameters[key].dtype, np.float64)
            self.assertTrue(compact.parameters[key].flags.c_contiguous)
            self.assertFalse(np.shares_memory(full.parameters[key], compact.parameters[key]))
        # The full document remains independent of the numeric bank.
        full.document["patches"][0]["center"][0] = 123.
        self.assertTrue(np.signbit(full.parameters["center"][0, 0]))
        base["patches"] = []
        p = self.write(json.dumps(base), ".json")
        empty = data.read_geometry_json(p, reference=False, retain_patches=False)
        for key, want in expected.items():
            self.assertEqual(empty.parameters[key].shape, (0, *want.shape[1:]))
        self.assertEqual(empty.document["termination"], "eos")

    def test_training_geometry_block_promotion_and_independent_storage(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base.pop("patches")[0]
        values = [-.5, 0., .125, .333333333333, .8, -.75]
        limit = data._GEOMETRY_JSON_PATCH_BLOCK
        for count in (1, limit+1, 2*limit+3):
            with self.subTest(count=count):
                # Put metadata after patches to exercise the complete outer
                # document, with varying records at every staging boundary.
                doc = {"patches": [
                    dict(template, patch_id=i-3,
                         center=[values[i % len(values)], -0.0, i/7],
                         rotation=[[0., -1., -0.0], [1., 0., 0.], [0., 0., 1.]],
                         length=1.5 if i % 2 else 2.0,
                         width=.25 if i % 3 == 0 else .8,
                         thickness=.123456789012345)
                    for i in range(count)], **base, "extra": {"note": "钢板"}}
                path = self.write(json.dumps(doc, ensure_ascii=False), ".json")
                full = data.read_geometry_json(path)
                expected = full.training_tensors()
                # Production training path must not build any full-sized
                # FP64 bank: one fixed FP64 staging block, final FP32 bank.
                original_arrays = data._geometry_arrays
                allocations = []

                def allocate(n, *, dtype=np.float64):
                    allocations.append((n, np.dtype(dtype)))
                    return original_arrays(n, dtype=dtype)

                with patch.object(data, "_geometry_arrays", side_effect=allocate):
                    actual = data._read_training_geometry(path)
                self.assertEqual([n for n, dtype in allocations
                                  if dtype == np.dtype(np.float64)], [limit])
                for key, want in expected.items():
                    value = actual[key]
                    self.assertEqual(value.dtype, torch.float32)
                    self.assertEqual(value.device.type, "cpu")
                    self.assertEqual(value.shape, want.shape)
                    self.assertTrue(value.is_contiguous())
                    self.assertEqual(value.untyped_storage().nbytes(),
                                     value.numel() * value.element_size())
                    self.assertEqual(value.numpy().tobytes(), want.numpy().tobytes())
                # Repeated reads have independent writable target storage.
                actual["center"].zero_()
                reread = data._read_training_geometry(path)
                self.assertEqual(reread["center"].numpy().tobytes(),
                                 expected["center"].numpy().tobytes())

    def test_training_geometry_failed_conversion_preserves_late_validation(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base.pop("patches")[0]
        doc = {"patches": [dict(template, patch_id=i) for i in range(7)], **base}
        for first_change in ({"width": 1e-100}, {"center": [1e100, 0., 0.]}):
            doc["patches"][0] = dict(template, patch_id=0, **first_change)
            raw = json.dumps(doc)
            bad_plate = deepcopy(doc)
            bad_plate["patches"][-1]["patch_id"] = 0
            bad_dimension = deepcopy(doc)
            bad_dimension["patches"][-1]["thickness"] = 0
            cases = (
                (json.dumps(bad_plate), "invalid/duplicate patch_id"),
                (json.dumps(bad_dimension), "invalid finite positive number"),
                (raw + " trailing", "extra data"),
                (raw[:-1] + ', "extra":{"x":1,"x":2}}', "duplicate JSON key"),
                (raw.replace('"schema_version": 1', '"schema_version": 2'),
                 "invalid/missing schema_version"),
                (raw[:-1] + ', "termination":"eos"}', "reference cannot contain"),
                (raw[:-1] + ', "extra":1e999}', "outside finite float64 range"),
            )
            with (patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 3),
                  patch.object(data, "_GEOMETRY_JSON_READ_CHARS", 37),
                  patch.object(data, "_assemble_geometry_patch_bank",
                               side_effect=AssertionError("invalid bank assembled"))):
                for invalid, message in cases:
                    with self.subTest(first_change=first_change, message=message):
                        with self.assertRaisesRegex(data.DataError, message):
                            data._read_training_geometry(self.write(invalid, ".json"))

    def test_geometry_json_disjoint_runs_keep_order_and_duplicate_rejection(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base["patches"][0]
        # A production-size block boundary falls inside the second run.
        wide = 1 << 100
        sequence = [*range(17), *range(wide, wide+620),
                    *range(-wide, -wide-530, -1), None, 1000000]
        patches = []
        for i, value in enumerate(sequence):
            item = dict(template, center=[i / 137, -0.0, -i / 173])
            item.pop("patch_id", None)
            if value is not None:
                item["patch_id"] = value
            patches.append(item)
        base["patches"] = patches
        path = self.write(json.dumps(base), ".json")
        full = data.read_geometry_json(path)
        compact = data.read_geometry_json(path, retain_patches=False)
        training = data._read_training_geometry(path)
        self.assertEqual([p.get("patch_id") for p in full.document["patches"]], sequence)
        for key, array in full.parameters.items():
            self.assertEqual(compact.parameters[key].tobytes(), array.tobytes())
            self.assertEqual(training[key].numpy().tobytes(), array.astype(np.float32).tobytes())
        # Reject an interior repeat from every representation after the
        # other runs have been consumed; do not reorder or coerce any ID.
        for repeated in (8, wide+311, -wide-300, 1000000):
            with self.subTest(repeated=repeated):
                doc = dict(base, patches=patches + [dict(template, patch_id=repeated)])
                path = self.write(json.dumps(doc), ".json")
                for retain in (True, False):
                    with self.assertRaisesRegex(data.DataError, "invalid/duplicate patch_id"):
                        data.read_geometry_json(path, retain_patches=retain)
                with self.assertRaisesRegex(data.DataError, "invalid/duplicate patch_id"):
                    data._read_training_geometry(path)

    def test_compact_geometry_stream_split_tokens_and_metadata_order(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base.pop("patches")[0]
        # Patches can legally precede every required metadata field.
        # Quotes, backslashes, container punctuation and non-ASCII inside
        # strings must never be interpreted as framing, even at a boundary.
        note = '钢板🙂\\"]},:{"\n\t' + chr(0x1f600)
        doc = {"patches": [
            dict(template, patch_id=i, step=i+1,
                 center=[-0.0, -5e-324, 1e308] if i == 0 else [i, .123456789012345, -i],
                 custom_patch={"nested": [{"note": note}, [None, True, -1e-250]]})
            for i in range(10)
        ], **base, "generation": "autoregressive", "termination": "eos",
            "metadata": {"note": note, "nested": [1, {"x": [False, None]}]},
            "numeric_tail": -1.23456789012345e-200, "integer_tail": 123456789012345678901}
        content = json.dumps(doc, ensure_ascii=False, indent=2).replace(
            '"patches"', r'"pat\u0063hes"', 1) + "\r\n \t"
        p = self.write(content, ".json")
        full = data.read_geometry_json(p, reference=False)
        for chunk in (1, 2, 7, 31, 97, 65536):
            with self.subTest(chunk=chunk), patch.object(data, "_GEOMETRY_JSON_READ_CHARS", chunk), \
                    patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 3), \
                    patch.object(Path, "read_text", side_effect=AssertionError("whole-file read")):
                compact = data.read_geometry_json(p, reference=False, retain_patches=False)
            self.assertEqual(compact.document, {k: v for k, v in full.document.items() if k != "patches"})
            self.assertEqual(list(compact.document), [k for k in full.document if k != "patches"])
            for key, values in full.parameters.items():
                actual = compact.parameters[key]
                self.assertEqual(actual.tobytes(), values.tobytes())
                self.assertEqual(actual.shape, values.shape)
                self.assertEqual(actual.dtype, np.float64)
                self.assertTrue(actual.flags.c_contiguous)
                self.assertTrue(actual.flags.owndata)

    def test_compact_geometry_stream_large_value_and_late_syntax(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base["patches"][0]
        note = ('{[\\"]},:钢🙂' * 16000)
        # One value is larger than a normal buffer; it must be assembled
        # across as many reads as necessary, without a hidden value limit.
        base["patches"] = [dict(template, patch_id=i) for i in range(6)]
        base["patches"][3]["custom"] = {"note": note}
        base["tail"] = {"note": note}
        content = json.dumps(base, ensure_ascii=False)
        p = self.write(content, ".json")
        full = data.read_geometry_json(p)
        with patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 2):
            compact = data.read_geometry_json(p, retain_patches=False)
        self.assertEqual(compact.document["tail"], base["tail"])
        for key in full.parameters:
            self.assertEqual(compact.parameters[key].tobytes(), full.parameters[key].tobytes())
        # Failure after multiple numeric blocks must never return a partial
        # GeometryRecord, including malformed trailing UTF-8 and top-level data.
        for bad in (content[:-1], content + " {}", content[:-1] + ',"tail": 0}',
                    content[:-1] + r',"pat\u0063hes": []}',
                    content.encode("utf-8") + b"\xe9\x92",
                    content[:-1] + ',"x": 1e}', content[:-1] + ',"x": 01}'):
            with self.subTest(suffix=repr(bad[-36:])), \
                    patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 2):
                with self.assertRaises(data.DataError):
                    data.read_geometry_json(self.write(bad, ".json"), retain_patches=False)


    def test_compact_geometry_stream_complete_numeric_token_before_range_check(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        # Valid finite numbers whose incomplete mantissas cannot be
        # decoded by the native float/int conversion at the block edge.
        numbers = [
            ("1" + "0"*309 + ".0", "e-309", 1.0),
            ("-125" + "0"*309 + ".0", "E-312", -0.125),
            ("1" + "0"*4400, "e-4400", 1.0),
            ("1" + "0"*4400, ".0e-4400", 1.0),
        ]
        int_limit = sys.get_int_max_str_digits()
        for prefix, suffix, expected in numbers:
            for nested_metadata in (False, True):
                doc = deepcopy(base)
                if nested_metadata:
                    doc["extra"] = {"nested": [{"value": "__ec314_number__"}]}
                else:
                    doc["patches"][0]["center"][0] = "__ec314_number__"
                # Cut immediately before, at, and just after the mantissa.
                # Also cover a complete token at the boundary.
                for offset in (-1, 0, 1, len(suffix)):
                    with self.subTest(prefix_length=len(prefix), suffix=suffix,
                                      nested_metadata=nested_metadata, offset=offset):
                        content = _geometry_with_split_number(doc, prefix, suffix, offset=offset)
                        path = self.write(content, ".json")
                        full = data.read_geometry_json(path)
                        compact = data.read_geometry_json(path, retain_patches=False)
                        self.assertEqual(compact.document,
                                         {k: v for k, v in full.document.items() if k != "patches"})
                        for key, values in full.parameters.items():
                            self.assertEqual(compact.parameters[key].tobytes(), values.tobytes())
                        value = (compact.document["extra"]["nested"][0]["value"]
                                 if nested_metadata else compact.parameters["center"][0, 0])
                        self.assertEqual(value, expected)
        self.assertEqual(sys.get_int_max_str_digits(), int_limit)

    def test_compact_geometry_stream_numeric_retry_still_rejects_invalid_values(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        base["patches"][0]["center"][0] = "__ec314_number__"
        wide = "1" + "0"*309 + ".0"
        invalid = [
            (wide, "e+1", "finite float64"),
            (wide, "", "finite float64"),
            (wide, "e-", None),
            (wide, "e-309junk", None),
            ("1e", "9999", "finite float64"),
            ("-Inf", "inity", "nonstandard JSON number"),
            ("Na", "N", "nonstandard JSON number"),
        ]
        int_limit = sys.get_int_max_str_digits()
        if 0 < int_limit < 10000:
            # The production reader must not disable the interpreter's
            # own integer conversion guard to make a prefix decode succeed.
            invalid.append(("1" + "0"*max(int_limit, 4400), "", "integer string conversion"))
        for prefix, suffix, message in invalid:
            path = self.write(_geometry_with_split_number(base, prefix, suffix), ".json")
            for retain in (True, False):
                with self.subTest(prefix_length=len(prefix), suffix=suffix, retain=retain):
                    if message is None:
                        with self.assertRaises(data.DataError):
                            data.read_geometry_json(path, retain_patches=retain)
                    else:
                        with self.assertRaisesRegex(data.DataError, message):
                            data.read_geometry_json(path, retain_patches=retain)
        self.assertEqual(sys.get_int_max_str_digits(), int_limit)

    def test_compact_geometry_stream_rejects_strict_json_grammar(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        encoded = json.dumps(base, separators=(",", ":"))
        # Both paths reject all of these. Only the first detected error may
        # differ, since compact decoding validates plate semantics as it reads.
        invalid = [
            "\ufeff" + encoded, encoded + "\u00a0", encoded + "null",
            encoded[:-1] + ",}", encoded[:-1] + ',"extra":true false}',
            encoded[:-1] + ',"extra":1.e2}', encoded[:-1] + ',"extra":+1}',
            encoded[:-1] + ',"extra":NaN}', encoded[:-1] + ',"extra":Infinity}',
            encoded[:-1] + ',"extra":-1e9999}',
            encoded[:-1] + r',"extra":{"a":0,"\u0061":1}}',
            encoded[:-1] + r',"extra":"\u00xz"}',
            encoded[:-1] + ',"extra":"raw\nnewline"}',
            encoded[:-1] + ',"extra":[1,]}',
            encoded[:-1] + ',"extra":[1}}',
            encoded[:-1] + ',"extra":[1 2]}',
            encoded[:-1] + ',"extra":{"a":1 "b":2}}',
            encoded.replace('"patches":[', '"patches":{', 1),
            encoded[:-2] + ",]}",
            encoded.replace('"patches":[{', '"patches":[null,{', 1),
            encoded.replace('"patches":[{', '"patches":[{"patch_id":0,', 1),
            encoded.replace('"patches":[{', '"patches":[\u00a0{', 1),
            encoded.replace('"schema_version":1,', "", 1),
            json.dumps(dict(base, patches=[])),
        ]
        for content in invalid:
            p = self.write(content, ".json")
            with self.subTest(suffix=content[-70:]), \
                    patch.object(data, "_GEOMETRY_JSON_READ_CHARS", 7):
                for retain in (True, False):
                    with self.assertRaises(data.DataError):
                        data.read_geometry_json(p, retain_patches=retain)

    def test_json_invalid(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        bad = []
        for key, value in [("length",0),("width",True),("thickness",1e-100),
                           ("rotation",[[1,0,0],[0,1,0]]),("center",[0,0,float("inf")])]:
            doc = deepcopy(base); doc["patches"][0][key] = value; bad.append(json.dumps(doc))
        doc = deepcopy(base); doc["patches"] = []; bad.append(json.dumps(doc))
        doc = deepcopy(base); doc["schema_version"] = True; bad.append(json.dumps(doc))
        doc = deepcopy(base); doc["generation"] = "autoregressive"; bad.append(json.dumps(doc))
        doc = deepcopy(base); doc["patches"][0]["step"] = 1; bad.append(json.dumps(doc))
        doc = deepcopy(base); doc["patches"].append(deepcopy(doc["patches"][0])); bad.append(json.dumps(doc))
        bad.extend(['{"schema_version":1,"schema_version":1}', '\ufeff'+json.dumps(base),
                    json.dumps(base).replace('"length": 2.0','"length": 1e400')])
        for i, value in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(data.DataError):
                data.read_geometry_json(self.write(value, ".json")).training_tensors()

    def test_non_symmetric_rotation_preserved(self):
        p = DB.parent/"references/sample_002.json"
        doc = json.loads(p.read_text())
        r = data.read_geometry_json(p)
        np.testing.assert_array_equal(r.parameters["rotation"], [x["rotation"] for x in doc["patches"]])
        self.assertTrue(any(not np.allclose(m,m.T) for m in r.parameters["rotation"]))

    def test_predictions_empty_and_termination(self):
        files = sorted((ROOT/"examples/geometry/predictions").glob("*.json"))
        self.assertEqual(len(files),6)
        empty = 0
        for path in files:
            record = data.read_geometry_json(path, reference=False)
            if not len(record.parameters["center"]):
                empty += 1
                self.assertEqual(record.parameters["rotation"].shape,(0,3,3))
        self.assertGreater(empty,0)
        d = deepcopy(record.document); d["generation"] = "autoregressive"; d.pop("termination",None)
        with self.assertRaises(data.DataError):
            data.read_geometry_json(self.write(json.dumps(d),".json"),reference=False)


class TestSnapshot(unittest.TestCase):
    def test_metadata_and_lazy_sql(self):
        traces = []
        real = data._connect_readonly
        def connect(path):
            conn = real(path); conn.set_trace_callback(traces.append); return conn
        with patch("rgformer.data._connect_readonly", side_effect=connect):
            with data.SnapshotIndex(DB) as index:
                self.assertEqual(len(index),5)
                self.assertEqual(index.metadata.thickness_scale(),float(np.float32(.02)))
                self.assertEqual(len(traces),1)
                self.assertIn("FROM metadata",traces[0])
                a = index.lookup(2)
                self.assertEqual(a.sample_id,"sample_003")
                self.assertIn("WHERE sample_index = 2",traces[-1])
                self.assertEqual(sum("FROM metadata" in q for q in traces), 1)
                original = index._connection
                with index.new_reader() as reader:
                    self.assertIsNone(reader._connection)
                    self.assertEqual(reader.metadata, index.metadata)
                    self.assertEqual(sum("FROM metadata" in q for q in traces), 1)
                    self.assertEqual(reader.lookup(2), a)
                    self.assertIsNot(reader._connection, original)
                    self.assertEqual(reader.lookup_id(2), a.sample_id)
                    self.assertEqual(sum("FROM metadata" in q for q in traces), 2)
                self.assertIs(index._connection, original)
                self.assertEqual(index.lookup(2), a)
                self.assertEqual(sum("FROM metadata" in q for q in traces), 2)
                with self.assertRaises(sqlite3.OperationalError):
                    index._get_connection().execute("DELETE FROM samples")
                restored = pickle.loads(pickle.dumps(index))
                self.assertIsNone(restored._connection)
                self.assertEqual(restored.lookup(2),a)
                restored.close()

    def test_connection_reopen_is_bound_to_original_metadata(self):
        # The source IDs are unchanged: checking only a selected sample_id
        # cannot detect that a new run's thickness statistic/identity entered
        # an existing run. Exercise the actual SQLite close/reopen path.
        changes = (
            ("database_id", "replacement"),
            ("sample_count", 6),
            ("thickness_median_normalized", .125),
        )
        with tempfile.TemporaryDirectory() as td:
            for field, value in changes:
                with self.subTest(field=field):
                    p = Path(td) / f"{field}.sqlite3"
                    shutil.copy2(DB, p)
                    with data.SnapshotIndex(p) as index:
                        old = index.metadata
                        ident = index.lookup_id(0)
                        index.close()
                        serialized = pickle.dumps(index)
                        with closing(sqlite3.connect(p)) as con, con:
                            con.execute(f"UPDATE metadata SET {field}=?", (value,))
                        with self.assertRaisesRegex(data.SnapshotIdentityError,
                                                    "snapshot metadata changed"):
                            index.lookup(0)
                        self.assertIsNone(index._connection)
                        self.assertIsNone(index._pid)
                        self.assertEqual(index.metadata, old)
                        with pickle.loads(serialized) as restored:
                            with self.assertRaises(data.SnapshotIdentityError):
                                restored.lookup_id(0)
                            self.assertIsNone(restored._connection)
                        # A different independent run can explicitly choose
                        # the new snapshot; no global caching of old metadata.
                        with data.SnapshotIndex(p) as new:
                            self.assertEqual(getattr(new.metadata, field), value)
                            self.assertEqual(new.lookup_id(0), ident)

    def test_fixed_source_uses_identity_only_and_keeps_bad_path_slot(self):
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "db"
            shutil.copytree(DB.parent, dst)
            p = dst / DB.name
            with closing(sqlite3.connect(p)) as con, con:
                con.execute("UPDATE samples SET scan=? WHERE sample_index=0",
                            ("bad\x00path.txt",))
            traces = []
            real = data._connect_readonly

            def connect(path):
                conn = real(path)
                conn.set_trace_callback(traces.append)
                return conn

            with patch("rgformer.data._connect_readonly", side_effect=connect):
                with data.SnapshotIndex(p) as index:
                    source = data.fixed_evaluation_source(index, 5, 42)
                    queries = [q for q in traces if "FROM samples" in q]
                    self.assertEqual(len(queries), 5)
                    self.assertTrue(all(q.startswith("SELECT sample_id FROM samples WHERE sample_index")
                                        for q in queries))
                    self.assertEqual(sum("FROM metadata" in q for q in traces), 1)
                    self.assertEqual(source["sample_indices"], list(range(5)))
                    self.assertEqual(source["sample_ids"][0], "sample_001")
                    self.assertEqual(data.fixed_evaluation_source(index, 5, 42, saved=source),
                                     source)
                    dataset = data.EvaluationDataset(index, source)
                    first = dataset[0]
                    self.assertEqual(first["termination"], "input_error")
                    self.assertEqual(first["sample_id"], "sample_001")
                    self.assertIsNone(first["reference_count"])
                    self.assertEqual(dataset[1]["sample_id"], "sample_002")
                    with self.assertRaises(data.DataError) as cm:
                        data.PlateDataset(index)[0]
                    self.assertNotIsInstance(cm.exception, data.SnapshotIdentityError)
                    self.assertIn("sample_id='sample_001'", str(cm.exception))
                    self.assertIn("sample_index=0", str(cm.exception))
                    # Reuse the existing handle for subsequent primary-key
                    # queries: no per-draw metadata scan or reconnection.
                    self.assertEqual(sum("FROM metadata" in q for q in traces), 1)
                    # An index query failure, unlike a path error, makes the
                    # fixed identity unknown and must abort the set.
                    with closing(sqlite3.connect(p)) as con, con:
                        con.execute("DROP TABLE samples")
                    with self.assertRaisesRegex(data.SnapshotIdentityError, "cannot query identity"):
                        dataset[1]

    def test_spawn_worker_rejects_different_snapshot(self):
        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "db"
            shutil.copytree(DB.parent, dst)
            p = dst / DB.name
            with data.SnapshotIndex(p) as index:
                source = data.fixed_evaluation_source(index, 5, 42)
                dataset = data.EvaluationDataset(index, source)
                index.close()
                with closing(sqlite3.connect(p)) as con, con:
                    con.execute("UPDATE metadata SET database_id='new-worker-snapshot'")
                opts = dict(cfg["loader"], num_workers=1, persistent_workers=False)
                loader = DataLoader(
                    dataset, batch_size=1, shuffle=False,
                    **data._loader_options(opts, data.derive_seed(7, "eval_loader")))
                iterator = iter(loader)
                try:
                    with self.assertRaisesRegex(data.SnapshotIdentityError,
                                                "snapshot metadata changed"):
                        next(iterator)
                finally:
                    iterator._shutdown_workers()

    def test_large_index_is_not_enumerated(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"中文 空格.sqlite3"
            with closing(sqlite3.connect(p)) as con, con:
                con.executescript((DB.parent/"schema.sql").read_text())
                con.execute("INSERT INTO metadata VALUES(1,'large',10000000000,.02)")
                con.execute("INSERT INTO samples VALUES(0,'one',?,?)",
                            (str(DB.parent/"scans/sample_001.txt"),str(DB.parent/"references/sample_001.json")))
            with data.SnapshotIndex(p) as index:
                self.assertEqual(len(index),10_000_000_000)
                self.assertEqual(data.read_xyz(index.lookup(0).scan).shape,(8,3))
                with self.assertRaisesRegex(data.DataError,"sample_index=999"):
                    index.lookup(999)
                with self.assertRaises(data.DataError):
                    index.lookup(-1)

    def test_bad_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"index.sqlite3"
            with closing(sqlite3.connect(p)) as con, con:
                con.executescript("CREATE TABLE metadata(schema_version,database_id,sample_count,thickness_median_normalized);"
                                  "INSERT INTO metadata VALUES(1,'bad',1,1e400);")
            with self.assertRaises(data.DataError):
                data.SnapshotIndex(p)
            # The original FP64 metadata remains legal for evaluation; only
            # training h0 must convert to finite, positive FP32.
            for median in (1e-10, 1e-39, 1e-45, 1e-100, 1e100):
                with closing(sqlite3.connect(p)) as con, con:
                    con.execute("UPDATE metadata SET thickness_median_normalized=?", (median,))
                with data.SnapshotIndex(p) as index:
                    self.assertEqual(index.metadata.thickness_median_normalized, median)
                    if median in (1e-100, 1e100):
                        with self.assertRaisesRegex(data.DataError, "h0.*FP32"):
                            index.metadata.thickness_scale()
                    else:
                        self.assertEqual(index.metadata.thickness_scale(), float(np.float32(median)))

    def test_fixed_evaluation_identity_and_failures(self):
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td)/"中文 空格"
            shutil.copytree(DB.parent,dst)
            with data.SnapshotIndex(dst/DB.name) as index:
                source = data.fixed_evaluation_source(index,3,42)
                expected = sorted(random.Random(data.derive_seed(42,"eval_draw")).sample(range(5),3))
                self.assertEqual(source["sample_indices"],expected)
                self.assertEqual(source,data.fixed_evaluation_source(index,3,42,saved=source))
                wrong = deepcopy(source); wrong["sample_ids"][0] = "wrong"
                with self.assertRaises(data.DataError):
                    data.fixed_evaluation_source(index,3,42,saved=wrong)
                wrong = deepcopy(source); wrong["sample_count"] += 1
                with self.assertRaises(data.DataError):
                    data.fixed_evaluation_source(index,3,42,saved=wrong)
                different = deepcopy(source); different["database_id"]="other"
                self.assertEqual(data.fixed_evaluation_source(index,3,42,saved=different),source)

                # A distinct validation database may legitimately reuse the
                # same integer indices and sample IDs, but not the training
                # database's established source or thickness statistic.
                validation = Path(td) / "validation"
                shutil.copytree(DB.parent, validation)
                with closing(sqlite3.connect(validation / DB.name)) as con, con:
                    con.execute("UPDATE metadata SET database_id=?, "
                                "thickness_median_normalized=?", ("validation", .125))
                train_h0 = index.metadata.thickness_scale()
                with data.SnapshotIndex(validation / DB.name) as valid_index:
                    valid_source = data.fixed_evaluation_source(
                        valid_index, 3, 42, saved=source)
                    self.assertEqual(valid_source["sample_ids"], source["sample_ids"])
                    self.assertEqual(valid_source["database_id"], "validation")
                    self.assertEqual(valid_index.metadata.thickness_scale(), .125)
                    self.assertEqual(index.metadata.thickness_scale(), train_h0)
                    with self.assertRaises(data.SnapshotIdentityError):
                        data.EvaluationDataset(valid_index, source)
                    with valid_index.new_reader() as reader:
                        valid_dataset = data.EvaluationDataset(reader, valid_source)
                        self.assertIsNone(reader._connection)
                        self.assertEqual(valid_dataset[0]["sample_index"], expected[0])
                        self.assertEqual(reader.lookup(expected[0]).scan.parent,
                                         validation / "scans")
                        self.assertIsNot(reader._connection, index._connection)
                bad = expected[0]
                index.lookup(bad).scan.unlink()
                dataset=data.EvaluationDataset(index, source)
                first=dataset[0]
                self.assertEqual(first["sample_index"],bad)
                self.assertEqual(first["termination"],"input_error")
                self.assertEqual(first["sample_id"],source["sample_ids"][0])
                self.assertEqual(dataset[1]["reference_plates"]["center"].dtype,np.float64)
                with self.assertRaises(data.DataError):
                    data.PlateDataset(index)[bad]
                loader = data.make_eval_loader(dataset,load_training_config(ROOT/"configs/smoke.yaml")["loader"],42)
                batches = list(loader)
                self.assertEqual([b[0]["sample_index"] for b in batches],expected)

    def test_training_reference_cache_reuses_strict_targets_without_aliasing(self):
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "db"
            shutil.copytree(DB.parent, dst)
            with closing(sqlite3.connect(dst / DB.name)) as con, con:
                model, = con.execute("SELECT model FROM samples WHERE sample_index=0").fetchone()
                con.execute("UPDATE samples SET model=? WHERE sample_index=1", (model,))
            with data.SnapshotIndex(dst / DB.name) as index:
                record = index.lookup(0)
                doc = json.loads(record.model.read_text(encoding="utf-8"))
                template = doc["patches"][0]
                doc["patches"] = [
                    dict(template, patch_id=i, center=[i / 1024 + 1e-12, 0., 0.])
                    for i in range(1024)]
                original = json.dumps(doc, separators=(",", ":"))
                record.model.write_text(original, encoding="utf-8")
                self.assertGreater(record.model.stat().st_size,
                                   data._TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES)
                want = data.read_geometry_json(record.model).training_tensors()
                ds = data.PlateDataset(index)
                try:
                    state = torch.get_rng_state().clone()
                    with (patch.object(data, "_read_training_geometry",
                                       wraps=data._read_training_geometry) as reader,
                          patch.object(index, "lookup", wraps=index.lookup) as lookup):
                        a = ds[0]
                        self.assertEqual(reader.call_count, 1)
                        self.assertEqual(ds._reference_cache.bytes, 1024 * 15 * 4)
                        for value in a["target_plates"].values():
                            value.fill_(123.)
                        b = ds[1]
                        c = ds[0]
                        self.assertEqual(reader.call_count, 1)
                        self.assertEqual(lookup.call_count, 3)
                        self.assertEqual((b["sample_index"], b["sample_id"]), (1, "sample_002"))
                        for key, expected in want.items():
                            self.assertEqual(b["target_plates"][key].numpy().tobytes(),
                                             expected.numpy().tobytes())
                            self.assertEqual(c["target_plates"][key].numpy().tobytes(),
                                             expected.numpy().tobytes())
                            self.assertNotEqual(b["target_plates"][key].data_ptr(),
                                                c["target_plates"][key].data_ptr())
                            b["target_plates"][key].zero_()
                            self.assertTrue(torch.equal(c["target_plates"][key], expected))
                        self.assertTrue(torch.equal(state, torch.get_rng_state()))
                        # A changed opened file must never reuse the prior
                        # valid reference or admit a partially parsed bank.
                        record.model.write_text(original + " invalid trailing data",
                                                encoding="utf-8")
                        with self.assertRaisesRegex(data.DataError, "sample_index=0"):
                            ds[0]
                        self.assertEqual(reader.call_count, 2)
                        self.assertEqual(ds._reference_cache.bytes, 0)
                        record.model.write_text(original, encoding="utf-8")
                        ds[0]
                        self.assertEqual(reader.call_count, 3)
                        record.model.unlink()
                        with self.assertRaisesRegex(data.DataError, "sample_index=1"):
                            ds[1]
                        self.assertEqual(ds._reference_cache.bytes, 0)
                        record.model.write_text(original, encoding="utf-8")
                        ds[1]
                        self.assertEqual(reader.call_count, 4)
                        self.assertEqual(ds._reference_cache.bytes, 1024 * 15 * 4)
                    # Evaluation reads the original FP64 reference every
                    # time, even when a training Dataset has a warm cache.
                    source = data.fixed_evaluation_source(index, 5, 42)
                    ev = data.EvaluationDataset(index, source)
                    try:
                        with patch.object(data, "read_geometry_json",
                                          wraps=data.read_geometry_json) as reader:
                            first, second = ev[0], ev[0]
                            self.assertEqual(reader.call_count, 2)
                        self.assertFalse(hasattr(ev, "_reference_cache"))
                        for sample in (first, second):
                            self.assertEqual(sample["reference_plates"]["center"].dtype,
                                             np.float64)
                            self.assertEqual(sample["reference_plates"]["center"][0, 0], 1e-12)
                    finally:
                        ev.close()
                finally:
                    ds.close()

    def test_training_scan_cache_spawned_loader_owns_samples(self):
        # A real regular file above the production admission threshold,
        # not a patched threshold that is lost on Windows spawn.
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td)/"db"
            shutil.copytree(DB.parent,dst)
            with data.SnapshotIndex(dst/DB.name) as index:
                record = index.lookup(0)
                record.scan.write_bytes(
                    b"0.125 0.25 0.5\n" * 140003
                    + b"-0.25 0.125 -0.5\n" * 70009
                    + b"0.5 -0.25 0.125\n" * 60007)
                self.assertGreater(record.scan.stat().st_size,
                                   data._TRAIN_SCAN_CACHE_MIN_FILE_BYTES)
                doc = json.loads(record.model.read_text(encoding="utf-8"))
                template = doc["patches"][0]
                doc["patches"] = [dict(template, patch_id=i, center=[i / 4096, 0., 0.])
                                  for i in range(4096)]
                record.model.write_text(json.dumps(doc), encoding="utf-8")
                self.assertGreater(record.model.stat().st_size,
                                   data._TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES)
                ds = data.PlateDataset(index)
                try:
                    # A warm parent dataset does not ship its cache.
                    first = ds[0]
                    self.assertEqual(len(ds._scan_cache.entries),1)
                    self.assertEqual(len(ds._reference_cache.entries),1)
                    wanted = ds._read_scan(record)
                    targets = data.read_geometry_json(record.model).training_tensors()
                    self.assertTrue(torch.equal(first["xyz"], wanted))
                    for key, expected in targets.items():
                        self.assertTrue(torch.equal(first["target_plates"][key], expected))
                    opts = load_training_config(ROOT/"configs/smoke.yaml")["loader"]
                    opts = dict(opts,num_workers=2,persistent_workers=True,
                                pin_memory=False,prefetch_factor=1)
                    # Independent spawned readers divide the same total
                    # allowance. A direct-reader warm cache is not needed
                    # once the production loader takes over.
                    cfg = load_training_config(ROOT/"configs/smoke.yaml")
                    cfg["loader"] = opts
                    production_loader = data.make_train_loader(ds, cfg, 1, 0)
                    self.assertEqual(ds._scan_cache.bytes, 0)
                    self.assertEqual(ds._reference_cache.bytes, 0)
                    del production_loader
                    # Repeat one index to exercise hits in both workers.
                    loader = DataLoader(ds,batch_sampler=[[0],[0],[0],[0]],
                        **data._loader_options(opts,data.derive_seed(10905,"cache_spawn")))
                    iterator = iter(loader)
                    try:
                        a = next(iterator)[0]
                        self.assertTrue(torch.equal(a["xyz"],wanted))
                        a["xyz"].zero_()
                        for value in a["target_plates"].values():
                            value.fill_(123.)
                        for _ in range(3):
                            b = next(iterator)[0]
                            self.assertTrue(torch.equal(b["xyz"],wanted))
                            self.assertEqual(b["sample_id"],"sample_001")
                            for key, expected in targets.items():
                                self.assertTrue(torch.equal(b["target_plates"][key], expected))
                                b["target_plates"][key].zero_()
                        with self.assertRaises(StopIteration):
                            next(iterator)
                    finally:
                        iterator._shutdown_workers()
                    parent = ds[0]
                    self.assertTrue(torch.equal(parent["xyz"], wanted))
                    for key, expected in targets.items():
                        self.assertTrue(torch.equal(parent["target_plates"][key], expected))
                finally:
                    ds.close()

    def test_five_fixture_samples_and_loader(self):
        c = load_training_config(ROOT/"configs/smoke.yaml")
        stage=resolve_stages(c)[0]
        with data.SnapshotIndex(DB) as index:
            dataset = data.PlateDataset(index)
            for i, (count, n) in enumerate([(8,1),(8,2),(1,1),(100,1),(3,2)]):
                x=dataset[i]
                self.assertEqual(x["xyz"].shape,(count,3))
                self.assertTrue(torch.equal(x["xyz"],data.read_xyz(index.lookup(i).scan)))
                self.assertEqual(x["xyz"].device.type,"cpu")
                self.assertTrue(x["xyz"].is_contiguous())
                self.assertNotIn("point_mask",x)
                self.assertNotIn("points",x)
                self.assertEqual(x["target_plates"]["rotation"].shape,(n,3,3))
                self.assertEqual(x["target_plates"]["center"].dtype,torch.float32)
            c["loader"]["persistent_workers"]=True  # workers=0 must ignore it
            loader=data.make_train_loader(dataset,c,stage.updates,stage.index)
            self.assertEqual(len(loader),4)
            self.assertFalse(loader.persistent_workers)
            self.assertIsNone(loader.prefetch_factor)
            rng=torch.get_rng_state().clone()
            batches=list(loader)
            self.assertEqual(len(batches),4)
            self.assertEqual(sum(map(len,batches)),4)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_consumed_draw_and_model_rng_state_roundtrip(self):
        import io

        # Preserve test-run global RNGs, including initialized CUDA states.
        before = data.capture_model_rng("cpu")
        try:
            data.seed_model_rng(987654321)
            # Include the cached second Gaussian values in the native states.
            random.gauss(0, 1)
            np.random.normal()
            cursor = data.TrainingDrawCursor(5, 3, 42, 2)
            sampler = data.RandomBatchSampler(5, 3, 2, 4, 42, 2, draw_cursor=cursor)
            expected = list(sampler)  # speculative work, no consumption
            self.assertEqual(cursor.consumed_batches, 0)
            cursor.consume(expected[0])
            saved = cursor.state_dict()
            wrong = [(expected[1][0] + 1) % 5, *expected[1][1:]]
            with self.assertRaisesRegex(data.DataError, "consumed draw stream"):
                cursor.consume(wrong)
            self.assertEqual(cursor.consumed_batches, 1)
            self.assertTrue(torch.equal(saved["generator_state"],
                                        cursor.state_dict()["generator_state"]))
            state = {"model_rng": data.capture_model_rng("cpu"), "train_draw": saved}
            stream = io.BytesIO()
            torch.save(state, stream)
            stream.seek(0)
            restored = torch.load(stream, map_location="cpu", weights_only=True)
            expected_model = (random.gauss(0, 1), np.random.normal(), torch.rand(5))
            data.restore_model_rng(restored["model_rng"], "cpu")
            actual_model = (random.gauss(0, 1), np.random.normal(), torch.rand(5))
            self.assertEqual(expected_model[:2], actual_model[:2])
            torch.testing.assert_close(expected_model[2], actual_model[2], atol=0, rtol=0)
            c = data.TrainingDrawCursor.from_state(restored["train_draw"])
            self.assertEqual(list(data.RandomBatchSampler(5, 3, 2, 4, 42, 2,
                                                          draw_cursor=c)), expected[1:])
            c.consume(expected[1])
            self.assertEqual(c.consumed_batches, 2)
            self.assertEqual(cursor.consumed_batches, 1)
            # A CPU model may have saved CUDA states from an initialized
            # original process. In a fresh process restoration must not
            # merely queue CUDA's lazy setters and lose the next snapshot.
            cuda_state = [torch.tensor([1], dtype=torch.uint8)]
            calls = []
            with (patch("torch.cuda.device_count", return_value=1),
                  patch("torch.cuda.is_initialized", return_value=False),
                  patch("torch.cuda.init", side_effect=lambda: calls.append("init")),
                  patch("torch.cuda.set_rng_state_all",
                        side_effect=lambda state: calls.append("restore"))):
                data.restore_model_rng(dict(restored["model_rng"], torch_cuda=cuda_state), "cpu")
            self.assertEqual(calls, ["init", "restore"])
        finally:
            data.restore_model_rng(before, "cpu")

    def test_training_repeated_draws_and_fixed_eval_are_independent(self):
        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        cfg["train"].update(batch_size=3, accum_steps=2, seed=42)
        cfg["loader"].update(num_workers=0, pin_memory=True)
        with data.SnapshotIndex(DB) as index:
            dataset = data.PlateDataset(index)
            expected = list(data.RandomBatchSampler(5, 3, 2, 3, 42, 1))
            before = torch.get_rng_state().clone()
            loader = data.make_train_loader(dataset, cfg, 3, 1)
            # The flag now controls actual device staging, not recursive
            # pinning of the complete raw micro-batch.
            self.assertFalse(loader.pin_memory)
            self.assertTrue(cfg["loader"]["pin_memory"])
            iterator = iter(loader)
            actual = []
            # Establish the fixed identities once, then read through a separate
            # evaluation reader while the training iterator is live.
            source = data.fixed_evaluation_source(index, 5, 42)
            for n, batch in enumerate(iterator):
                self.assertIsInstance(batch, list)
                actual.append([x["sample_index"] for x in batch])
                # Simultaneously delivered draws, including repeats, own
                # independent observations and target storage.
                self.assertEqual(len({x["xyz"].data_ptr() for x in batch}), len(batch))
                for key in ("center", "rotation", "extent", "thickness"):
                    self.assertEqual(len({x["target_plates"][key].data_ptr()
                                          for x in batch}), len(batch))
                for x in batch:
                    i = x["sample_index"]
                    self.assertEqual(x["xyz"].device.type, "cpu")
                    self.assertTrue(x["xyz"].is_contiguous())
                    self.assertFalse(x["xyz"].is_pinned())
                    self.assertNotIn("point_mask", x)
                    self.assertEqual(x["sample_id"], f"sample_{i + 1:03d}")
                    self.assertEqual(len(x["xyz"]), (8, 8, 1, 100, 3)[i])
                    self.assertEqual(len(x["target_plates"]["center"]), (1, 2, 1, 1, 2)[i])
                if n == 0:
                    with index.new_reader() as reader:
                        evaluation = data.EvaluationDataset(reader, source)
                        rows = [slot[0] for slot in
                                data.make_eval_loader(evaluation, cfg["loader"], 42)]
                        self.assertEqual([x["sample_index"] for x in rows], list(range(5)))
                        self.assertEqual([x["sample_id"] for x in rows], source["sample_ids"])
                        self.assertTrue(all(x["reference_plates"]["center"].dtype == np.float64
                                            for x in rows))
            self.assertEqual(actual, expected)
            self.assertEqual(sum(map(len, actual)), 18)
            self.assertLess(len(set(i for b in actual for i in b)), 18)
            self.assertTrue(torch.equal(torch.get_rng_state(), before))
            dataset.close()

    def test_training_read_errors_keep_draw_identity(self):
        with data.SnapshotIndex(DB) as index:
            dataset = data.PlateDataset(index)
            with patch.object(dataset, "_training_scan", side_effect=MemoryError("allocation")):
                with self.assertRaises(MemoryError) as failure:
                    dataset[2]
            self.assertIn("sample_index=2, sample_id='sample_003'", failure.exception.__notes__)
            # No replacement draw or silent skipped sample.
            with patch.object(dataset, "_training_scan", side_effect=data.DataError("bad scan")):
                with self.assertRaisesRegex(data.DataError, "sample_id='sample_003'.*bad scan"):
                    dataset[2]
            dataset.close()

class TestCompleteObservation(unittest.TestCase):
    def test_duplicate_and_reordered_records_preserved_by_both_datasets(self):
        x = torch.tensor([[.375,.25,.25], [.125,.25,.25], [.125,.25,.25],
                          [-.25,-.25,-.25], [.75,.25,.25], [.92,.51,.13]])
        seed = 43
        state = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            scan = path / "stable_ties.txt"
            np.savetxt(scan, x.numpy(), fmt="%.17g")
            db = path / "index.sqlite3"
            with closing(sqlite3.connect(db)) as con, con:
                con.executescript((DB.parent / "schema.sql").read_text())
                con.execute("INSERT INTO metadata VALUES(1,'stable-ties',1,.02)")
                con.execute("INSERT INTO samples VALUES(0,'sample',?,?)",
                            (str(scan), str(DB.parent / "references/sample_001.json")))
            with data.SnapshotIndex(db) as index:
                train = data.PlateDataset(index)[0]
                source = data.fixed_evaluation_source(index, 1, seed)
                evaluate = data.EvaluationDataset(index, source)[0]
                for sample in (train, evaluate):
                    torch.testing.assert_close(sample["xyz"], x, rtol=0, atol=0)
                    self.assertEqual(len(sample["xyz"]), len(x))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
