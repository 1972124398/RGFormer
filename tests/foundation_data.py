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
import weakref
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

    def test_txt_valid_and_duplicate(self):
        p = self.write(b" -1.25e-1\t+2.0  .5 \r\n0 0 0\n0 0 0")
        x = data.read_xyz(p)
        self.assertEqual(x.dtype, torch.float32)
        torch.testing.assert_close(x, torch.tensor([[-.125,2,.5],[0,0,0],[0,0,0]]))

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

    def test_shared_geometry_reader_one_pass_and_owned_results(self):
        from io import StringIO

        class ForwardOnly(StringIO):
            def read(self, size=-1):
                if size <= 0:
                    raise AssertionError("unbounded read")
                return super().read(size)

            def seek(self, *args, **kwargs):
                raise AssertionError("geometry input must not be reread")

        base = json.loads((DB.parent / "references/sample_001.json").read_text())
        template = base.pop("patches")[0]
        count = data._GEOMETRY_JSON_PATCH_BLOCK + 3
        patches = [dict(template, patch_id=i, center=[i / 137, -.3, .123456789012345],
                        rotation=[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]],
                        length=1.75, width=.9, thickness=.025)
                   for i in range(count)]
        doc = {"patches": patches, **base, "extra": {"label": "板件"}}
        content = json.dumps(doc, ensure_ascii=False)
        path = self.write(content, ".json")
        stream = ForwardOnly(content)
        with patch.object(Path, "open", side_effect=AssertionError("reopened input")):
            train = data._read_training_geometry(path, stream=stream)
        self.assertFalse(stream.closed)
        self.assertEqual(stream.tell(), len(content))
        full = data.read_geometry_json(path)
        compact = data.read_geometry_json(path, retain_patches=False)
        self.assertEqual(list(full.document), list(doc))
        self.assertEqual(full.document, doc)
        self.assertNotIn("patches", compact.document)
        for key, expected in full.parameters.items():
            self.assertEqual(expected.dtype, np.float64)
            self.assertTrue(expected.flags.c_contiguous)
            np.testing.assert_array_equal(compact.parameters[key], expected)
            self.assertEqual(train[key].dtype, torch.float32)
            self.assertTrue(train[key].is_contiguous())
            np.testing.assert_array_equal(train[key].numpy(), expected.astype(np.float32))
        train["center"].zero_()
        full.document["patches"][0]["center"][2] = 999.
        self.assertEqual(full.parameters["center"][0, 2], .123456789012345)
        self.assertEqual(compact.parameters["center"][0, 2], .123456789012345)

    def test_geometry_bank_finalizes_one_field_at_a_time(self):
        # Use actual streaming reads, including an incomplete final FP64
        # staging block and a short converted FP32 block. Check storage
        # lifetimes as well as the numeric result.
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base.pop("patches")[0]
        doc = {"patches": [
            dict(template, patch_id=i, center=[i/7, -0.0, -5e-324],
                 rotation=[[0., -1., -0.0], [1., 0., 0.], [0., 0., 1.]],
                 length=1+i/9, width=.123456789012345, thickness=.02)
            for i in range(8)], **base, "extra": {"note": "钢板"}}
        path = self.write(json.dumps(doc, ensure_ascii=False), ".json")
        full = data.read_geometry_json(path)
        assemble = data._assemble_geometry_patch_bank
        empty = np.empty
        for training in (False, True):
            expected = (full.training_tensors() if training else full.parameters)
            keys = tuple(expected)
            allocations = []

            def observe(blocks, n, *, training=False):
                self.assertEqual(n, 8)
                self.assertEqual(len(blocks), 3)
                refs = {key: [weakref.ref(block[key]) for block in blocks]
                        for key in keys}

                def allocate(shape, *, dtype):
                    key = keys[len(allocations)]
                    for previous in keys[:len(allocations)]:
                        self.assertTrue(all(ref() is None for ref in refs[previous]))
                    for pending in keys[len(allocations):]:
                        self.assertTrue(all(ref() is not None for ref in refs[pending]))
                    self.assertEqual(shape, tuple(expected[key].shape))
                    allocations.append(key)
                    return empty(shape, dtype=dtype)

                with patch.object(data.np, "empty", new=allocate):
                    bank = assemble(blocks, n, training=training)
                self.assertTrue(all(ref() is None for group in refs.values()
                                    for ref in group))
                self.assertTrue(all(not block for block in blocks))
                return bank

            with (self.subTest(training=training),
                  patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 3),
                  patch.object(data, "_GEOMETRY_JSON_READ_CHARS", 37),
                  patch.object(data, "_assemble_geometry_patch_bank", new=observe)):
                if training:
                    actual = {k: v.numpy() for k, v in
                              data._read_training_geometry(path).items()}
                else:
                    compact = data.read_geometry_json(path, retain_patches=False)
                    actual = compact.parameters
                    self.assertEqual(compact.document,
                                     {k: v for k, v in doc.items() if k != "patches"})
                self.assertEqual(allocations, list(keys))
                for key, value in actual.items():
                    want = expected[key].numpy() if training else expected[key]
                    self.assertEqual(value.dtype, want.dtype)
                    self.assertEqual(value.shape, want.shape)
                    self.assertTrue(value.flags.c_contiguous)
                    self.assertEqual(value.tobytes(), want.tobytes())
                    self.assertFalse(np.shares_memory(value, want))

    def test_geometry_bank_assembly_waits_for_complete_document(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base.pop("patches")[0]
        doc = {"patches": [dict(template, patch_id=i) for i in range(8)], **base}
        text = json.dumps(doc)
        invalid = (
            (text + " trailing", "extra data"),
            (text[:-1] + ', "patches":[]}', "duplicate JSON key"),
            (text[:-1] + ', "extra":{"a":1,"a":2}}', "duplicate JSON key"),
            (text.replace('"schema_version": 1', '"schema_version": 2'),
             "invalid/missing schema_version"),
            (text[:-1] + ', "generation":"autoregressive"}',
             "reference cannot contain"),
        )
        # The complete numeric prefix must not trigger final contiguous
        # allocation if any later part of the document is invalid.
        with (patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 3),
              patch.object(data, "_GEOMETRY_JSON_READ_CHARS", 37),
              patch.object(data, "_assemble_geometry_patch_bank",
                           side_effect=AssertionError("premature assembly")) as finish):
            for content, message in invalid:
                path = self.write(content, ".json")
                for training in (False, True):
                    with self.subTest(message=message, training=training):
                        with self.assertRaisesRegex(data.DataError, message):
                            if training:
                                data._read_training_geometry(path)
                            else:
                                data.read_geometry_json(path, retain_patches=False)
            finish.assert_not_called()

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

    def test_training_geometry_rejects_late_invalid_records_and_fp32_conversion(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        first = base["patches"][0]
        base["patches"] = [dict(first, patch_id=i) for i in range(7)]
        # FP64 values are legal for original-precision evaluation but must
        # fail training if the resulting stored FP32 parameters are invalid.
        with (patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 3),
              patch.object(data, "_GEOMETRY_JSON_READ_CHARS", 37)):
            for pos in (0, 2, 3, 6):
                for change, message in (
                    ({"center": [1e100, 0., 0.]}, "non-finite FP32 conversion"),
                    ({"length": 1e100}, "non-finite FP32 conversion"),
                    ({"width": 1e-100}, "size becomes nonpositive in FP32"),
                    ({"thickness": 5e-324}, "size becomes nonpositive in FP32"),
                ):
                    with self.subTest(pos=pos, change=change):
                        doc = deepcopy(base)
                        doc["patches"][pos].update(change)
                        path = self.write(json.dumps(doc), ".json")
                        full = data.read_geometry_json(path)
                        compact = data.read_geometry_json(path, retain_patches=False)
                        for key in full.parameters:
                            self.assertEqual(full.parameters[key].tobytes(),
                                             compact.parameters[key].tobytes())
                        with self.assertRaisesRegex(data.DataError, message):
                            full.training_tensors()
                        with self.assertRaisesRegex(data.DataError, message):
                            data._read_training_geometry(path)

            for change in ({"patch_id": 0}, {"length": 0}, {"width": True},
                           {"center": [0., 1., "2"]}, {"step": 1}):
                doc = deepcopy(base)
                doc["patches"][-1].update(change)
                with self.subTest(change=change), self.assertRaises(data.DataError):
                    data._read_training_geometry(self.write(json.dumps(doc), ".json"))
            # A conversion failure in an early completed block must not
            # bypass the later strict grammar/metadata validation.
            doc = deepcopy(base)
            doc["patches"][0]["center"] = [1e100, 0., 0.]
            text = json.dumps(doc)
            for invalid, message in (
                (text[:-1] + ', "extra": {"a":1,"a":2}}', "duplicate JSON key"),
                (text + " trailing", "extra data"),
                (text.replace('"schema_version": 1', '"schema_version": 2'),
                 "invalid/missing schema_version"),
            ):
                with self.subTest(message=message), self.assertRaisesRegex(data.DataError, message):
                    data._read_training_geometry(self.write(invalid, ".json"))
            base["patches"] = []
            with self.assertRaisesRegex(data.DataError, "invalid patches array"):
                data._read_training_geometry(self.write(json.dumps(base), ".json"))

    def test_training_geometry_discards_failed_banks_without_early_rejection(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base.pop("patches")[0]
        convert = data._fp32_geometry_arrays
        store = data._store_geometry_patch
        for first_error, later_overflow, conversions, expected in (
            ("overflow", False, 2, "non-finite FP32 conversion"),
            ("underflow", False, 4, "size becomes nonpositive in FP32"),
            ("underflow", True, 4, "non-finite FP32 conversion"),
        ):
            doc = {"patches": [dict(template, patch_id=i) for i in range(10)], **base}
            # A successful first block must be released after block two.
            if first_error == "overflow":
                doc["patches"][4]["center"] = [1e100, 0., 0.]
            else:
                doc["patches"][4]["width"] = 1e-100
            if later_overflow:
                # Only the short final block reveals the higher priority.
                doc["patches"][-1]["thickness"] = 1e100
            raw = json.dumps(doc)
            path = self.write(raw, ".json")
            refs = []
            rows = []

            def observe_convert(arrays):
                bank = convert(arrays)
                refs.append(tuple(weakref.ref(v) for v in bank.values()))
                return bank

            def observe_store(params, row, plate, i, reference, ids):
                if i >= 6:
                    self.assertTrue(all(ref() is None
                                        for bank in refs for ref in bank))
                rows.append(i)
                return store(params, row, plate, i, reference, ids)

            with (self.subTest(first_error=first_error, later_overflow=later_overflow),
                  patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 3),
                  patch.object(data, "_GEOMETRY_JSON_READ_CHARS", 37),
                  patch.object(data, "_fp32_geometry_arrays", new=observe_convert),
                  patch.object(data, "_store_geometry_patch", new=observe_store),
                  patch.object(data, "_assemble_geometry_patch_bank",
                               side_effect=AssertionError("invalid bank assembled")) as finish):
                with self.assertRaisesRegex(data.DataError, expected):
                    data._read_training_geometry(path)
                self.assertEqual(rows, list(range(10)))
                self.assertEqual(len(refs), conversions)
                self.assertTrue(all(ref() is None for bank in refs for ref in bank))
                finish.assert_not_called()

            full = data.read_geometry_json(path)
            compact = data.read_geometry_json(path, retain_patches=False)
            for key in full.parameters:
                self.assertEqual(full.parameters[key].tobytes(),
                                 compact.parameters[key].tobytes())
            with self.assertRaisesRegex(data.DataError, expected):
                full.training_tensors()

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

    def test_compact_geometry_json_rejects_late_invalid_records(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        first = base["patches"][0]
        base["patches"] = [dict(first, patch_id=i) for i in range(33)]
        invalid = []
        for change in ({"patch_id": 0}, {"length": 0}, {"width": True},
                       {"rotation": [[1., 0., 0.]]}, {"center": [0., 1., "2"]},
                       {"thickness": -1.}, {"step": 1}):
            doc = deepcopy(base)
            doc["patches"][-1].update(change)
            invalid.append(json.dumps(doc))
        # Unknown nested metadata is still subject to strict JSON parsing.
        invalid.extend([json.dumps(base)[:-1] + ', "extra": {"a":1,"a":2}}',
                        json.dumps(base)[:-1] + ', "extra": 1e400}'])
        for content in invalid:
            p = self.write(content, ".json")
            messages = []
            for retain in (True, False):
                with self.assertRaises(data.DataError) as error:
                    data.read_geometry_json(p, retain_patches=retain)
                messages.append(str(error.exception))
            self.assertEqual(messages[0], messages[1])

    def test_geometry_patch_id_tracker_preserves_exact_set_semantics(self):
        # The canonical prediction stream and consecutive references keep
        # only two endpoints, even for IDs outside signed int64.
        for first, step in ((0, 1), (-(1 << 120), -1), (1 << 120, 1)):
            ids = data._GeometryPatchIds()
            for i in range(12000):
                self.assertTrue(ids.add(first + i * step))
            last = first + 11999 * step
            self.assertEqual((ids._low, ids._high),
                             (min(first, last), max(first, last)))
            self.assertIsNone(ids._sparse)
            self.assertFalse(ids.add(first))
            self.assertFalse(ids.add(last))
            self.assertFalse(ids.add(first + 6000 * step))

        # Closing gaps must absorb sparse IDs at both ends, while an
        # unrelated ID remains sparse and continues to reject duplicates.
        ids = data._GeometryPatchIds()
        for value in (10, 13, 14, 7, 6, 1000, 11, 12, 9, 8):
            self.assertTrue(ids.add(value))
        self.assertEqual((ids._low, ids._high), (6, 14))
        self.assertEqual(ids._sparse, {1000})
        for value in (6, 7, 10, 14, 1000):
            self.assertFalse(ids.add(value))

        rng = random.Random(313)
        shuffled = list(range(-2048, 2049))
        rng.shuffle(shuffled)
        wide = (1 << 200, -(1 << 200), 1 << 90)
        seen = set()
        ids = data._GeometryPatchIds()
        sequence = shuffled + list(wide) + rng.choices(shuffled + list(wide), k=4096)
        for value in sequence:
            self.assertEqual(ids.add(value), value not in seen)
            seen.add(value)
        self.assertEqual((ids._low, ids._high), (-2048, 2048))
        self.assertEqual(ids._sparse, set(wide))

        # A formerly sparse bank is released completely when its last
        # missing neighbor is read; no retained empty large hash table.
        ids = data._GeometryPatchIds()
        self.assertTrue(ids.add(0))
        for value in range(2, 2048):
            self.assertTrue(ids.add(value))
        self.assertTrue(ids.add(1))
        self.assertEqual((ids._low, ids._high), (0, 2047))
        self.assertIsNone(ids._sparse)
        self.assertFalse(ids.add(1024))

    def test_geometry_patch_ids_disjoint_runs_and_sparse_ids(self):
        # Disjoint runs and gaps need exact uniqueness, not a particular
        # private multi-interval representation.
        ids = data._GeometryPatchIds()
        seen = set()
        sequence = (list(range(100)) + list(range(200, 300)) +
                    list(range(-300, -200)) + list(range(100, 200)) +
                    [10, 250, -250, 400, 400, -1, -1])
        for value in sequence:
            self.assertEqual(ids.add(value), value not in seen)
            seen.add(value)
        for value in seen:
            self.assertFalse(ids.add(value))
        self.assertTrue(ids.add(401))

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

    def test_geometry_json_patch_ids_sparse_bridged_and_optional(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = dict(base["patches"][0])
        template.pop("patch_id", None)
        big = 1 << 120
        # A patch without ID does not reserve its position or disturb the
        # interval. Negative and arbitrary-size integers stay legal.
        sequence = [None, big, big+3, -big, big+1, None,
                    big+2, big-3, big-1, big-2, 0, -1, None]
        base["patches"] = []
        for i, value in enumerate(sequence):
            item = dict(template, center=[i, -0.0, -i])
            if value is not None:
                item["patch_id"] = value
            base["patches"].append(item)
        for reference in (True, False):
            doc = deepcopy(base)
            if not reference:
                doc.update(generation="autoregressive", termination="eos")
                for i, item in enumerate(doc["patches"]):
                    item["step"] = i + 1
            p = self.write(json.dumps(doc), ".json")
            with patch.object(data, "_GEOMETRY_JSON_PATCH_BLOCK", 3), \
                    patch.object(data, "_GEOMETRY_JSON_READ_CHARS", 37):
                full = data.read_geometry_json(p, reference=reference)
                compact = data.read_geometry_json(p, reference=reference,
                                                  retain_patches=False)
                self.assertEqual(full.document, doc)
                self.assertEqual(compact.document, {k:v for k,v in doc.items() if k != "patches"})
                np.testing.assert_array_equal(compact.parameters["center"][:,0],
                                              np.arange(len(sequence)))
                for key in full.parameters:
                    self.assertEqual(compact.parameters[key].tobytes(),
                                     full.parameters[key].tobytes())

                # Late duplicates can be inside the merged interval or
                # outside it. A duplicate sparse ID before merging is
                # also rejected, as are non-integer explicit IDs.
                bad = [(len(sequence)-1, value)
                       for value in (big, big+2, big-3, -big, 0, -1, True, 1.0, "1", None)]
                bad.append((4, big+3))
                for index, value in bad:
                    invalid = deepcopy(doc)
                    invalid["patches"][index]["patch_id"] = value
                    p = self.write(json.dumps(invalid), ".json")
                    for retain in (True, False):
                        with self.subTest(reference=reference, retain=retain,
                                          index=index, value=value):
                            with self.assertRaisesRegex(
                                    data.DataError, rf"patches\[{index}\]: invalid/duplicate patch_id"):
                                data.read_geometry_json(p, reference=reference,
                                                        retain_patches=retain)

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
                self.assertEqual(index.metadata.thickness_scale(1e-6),.02)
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
                    dataset = data.EvaluationDataset(index, 16, 32, 7, source)
                    first = dataset[0]
                    self.assertEqual(first["termination"], "input_error")
                    self.assertEqual(first["sample_id"], "sample_001")
                    self.assertIsNone(first["reference_count"])
                    self.assertEqual(dataset[1]["sample_id"], "sample_002")
                    with self.assertRaises(data.DataError) as cm:
                        data.PlateDataset(index, 16, 32, 7)[0]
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
                dataset = data.EvaluationDataset(index, 16, 32, 7, source)
                index.close()
                with closing(sqlite3.connect(p)) as con, con:
                    con.execute("UPDATE metadata SET database_id='new-worker-snapshot'")
                opts = dict(cfg["loader"], num_workers=1, persistent_workers=False)
                loader = DataLoader(
                    dataset, batch_size=1, shuffle=False, multiprocessing_context="spawn",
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
                bad = expected[0]
                index.lookup(bad).scan.unlink()
                dataset=data.EvaluationDataset(index,64,32,123,source)
                first=dataset[0]
                self.assertEqual(first["sample_index"],bad)
                self.assertEqual(first["termination"],"input_error")
                self.assertEqual(first["sample_id"],source["sample_ids"][0])
                self.assertEqual(dataset[1]["reference_plates"]["center"].dtype,np.float64)
                with self.assertRaises(data.DataError):
                    data.PlateDataset(index,64,32,123)[bad]
                loader = data.make_eval_loader(dataset,load_training_config(ROOT/"configs/smoke.yaml")["loader"],42)
                batches = list(loader)
                self.assertEqual([b[0]["sample_index"] for b in batches],expected)

    def test_training_scan_cache_reuses_only_fixed_scan(self):
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td)/"db"
            shutil.copytree(DB.parent,dst)
            with closing(sqlite3.connect(dst/DB.name)) as con, con:
                scan, = con.execute("SELECT scan FROM samples WHERE sample_index=0").fetchone()
                con.execute("UPDATE samples SET scan=? WHERE sample_index=1",(scan,))
            with data.SnapshotIndex(dst/DB.name) as index:
                ds = data.PlateDataset(index,16,32,10903)
                try:
                    # Read an independent reference before the cache test.
                    rec = index.lookup(0)
                    want = data.spatial_sample(data.read_xyz(rec.scan),16,32,ds.input_seed)
                    state = torch.get_rng_state().clone()
                    with (patch.object(data,"_TRAIN_SCAN_CACHE_MIN_FILE_BYTES",0),
                          patch.object(data,"_read_xyz_stream",wraps=data._read_xyz_stream) as parser,
                          patch.object(data,"spatial_sample",wraps=data.spatial_sample) as sampler,
                          patch.object(index,"lookup",wraps=index.lookup) as lookup,
                          patch.object(data,"_read_training_geometry",wraps=data._read_training_geometry) as refs):
                        a = ds[0]
                        self.assertEqual(parser.call_count,1)
                        self.assertEqual(sampler.call_count,1)
                        self.assertEqual(ds._scan_cache.bytes,16*13)
                        # Neither the first miss nor later hits expose the
                        # private cached storage. These small fixture targets
                        # do not qualify for the separate reference cache.
                        a["points"].fill_(123.)
                        a["point_mask"].zero_()
                        a["target_plates"]["center"].fill_(123.)
                        b = ds[1]
                        c = ds[0]
                        self.assertEqual((parser.call_count,sampler.call_count),(1,1))
                        self.assertEqual(lookup.call_count,3)
                        self.assertEqual(refs.call_count,3)
                        self.assertEqual((b["sample_index"],b["sample_id"]),(1,"sample_002"))
                        self.assertEqual(len(b["target_plates"]["center"]),2)
                        self.assertEqual(len(c["target_plates"]["center"]),1)
                        for sample in (b,c):
                            self.assertTrue(torch.equal(sample["points"],want.points))
                            self.assertTrue(torch.equal(sample["point_mask"],want.mask))
                        b["points"].fill_(321.)
                        b["point_mask"].zero_()
                        self.assertTrue(torch.equal(c["points"],want.points))
                        self.assertTrue(torch.equal(ds[0]["points"],want.points))
                        self.assertTrue(torch.equal(state,torch.get_rng_state()))
                        # A reference failure on a scan-cache hit is still
                        # an actual sample failure, never a stale target.
                        model = index.lookup(1).model
                        model.unlink()
                        with self.assertRaisesRegex(data.DataError,"sample_index=1"):
                            ds[1]
                        self.assertEqual(parser.call_count,1)
                        # Even though file mutation is forbidden by the
                        # snapshot contract, do not hide obvious I/O errors.
                        rec.scan.write_bytes(b"1 2 invalid\n")
                        with self.assertRaisesRegex(data.DataError,"expected exactly three"):
                            ds[0]
                        self.assertEqual(len(ds._scan_cache.entries),0)
                        rec.scan.write_bytes(b"0.125 0.25 0.5\n")
                        d = ds[0]
                        self.assertEqual(d["point_mask"].sum().item(),1)
                        torch.testing.assert_close(d["points"][0],
                                                   torch.tensor([.125,.25,.5]))
                        rec.scan.unlink()
                        with self.assertRaisesRegex(data.DataError,"sample_index=0"):
                            ds[0]
                        self.assertEqual(len(ds._scan_cache.entries),0)
                finally:
                    ds.close()

    def test_training_scan_cache_budget_settings_and_process_scope(self):
        with data.SnapshotIndex(DB) as index:
            ds = data.PlateDataset(index,8,32,10904)
            try:
                with (patch.object(data,"_TRAIN_SCAN_CACHE_MIN_FILE_BYTES",0),
                      patch.object(data,"_TRAIN_SCAN_CACHE_ENTRIES",2),
                      patch.object(data,"_TRAIN_SCAN_CACHE_BYTES",2*8*13),
                      patch.object(data,"_read_xyz_stream",wraps=data._read_xyz_stream) as parser):
                    self.assertEqual(len(ds._scan_cache.entries),0)
                    for i in (0,1,0,2):
                        ds[i]
                    self.assertEqual(parser.call_count,3)
                    self.assertEqual(ds._scan_cache.bytes,2*8*13)
                    self.assertEqual([key[0] for key in ds._scan_cache.entries],
                                     [index.lookup(0).scan,index.lookup(2).scan])
                    ds[1]
                    self.assertEqual(parser.call_count,4)
                    # Config changes are not used in production (a stage
                    # builds a new dataset), but cannot yield a stale hit.
                    ds.grid_resolution = 16
                    a = ds[1]
                    self.assertEqual(parser.call_count,5)
                    want = data.spatial_sample(data.read_xyz(index.lookup(1).scan),
                                               8,16,ds.input_seed)
                    self.assertTrue(torch.equal(a["points"],want.points))
                    self.assertTrue(torch.equal(a["point_mask"],want.mask))
                    # Pickling drops the private cache and SQLite handle.
                    restored = pickle.loads(pickle.dumps(ds))
                    try:
                        self.assertEqual(len(restored._scan_cache.entries),0)
                        self.assertIsNone(restored.index._connection)
                        restored[1]
                        self.assertEqual(len(restored._scan_cache.entries),1)
                    finally:
                        restored.close()
                    self.assertEqual(len(ds._scan_cache.entries),2)
                    # Simulate the first call after a POSIX fork. A stale
                    # process ID must clear even a matching key.
                    ds._scan_cache.pid = -1
                    before = parser.call_count
                    ds[1]
                    self.assertEqual(parser.call_count,before+1)
                    self.assertEqual(len(ds._scan_cache.entries),1)
                    ds.close()
                    self.assertEqual(ds._scan_cache.bytes,0)
                    ds[0]
                    self.assertEqual(len(ds._scan_cache.entries),1)
                # Exercise byte-based eviction independently of the
                # entry count limit, and small-file admission separately.
                ds.close()
                with (patch.object(data,"_TRAIN_SCAN_CACHE_MIN_FILE_BYTES",0),
                      patch.object(data,"_TRAIN_SCAN_CACHE_ENTRIES",64),
                      patch.object(data,"_TRAIN_SCAN_CACHE_BYTES",2*8*13-1)):
                    ds[0]; ds[1]
                    self.assertEqual(ds._scan_cache.bytes,8*13)
                    self.assertEqual([key[0] for key in ds._scan_cache.entries],
                                     [index.lookup(1).scan])
                ds.close()
                ds[0]  # The ordinary small fixture is not admitted.
                self.assertEqual(ds._scan_cache.bytes,0)
                # A sampled tensor payload larger than the byte budget
                # must be served normally without retaining it.
                ds.close()
                with (patch.object(data,"_TRAIN_SCAN_CACHE_MIN_FILE_BYTES",0),
                      patch.object(data,"_TRAIN_SCAN_CACHE_BYTES",8*13-1)):
                    ds[0]
                    self.assertEqual(ds._scan_cache.bytes,0)
                # The evaluator never uses the training cache, even for
                # a large or repeatedly visited scan.
                source = data.fixed_evaluation_source(index,5,42)
                ev = data.EvaluationDataset(index,8,32,10904,source)
                with (patch.object(data,"_TRAIN_SCAN_CACHE_MIN_FILE_BYTES",0),
                      patch.object(data,"_read_xyz_stream",wraps=data._read_xyz_stream) as parser):
                    ev[0]; ev[0]
                    self.assertEqual(parser.call_count,2)
                    self.assertFalse(hasattr(ev, "_scan_cache"))
            finally:
                ds.close()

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
                ds = data.PlateDataset(index, 16, 32, 34901)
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
                    ev = data.EvaluationDataset(index, 16, 32, 34901, source)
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

    def test_training_reference_cache_limits_and_process_lifecycle(self):
        with data.SnapshotIndex(DB) as index:
            ds = data.PlateDataset(index, 8, 32, 34902)
            try:
                self.assertEqual(ds._reference_cache.bytes, 0)
                ds[0]  # Small files keep the normal parsing path.
                self.assertEqual(ds._reference_cache.bytes, 0)
                with (patch.object(data, "_TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES", 0),
                      patch.object(data, "_TRAIN_REFERENCE_CACHE_ENTRIES", 2),
                      patch.object(data, "_read_training_geometry",
                                   wraps=data._read_training_geometry) as reader):
                    for i in (0, 1, 0, 2):
                        ds[i]
                    self.assertEqual(reader.call_count, 3)
                    self.assertEqual(list(ds._reference_cache.entries),
                                     [index.lookup(0).model, index.lookup(2).model])
                    restored = pickle.loads(pickle.dumps(ds))
                    try:
                        self.assertEqual(restored._reference_cache.bytes, 0)
                        self.assertIsNone(restored.index._connection)
                        restored[0]
                        self.assertEqual(len(restored._reference_cache.entries), 1)
                    finally:
                        restored.close()
                    ds._reference_cache.pid = -1
                    before = reader.call_count
                    ds[0]
                    self.assertEqual(reader.call_count, before + 1)
                    self.assertEqual(len(ds._reference_cache.entries), 1)
                    ds.close()
                    self.assertEqual(ds._reference_cache.bytes, 0)
                # One plate is 60 bytes. Two-plate fixture fits by itself,
                # but not alongside the first one under this budget.
                with (patch.object(data, "_TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES", 0),
                      patch.object(data, "_TRAIN_REFERENCE_CACHE_BYTES", 120)):
                    ds[0]; ds[1]
                    self.assertEqual(ds._reference_cache.bytes, 120)
                    self.assertEqual(list(ds._reference_cache.entries), [index.lookup(1).model])
                    ds[0]
                    self.assertEqual(ds._reference_cache.bytes, 60)
                ds.close()
                with (patch.object(data, "_TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES", 0),
                      patch.object(data, "_TRAIN_REFERENCE_CACHE_BYTES", 59),
                      patch.object(data, "_read_training_geometry",
                                   wraps=data._read_training_geometry) as reader):
                    ds[0]; ds[0]
                    self.assertEqual(reader.call_count, 2)
                    self.assertEqual(ds._reference_cache.bytes, 0)
                # Reject a cache insertion if the file changed during the
                # original successful parse; preserve the actual read.
                def changed_signature(info):
                    return object()
                with (patch.object(data, "_TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES", 0),
                      patch.object(data, "_file_signature", side_effect=changed_signature)):
                    self.assertTrue(ds[0]["target_plates"])
                    self.assertEqual(ds._reference_cache.bytes, 0)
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
                ds = data.PlateDataset(index,32,32,10905)
                try:
                    # A warm parent dataset does not ship its cache.
                    first = ds[0]
                    self.assertEqual(len(ds._scan_cache.entries),1)
                    self.assertEqual(len(ds._reference_cache.entries),1)
                    uncached = ds._sample_scan(record)
                    wanted, mask = uncached.points, uncached.mask
                    targets = data.read_geometry_json(record.model).training_tensors()
                    self.assertTrue(torch.equal(first["points"], wanted))
                    self.assertTrue(torch.equal(first["point_mask"], mask))
                    for key, expected in targets.items():
                        self.assertTrue(torch.equal(first["target_plates"][key], expected))
                    opts = load_training_config(ROOT/"configs/smoke.yaml")["loader"]
                    opts = dict(opts,num_workers=1,persistent_workers=False,
                                pin_memory=False,prefetch_factor=1)
                    loader = DataLoader(ds,batch_sampler=[[0],[0],[0]],
                        multiprocessing_context="spawn",
                        **data._loader_options(opts,data.derive_seed(10905,"cache_spawn")))
                    iterator = iter(loader)
                    try:
                        a = next(iterator)[0]
                        self.assertTrue(torch.equal(a["points"],wanted))
                        a["points"].zero_()
                        a["point_mask"].zero_()
                        for value in a["target_plates"].values():
                            value.fill_(123.)
                        for _ in range(2):
                            b = next(iterator)[0]
                            self.assertTrue(torch.equal(b["points"],wanted))
                            self.assertTrue(torch.equal(b["point_mask"],mask))
                            self.assertEqual(b["sample_id"],"sample_001")
                            for key, expected in targets.items():
                                self.assertTrue(torch.equal(b["target_plates"][key], expected))
                                b["target_plates"][key].zero_()
                        with self.assertRaises(StopIteration):
                            next(iterator)
                    finally:
                        iterator._shutdown_workers()
                    parent = ds[0]
                    self.assertTrue(torch.equal(parent["points"], wanted))
                    for key, expected in targets.items():
                        self.assertTrue(torch.equal(parent["target_plates"][key], expected))
                finally:
                    ds.close()

    def test_datasets_consume_compact_geometry_without_changing_targets(self):
        with data.SnapshotIndex(DB) as index:
            source = data.fixed_evaluation_source(index, 5, 42)
            train = data.PlateDataset(index, 16, 32, 123)
            evaluation = data.EvaluationDataset(index, 16, 32, 123, source)
            original_reader = data.read_geometry_json
            original_training = data._read_training_geometry
            seen = []

            def reader(path, **kwargs):
                record = original_reader(path, **kwargs)
                self.assertNotIn("patches", record.document)
                seen.append(("evaluation", path))
                return record

            def training_reader(path, **kwargs):
                seen.append(("training", path))
                return original_training(path, **kwargs)

            for pos, i in enumerate(source["sample_indices"]):
                path = index.lookup(i).model
                full = original_reader(path)
                with (patch.object(data, "read_geometry_json", side_effect=reader),
                      patch.object(data, "_read_training_geometry", side_effect=training_reader)):
                    a, b = train[i], evaluation[pos]
                self.assertEqual(seen[-2:], [("training", path), ("evaluation", path)])
                self.assertEqual(a["sample_id"], b["sample_id"])
                self.assertTrue(torch.equal(a["points"], b["points"]))
                self.assertTrue(torch.equal(a["point_mask"], b["point_mask"]))
                self.assertEqual(b["reference_count"], len(full.parameters["center"]))
                for key, want in full.training_tensors().items():
                    self.assertEqual(a["target_plates"][key].numpy().tobytes(),
                                     want.numpy().tobytes())
                    self.assertEqual(b["reference_plates"][key].tobytes(),
                                     full.parameters[key].tobytes())
            self.assertEqual(len(seen), 2 * len(source["sample_indices"]))


    def test_datasets_accept_complete_cross_block_scientific_number(self):
        # Exercise both production data consumers without a mocked parser.
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td)/"db"
            shutil.copytree(DB.parent, dst)
            with data.SnapshotIndex(dst/DB.name) as index:
                record = index.lookup(0)
                doc = json.loads(record.model.read_text(encoding="utf-8"))
                doc["patches"][0]["center"][0] = "__ec314_number__"
                prefix = "125" + "0"*309 + ".0"
                record.model.write_text(_geometry_with_split_number(doc, prefix, "e-312"),
                                        encoding="utf-8")
                full = data.read_geometry_json(record.model)
                source = data.fixed_evaluation_source(index, 5, 42)
                train = data.PlateDataset(index, 16, 32, 123)
                evaluation = data.EvaluationDataset(index, 16, 32, 123, source)
                try:
                    a = train[0]
                    b = evaluation[source["sample_indices"].index(0)]
                    self.assertNotIn("termination", b)
                    self.assertEqual(a["sample_id"], b["sample_id"])
                    self.assertTrue(torch.equal(a["points"], b["points"]))
                    self.assertTrue(torch.equal(a["point_mask"], b["point_mask"]))
                    for key, want in full.training_tensors().items():
                        self.assertTrue(torch.equal(a["target_plates"][key], want))
                        self.assertEqual(b["reference_plates"][key].tobytes(),
                                         full.parameters[key].tobytes())
                    self.assertEqual(b["reference_plates"]["center"][0, 0], 0.125)
                finally:
                    train.close()
                    evaluation.close()

    def test_five_fixture_samples_and_loader(self):
        c = load_training_config(ROOT/"configs/smoke.yaml")
        stage=resolve_stages(c)[0]
        with data.SnapshotIndex(DB) as index:
            dataset = data.PlateDataset(index,64,32,inference_config(c)["sampling_seed"])
            for i, (count, n) in enumerate([(8,1),(8,2),(1,1),(64,1),(3,2)]):
                x=dataset[i]
                self.assertEqual(x["points"].shape,(64,3))
                self.assertEqual(int(x["point_mask"].sum()),count)
                self.assertEqual(x["target_plates"]["rotation"].shape,(n,3,3))
                self.assertEqual(x["target_plates"]["center"].dtype,torch.float32)
                self.assertTrue(torch.equal(x["points"][~x["point_mask"]],torch.zeros_like(x["points"][~x["point_mask"]])))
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

    def test_training_repeated_draws_and_fixed_eval_are_independent(self):
        cfg = load_training_config(ROOT / "configs/smoke.yaml")
        cfg["train"].update(batch_size=3, accum_steps=2, seed=42)
        cfg["loader"]["num_workers"] = 0
        with data.SnapshotIndex(DB) as index:
            dataset = data.PlateDataset(index, 64, 32, 123)
            expected = list(data.RandomBatchSampler(5, 3, 2, 3, 42, 1))
            before = torch.get_rng_state().clone()
            loader = data.make_train_loader(dataset, cfg, 3, 1)
            iterator = iter(loader)
            actual = []
            # Establish the fixed identities once, then read through a separate
            # evaluation reader while the training iterator is live.
            source = data.fixed_evaluation_source(index, 5, 42)
            for n, batch in enumerate(iterator):
                self.assertIsInstance(batch, list)
                actual.append([x["sample_index"] for x in batch])
                for x in batch:
                    i = x["sample_index"]
                    self.assertEqual(x["sample_id"], f"sample_{i + 1:03d}")
                    self.assertEqual(int(x["point_mask"].sum()), (8, 8, 1, 64, 3)[i])
                    self.assertEqual(len(x["target_plates"]["center"]), (1, 2, 1, 1, 2)[i])
                if n == 0:
                    with index.new_reader() as reader:
                        evaluation = data.EvaluationDataset(reader, 64, 32, 123, source)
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
            dataset = data.PlateDataset(index, 16, 32, 123)
            with patch.object(dataset, "_training_scan", side_effect=MemoryError("allocation")):
                with self.assertRaises(MemoryError) as failure:
                    dataset[2]
            self.assertIn("sample_index=2, sample_id='sample_003'", failure.exception.__notes__)
            # No replacement draw or silent skipped sample.
            with patch.object(dataset, "_training_scan", side_effect=data.DataError("bad scan")):
                with self.assertRaisesRegex(data.DataError, "sample_id='sample_003'.*bad scan"):
                    dataset[2]
            dataset.close()

    def test_spawn_worker(self):
        c=load_training_config(ROOT/"configs/smoke.yaml")
        with data.SnapshotIndex(DB) as index:
            dataset=data.PlateDataset(index,16,32,10)
            index.lookup(0)  # a live connection must not be pickled
            opts=dict(c["loader"],num_workers=1,persistent_workers=False)
            sampler=data.RandomBatchSampler(5,2,1,2,7,0)
            expected=list(data.RandomBatchSampler(5,2,1,2,7,0))
            loader=DataLoader(dataset,batch_sampler=sampler,multiprocessing_context="spawn",
                              **data._loader_options(opts,data.derive_seed(7,"train_loader/stage/0")))
            actual=[[r["sample_index"] for r in batch] for batch in loader]
            self.assertEqual(actual,expected)


class TestSampling(unittest.TestCase):
    def test_seed_and_sampler_exact(self):
        seed=42; tag="train_draw/stage/0"
        digest=hashlib.sha256(b"42:train_draw/stage/0").digest()
        expected=int.from_bytes(digest[:8],"little")&((1<<63)-1)
        self.assertEqual(data.derive_seed(seed,tag),expected)
        g=torch.Generator().manual_seed(expected)
        sampler=data.RandomBatchSampler(5,3,2,4,seed,0)
        state=torch.get_rng_state().clone()
        self.assertEqual(len(sampler),8)
        self.assertEqual(list(sampler),[torch.randint(0,5,(3,),generator=g).tolist() for _ in range(8)])
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertEqual(list(data.RandomBatchSampler(1,3,1,2,seed,0)),[[0,0,0],[0,0,0]])

    def test_grid_representative_and_random_fill(self):
        x=torch.tensor([[-.875,0.,0.],[-.625,0.,0.],[-.75,0.,0.],
                        [0.,0.,0.],[.25,0.,0.],[.25,0.,0.],[.75,0.,0.],[1.,0.,0.]])
        for cap in (1,3,4,6,8,10):
            with self.subTest(capacity=cap):
                r=data.spatial_sample(x,cap,4,123)
                expected=self.reference(x.numpy(),cap,4,123)
                self.assertEqual(r.indices[r.mask].tolist(),expected)
                torch.testing.assert_close(r.points[r.mask],x[expected])
                self.assertTrue((r.indices[~r.mask]==0).all())
                self.assertTrue((r.points[~r.mask]==0).all())

    def test_reorder_and_rng_isolation(self):
        x=torch.tensor([[0.,0.,0.],[.25,0,0],[-.75,0,0],[.75,0,0],[.25,0,0],[1.,0,0]])
        state=torch.get_rng_state().clone()
        a=data.spatial_sample(x,4,4,9)
        b=data.spatial_sample(x.flip(0),4,4,9)
        torch.testing.assert_close(a.points,b.points,rtol=0,atol=0)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

    def test_random_fill_exact_complement(self):
        # Consecutive excluded positions produce equal boundaries; leading
        # and trailing exclusions must not shift the wrong ordinal. The
        # generator state and drawn order must match the old population.
        cases = [(1, []), (9, [0]), (9, [8]), (12, [0, 1, 4, 5, 6, 11]),
                 (12, list(range(11))), (12, list(range(1, 12))),
                 (33, list(range(0, 33, 2))), (65539, [0, 1, 100, 65538])]
        global_state = torch.get_rng_state().clone()
        for n, excluded in cases:
            representatives = torch.tensor(excluded, dtype=torch.long)
            excluded_set = set(excluded)
            remaining = torch.tensor([i for i in range(n) if i not in excluded_set],
                                     dtype=torch.long)
            for count in sorted({1, len(remaining) // 2, len(remaining)} - {0}):
                for seed in (0, 27301, (1 << 63) - 1):
                    with self.subTest(n=n, excluded=len(excluded), count=count, seed=seed):
                        old_g = torch.Generator().manual_seed(seed)
                        new_g = torch.Generator().manual_seed(seed)
                        expected = remaining[torch.randperm(len(remaining), generator=old_g)[:count]]
                        actual = data._random_fill(
                            n, representatives, count, new_g)
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(torch.equal(new_g.get_state(), old_g.get_state()))
                        # A small result must not keep the full randperm alive.
                        self.assertEqual(actual.untyped_storage().nbytes(),
                                         actual.numel() * actual.element_size())
        self.assertTrue(torch.equal(torch.get_rng_state(), global_state))

    @staticmethod
    def reference(x, capacity, res, seed, device="cpu"):
        # Independent small Python grouping and native FP32 distance.
        keys = [tuple(np.floor(a * np.float32(res / 2))) for a in x]
        order = sorted(range(len(x)), key=lambda i: (keys[i], tuple(x[i]), i))
        if len(order) <= capacity:
            return order
        groups = {}
        for i in order:
            groups.setdefault(keys[i], []).append(i)
        reps = []
        for key, group in groups.items():
            center = ((np.asarray(key, dtype=np.float32) + np.float32(.5))
                      * np.float32(2) / np.float32(res))
            reps.append(min(group, key=lambda i: np.sum((x[i] - center)**2,
                                                        dtype=np.float32)))
        g = torch.Generator(device=device).manual_seed(seed)
        if len(reps) > capacity:
            chosen = [reps[j] for j in torch.randperm(
                len(reps), generator=g, device=device)[:capacity].tolist()]
        elif len(reps) < capacity:
            excluded = set(reps)
            rest = [i for i in order if i not in excluded]
            chosen = reps + [rest[j] for j in torch.randperm(
                len(rest), generator=g, device=device)[:capacity-len(reps)].tolist()]
        else:
            chosen = reps
        chosen = set(chosen)
        return [i for i in order if i in chosen]

    def test_numeric_grid_and_stable_order(self):
        # Negative cells use floor, not truncation. Boundaries, signed zero,
        # equal XYZ records, and all three grid axes participate in order.
        below = torch.nextafter(torch.tensor(-.5), torch.tensor(-float("inf")))
        x = torch.tensor([[.5, -.25, .25], [-.5, .25, .25],
                          [below, .25, .25], [-.5, -.25, .25],
                          [0., .5, -.5], [-0., .5, -.5],
                          [0., .25, -.5], [0., .25, .5],
                          [.25, .25, .25], [.25, .25, .25]])
        expected_grid = torch.floor(x * 4 / 2)
        expected_order = sorted(range(len(x)), key=lambda i: (
            tuple(expected_grid[i].tolist()), tuple(x[i].tolist()), i))
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                a = x.to(device)
                k = data._sampling_grid(a, 4)
                torch.testing.assert_close(k.cpu(), expected_grid)
                self.assertEqual(data._stable_point_order(a, k).cpu().tolist(),
                                 expected_order)
                self.assertEqual(data._stable_xyz_order(a).cpu().tolist(),
                                 sorted(range(len(x)), key=lambda i: (tuple(x[i].tolist()), i)))
                result = data.spatial_sample(a, len(x) + 2, 4, 123)
                self.assertEqual(result.indices[result.mask].cpu().tolist(), expected_order)
                torch.testing.assert_close(result.points[result.mask].cpu(), x[expected_order])
                self.assertEqual(result.indices[~result.mask].cpu().tolist(), [0, 0])
                self.assertTrue((result.points[~result.mask] == 0).all())

    def test_nearest_and_tied_representatives(self):
        # One true tie, one unambiguous nearest point, and independent
        # duplicates. Selection cannot use input arrival order as a tie.
        x = torch.tensor([[.375, .25, .25], [.125, .25, .25],
                          [.125, .25, .25], [-.375, -.25, -.25],
                          [-.25, -.25, -.25], [-.125, -.25, -.25],
                          [.625, .25, .25], [.875, .25, .25]])
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for perm in (torch.arange(len(x)), torch.arange(len(x)-1, -1, -1)):
                with self.subTest(device=device, reversed=bool(perm[0])):
                    a = x[perm].to(device)
                    out = data.spatial_sample(a, 3, 4, 57)
                    expected = torch.tensor([[-.25, -.25, -.25],
                                             [.125, .25, .25],
                                             [.625, .25, .25]])
                    torch.testing.assert_close(out.points.cpu(), expected, rtol=0, atol=0)
                    # First identical record in the source wins.
                    expected_ids = [(a == row.to(device)).all(-1).nonzero()[0,0].item()
                                    for row in expected]
                    self.assertEqual(out.indices.cpu().tolist(), expected_ids)
                    torch.testing.assert_close(out.points, a[out.indices])

    def test_non_power_of_two_resolution(self):
        x = torch.tensor([[-.91, -.4, .02], [-.88, -.42, .04],
                          [-.71, -.46, .1], [-.1, .16, .04],
                          [.03, .13, .24], [.14, .19, .12],
                          [.28, .59, -.33], [.32, .58, -.37],
                          [.91, -.31, .49]])
        for res in (3, 7, 31):
            for cap in (2, 4, 8, 11):
                with self.subTest(res=res, capacity=cap):
                    expected = self.reference(x.numpy(), cap, res, 18)
                    out = data.spatial_sample(x, cap, res, 18)
                    self.assertEqual(out.indices[out.mask].tolist(), expected)

    def test_mask_and_wide_finite_coordinates(self):
        limit = torch.finfo(torch.float32).max
        # Neither signed-int64 grid range nor intermediate FP32 overflow
        # is a reason to reject a finite source record.
        x = torch.tensor([[float("nan"), 0., 0.], [limit, 0., 0.],
                          [-limit, 0., 0.], [1e20, 0., 0.],
                          [.25, 0., 0.], [.25, 0., 0.]])
        m = torch.tensor([False, True, True, True, True, True])
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                a, mask = x.to(device), m.to(device)
                out = data.spatial_sample(a, 7, 32, 3, mask)
                self.assertEqual(out.indices.cpu().tolist(), [2, 4, 5, 3, 1, 0, 0])
                torch.testing.assert_close(out.points[out.mask], a[out.indices[out.mask]])
                self.assertTrue((out.points[~out.mask] == 0).all())
                # Force representative work with duplicate wide keys.
                d = torch.cat((a[1:3], a[1:3], a[4:5]))
                selected = data.spatial_sample(d, 3, 32, 4)
                self.assertEqual(selected.indices.cpu().tolist(), [1, 4, 0])
                self.assertTrue(selected.mask.all())
                empty = data.spatial_sample(a, 4, 32, 3, torch.zeros_like(mask))
                self.assertFalse(empty.mask.any())
                self.assertTrue((empty.indices == 0).all())
                with self.assertRaisesRegex(data.DataError, "non-finite sampling"):
                    data.spatial_sample(a, 7, 32, 3)
                b = data.sample_batched(a.unsqueeze(0), mask.unsqueeze(0), 7, 32, 3)
                torch.testing.assert_close(b.points[0], out.points)
                torch.testing.assert_close(b.indices[0], out.indices)

    def test_large_scan_selected_complete_grid_runs(self):
        # 294,912 actual records, 32,768 cells, 8,192 selected cells.
        # Each exact cell center is independently known, regardless of
        # how the remaining eight records or source order are arranged.
        grid = torch.cartesian_prod(torch.arange(-16, 16), torch.arange(-16, 16),
                                    torch.arange(-16, 16))
        centers = (grid.float() + .5) / 16
        offsets = torch.tensor([[0,0,0], [1,0,0], [-1,0,0],
                                [0,1,0], [0,-1,0], [0,0,1],
                                [0,0,-1], [1,1,0], [-1,-1,0]]) / 128
        cloud = (centers[:, None] + offsets).reshape(-1, 3)
        perm = torch.randperm(len(cloud), generator=torch.Generator().manual_seed(9501))
        inverse = torch.argsort(perm)
        cloud = cloud[perm]
        capacity, seed = 8192, 9502
        selected = torch.randperm(len(grid), generator=torch.Generator().manual_seed(seed))
        selected = selected[:capacity].sort().values
        result = data.spatial_sample(cloud, capacity, 32, seed)
        self.assertTrue(result.mask.all())
        self.assertTrue(torch.equal(result.indices, inverse[9*selected]))
        torch.testing.assert_close(result.points, centers[selected], rtol=0, atol=0)

    def test_sparse_selection_with_irregular_long_runs(self):
        # Real large scan: three long runs span several boundary blocks,
        # surrounded by singleton and short runs. Exact centers are known
        # independently of the sorted-run boundary algorithm.
        cells = 1024
        counts = 1 + torch.arange(cells) % 5
        counts[0] = 140003
        counts[511] = 72011
        counts[-1] = 70009
        ends = counts.cumsum(0)
        owners = torch.repeat_interleave(torch.arange(cells), counts)
        centers = torch.stack(((torch.arange(cells).float() - 512 + .5) / 16,
                               torch.full((cells,), .5 / 16),
                               torch.full((cells,), .5 / 16)), dim=1)
        cloud = centers[owners].clone()
        cloud[:, 0] -= 1 / 128
        cloud[ends - 1] = centers
        cloud = cloud.flip(0)
        capacity = 640
        self.assertGreater(len(cloud), data._CPU_REPRESENTATIVE_MIN_POINTS)
        for seed in (17, 387):
            with self.subTest(seed=seed):
                selected = torch.randperm(cells, generator=torch.Generator().manual_seed(seed))
                selected = selected[:capacity].sort().values
                expected = len(cloud) - ends[selected]
                result = data.spatial_sample(cloud, capacity, 32, seed)
                self.assertTrue(result.mask.all())
                self.assertTrue(torch.equal(result.indices, expected))
                torch.testing.assert_close(result.points, centers[selected], rtol=0, atol=0)

    def test_large_dense_runs_keep_cross_block_first_tie(self):
        # More than two real representative blocks per occupied cell.
        # Earlier far candidates, repeated exact ties, and a later block
        # containing a different equally near XYZ all remain real records.
        count = 2 * data._CPU_REPRESENTATIVE_BLOCK_POINTS + 13
        left = torch.tensor([-.375, -.25, -.25]).repeat(count, 1)
        left[:3] = torch.tensor([[-.49,-.49,-.49],
                                 [-.125,-.25,-.25], [-.375,-.25,-.25]])
        right = torch.tensor([.01, .01, .01]).repeat(count, 1)
        right[-3:] = torch.tensor([[.125,.25,.25],
                                   [.375,.25,.25], [.125,.25,.25]])
        x = torch.cat((right, left, torch.tensor([[.75,.25,.25]])))
        expected = torch.tensor([count+2, count-3, 2*count])
        seed = 17
        equal = data.spatial_sample(x, 3, 4, seed)
        self.assertTrue(torch.equal(equal.indices, expected))
        # Same sorted grid ordinals are drawn when representatives exceed
        # capacity. The result is still in stable physical order.
        g = torch.Generator().manual_seed(seed)
        selected = torch.randperm(3, generator=g)[:2].sort().values
        over = data.spatial_sample(x, 2, 4, seed)
        self.assertTrue(torch.equal(over.indices, expected[selected]))
        # Independent stable complement ordinals for one extra record.
        order = np.lexsort((x.numpy()[:,2], x.numpy()[:,1], x.numpy()[:,0]))
        remainder = order[~np.isin(order, expected.numpy())]
        extra = remainder[torch.randperm(len(remainder),
                            generator=torch.Generator().manual_seed(seed))[0].item()]
        chosen = set(expected.tolist() + [int(extra)])
        fill = data.spatial_sample(x, 4, 4, seed)
        self.assertEqual(fill.indices.tolist(), [int(i) for i in order if i in chosen])
        torch.testing.assert_close(fill.points, x[fill.indices])

    def test_grid_widening_after_cpu_block_boundary(self):
        x = torch.tensor([[-.125, .25, 0.], [0., 0., 0.],
                          [1e20, .25, 0.], [torch.finfo(torch.float32).max, 0., 0.]])
        with patch.object(data, "_CPU_GRID_BUILD_MIN_POINTS", 1), \
             patch.object(data, "_CPU_GRID_BUILD_BLOCK_POINTS", 2):
            grid = data._sampling_grid(x, 32)
            expected = data.spatial_sample(x, 5, 32, 1)
        self.assertEqual(grid.dtype, torch.float64)
        torch.testing.assert_close(grid[:3], torch.floor(x[:3] * 16).double())
        self.assertTrue(torch.isfinite(grid).all())
        torch.testing.assert_close(expected.points[:4], x)
        # Real nonfinite coordinates are rejected even in a late block.
        x[-1, 1] = float("inf")
        with patch.object(data, "_CPU_GRID_BUILD_MIN_POINTS", 1), \
             patch.object(data, "_CPU_GRID_BUILD_BLOCK_POINTS", 2):
            with self.assertRaisesRegex(data.DataError, "non-finite sampling"):
                data.spatial_sample(x, 5, 32, 1)

    def test_batched_capacity_seed_and_padding(self):
        # Rows use the same position seed, not a sample ID or batch position.
        # The second row has fewer valid points and the third is empty.
        x = torch.tensor([[-.25, -.25, -.25], [.125, .25, .25],
                          [.375, .25, .25], [.75, .25, .25],
                          [.625, .25, .25], [1.25, .25, .25]])
        batch = torch.stack((x, x.flip(0), torch.full_like(x, float("nan")), x, x.flip(0)))
        mask = torch.tensor([[True]*6, [False, True, False, False, True, False],
                             [False]*6, [True]*6, [True]*6])
        seed = data.derive_seed(data.derive_seed(42, "space_sampling"), "stem")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            a, m = batch.to(device), mask.to(device)
            cpu_rng = torch.get_rng_state().clone()
            device_rng = torch.cuda.get_rng_state(a.device).clone() if device == "cuda" else None
            for capacity in (1, 3, 4, 5, 6, 9):
                with self.subTest(device=device, capacity=capacity):
                    out = data.sample_batched(a, m, capacity, 4, seed)
                    repeat = data.sample_batched(a, m, capacity, 4, seed)
                    self.assertEqual(out.points.shape, (5, capacity, 3))
                    self.assertEqual(out.points.dtype, torch.float32)
                    self.assertEqual(out.indices.dtype, torch.long)
                    self.assertEqual(out.mask.dtype, torch.bool)
                    for actual, expected in zip(out, repeat):
                        self.assertTrue(torch.equal(actual, expected))
                    for i in range(len(a)):
                        single = data.spatial_sample(a[i], capacity, 4, seed, m[i])
                        valid = out.mask[i]
                        self.assertEqual(int(valid.sum()), min(capacity, int(m[i].sum())))
                        for actual, expected in zip(out, single):
                            self.assertTrue(torch.equal(actual[i], expected))
                        ids = m[i].nonzero(as_tuple=True)[0]
                        expected_local = self.reference(a[i, ids].cpu().numpy(), capacity,
                                                        4, seed, device=device)
                        self.assertEqual(out.indices[i, valid].cpu().tolist(),
                                         ids[expected_local].cpu().tolist())
                        self.assertTrue(m[i, out.indices[i, valid]].all())
                        torch.testing.assert_close(out.points[i, valid], a[i, out.indices[i, valid]])
                        self.assertEqual(out.indices[i, valid].unique().numel(), int(valid.sum()))
                        self.assertTrue((out.points[i, ~valid] == 0).all())
                        self.assertTrue((out.indices[i, ~valid] == 0).all())
                    self.assertTrue(torch.equal(out.points[0], out.points[3]))
                    self.assertTrue(torch.equal(out.indices[0], out.indices[3]))
                    self.assertTrue(torch.equal(out.points[0], out.points[4]))
                    self.assertTrue(torch.equal(out.indices[0, out.mask[0]],
                                                len(x)-1-out.indices[4, out.mask[4]]))
            empty = data.sample_batched(a[:, :0], m[:, :0], 3, 4, seed)
            self.assertFalse(empty.mask.any())
            self.assertTrue((empty.points == 0).all())
            self.assertTrue((empty.indices == 0).all())
            self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
            if device_rng is not None:
                self.assertTrue(torch.equal(torch.cuda.get_rng_state(a.device), device_rng))

    def test_large_singleton_and_dense_capacity_paths(self):
        # Actual large CPU scan, with a known stable permutation and
        # distinct cells. Exercise sparse and dense output without a
        # fabricated small threshold or alternative grid backend.
        n = data._CPU_REPRESENTATIVE_MIN_POINTS + 19
        cell = torch.arange(n, dtype=torch.float32)
        xyz = torch.stack((cell + .25, torch.full_like(cell, .25),
                           torch.full_like(cell, .25)), dim=1)
        cloud = xyz.flip(0)
        for capacity in (8192, n // 2, n, n + 3):
            with self.subTest(capacity=capacity):
                seed = 9503
                result = data.spatial_sample(cloud, capacity, 2, seed)
                count = min(n, capacity)
                chosen = (torch.randperm(n, generator=torch.Generator().manual_seed(seed))
                          [:capacity].sort().values if capacity < n else torch.arange(n))
                self.assertTrue(torch.equal(result.indices[:count], n - 1 - chosen))
                torch.testing.assert_close(result.points[:count], xyz[chosen], rtol=0, atol=0)
                self.assertEqual(int(result.mask.sum()), count)
                self.assertTrue((result.points[count:] == 0).all())
                self.assertTrue((result.indices[count:] == 0).all())

    def test_dense_output_with_non_singleton_runs(self):
        # A large CPU scan with two records per cell exercises the
        # dense retained-offset branch, plus exact complement fill.
        cells = data._CPU_REPRESENTATIVE_MIN_POINTS // 2 + 17
        x = torch.arange(cells, dtype=torch.float32)
        centers = torch.stack((x + .5, torch.full_like(x, .5),
                               torch.full_like(x, .5)), dim=1)
        cloud = torch.stack((centers, centers - torch.tensor([.25,0,0])), dim=1).reshape(-1,3).flip(0)
        # The lower XYZ record comes before the exact center in each cell,
        # regardless of the reversed source order.
        i = torch.arange(cells)
        order = torch.stack((len(cloud)-2-2*i, len(cloud)-1-2*i), dim=1).flatten()
        for capacity in (cells - 7, cells, cells + 37):
            with self.subTest(capacity=capacity):
                seed = 9504
                g = torch.Generator().manual_seed(seed)
                if capacity < cells:
                    selected = torch.randperm(cells, generator=g)[:capacity].sort().values
                    positions = 2 * selected + 1
                else:
                    positions = 2 * i + 1
                    if capacity > cells:
                        extra = torch.randperm(cells, generator=g)[:capacity-cells]
                        positions = torch.cat((positions, 2*extra)).sort().values
                expected = order[positions]
                result = data.spatial_sample(cloud, capacity, 2, seed)
                self.assertTrue(result.mask.all())
                self.assertTrue(torch.equal(result.indices, expected))
                torch.testing.assert_close(result.points, cloud[expected], rtol=0, atol=0)

    def test_shared_sampling_adapters_and_source_indices(self):
        from rgformer.generation import sample_inference_input
        # Normal non-binary coordinates, a true tie, duplicate identity,
        # invalid padding, and actual read-only dataset adapters.
        x = torch.tensor([[.375,.25,.25], [.125,.25,.25], [.125,.25,.25],
                          [-.25,-.25,-.25], [.75,.25,.25], [.92,.51,.13]])
        seed = 43
        input_seed = data.derive_seed(seed, "input")
        expected = self.reference(x.numpy(), 4, 4, input_seed)
        cfg = {"data": {"num_points": 4, "sampling": {"grid_resolution": 4}},
               "sampling_seed": seed}
        state = torch.get_rng_state().clone()
        direct = sample_inference_input(x, cfg)
        self.assertEqual(direct.indices.tolist(), expected)
        pad = torch.full((1, 3), float("nan"))
        batch = torch.stack((torch.cat((x, pad)), torch.cat((x.flip(0), pad))))
        mask = torch.ones(batch.shape[:2], dtype=torch.bool)
        mask[:, -1] = False
        with torch.autocast("cpu", dtype=torch.bfloat16):
            b = data.sample_batched(batch, mask, 4, 4, input_seed)
        for i in range(2):
            torch.testing.assert_close(b.points[i], direct.points, rtol=0, atol=0)
            torch.testing.assert_close(b.points[i], batch[i,b.indices[i]], rtol=0, atol=0)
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
                train = data.PlateDataset(index, 4, 4, seed)[0]
                source = data.fixed_evaluation_source(index, 1, seed)
                evaluate = data.EvaluationDataset(index, 4, 4, seed, source)[0]
                for sample in (train, evaluate):
                    torch.testing.assert_close(sample["points"], direct.points, rtol=0, atol=0)
                    torch.testing.assert_close(sample["point_mask"], direct.mask)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
