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
                  b"1\v2 3", "1\u00a02 3", b"inf 0 0", b"1,0 2 3"):
            with self.subTest(content=v), self.assertRaises(data.DataError):
                data.read_xyz(self.write(v))

    def test_streamed_xyz_exact_fp32_order_and_late_error(self):
        # Cover signed zero, underflow, subnormal/normal rounding, scientific
        # notation, duplicate rows and a final line without newline. Compare
        # bits, not just approximate numeric equality.
        lines = [b"-0 1e-46 -1e-46", b"1.401298464324817e-45 0.123456789 3.4028234663852886e38",
                 b"-1.25e-1 +2.0 .5", b"0 0 0"] * 4097
        raw = b"\r\n".join(lines)
        expected = np.asarray([[float(x) for x in line.split()] for line in lines],
                              dtype=np.float32)
        actual = data.read_xyz(self.write(raw))
        self.assertTrue(actual.is_contiguous())
        np.testing.assert_array_equal(actual.numpy().view(np.uint32), expected.view(np.uint32))
        # Fail on the actual offending line even after a large valid prefix;
        # the streaming parser must not silently return a partial tensor.
        with self.assertRaisesRegex(data.DataError, rf":{len(lines)+1}: expected exactly three"):
            data.read_xyz(self.write(raw + b"\n1 2 invalid"))

    def test_xyz_scalar_range_and_decimal_conversion(self):
        # The optimized row loop must preserve the old float64 -> FP32
        # conversion, even near a midpoint and at subnormal/maximum values.
        fields = [
            b"0", b"-0", b"+0.0", b"-1e-10000", b"1e-10000",
            b"1.401298464324817e-45", b"-1.401298464324817e-45",
            b"1.1754943508222875e-38", b"1.000000059604644775390625",
            b"1.000000059604644775390626", b"0.9999999701976776123046875",
            b"3.4028234663852886e38", b"-3.4028234663852886e38",
            b"+001.20E-3", b"1.", b"-.5",
            b"0e+9999999999999999999999999",
        ]
        rng = random.Random(10703)
        for _ in range(4096):
            significand = rng.uniform(-9.999,9.999)
            exponent = rng.randint(-330,37)
            fields.append(f"{significand:.17g}e{exponent:+d}".encode("ascii"))
        rows = [fields[i % len(fields)] + b"\t " +
                fields[(i+3) % len(fields)] + b" " +
                fields[(i+7) % len(fields)]
                for i in range(len(fields))]
        raw = b"\r\n".join(rows)
        expected = np.asarray([[float(v) for v in row.split()] for row in rows],
                              dtype=np.float32)
        actual = data.read_xyz(self.write(raw))
        self.assertEqual(actual.shape,(len(rows),3))
        self.assertEqual(actual.dtype,torch.float32)
        self.assertTrue(actual.is_contiguous())
        np.testing.assert_array_equal(actual.numpy().view(np.uint32),
                                      expected.view(np.uint32))
        # Reject before FP32 casting, including a finite float64 just above
        # max32 that would otherwise round back to the finite FP32 maximum.
        above = np.nextafter(float(np.finfo(np.float32).max),np.inf)
        invalid = [repr(float(above)).encode("ascii"), repr(float(-above)).encode("ascii"),
                   b"1e9999", b"-1e9999", b"3.5e38", b"-3.5e38"]
        for token in invalid:
            for axis in range(3):
                row = [b"0",b"0",b"0"]
                row[axis] = token
                with self.subTest(token=token, axis=axis):
                    with self.assertRaisesRegex(data.DataError,
                            rf":{len(rows)+1}: number outside finite FP32 range"):
                        data.read_xyz(self.write(raw + b"\n" + b" ".join(row)))
        for suffix in (b"0 0 0\r", b"0 0 0 0", b"0 nan 0", b"0 inf 0", b"0 0 0\x00"):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(data.DataError,
                    rf":{len(rows)+1}: expected exactly three ASCII decimal fields"):
                data.read_xyz(self.write(raw + b"\n" + suffix))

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

    def test_training_geometry_block_promotion_preserves_stored_bits(self):
        base = json.loads((DB.parent/"references/sample_001.json").read_text())
        template = base.pop("patches")[0]
        tiny = float(np.nextafter(np.float32(0), np.float32(1)))
        maximum = float(np.finfo(np.float32).max)
        midpoint = 1.0 + 2.0**-24
        values = [-0.0, -5e-324, tiny, -tiny, maximum, -maximum,
                  midpoint, float(np.nextafter(midpoint, np.inf)),
                  float(np.nextafter(midpoint, -np.inf)), .123456789012345]
        limit = data._GEOMETRY_JSON_PATCH_BLOCK
        for count in (1, limit-1, limit, limit+1, 2*limit, 2*limit+3):
            with self.subTest(count=count):
                # Put metadata after patches to exercise the complete outer
                # document, with varying records at every staging boundary.
                doc = {"patches": [
                    dict(template, patch_id=i-3,
                         center=[values[i % len(values)], -0.0, i/7],
                         rotation=[[0., -1., -0.0], [1., 0., 0.], [0., 0., 1.]],
                         length=maximum if i % 2 else 2.0,
                         width=tiny if i % 3 == 0 else .8,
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

    def test_geometry_patch_ids_disjoint_runs_and_bounded_fallback(self):
        # Widely separated, ascending and descending runs must be stored as
        # endpoints, not one Python integer per plate. Arbitrary-size signed
        # IDs are never truncated, and isolated IDs do not consume run slots.
        big = 1 << 160
        ids = data._GeometryPatchIds()
        sequences = [range(1000), range(big, big+6000),
                     range(-big, -big-6000, -1), range(10001, 16001)]
        for sequence in sequences:
            for value in sequence:
                self.assertTrue(ids.add(value))
            for value in (sequence[0], sequence[len(sequence)//2], sequence[-1]):
                self.assertFalse(ids.add(value))
        self.assertEqual((ids._low, ids._high), (0, 999))
        self.assertEqual(set(ids._ranges), {(big, big+5999),
                                            (-big-5999, -big), (10001, 16000)})
        self.assertIsNone(ids._sparse)
        # Fill the bounded run bank; a third distant run must stay exact in
        # the sparse fallback. Later bridges consume both representations
        # and free the run slot and the now empty sparse table.
        with patch.object(data, "_GEOMETRY_ID_EXTRA_RANGES", 2):
            ids = data._GeometryPatchIds()
            seen = set()
            def add(value):
                self.assertEqual(ids.add(value), value not in seen)
                seen.add(value)
                if ids._ranges is not None:
                    self.assertLessEqual(len(ids._ranges), 2)
            for value in (0, 1, 5, 6, 10, 11, 15, 16, 17, 18,
                          5, 11, 17, 4, 3, 2, 9, 8, 7, 14, 13, 12):
                add(value)
            self.assertEqual((ids._low, ids._high), (0, 18))
            self.assertIsNone(ids._ranges)
            self.assertIsNone(ids._sparse)
            for value in range(19):
                add(value)

        # Differential check against a plain set for interleaved gaps,
        # duplicate insertions, huge signed IDs and persistent fallback.
        rng = random.Random(318)
        for budget in (0, 1, 3, data._GEOMETRY_ID_EXTRA_RANGES):
            with self.subTest(budget=budget), patch.object(data, "_GEOMETRY_ID_EXTRA_RANGES", budget):
                values = [base + j for base in (-big, -2000, 0, 2000, big)
                          for j in range(300)]
                rng.shuffle(values)
                sequence = values + rng.choices(values, k=1200)
                ids, seen = data._GeometryPatchIds(), set()
                for value in sequence:
                    self.assertEqual(ids.add(value), value not in seen)
                    seen.add(value)
                intervals = [(ids._low, ids._high), *(ids._ranges or ())]
                stored = set(ids._sparse or ())
                for lo, hi in intervals:
                    self.assertTrue(stored.isdisjoint(range(lo, hi+1)))
                    stored.update(range(lo, hi+1))
                self.assertEqual(stored, seen)
                self.assertLessEqual(len(ids._ranges or ()), budget)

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
                    self.assertEqual(sum("FROM metadata" in q for q in traces), 2)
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
                    # Reuse the existing handle for subsequent primary-key
                    # queries: no per-draw metadata scan or reconnection.
                    self.assertEqual(sum("FROM metadata" in q for q in traces), 2)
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
                    self.assertEqual(ev._scan_cache.bytes,0)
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
                        self.assertEqual(ev._reference_cache.bytes, 0)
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
                record.scan.write_bytes(b"0.125 0.25 0.5\n"*80000)
                self.assertGreater(record.scan.stat().st_size,
                                   data._TRAIN_SCAN_CACHE_MIN_FILE_BYTES)
                doc = json.loads(record.model.read_text(encoding="utf-8"))
                template = doc["patches"][0]
                doc["patches"] = [dict(template, patch_id=i, center=[i / 1024, 0., 0.])
                                  for i in range(1024)]
                record.model.write_text(json.dumps(doc), encoding="utf-8")
                self.assertGreater(record.model.stat().st_size,
                                   data._TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES)
                ds = data.PlateDataset(index,32,32,10905)
                try:
                    # A warm parent dataset does not ship its cache.
                    first = ds[0]
                    self.assertEqual(len(ds._scan_cache.entries),1)
                    self.assertEqual(len(ds._reference_cache.entries),1)
                    wanted = first["points"].clone()
                    mask = first["point_mask"].clone()
                    targets = {k: v.clone() for k, v in first["target_plates"].items()}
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

    @staticmethod
    def reference(x, capacity, res, seed):
        # Independent small Python grouping, using exact binary-fraction fixtures.
        keys=[tuple(np.floor(a*res/2).astype(np.int64)) for a in x]
        order=sorted(range(len(x)),key=lambda i:(keys[i],tuple(x[i]),i))
        if len(order)<=capacity: return order
        groups={}
        for i in order: groups.setdefault(keys[i],[]).append(i)
        reps=[min(group,key=lambda i: sum((x[i]-(np.asarray(key)+.5)*2/res)**2))
              for key,group in groups.items()]
        g=torch.Generator().manual_seed(seed)
        if len(reps)>capacity:
            chosen=[reps[j] for j in torch.randperm(len(reps),generator=g)[:capacity].tolist()]
        else:
            rest=[i for i in order if i not in reps]
            chosen=reps+[rest[j] for j in torch.randperm(len(rest),generator=g)[:capacity-len(reps)].tolist()]
        return [i for i in order if i in chosen]

    def test_cpu_grid_rank_exact_order_and_overflow_fallback(self):
        # Grid order is exact integer lexicographic order, not a hash.
        # Include a box with 2**63 ranks (maximum rank 2**63-1),
        # large negative offsets, repeated cells, and overflowing spans.
        lo, hi = -(1 << 63), (1 << 63)-1
        cases = [
            ([[-7,3,-2], [-7,3,-1], [-6,1,4], [-7,3,-2]], True),
            ([[lo,lo,lo], [lo+1,lo+2,lo+3], [lo,lo,lo]], True),
            ([[hi-3,hi-2,hi-1], [hi,hi,hi], [hi-3,hi-2,hi-1]], True),
            ([[0,0,0], [(1<<21)-1]*3, [0,1,0], [1,0,0]], True),
            ([[lo,0,0], [hi,0,0], [lo,0,0]], False),
            ([[0,0,0], [1<<21,1<<21,1<<21], [0,1,0]], False),
            ([[lo,0,0], [-1,0,0], [lo,1,0]], False),
        ]
        for rows, fits in cases:
            with self.subTest(rows=rows):
                grid = torch.tensor(rows,dtype=torch.long)
                rank = data._cpu_grid_rank(grid)
                expected_grid = sorted(range(len(rows)),key=lambda i:tuple(rows[i]))
                if fits:
                    self.assertIsNotNone(rank)
                    self.assertEqual(rank.dtype,torch.int64)
                    lower = [min(row[j] for row in rows) for j in range(3)]
                    spans = [max(row[j] for row in rows)-lower[j]+1 for j in range(3)]
                    expected_rank = [((r[0]-lower[0])*spans[1]+r[1]-lower[1])*spans[2]
                                     +r[2]-lower[2] for r in rows]
                    self.assertEqual(rank.tolist(),expected_rank)
                    self.assertEqual(torch.argsort(rank,stable=True).tolist(),expected_grid)
                else:
                    self.assertIsNone(rank)
                xyz = torch.tensor([[0.,0.,0.],[.25,-.125,.5],
                                    [-.25,0.,.5],[0.,0.,0.]])[:len(rows)]
                expected = sorted(range(len(rows)),
                                  key=lambda i:(tuple(rows[i]),tuple(xyz[i].tolist()),i))
                with patch.object(data,"_CPU_GRID_RANK_MIN_POINTS",1):
                    self.assertEqual(data._stable_point_order(xyz,grid).tolist(),expected)

    def test_cpu_bounded_rank_build_global_box_and_int64_endpoints(self):
        # Force short blocks so the extrema reside in different blocks,
        # a duplicate crosses a boundary, and the final block is partial.
        # Compute the reference in Python integers, including the maximal
        # signed rank and radices close to the signed integer limit.
        lo, hi = -(1 << 63), (1 << 63) - 1
        cases = [
            ([[-11, 7, -3], [-10, 5, 2], [-11, 7, -3],
              [-9, 6, 1], [-11, 7, -3], [-8, 9, 4], [-10, 5, 2]], True),
            ([[lo, lo, lo], [lo+1, lo+2, lo+3], [lo, lo, lo],
              [lo+3, lo+2, lo+1], [lo+1, lo+2, lo+3]], True),
            ([[hi-4, hi-3, hi-2], [hi, hi, hi], [hi-1, hi-1, hi-1],
              [hi-4, hi-3, hi-2], [hi-2, hi-1, hi]], True),
            ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0],
              [(1 << 21)-1]*3], True),
            ([[0, lo, 0], [0, lo+1, 0], [0, -2, 0],
              [0, lo, 0], [0, -3, 0]], True),
            ([[0, 0, 0], [0, 1, 1], [0, 0, 0], [hi, 0, 0]], False),
            ([[lo, 0, 0], [lo+1, 1, 0], [lo, 0, 0], [hi, 0, 0]], False),
            ([[0, 0, 0], [1 << 21, 1 << 21, 1 << 21],
              [0, 1, 0], [0, 0, 0]], False),
        ]
        with patch.object(data, "_CPU_GRID_RANK_BUILD_MIN_POINTS", 1), \
             patch.object(data, "_CPU_GRID_RANK_BUILD_BLOCK_POINTS", 2):
            for rows, fits in cases:
                with self.subTest(rows=rows):
                    # Column-major view with a nonzero storage offset.
                    base = torch.empty((3, len(rows)+2), dtype=torch.int64)
                    grid = base[:, 1:-1].T
                    grid.copy_(torch.tensor(rows, dtype=torch.int64))
                    before = grid.clone()
                    rank = data._cpu_grid_rank(grid)
                    self.assertTrue(torch.equal(before, grid))
                    if not fits:
                        self.assertIsNone(rank)
                        continue
                    lower = [min(row[j] for row in rows) for j in range(3)]
                    spans = [max(row[j] for row in rows)-lower[j]+1
                             for j in range(3)]
                    expected = [((r[0]-lower[0])*spans[1]+r[1]-lower[1])
                                *spans[2]+r[2]-lower[2] for r in rows]
                    self.assertEqual(rank.tolist(), expected)
                    self.assertTrue(rank.is_contiguous())
                    self.assertEqual(rank.dtype, torch.int64)
                    self.assertEqual(torch.argsort(rank, stable=True).tolist(),
                                     sorted(range(len(rows)), key=lambda i: rows[i]))

    def test_cpu_bounded_rank_build_sampling_default_capacity(self):
        # Actual block size and default capacity; a partial final block,
        # duplicate source records, both zero signs and a masked NaN.
        # Compare both dense and sparse discovery with the old rank builder.
        n, cap, seed = 327691, 8192, 28801
        generator = torch.Generator().manual_seed(28802)
        cloud = torch.rand((n, 3), generator=generator)*2-1
        cloud[0] = torch.tensor([0., -0., 0.])
        cloud[65536] = cloud[0]
        cloud[-1] = torch.tensor([-0., 0., 0.])
        cloud[17] = float("nan")
        mask = torch.ones(n, dtype=torch.bool)
        mask[17] = False
        cloud = cloud.T.contiguous().T
        rng = torch.get_rng_state().clone()
        for res in (32, 4096):
            with self.subTest(res=res):
                grid = data._sampling_grid(cloud[mask], res)
                with patch.object(data, "_CPU_GRID_RANK_BUILD_MIN_POINTS", n+1):
                    expected_rank = data._cpu_grid_rank(grid)
                    expected = data.spatial_sample(cloud, cap, res, seed, mask)
                rank = data._cpu_grid_rank(grid)
                actual = data.spatial_sample(cloud, cap, res, seed, mask)
                self.assertTrue(torch.equal(rank, expected_rank))
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_cpu_rank_sampler_preserves_source_indices_and_rng(self):
        g = torch.Generator().manual_seed(10805)
        # Different occupied-grid counts, actual repeated points, signed
        # zero, masked NaN padding and a wide valid integer-coordinate box.
        x = torch.rand((8231,3),generator=g)*2-1
        x[0] = torch.tensor([-0.,0.,0.])
        x[1] = torch.tensor([0.,-0.,0.])
        x[2] = x[0]
        x[3] = x[4]
        x[5] = torch.tensor([.125,.25,.5])
        x[6] = torch.nextafter(x[5],torch.zeros(3))
        mask = torch.ones(len(x),dtype=torch.bool)
        mask[::211] = False
        x[~mask] = float("nan")
        planar = x.clone()
        planar[mask,2] = .01
        wide = x.clone()
        # grid_resolution=2; these signed int64 coordinates are valid
        # but their span exceeds a signed rank. No range approximation.
        wide[7] = torch.tensor([-(2.**63),0.,0.])
        wide[8] = torch.tensor([2.**62,0.,0.])
        rng = torch.get_rng_state().clone()
        for points,res in ((x,32),(planar,32),(wide,2)):
            for cap in (3,100,8192,len(x)+1):
                with self.subTest(res=res,capacity=cap):
                    # The original six stable sorts are the exact
                    # production reference; representative and RNG rules
                    # run identically in both modes.
                    with patch.object(data,"_CPU_GRID_RANK_MIN_POINTS",10**9):
                        reference = data.spatial_sample(points,cap,res,10806,mask)
                    with patch.object(data,"_CPU_GRID_RANK_MIN_POINTS",1):
                        actual = data.spatial_sample(points,cap,res,10806,mask)
                    self.assertTrue(torch.equal(actual.indices,reference.indices))
                    self.assertTrue(torch.equal(actual.mask,reference.mask))
                    self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                reference.points.view(torch.int32)))
                    self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        # Small CPU inputs must not build the rank; CUDA (when available)
        # never uses the CPU-only fast path, even above its threshold.
        with patch.object(data,"_cpu_grid_rank",
                          side_effect=AssertionError("unexpected rank construction")):
            data.spatial_sample(x[:10],4,32,10806,mask[:10])
            if torch.cuda.is_available():
                data.spatial_sample(x.cuda(),8192,32,10806,mask.cuda())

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

    def test_mask_and_overflow(self):
        x=torch.tensor([[float("nan"),0,0],[.25,0,0],[.5,0,0]])
        m=torch.tensor([False,True,True])
        out=data.spatial_sample(x,4,32,3,m)
        self.assertEqual(out.indices.tolist(),[1,2,0,0])
        empty=data.spatial_sample(x,4,32,3,torch.zeros(3,dtype=torch.bool))
        self.assertEqual(int(empty.mask.sum()),0)
        with self.assertRaises(data.DataError):
            data.spatial_sample(torch.tensor([[1e20,0,0]]),1,32,3)
        b=data.sample_batched(x.unsqueeze(0),m.unsqueeze(0),4,32,3)
        self.assertEqual(b.points.shape,(1,4,3))
        torch.testing.assert_close(b.points[0],out.points)


    def test_over_capacity_selects_only_needed_grid_runs(self):
        # Default grid and network input capacity; two actual records per
        # occupied grid, in arbitrary source order. The first record is
        # precisely at its grid center, so the independent expected
        # representative and source identity need no distance routine.
        grid = torch.cartesian_prod(torch.arange(-16, 16), torch.arange(-16, 16),
                                    torch.arange(-16, 16))
        centers = (grid.float() + .5) / 16
        far = centers + torch.tensor([1/128, -1/64, 1/128])
        cloud = torch.stack((centers, far), dim=1).reshape(-1, 3)
        permutation = torch.randperm(len(cloud), generator=torch.Generator().manual_seed(9501))
        inverse = torch.argsort(permutation)
        cloud = cloud[permutation]
        cloud = torch.cat((cloud, torch.full((1, 3), float("nan"))))
        mask = torch.ones(len(cloud), dtype=torch.bool)
        mask[-1] = False
        capacity, seed = 8192, 9502
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                x, m = cloud.to(device), mask.to(device)
                selected = torch.randperm(len(grid),
                    generator=torch.Generator(device=device).manual_seed(seed),
                    device=device)[:capacity].sort().values.cpu()
                expected = inverse[2*selected]
                # Record the actual geometry work, not a simulated
                # representative. It must receive only these whole runs.
                with patch.object(data, "_grid_representatives",
                                  wraps=data._grid_representatives) as refined:
                    result = data.spatial_sample(x, capacity, 32, seed, m)
                refined.assert_called_once()
                points, grid_centers, groups, count = refined.call_args.args
                self.assertEqual((len(points), count), (2*capacity, capacity))
                torch.testing.assert_close(grid_centers.cpu(),
                                           centers[selected].repeat_interleave(2, dim=0),
                                           rtol=0, atol=0)
                self.assertTrue(torch.equal(groups.cpu(),
                                            torch.arange(capacity).repeat_interleave(2)))
                self.assertTrue(torch.equal(result.indices.cpu(), expected))
                torch.testing.assert_close(result.points.cpu(), centers[selected],
                                           rtol=0, atol=0)
                self.assertTrue(result.mask.all().item())

    def test_over_capacity_compaction_preserves_ties_duplicates_and_singletons(self):
        # Irregular grid-run lengths, some near ties and exact duplicates.
        # Select grid ordinals from the same independent device RNG; use
        # Python stable grouping and binary64 distances as the reference.
        centers = (torch.arange(-8, 8).float() + .5) / 16
        cloud = []
        for i, cx in enumerate(centers.tolist()):
            c = torch.tensor([cx, .03125, .03125])
            a = c + torch.tensor([-.015625, .0078125, .00390625])
            b = c + torch.tensor([.0078125, -.015625, .00390625])
            # In some runs, choose the nearer point at a one-ULP
            # difference, even if the ordinary square sum ties.
            near = c + torch.tensor([-.00390625, -.015625, -.0078125])
            closer = near.clone()
            closer[0] = torch.nextafter(near[0], c[0])
            variants = ([c] if i % 4 == 0 else
                        [a, b, a] if i % 4 == 1 else
                        [near, closer, near] if i % 4 == 2 else
                        [a, b, c, c])
            cloud.extend(variants)
        x = torch.stack(cloud)
        permutation = torch.randperm(len(x), generator=torch.Generator().manual_seed(9503))
        x = x[permutation]
        keys = [tuple(np.floor(v*32/2).astype(np.int64)) for v in x.numpy()]
        order = sorted(range(len(x)), key=lambda i: (keys[i], tuple(x[i].tolist()), i))
        groups = {}
        for i in order:
            groups.setdefault(keys[i], []).append(i)
        reps = [min(group, key=lambda i: float(
                ((x[i].double()-torch.tensor((np.asarray(key)+.5)/16,
                                              dtype=torch.float64))**2).sum()))
                for key, group in groups.items()]
        # Compare all branches, including exact capacity, random fill,
        # all-valid retention and padding. Preserve source identity and
        # model RNG; selected run refinement can cross chunk boundaries.
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            xx = x.to(device)
            rng_before = (torch.get_rng_state().clone(),
                          torch.cuda.get_rng_state() if device == "cuda" else None)
            with patch.object(data, "_GRID_REFINEMENT_CHUNK", 1):
                for cap in (1, 5, 15, 16, 17, len(x)-1, len(x), len(x)+2):
                    for seed in (0, 9504):
                        with self.subTest(device=device, cap=cap, seed=seed):
                            gen = torch.Generator(device=device).manual_seed(seed)
                            if len(order) <= cap:
                                expected = order
                            elif len(reps) > cap:
                                draws = torch.randperm(len(reps), generator=gen,
                                                       device=device)[:cap].cpu().tolist()
                                chosen = {reps[j] for j in draws}
                                expected = [i for i in order if i in chosen]
                            else:
                                rest = [i for i in order if i not in reps]
                                draws = torch.randperm(len(rest), generator=gen,
                                                       device=device)[:cap-len(reps)].cpu().tolist()
                                chosen = set(reps) | {rest[j] for j in draws}
                                expected = [i for i in order if i in chosen]
                            result = data.spatial_sample(xx, cap, 32, seed)
                            self.assertEqual(result.indices[result.mask].cpu().tolist(), expected)
                            torch.testing.assert_close(result.points[result.mask].cpu(),
                                                       x[expected], atol=0, rtol=0)
                            self.assertTrue((result.indices[~result.mask] == 0).all().item())
                            self.assertTrue((result.points[~result.mask] == 0).all().item())
            # All occupied cells are singletons: do not compute a distance.
            singletons = torch.stack((centers, torch.zeros_like(centers),
                                      torch.zeros_like(centers)), dim=-1).to(device)
            cap, seed = 5, 9505
            chosen = torch.randperm(len(singletons),
                generator=torch.Generator(device=device).manual_seed(seed),
                device=device)[:cap].sort().values
            with patch.object(data, "_grid_representatives",
                              side_effect=AssertionError("singleton distance is unnecessary")):
                result = data.spatial_sample(singletons, cap, 32, seed)
                self.assertTrue(torch.equal(result.indices, chosen))
                # Only the drawn cells are singletons; other cells contain
                # extra records. Their geometry still must not be evaluated.
                extra_mask = torch.ones(len(singletons), dtype=torch.bool, device=device)
                extra_mask[chosen] = False
                mixed = torch.cat((singletons, singletons[extra_mask]))
                result = data.spatial_sample(mixed, cap, 32, seed)
                self.assertTrue(torch.equal(result.indices, chosen))
            self.assertTrue(torch.equal(rng_before[0], torch.get_rng_state()))
            if device == "cuda":
                self.assertTrue(torch.equal(rng_before[1], torch.cuda.get_rng_state()))

    def test_cpu_occupancy_presort_preserves_exact_selected_runs(self):
        # A dense observed grid with holes, mixed run lengths, exact
        # duplicates and signed-zero ties. Force only the internal CPU
        # size threshold; the actual occupied-grid RNG and geometry
        # kernels execute unmodified.
        grid = torch.cartesian_prod(torch.arange(-8, 8),
                                    torch.arange(-4, 4),
                                    torch.arange(-2, 2))
        grid = grid[torch.arange(len(grid)) % 7 != 0]
        centers = (grid.float() + .5) / 16
        points = []
        for i, center in enumerate(centers):
            # Distinct near/equal-distance candidates and repeated
            # coordinates exercise the same stable representative order.
            a = center + torch.tensor([-.015625, .0078125, 0.])
            b = center + torch.tensor([.0078125, -.015625, 0.])
            close = a.clone()
            close[0] = torch.nextafter(a[0], center[0])
            points.extend(([center] if i % 3 == 0 else
                           [a, b, a] if i % 3 == 1 else
                           [a, close, a, b]))
        # Additional physical grid with signed zeros and identical
        # distances; masking is independent of the selected-grid path.
        points.extend([torch.tensor([-0., 0., 0.]),
                       torch.tensor([0., -0., 0.])])
        points = torch.stack(points)
        perm = torch.randperm(len(points),
                              generator=torch.Generator().manual_seed(11303))
        points = points[perm]
        points = torch.cat((points, torch.full((1, 3), float("nan"))))
        mask = torch.ones(len(points), dtype=torch.bool)
        mask[-1] = False
        capacity, seed = 48, 11304
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1):
            with patch.object(data, "_CPU_GRID_OCCUPANCY_MAX_CELLS", 0):
                expected = data.spatial_sample(points, capacity, 32, seed, mask)
            with patch.object(data, "_stable_xyz_order",
                              wraps=data._stable_xyz_order) as sort_xyz:
                actual = data.spatial_sample(points, capacity, 32, seed, mask)
            sort_xyz.assert_called_once()
            # The production sorter must only receive selected records,
            # not merely sort the full scan before gathering its subset.
            rows = sort_xyz.call_args.args[0]
            actual_keys = torch.floor(actual.points * 16).long()
            valid = points[mask]
            valid_keys = torch.floor(valid * 16).long()
            selected_rows = (valid_keys[:, None] ==
                             actual_keys[None]).all(-1).any(-1)
            self.assertEqual(len(rows), int(selected_rows.sum()))
            self.assertLess(len(rows), len(valid))
            self.assertTrue(torch.equal(rows.view(torch.int32),
                                        valid[selected_rows].view(torch.int32)))
            self.assertTrue(torch.equal(actual.indices, expected.indices))
            self.assertTrue(torch.equal(actual.mask, expected.mask))
            self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                        expected.points.view(torch.int32)))
            # Dense workspace disabled / occupied count below capacity /
            # near-capacity selection: the old complete sort/fill remains.
            for cap in (len(grid) + 1, len(grid) - 3, len(points) + 1):
                with self.subTest(cap=cap):
                    with patch.object(data, "_CPU_GRID_OCCUPANCY_MAX_CELLS", 0):
                        expected = data.spatial_sample(points, cap, 32, seed, mask)
                    with patch.object(data, "_stable_xyz_order",
                                      wraps=data._stable_xyz_order) as sort_xyz:
                        actual = data.spatial_sample(points, cap, 32, seed, mask)
                    sort_xyz.assert_called_once()
                    self.assertEqual(len(sort_xyz.call_args.args[0]), len(valid))
                    self.assertTrue(torch.equal(actual.indices, expected.indices))
                    self.assertTrue(torch.equal(actual.mask, expected.mask))
                    self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_occupancy_selected_singletons_and_wide_box_fallback(self):
        centers = torch.stack(((torch.arange(-64, 64).float() + .5) / 16,
                               torch.zeros(128), torch.zeros(128)), dim=-1)
        cap, seed = 12, 11305
        selected = torch.randperm(len(centers),
                    generator=torch.Generator().manual_seed(seed))[:cap].sort().values
        extra = torch.ones(len(centers), dtype=torch.bool)
        extra[selected] = False
        # Only unselected cells have duplicate measurements.
        cloud = torch.cat((centers, centers[extra]))
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1):
            with patch.object(data, "_stable_xyz_order",
                              side_effect=AssertionError("singleton sort unnecessary")), \
                 patch.object(data, "_grid_representatives",
                              side_effect=AssertionError("singleton distance unnecessary")):
                actual = data.spatial_sample(cloud, cap, 32, seed)
            self.assertTrue(torch.equal(actual.indices, selected))
            # Valid mixed-radix rank, but its observed span is too large
            # for dense occupancy. Do not allocate a sparse huge table.
            wide = cloud.clone()
            wide[-1, 0] = 2. ** 30
            with patch.object(data.np, "bincount",
                              side_effect=AssertionError("unbounded occupancy allocation")):
                actual = data.spatial_sample(wide, cap, 32, seed)
            with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 10**9):
                expected = data.spatial_sample(wide, cap, 32, seed)
            self.assertTrue(torch.equal(actual.indices, expected.indices))
            self.assertTrue(torch.equal(actual.mask, expected.mask))
            self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                        expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_packed_point_order_exact_keys_and_source_ties(self):
        # Noncontiguous inputs, signed zeros, exact duplicate records,
        # negative and positive coordinates at the same integer rank.
        xyz = torch.tensor([[0., -0., 0.], [-0., 0., 0.],
                            [1., 2., 3.], [1., 2., 3.],
                            [-1., 2., 3.], [1., -2., 3.],
                            [1., 2., -3.], [0., 0., -0.],
                            [-1., -2., -3.], [-1., -2., -2.]])
        xyz = xyz.T.contiguous().T
        rank = torch.tensor([0, 0, 2**32-1, 2**32-1, 2**32-1,
                             2**31, 2**31, 0, 2**32-1, 2**32-1])
        # Include the unsigned endpoint, and ranks sharing high bits.
        expected = sorted(range(len(xyz)),
                          key=lambda i: (int(rank[i]), tuple(xyz[i].tolist()), i))
        with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1):
            actual = data._stable_ranked_point_order(xyz, rank)
        self.assertEqual(actual.tolist(), expected)
        self.assertEqual(actual.dtype, torch.int64)
        self.assertEqual(actual.device.type, "cpu")
        # The wide-key path must not narrow or convert adjacent int64
        # ranks to floats. It must also preserve XYZ and stable source
        # ties at the signed-int64 endpoint.
        wide_rank = rank.clone()
        wide_rank[2:4] = torch.tensor([2**55+1, 2**55])
        wide_rank[4:7] = 2**63-1
        wide_rank[8] = 2**32
        wide_rank[9] = 2**32-1
        with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
             patch.object(data, "_stable_xyz_order",
                          side_effect=AssertionError("wide rank used old XYZ sorts")):
            actual = data._stable_ranked_point_order(xyz, wide_rank)
        expected = sorted(range(len(xyz)), key=lambda i:
                          (int(wide_rank[i]), tuple(xyz[i].tolist()), i))
        self.assertEqual(actual.tolist(), expected)
        # Explicit stored subnormal bits (of either sign) bypass packed
        # order, irrespective of the CPU's arithmetic denormal mode.
        tiny = xyz.clone()
        tiny[0, 1] = torch.tensor([1], dtype=torch.int32).view(torch.float32)[0]
        tiny[1, 1] = torch.tensor([-2147483647], dtype=torch.int32).view(torch.float32)[0]
        self.assertIsNone(data._cpu_packed_point_order(tiny, rank))
        with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1):
            actual = data._stable_ranked_point_order(tiny, rank)
        with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9):
            expected = data._stable_ranked_point_order(tiny, rank)
        self.assertTrue(torch.equal(actual, expected))

    def test_cpu_packed_wide_rank_order_and_subnormal_fallback(self):
        # A noncontiguous XYZ view and rank view. Exercise all key
        # components inside repeated large ranks, including stable ties,
        # adjacent int64 values, zero signs and normal exponent extremes.
        base = torch.tensor([
            [-1., 2., 3.], [-1., 2., 2.], [-1., -2., 3.],
            [1., -2., 3.], [1., 2., 3.], [1., 2., 3.],
            [-0., 0., -0.], [0., -0., 0.],
            [-torch.finfo(torch.float32).max, 0., 0.],
            [torch.finfo(torch.float32).tiny, 0., 0.],
            [0., 0., torch.finfo(torch.float32).max],
        ])
        keys = torch.tensor([0, 2**32-1, 2**32, 2**55,
                             2**55+1, 2**63-2, 2**63-1])
        xyz = base.repeat(len(keys), 1)
        rank = keys.repeat_interleave(len(base))
        order = torch.randperm(len(xyz), generator=torch.Generator().manual_seed(28501))
        xyz = xyz[order].T.contiguous().T
        rank = torch.stack((rank[order], rank[order]), dim=1)[:, 0]
        xyz_bits = xyz.view(torch.int32).clone()
        rank_copy = rank.clone()
        expected = sorted(range(len(xyz)), key=lambda i:
                          (int(rank[i]), tuple(xyz[i].tolist()), i))
        with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
             patch.object(data, "_stable_xyz_order",
                          side_effect=AssertionError("wide rank used old XYZ sorts")):
            actual = data._stable_ranked_point_order(xyz, rank)
        self.assertEqual(actual.tolist(), expected)
        self.assertTrue(torch.equal(xyz.view(torch.int32), xyz_bits))
        self.assertTrue(torch.equal(rank, rank_copy))
        # Any stored subnormal word on any axis, positive or negative,
        # must use the original numeric comparator, not bit ordering.
        for col in range(3):
            for bits in (1, -2147483647):
                tiny = xyz.clone()
                tiny.view(torch.int32)[0, col] = bits
                self.assertIsNone(data._cpu_packed_point_order(tiny, rank))
                with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9):
                    expected = data._stable_ranked_point_order(tiny, rank)
                with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
                     patch.object(data, "_stable_xyz_order",
                                  wraps=data._stable_xyz_order) as fallback:
                    actual = data._stable_ranked_point_order(tiny, rank)
                fallback.assert_called_once()
                self.assertTrue(torch.equal(actual, expected))

    def test_cpu_bounded_packed_order_complete_keys_and_stability(self):
        # Force multiple blocks and a short tail. Use storage-offset,
        # strided coordinate/rank views, signed zero and repeated complete
        # keys spanning blocks. The reference is independent of packing.
        block, n = 7, 37
        base = torch.tensor([
            [-1., 2., 3.], [-1., 2., 2.], [-1., -2., 3.],
            [1., -2., 3.], [1., 2., 3.], [-0., 0., -0.],
            [0., -0., 0.], [torch.finfo(torch.float32).tiny, 0., 0.],
            [-torch.finfo(torch.float32).max, 0., 0.],
            [0., 0., torch.finfo(torch.float32).max],
        ])
        xyz_bank = torch.empty((n + 2, 6))
        xyz = xyz_bank[1:n + 1, ::2]
        xyz.copy_(base[torch.arange(n) % len(base)])
        xyz[block] = xyz[0]
        xyz[-1] = xyz[0]
        xyz[block + 1] = xyz[5]
        xyz[-2] = xyz[6]
        original_bits = xyz.view(torch.int32).clone()
        encode = data._ordered_fp32_word
        for values in ([0, 2**31, 2**32 - 1],
                       [0, 2**32, 2**55, 2**55 + 1, 2**63 - 1]):
            with self.subTest(wide=max(values) > 2**32 - 1):
                rank_bank = torch.empty((n + 2, 2), dtype=torch.int64)
                rank = rank_bank[1:n + 1, 0]
                rank.copy_(torch.tensor(values)[torch.arange(n) % len(values)])
                rank[block] = rank[0]
                rank[-1] = rank[0]
                rank[block + 1] = rank[5]
                rank[-2] = rank[5]
                original_rank = rank.clone()
                expected = sorted(range(n), key=lambda i:
                                  (int(rank[i]), tuple(xyz[i].tolist()), i))
                sizes = []

                def encode_block(column):
                    sizes.append(len(column))
                    return encode(column)

                with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_PACKED_ORDER_BLOCK_POINTS", block), \
                     patch.object(data, "_ordered_fp32_word", side_effect=encode_block), \
                     patch.object(data, "_stable_xyz_order", side_effect=AssertionError(
                         "normal packed keys should not require fallback")):
                    actual = data._stable_ranked_point_order(xyz, rank)
                self.assertEqual(actual.tolist(), expected)
                self.assertEqual(actual.dtype, torch.int64)
                self.assertEqual(sizes, [block] * (3 * (n // block)) +
                                 [n % block] * 3)
                self.assertTrue(torch.equal(xyz.view(torch.int32), original_bits))
                self.assertTrue(torch.equal(rank, original_rank))

    def test_cpu_bounded_packed_order_late_subnormal_rejects_all_keys(self):
        # All earlier blocks are valid. A final-block subnormal of either
        # sign on any axis must reject the *whole* packed sort before it
        # can publish a permutation; numeric Torch fallback owns the
        # original comparison, including the current denormal policy.
        n, block = 19, 6
        g = torch.Generator().manual_seed(28901)
        xyz = torch.rand((n, 3), generator=g) - .5
        xyz[1] = xyz[0]
        xyz[2] = torch.tensor([0., -0., 0.])
        xyz[3] = torch.tensor([-0., 0., -0.])
        for wide in (False, True):
            rank = torch.arange(n, dtype=torch.long) % 4
            if wide:
                rank += 2**55
            for axis in range(3):
                for bits in (1, -2147483647):
                    with self.subTest(wide=wide, axis=axis, bits=bits):
                        tiny = xyz.clone()
                        tiny.view(torch.int32)[-1, axis] = bits
                        before = tiny.view(torch.int32).clone()
                        with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", n+1):
                            expected = data._stable_ranked_point_order(tiny, rank)
                        with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
                             patch.object(data, "_CPU_PACKED_ORDER_BLOCK_POINTS", block), \
                             patch.object(data.np, "lexsort", side_effect=AssertionError(
                                 "partial packed keys must not reach lexsort")), \
                             patch.object(data, "_stable_xyz_order",
                                          wraps=data._stable_xyz_order) as fallback:
                            actual = data._stable_ranked_point_order(tiny, rank)
                        fallback.assert_called_once()
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(torch.equal(tiny.view(torch.int32), before))

    def test_cpu_packed_wide_rank_sampling_default_capacity(self):
        # Wide-rank clusters below the actual default output capacity.
        # Random fill is over the complete stable point population;
        # it cannot be replaced by a rank-only or approximate order.
        n = data._CPU_PACKED_ORDER_MIN_POINTS + 173
        g = torch.Generator().manual_seed(28502)
        res, cap, seed = 8192, 8192, 28503
        keys = torch.randint(-4000, 4000, (1600, 3), generator=g)
        centers = (keys.float() + .5) * 2 / res
        cloud = centers[torch.randint(0, len(keys), (n,), generator=g)]
        cloud += (torch.rand((n, 3), generator=g) - .5) / (2 * res)
        cloud[1::31] = cloud[::31][:len(cloud[1::31])]
        cloud[:3] = torch.tensor([[-0., 0., 0.], [0., -0., 0.], [0., 0., -0.]])
        rank = data._cpu_grid_rank(data._sampling_grid(cloud, res))
        self.assertGreater(int(rank.max()), 2**32-1)
        self.assertLess(torch.unique(rank).numel(), cap)
        # Explicitly exercise the whole-scan wide-rank sorter, which
        # remains the fallback when complete-run worksets are rejected.
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_SPARSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9), \
             patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9):
            expected = data.spatial_sample(cloud, cap, res, seed)
        with patch.object(data, "_CPU_SPARSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9), \
             patch.object(data, "_stable_xyz_order",
                          side_effect=AssertionError("wide rank used old XYZ sorts")), \
             patch.object(data, "_cpu_packed_point_order",
                          wraps=data._cpu_packed_point_order) as packed:
            actual = data.spatial_sample(cloud, cap, res, seed)
        packed.assert_called_once()
        self.assertEqual(packed.call_args.args[0].shape[0], n)
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(actual.mask.all())
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_cpu_packed_unencodable_grid_exact_order(self):
        # Deliberately independent integer and XYZ banks exercise all key
        # positions, not just coordinate-derived keys which are correlated.
        # Every grid axis has signed endpoints and adjacent integers above
        # 2**53. Both banks have a nonzero storage offset and strided rows.
        n, block = 43, 7
        limit = 2**63 - 1
        cells = torch.tensor([
            [-2**63, 0, 0], [-2**63 + 1, 0, 0],
            [0, -2**63, 0], [0, -2**63 + 1, 0],
            [0, 0, -2**63], [0, 0, -2**63 + 1],
            [2**55, 2**55, 2**55], [2**55, 2**55, 2**55 + 1],
            [2**55, 2**55 + 1, 2**55], [2**55 + 1, 2**55, 2**55],
            [limit, limit, limit], [limit - 1, limit, limit],
        ], dtype=torch.int64)
        values = torch.tensor([
            [-1., 2., 3.], [-1., 2., 2.], [-1., -2., 3.],
            [1., -2., 3.], [1., 2., 3.], [-0., 0., -0.],
            [0., -0., 0.], [-torch.finfo(torch.float32).max, 0., 0.],
            [torch.finfo(torch.float32).tiny, 0., 0.],
            [0., 0., torch.finfo(torch.float32).max],
        ])
        g = torch.Generator().manual_seed(29303)
        grid = torch.empty((n + 2, 6), dtype=torch.int64)[1:n+1, ::2]
        xyz = torch.empty((n + 2, 6))[1:n+1, ::2]
        grid.copy_(cells[torch.arange(n) % len(cells)])
        xyz.copy_(values[torch.randperm(n, generator=g) % len(values)])
        # Force complete-key equality, including signed zeros, across
        # blocks and into the tail. Stable ties must keep the source IDs.
        grid[[0, block, n-1]] = cells[6]
        xyz[0] = values[5]
        xyz[block] = values[6]
        xyz[-1] = values[5]
        grid[[1, block+1, n-2]] = cells[6]
        xyz[[1, block+1, n-2]] = values[2]
        self.assertIsNone(data._cpu_grid_rank(grid))
        before_xyz, before_grid = xyz.view(torch.int32).clone(), grid.clone()
        expected = sorted(range(n), key=lambda i:
                          (tuple(grid[i].tolist()), tuple(xyz[i].tolist()), i))
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
             patch.object(data, "_CPU_PACKED_ORDER_BLOCK_POINTS", block), \
             patch.object(data, "_cpu_grid_rank", wraps=data._cpu_grid_rank) as rank, \
             patch.object(data, "_stable_xyz_order",
                          side_effect=AssertionError("old wide sorter")):
            actual = data._stable_point_order(xyz, grid)
        rank.assert_called_once()
        self.assertEqual(actual.tolist(), expected)
        self.assertEqual(actual.dtype, torch.int64)
        self.assertTrue(torch.equal(xyz.view(torch.int32), before_xyz))
        self.assertTrue(torch.equal(grid, before_grid))

    def test_cpu_packed_unencodable_grid_late_subnormal_fallback(self):
        # A subnormal in the final block on any axis rejects the complete
        # packed ordering. The original numeric comparator owns ties and
        # denormal semantics; a previously rejected rank is not rebuilt.
        n, block = 19, 6
        xyz = torch.rand((n, 3), generator=torch.Generator().manual_seed(29304)) - .5
        xyz[2] = torch.tensor([-0., 0., -0.])
        xyz[3] = torch.tensor([0., -0., 0.])
        grid = torch.zeros((n, 3), dtype=torch.int64)
        grid[0] = -2**63
        grid[1] = 2**63 - 1
        for axis in range(3):
            for bits in (1, -2147483647):
                with self.subTest(axis=axis, bits=bits):
                    tiny = xyz.clone()
                    tiny.view(torch.int32)[-1, axis] = bits
                    before = tiny.view(torch.int32).clone()
                    with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", n+1):
                        expected = data._stable_point_order(tiny, grid, packed_rank=None)
                    with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
                         patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
                         patch.object(data, "_CPU_PACKED_ORDER_BLOCK_POINTS", block), \
                         patch.object(data, "_cpu_grid_rank",
                                      side_effect=AssertionError("rank already rejected")), \
                         patch.object(data.np, "lexsort",
                                      side_effect=AssertionError("partial packed keys")), \
                         patch.object(data, "_stable_xyz_order",
                                      wraps=data._stable_xyz_order) as fallback:
                        actual = data._stable_point_order(tiny, grid, packed_rank=None)
                    fallback.assert_called_once()
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(tiny.view(torch.int32), before))

    def test_cpu_packed_sampling_preserves_actual_draws(self):
        # Irregular occupied cells, representative ties and duplicate
        # records. The same seeded sampler must select the same source
        # IDs and stored bits with either sorter, including padded slots.
        grid = torch.cartesian_prod(torch.arange(-5, 6),
                                    torch.arange(-3, 4),
                                    torch.arange(-2, 3))
        centers = (grid.float() + .5) / 16
        a = centers + torch.tensor([-.015625, .0078125, 0.])
        b = centers + torch.tensor([.0078125, -.015625, 0.])
        x = torch.cat((a, b, a[::3], centers[::5],
                       torch.tensor([[-0., 0., 0.], [0., -0., 0.]])))
        g = torch.Generator().manual_seed(27001)
        x = x[torch.randperm(len(x), generator=g)]
        x = torch.cat((x, torch.full((1, 3), float("nan"))))
        mask = torch.ones(len(x), dtype=torch.bool)
        mask[-1] = False
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1):
            for wide in (False, True):
                cloud = x.clone()
                if wide:
                    # Mixed-radix overflow, but the original grid keys
                    # remain valid. Use the three signed grid columns.
                    cloud[0] = torch.tensor([2.**30, -2.**30, 2.**30])
                for cap in (32, len(grid), len(grid)+25, len(x)+3):
                    with self.subTest(wide=wide, capacity=cap):
                        with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9):
                            expected = data.spatial_sample(cloud, cap, 32, 27002, mask)
                        with patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
                             patch.object(data, "_cpu_packed_point_order",
                                          wraps=data._cpu_packed_point_order) as packed:
                            actual = data.spatial_sample(cloud, cap, 32, 27002, mask)
                        packed.assert_called_once()
                        if wide:
                            self.assertIsNone(packed.call_args.args[1])
                            self.assertIn("grid", packed.call_args.kwargs)
                        self.assertTrue(torch.equal(actual.indices, expected.indices))
                        self.assertTrue(torch.equal(actual.mask, expected.mask))
                        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_packed_large_scan_default_policy(self):
        # Exercise the actual threshold and default input capacity, with
        # occupied grids below capacity (random fill over the whole scan).
        n = data._CPU_PACKED_ORDER_MIN_POINTS + 17
        g = torch.Generator().manual_seed(27003)
        x = (torch.rand((n, 3), generator=g) - .5) * .7
        x[1::11] = x[::11][:len(x[1::11])]
        with patch.object(data, "_CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9), \
             patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9):
            expected = data.spatial_sample(x, 8192, 32, 27004)
        with patch.object(data, "_CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9), \
             patch.object(data, "_cpu_packed_point_order",
                          wraps=data._cpu_packed_point_order) as packed:
            actual = data.spatial_sample(x, 8192, 32, 27004)
        packed.assert_called_once()
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))


    def test_cpu_bounded_grid_runs_preserve_draws(self):
        # Irregular complete runs, signed zeros, duplicates, an invalid
        # masked row and near ties. Force small work blocks to exercise
        # gapped selected runs, giant runs, and both grid offset paths.
        cloud = []
        for i in range(-6, 6):
            c = torch.tensor([(i + .5) / 16, .03125, .03125])
            a = c + torch.tensor([-.015625, .0078125, .00390625])
            b = c + torch.tensor([.0078125, -.015625, .00390625])
            closer = a.clone()
            closer[0] = torch.nextafter(a[0], c[0])
            variants = (c[None] if i % 4 == 0 else
                        torch.stack((a, b, a, closer)) if i % 4 == 1 else
                        torch.stack((a, b, closer, a)).repeat(3, 1)
                        if i % 4 == 2 else
                        torch.stack((a, b, c, c, a, b)))
            cloud.append(variants)
        cloud.append(torch.tensor([[-0., 0., 0.], [0., -0., 0.]]))
        x = torch.cat(cloud)
        g = torch.Generator().manual_seed(27102)
        x = x[torch.randperm(len(x), generator=g)]
        x = torch.cat((x, torch.full((1, 3), float("nan"))))
        mask = torch.ones(len(x), dtype=torch.bool)
        mask[-1] = False
        before = torch.get_rng_state().clone()
        seen = {"ordinary": [], "large": [], "offsets": []}
        kernel = data._grid_representatives
        large = data._cpu_large_grid_representative
        offsets = data._cpu_sorted_grid_offsets

        def check_kernel(points, centers, groups, count):
            seen["ordinary"].append(len(points))
            self.assertLessEqual(len(points), 7)
            return kernel(points, centers, groups, count)

        def check_large(xyz, grid, order, first, length, res):
            seen["large"].append(length)
            self.assertGreater(length, 7)
            return large(xyz, grid, order, first, length, res)

        def check_offsets(grid, order, rank):
            seen["offsets"].append(rank is not None)
            return offsets(grid, order, rank)

        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1):
            for wide in (False, True):
                xx = x.clone()
                if wide:
                    # The actual int64 grid keys fit, but the observed
                    # mixed-radix volume does not.
                    xx[0] = torch.tensor([2.**25, -2.**25, 2.**25])
                for occupancy_limit in (1, 1 << 20):
                    with patch.object(data, "_CPU_GRID_OCCUPANCY_MAX_CELLS",
                                      occupancy_limit):
                        for cap in (1, 3, 8, 12, 17, len(x)-2, len(x)+3):
                            with self.subTest(wide=wide, dense=occupancy_limit,
                                              capacity=cap):
                                with patch.object(data, "_CPU_REPRESENTATIVE_MIN_POINTS",
                                                  10**9):
                                    expected = data.spatial_sample(xx, cap, 32, 27103, mask)
                                with patch.object(data, "_CPU_REPRESENTATIVE_MIN_POINTS", 1), \
                                     patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 7), \
                                     patch.object(data, "_GRID_REFINEMENT_CHUNK", 3), \
                                     patch.object(data, "_grid_representatives",
                                                  side_effect=check_kernel), \
                                     patch.object(data, "_cpu_large_grid_representative",
                                                  side_effect=check_large), \
                                     patch.object(data, "_cpu_sorted_grid_offsets",
                                                  side_effect=check_offsets):
                                    actual = data.spatial_sample(xx, cap, 32, 27103, mask)
                                self.assertTrue(torch.equal(actual.indices, expected.indices))
                                self.assertTrue(torch.equal(actual.mask, expected.mask))
                                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                            expected.points.view(torch.int32)))
        self.assertTrue(seen["ordinary"])
        self.assertTrue(seen["large"])
        self.assertEqual(set(seen["offsets"]), {False, True})
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_large_grid_refinement_spans_blocks(self):
        # Independent FP64 nearest-point reference for stored binary32
        # values. In each case duplicates cross block boundaries; the
        # first case's rounded squared distances tie, the second reverses
        # their actual order. Include an exact-distance tie as well.
        center = torch.full((3,), 1/32)
        previous = torch.nextafter(center[0], torch.tensor(-float("inf")))
        cases = (
            torch.tensor([[previous.item(), .01, .02],
                          [center[0].item(), .01, .02]]),
            torch.tensor([[.026985999196767807, .015474237501621246,
                           .03189665824174881],
                          [.026986001059412956, .015474236570298672,
                           .03189665824174881]]),
            torch.tensor([[.015625, .0390625, .03125],
                          [.0390625, .015625, .03125]]),
        )
        g = torch.Generator().manual_seed(27104)
        key = data.spatial_squared_distance_key
        for pair in cases:
            x = pair.repeat_interleave(torch.tensor([9, 10]), dim=0)
            x = x[torch.randperm(len(x), generator=g)]
            distances = (x.double() - center.double()).square().sum(-1)
            expected = min(range(len(x)),
                           key=lambda i: (float(distances[i]), tuple(x[i].tolist()), i))
            calls = []
            def check_key(points, centers, power):
                calls.append((len(points), power.clone()))
                return key(points, centers, power)
            with patch.object(data, "_CPU_REPRESENTATIVE_MIN_POINTS", 1), \
                 patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 4), \
                 patch.object(data, "_GRID_REFINEMENT_CHUNK", 2), \
                 patch.object(data, "spatial_squared_distance_key", side_effect=check_key):
                result = data.spatial_sample(x, 1, 32, 27105)
            self.assertEqual(result.indices.tolist(), [expected])
            self.assertTrue(torch.equal(result.points, x[expected:expected+1]))
            # Exactly one candidate per distinct stored point, even if
            # its duplicate run straddles a boundary; one shared exponent.
            self.assertEqual(sum(n for n, _ in calls), 2)
            self.assertEqual(torch.cat([p for _, p in calls]).unique().numel(), 1)

    def test_cpu_bounded_representatives_default_policy(self):
        # Actual large raw scan and network input capacity. The original
        # random-fill population and stable source indices are preserved.
        n = data._CPU_REPRESENTATIVE_MIN_POINTS + 17
        g = torch.Generator().manual_seed(27106)
        x = (torch.rand((n, 3), generator=g) - .5) * .7
        x[1::19] = x[::19][:len(x[1::19])]
        with patch.object(data, "_CPU_REPRESENTATIVE_MIN_POINTS", 10**9):
            expected = data.spatial_sample(x, 8192, 32, 27107)
        sizes = []
        kernel = data._grid_representatives
        def measure(points, centers, groups, count):
            sizes.append(len(points))
            return kernel(points, centers, groups, count)
        with patch.object(data, "_grid_representatives", side_effect=measure):
            actual = data.spatial_sample(x, 8192, 32, 27107)
        self.assertGreater(len(sizes), 1)
        self.assertEqual(sum(sizes), n)
        self.assertLessEqual(max(sizes), data._CPU_REPRESENTATIVE_BLOCK_POINTS)
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))

        # Actual oversized grid, not only a reduced test threshold.
        # Distinct near candidates lie in different blocks, with many
        # coincident records spanning the intervening boundaries.
        x = torch.empty((n, 3))
        x[:] = torch.tensor([.015625, .03125, .03125])
        x[-2] = torch.tensor([.046875, .03125, .03125])
        x[-1] = torch.tensor([.04687499, .03125, .03125])
        with patch.object(data, "_CPU_REPRESENTATIVE_MIN_POINTS", 10**9):
            expected = data.spatial_sample(x, 8192, 32, 27108)
        with patch.object(data, "_cpu_large_grid_representative",
                          wraps=data._cpu_large_grid_representative) as large:
            actual = data.spatial_sample(x, 8192, 32, 27108)
        large.assert_called_once()
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        nearest = int((x.double() - 1/32).square().sum(-1).argmin())
        self.assertIn(nearest, actual.indices.tolist())

    def test_cpu_bounded_grid_build_exact_keys_and_error_precedence(self):
        # FP32 grid arithmetic must remain multiply, divide, floor in
        # that order. Test boundaries, signed zero and subnormal values,
        # noncontiguous rows, and finite signed-int64 extremes.
        g = torch.Generator().manual_seed(27201)
        values = (torch.rand((3, 101), generator=g) - .5).T
        values[0] = torch.tensor([-0., 0., torch.finfo(torch.float32).tiny])
        values[1] = torch.tensor([-2.**63, 2.**62, -2.**62])
        values[2] = torch.tensor([torch.nextafter(torch.tensor(2.**63),
                                                torch.tensor(0.)).item(), .5, -.5])
        before = values.clone()
        with patch.object(data, "_CPU_GRID_BUILD_MIN_POINTS", 1), \
             patch.object(data, "_CPU_GRID_BUILD_BLOCK_POINTS", 7):
            for resolution in (1, 2):
                expected = torch.floor(values * resolution / 2).to(torch.int64)
                actual = data._sampling_grid(values, resolution)
                self.assertTrue(torch.equal(actual, expected))
            # Finite range error in the first block; nonfinite error
            # in a later block must retain precedence over it.
            bad = torch.zeros((23, 3))
            bad[0, 0] = 2.**63
            with self.assertRaisesRegex(data.DataError, "exceeds signed int64 range"):
                data.spatial_sample(bad, 4, 2, 27202)
            bad[-1, 1] = float("nan")
            with self.assertRaisesRegex(data.DataError, "non-finite sampling"):
                data.spatial_sample(bad, 4, 2, 27202)
            bad[-1, 1] = torch.finfo(torch.float32).max
            with self.assertRaisesRegex(data.DataError, "non-finite sampling"):
                data.spatial_sample(bad, 4, 2, 27202)
            mask = torch.ones(len(bad), dtype=torch.bool)
            mask[[0, -1]] = False
            actual = data.spatial_sample(bad, 4, 2, 27202, mask)
            self.assertTrue(mask[actual.indices].all())
        self.assertTrue(torch.equal(values.view(torch.int32), before.view(torch.int32)))

    def test_cpu_grid_preparation_preserves_source_mapping_and_draws(self):
        # Cover the raw scan's identity map, explicit sparse masks,
        # noncontiguous input, both random draw branches and padding.
        g = torch.Generator().manual_seed(27203)
        x = (torch.rand((3, 193), generator=g) - .5).T.contiguous()
        x[7] = x[0]
        x[8] = torch.tensor([-0., 0., 0.])
        x[9] = torch.tensor([0., -0., 0.])
        x[10] = torch.tensor([2.**-149, -2.**-149, 0.])
        masked = x.clone()
        masked[::11] = float("nan")
        mask = torch.ones(len(x), dtype=torch.bool)
        mask[::11] = False
        before = torch.get_rng_state().clone()
        check_grid = data._sampling_grid
        calls = []
        def inspect_grid(xyz, resolution):
            calls.append(xyz.data_ptr())
            return check_grid(xyz, resolution)
        for cloud, valid in ((x, None), (x.T.contiguous().T, None),
                             (masked, mask), (x, torch.ones(len(x), dtype=torch.bool))):
            for capacity in (1, 19, 150, len(x), len(x)+5):
                with self.subTest(capacity=capacity, explicit_mask=valid is not None,
                                  contiguous=cloud.is_contiguous()):
                    with patch.object(data, "_CPU_GRID_BUILD_MIN_POINTS", 10**9):
                        expected = data.spatial_sample(cloud, capacity, 16, 27204, valid)
                    with patch.object(data, "_CPU_GRID_BUILD_MIN_POINTS", 1), \
                         patch.object(data, "_CPU_GRID_BUILD_BLOCK_POINTS", 13), \
                         patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
                         patch.object(data, "_sampling_grid", side_effect=inspect_grid):
                        actual = data.spatial_sample(cloud, capacity, 16, 27204, valid)
                    self.assertTrue(torch.equal(actual.indices, expected.indices))
                    self.assertTrue(torch.equal(actual.mask, expected.mask))
                    self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                expected.points.view(torch.int32)))
                    if valid is None and cloud.is_contiguous():
                        self.assertEqual(calls[-1], cloud.data_ptr())
                    else:
                        self.assertNotEqual(calls[-1], cloud.data_ptr())
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_cpu_grid_preparation_default_large_scan(self):
        # Actual threshold and production capacity, not only a forced
        # small-block path. Check original draw and source identity.
        n = data._CPU_GRID_BUILD_MIN_POINTS + 17
        g = torch.Generator().manual_seed(27205)
        x = (torch.rand((n, 3), generator=g) - .5) * .7
        x[1::31] = x[::31][:len(x[1::31])]
        with patch.object(data, "_CPU_GRID_BUILD_MIN_POINTS", 10**9):
            expected = data.spatial_sample(x, 8192, 32, 27206)
        original_floor = torch.floor
        sizes = []
        def measured_floor(values):
            if values.ndim == 2 and values.shape[-1] == 3:
                sizes.append(len(values))
            return original_floor(values)
        with patch.object(data.torch, "floor", side_effect=measured_floor):
            actual = data.spatial_sample(x, 8192, 32, 27206)
        self.assertGreater(len(sizes), 1)
        self.assertEqual(sum(sizes), n)
        self.assertLessEqual(max(sizes), data._CPU_GRID_BUILD_BLOCK_POINTS)
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    x[actual.indices].view(torch.int32)))

    def test_cpu_sparse_random_fill_exact_complement(self):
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
                        actual = data._cpu_sparse_random_fill(
                            n, representatives, count, new_g)
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(torch.equal(new_g.get_state(), old_g.get_state()))
                        # A small result must not keep the full randperm alive.
                        self.assertEqual(actual.untyped_storage().nbytes(),
                                         actual.numel() * actual.element_size())
        self.assertTrue(torch.equal(torch.get_rng_state(), global_state))

    def test_cpu_sparse_random_fill_sampling_and_policy(self):
        # Exact binary coordinates, duplicate records and signed zero.
        # Four occupied grids; one includes a long run of coincident points.
        # The independent stable-sort reference includes every duplicate in
        # the remaining population, even with invalid masked coordinates.
        x = torch.tensor([[-.75, 0., 0.], [-.625, 0., 0.],
                          [-.25, 0., 0.], [-.125, 0., 0.],
                          [-0., 0., 0.], [0., -0., 0.], [.25, 0., 0.],
                          [.75, 0., 0.]], dtype=torch.float32).repeat(17, 1)
        x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(27302))]
        valid = torch.ones(len(x), dtype=torch.bool)
        valid[::13] = False
        masked = x.clone()
        masked[~valid] = float("nan")
        state = torch.get_rng_state().clone()
        for cloud, mask in ((x, None), (masked, valid), (x.T.contiguous().T, None)):
            ids = torch.arange(len(cloud)) if mask is None else mask.nonzero().flatten()
            n = len(ids)
            for capacity in (3, 4, 5, n // 4, n // 4 + 1, n - 1, n + 1):
                with self.subTest(capacity=capacity, explicit_mask=mask is not None,
                                  contiguous=cloud.is_contiguous()):
                    expected = ids[self.reference(cloud[ids].numpy(), capacity, 4, 27303)]
                    with patch.object(data, "_CPU_REPRESENTATIVE_MIN_POINTS", 1), \
                         patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 13), \
                         patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
                         patch.object(data, "_CPU_GRID_BUILD_MIN_POINTS", 1), \
                         patch.object(data, "_cpu_sparse_random_fill",
                                      wraps=data._cpu_sparse_random_fill) as draw:
                        actual = data.spatial_sample(cloud, capacity, 4, 27303, mask)
                    self.assertEqual(draw.call_count, int(4 < capacity <= n // 4))
                    self.assertTrue(torch.equal(actual.indices[actual.mask], expected))
                    self.assertTrue(torch.equal(actual.points[actual.mask].view(torch.int32),
                                                cloud[expected].view(torch.int32)))
                    self.assertEqual(int(actual.mask.sum()), min(n, capacity))
                    self.assertTrue((actual.indices[~actual.mask] == 0).all())
                    self.assertTrue((actual.points[~actual.mask] == 0).all())
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_cpu_sparse_random_fill_default_large_scan(self):
        # Use the production threshold and capacity. Compare to the old
        # materialized complement while keeping grid representatives fixed.
        n = data._CPU_REPRESENTATIVE_MIN_POINTS + 17
        x = (torch.rand((n, 3), generator=torch.Generator().manual_seed(27304)) - .5) * .7
        x[1::31] = x[::31][:len(x[1::31])]
        state = torch.get_rng_state().clone()
        def legacy_fill(n, representatives, count, generator):
            other = torch.ones(n, dtype=torch.bool)
            other[representatives] = False
            remaining = torch.arange(n)[other]
            return remaining[torch.randperm(len(remaining), generator=generator)[:count]]
        with patch.object(data, "_CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9), \
             patch.object(data, "_cpu_sparse_random_fill", side_effect=legacy_fill) as old:
            expected = data.spatial_sample(x, 8192, 32, 27305)
        with patch.object(data, "_CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9), \
             patch.object(data, "_cpu_sparse_random_fill",
                          wraps=data._cpu_sparse_random_fill) as draw:
            actual = data.spatial_sample(x, 8192, 32, 27305)
        self.assertEqual(old.call_count, 1)
        self.assertEqual(draw.call_count, 1)
        self.assertEqual(draw.call_args.args[0], n)
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    x[actual.indices].view(torch.int32)))
        self.assertEqual(actual.indices.unique().numel(), 8192)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_cpu_sparse_occupancy_selected_runs_and_source_ties(self):
        # Exact binary coordinates and a sparse box whose mixed-radix
        # rank exceeds uint32. All chosen runs retain source-order ties.
        res, seed = 4096, 27403
        grid = torch.tensor([[-1024 + 89*i, -1000 + 83*i, -900 + 71*i]
                             for i in range(24)], dtype=torch.float32)
        centers = (grid + .5) * 2 / res
        offset = torch.tensor([2.**-14, -2.**-15, 0.])
        rows = []
        for i, c in enumerate(centers):
            a, b = c - offset, c + offset
            rows.extend([c] if i % 3 == 0 else [a, b, a, b, c]
                        if i % 3 == 1 else [a, b, a])
        rows.extend([torch.tensor([-0., 0., 0.]), torch.tensor([0., -0., 0.])])
        x = torch.stack(rows)
        x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))]
        x = torch.cat((x, torch.full((1, 3), float("nan"))))
        mask = torch.ones(len(x), dtype=torch.bool)
        mask[-1] = False
        x = x.T.contiguous().T
        valid = mask.nonzero().flatten()
        cap = 3
        expected = valid[self.reference(x[valid].numpy(), cap, res, seed)]
        rank = data._cpu_grid_rank(data._sampling_grid(x[valid], res))
        self.assertGreater(int(rank.max()), (1 << 32) - 1)
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
             patch.object(data, "_stable_xyz_order",
                          side_effect=AssertionError("compact wide rank used XYZ sorts")), \
             patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
             patch.object(data, "_CPU_REPRESENTATIVE_MIN_POINTS", 1), \
             patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 4), \
             patch.object(data.np, "bincount",
                          side_effect=AssertionError("dense table for sparse ranks")), \
             patch.object(data, "_stable_ranked_point_order",
                          wraps=data._stable_ranked_point_order) as sort:
            actual = data.spatial_sample(x, cap, res, seed, mask)
        self.assertTrue(torch.equal(actual.indices, expected))
        self.assertTrue(actual.mask.all())
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    x[expected].view(torch.int32)))
        keys = torch.floor(x[valid] * res / 2).long()
        wanted = torch.floor(actual.points * res / 2).long()
        selected_rows = (keys[:, None] == wanted[None]).all(-1).any(-1)
        selected_count = int(selected_rows.sum())
        self.assertGreater(selected_count, cap)
        sort.assert_called_once()
        self.assertEqual(len(sort.call_args.args[0]), selected_count)
        self.assertLess(selected_count, len(valid))
        # This original draw can select only narrow ranks despite the
        # wide complete box. Choose a second local seed which includes
        # at least one wide rank and still admits a compact selected sort.
        ranks, counts = torch.unique(rank, sorted=True, return_counts=True)
        for wide_seed in range(100):
            draw = torch.randperm(len(ranks), generator=torch.Generator().manual_seed(
                wide_seed))[:cap]
            if (int(ranks[draw].max()) > 2**32-1
                    and cap < int(counts[draw].sum()) <= len(valid)//4):
                break
        else:
            self.fail("no wide compact draw in fixture")
        expected = valid[self.reference(x[valid].numpy(), cap, res, wide_seed)]
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
             patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
             patch.object(data, "_stable_xyz_order",
                          side_effect=AssertionError("compact wide rank used XYZ sorts")), \
             patch.object(data, "_cpu_packed_point_order",
                          wraps=data._cpu_packed_point_order) as packed:
            actual = data.spatial_sample(x, cap, res, wide_seed, mask)
        packed.assert_called_once()
        self.assertGreater(int(packed.call_args.args[1].max()), 2**32-1)
        self.assertLess(len(packed.call_args.args[0]), len(valid))
        self.assertTrue(torch.equal(actual.indices, expected))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    x[expected].view(torch.int32)))
        self.assertTrue(actual.mask.all())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_sparse_occupancy_singletons_and_fallbacks(self):
        res, seed = 4096, 27404
        # Sparse ordered ranks include the first and last possible run.
        centers = (torch.arange(-1024, 1024, 128).float() + .5) * 2 / res
        x = torch.stack((centers, centers, centers), dim=1)
        n = len(x)
        cap = 3
        selected = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:cap].sort().values
        extra = torch.ones(n, dtype=torch.bool)
        extra[selected] = False
        # Only unselected cells have duplicates. No XYZ sort or distance
        # is needed even though the whole scan is not singleton.
        cloud = torch.cat((x, x[extra]))
        state = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1):
            with patch.object(data, "_stable_ranked_point_order",
                              side_effect=AssertionError("singleton XYZ sort")), \
                 patch.object(data, "_grid_representatives",
                              side_effect=AssertionError("singleton distance")):
                actual = data.spatial_sample(cloud, cap, res, seed)
            self.assertTrue(torch.equal(actual.indices, selected))
            # Force one selected cell to contain most of the input.
            # The sparse trial must decline it, without consuming global RNG
            # or changing the old complete-sort/representative semantics.
            skew = torch.cat((x, x[selected[:1]].repeat(128, 1)))
            for points, capacity in ((cloud, n), (skew, cap), (cloud, len(cloud)+1)):
                with self.subTest(capacity=capacity, size=len(points)):
                    with patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 10**9):
                        expected = data.spatial_sample(points, capacity, res, seed)
                    with patch.object(data, "_stable_ranked_point_order",
                                      wraps=data._stable_ranked_point_order) as sort:
                        actual = data.spatial_sample(points, capacity, res, seed)
                    sort.assert_called_once()
                    self.assertEqual(len(sort.call_args.args[0]), len(points))
                    self.assertTrue(torch.equal(actual.indices, expected.indices))
                    self.assertTrue(torch.equal(actual.mask, expected.mask))
                    self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                expected.points.view(torch.int32)))

            # Under-capacity occupied count but sparse low-density input:
            # after the rank-only trial, exact original random fill.
            under = x[:4].repeat(64, 1)
            with patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 10**9):
                expected = data.spatial_sample(under, 7, res, seed)
            actual = data.spatial_sample(under, 7, res, seed)
            self.assertTrue(torch.equal(actual.indices, expected.indices))
            self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                        expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_cpu_sparse_occupancy_default_large_scan(self):
        # Actual threshold, default input capacity and a legal finer grid.
        # Compare against the complete stable-sort path, not a fake sampler.
        n = data._CPU_SPARSE_OCCUPANCY_MIN_POINTS + 17
        x = (torch.rand((n, 3), generator=torch.Generator().manual_seed(27401)) - .5) * 1.8
        x[1::23] = x[::23][:len(x[1::23])]
        state = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 10**9):
            expected = data.spatial_sample(x, 8192, 512, 27402)
        with patch.object(data, "_stable_ranked_point_order",
                          wraps=data._stable_ranked_point_order) as sort:
            actual = data.spatial_sample(x, 8192, 512, 27402)
        sort.assert_called_once()
        self.assertLessEqual(len(sort.call_args.args[0]), n // 4)
        self.assertGreater(len(sort.call_args.args[0]), 8192)
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    x[actual.indices].view(torch.int32)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))


    def test_cpu_indexed_long_run_physical_order(self):
        # Source IDs are a gapped subsequence, not an already gathered
        # XYZ bank. Stable numeric zero and duplicate identities matter.
        g = torch.Generator().manual_seed(30001)
        cloud = torch.randint(-5, 6, (409, 3), generator=g).float() / 8
        cloud[::7] = 0
        cloud[::14, 0] = -0.
        source = torch.arange(0, len(cloud), 2)
        before = torch.get_rng_state().clone()
        for late_subnormal in (False, True):
            if late_subnormal:
                cloud[source[-1], 0] = torch.tensor(
                    1, dtype=torch.int32).view(torch.float32)
            expected = source[data._stable_xyz_order(cloud[source])]
            with patch.object(data, "_CPU_PACKED_ORDER_BLOCK_POINTS", 17), \
                 patch.object(data, "_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS", 1):
                packed = data._cpu_packed_point_order(cloud, None, source=source)
                if late_subnormal:
                    self.assertIsNone(packed)
                else:
                    self.assertTrue(torch.equal(source[packed], expected))
                actual = data._cpu_long_run_physical_order(cloud, source)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(cloud[actual].view(torch.int32),
                                        cloud[expected].view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_long_run_fill_touched_and_untouched_ordinals(self):
        # Two overlong runs separated by short and singleton cells.
        # Draws may touch neither, either, or both. Verify exact output
        # positions and branch selection against the explicit complement.
        res = 32
        keys = torch.tensor([[-2, 0, 0], [-1, 0, 0], [0, 0, 0],
                             [1, 0, 0], [2, 0, 0], [3, 0, 0]])
        centers = (keys.float() + .5) * 2 / res
        sizes = [19, 4, 1, 17, 6, 1]
        cloud = centers.repeat_interleave(torch.tensor(sizes), dim=0)
        cloud[::3, 0] += 1 / (4 * res)
        cloud[1::3, 0] -= 1 / (4 * res)
        cloud[::5, 1] += 1 / (8 * res)
        cloud = cloud[torch.randperm(len(cloud), generator=
                      torch.Generator().manual_seed(30002))]
        grid = data._sampling_grid(cloud, res)
        rank = data._cpu_grid_rank(grid)
        integer_order = torch.argsort(rank, stable=True)
        first = data._cpu_sorted_grid_offsets(grid, integer_order, rank)
        lengths = torch.diff(first, append=first.new_tensor([len(cloud)]))
        self.assertEqual(lengths.tolist(), sizes)
        physical = data._stable_point_order(cloud, grid, packed_rank=rank)
        groups = torch.repeat_interleave(torch.arange(len(sizes)), lengths)
        reps = data._grid_representatives(
            cloud[physical], (grid[physical].float()+.5)*2/res, groups, len(sizes))
        keep = torch.ones(len(cloud), dtype=torch.bool)
        keep[reps] = False
        complement = torch.arange(len(cloud))[keep]
        prefix = (lengths - 1).cumsum(0)
        cases = set()
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 8), \
             patch.object(data, "_CPU_PACKED_ORDER_BLOCK_POINTS", 5), \
             patch.object(data, "_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS", 1):
            for fill in (1, 3, 9, len(complement)):
                for seed in range(30003, 30019):
                    draws = torch.randperm(len(complement), generator=
                              torch.Generator().manual_seed(seed))[:fill]
                    touched = set(torch.searchsorted(prefix, draws, right=True).tolist())
                    long_touched = touched.intersection((0, 3))
                    cases.add(tuple(sorted(long_touched)))
                    expected = physical[torch.cat((reps, complement[draws])).sort().values]
                    with patch.object(data, "_cpu_long_run_physical_order",
                                      wraps=data._cpu_long_run_physical_order) as sort_long, \
                         patch.object(data, "_cpu_unsorted_large_grid_representative",
                                      wraps=data._cpu_unsorted_large_grid_representative) as reduce_long:
                        actual = data._cpu_sort_complete_grid_run_blocks(
                            cloud, grid, integer_order, first, lengths, res,
                            fill=fill, seed=seed)
                    self.assertEqual(sort_long.call_count, len(long_touched))
                    self.assertEqual(reduce_long.call_count, 2-len(long_touched))
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertEqual(actual.unique().numel(), len(sizes)+fill)
        self.assertEqual(cases, {(), (0,), (3,), (0, 3)})
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_unsorted_long_run_exact_representative(self):
        # A long integer run need not be in physical order. Its global
        # admission scale must include every near coordinate; per-chunk
        # refinement and lexicographic tie breaking must match the original
        # complete XYZ sorter, including repeated source identities.
        center = torch.full((3,), 1/32)
        previous = torch.nextafter(center[0], torch.tensor(-float("inf")))
        pairs = (
            torch.tensor([[previous.item(), .01, .02],
                          [center[0].item(), .01, .02]]),
            torch.tensor([[.026985999196767807, .015474237501621246,
                           .03189665824174881],
                          [.026986001059412956, .015474236570298672,
                           .03189665824174881]]),
            torch.tensor([[.015625, .0390625, .03125],
                          [.0390625, .015625, .03125]]),
            torch.tensor([[.03125, .015625, .03125],
                          [.03125, .03125, .015625]]),
        )
        far = torch.tensor([[.061, .061, .061]])
        outside = torch.tensor([[-.5, -.5, -.5], [.5, .5, .5]])
        before = torch.get_rng_state().clone()
        kernel = data.spatial_squared_distance_key
        for pair in pairs:
            # Smaller XYZ and/or physically nearer candidates can first
            # occur in later blocks; duplicate families straddle chunks.
            points = torch.cat((outside[:1], far.repeat(4, 1),
                                pair[1:2].repeat(7, 1),
                                pair[:1].repeat(9, 1), outside[1:],
                                pair.repeat((5, 1)), far))
            grid = data._sampling_grid(points, 32)
            rank = data._cpu_grid_rank(grid)
            integer_order = torch.argsort(rank, stable=True)
            full_order = data._stable_point_order(points, grid, packed_rank=rank)
            member = (grid == 0).all(-1)
            first = int((rank[integer_order] < rank[member][0]).sum())
            length = int(member.sum())
            expected = min(member.nonzero(as_tuple=True)[0].tolist(),
                           key=lambda i: (float((points[i].double() -
                                                center.double()).square().sum()),
                                          tuple(points[i].tolist()), i))
            sizes = []
            powers = []

            def observe_key(x, centers, power):
                sizes.append(len(x))
                powers.append(power.clone())
                return kernel(x, centers, power)

            with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 5), \
                 patch.object(data, "_GRID_REFINEMENT_CHUNK", 3), \
                 patch.object(data, "_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS", 1), \
                 patch.object(data, "spatial_squared_distance_key", side_effect=observe_key):
                pos = data._cpu_unsorted_large_grid_representative(
                    points, grid, integer_order, first, length, 32)
            self.assertEqual(int(integer_order[pos]), expected)
            self.assertGreater(len(sizes), 1)
            self.assertLessEqual(max(sizes), 3)
            # Exact duplicates within a refinement workset are removed,
            # but cross-workset families may be evaluated again.
            self.assertLess(sum(sizes), 26)
            self.assertEqual(torch.cat(powers).unique().numel(), 1)
            with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 5):
                reference = data._cpu_large_grid_representative(
                    points, grid, full_order, first, length, 32)
            self.assertEqual(int(full_order[reference]), expected)

        # Single numeric near family, signed zero, and non-near rows.
        # The earliest source keeps its stored sign; no compensated key.
        same = torch.tensor([[-0., .03125, .03125],
                             [0., .03125, .03125]])
        # These zero-x candidates need the other coordinates at center;
        # the distant row has a larger squared distance.
        points = torch.cat((far.repeat(6, 1), same.repeat((9, 1))))
        grid = data._sampling_grid(points, 32)
        order = torch.arange(len(points))
        with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 5), \
             patch.object(data, "spatial_squared_distance_key",
                          side_effect=AssertionError("single near family refined")):
            result = data._cpu_unsorted_large_grid_representative(
                points, grid, order, 0, len(points), 32)
        self.assertEqual(result, 6)
        self.assertEqual(points[result, 0].view(torch.int32).item(), -2147483648)

        # A subnormal coordinate uses the existing numeric sort rather
        # than imposing a new word-order/equality rule. Match the complete
        # physical-order kernel, not an arbitrary higher-precision tie rule.
        sub = torch.tensor(1, dtype=torch.int32).view(torch.float32)
        points = torch.cat((same.repeat((5, 1)),
                            torch.stack((sub, center[1], center[2]))[None],
                            same.repeat((5, 1))))
        grid = data._sampling_grid(points, 32)
        order = torch.arange(len(points))
        full_order = data._stable_point_order(points, grid, packed_rank=None)
        with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 5), \
             patch.object(data, "_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS", 1):
            pos = data._cpu_unsorted_large_grid_representative(
                points, grid, order, 0, len(points), 32)
            expected = data._cpu_large_grid_representative(
                points, grid, full_order, 0, len(points), 32)
        self.assertEqual(int(order[pos]), int(full_order[expected]))
        # A later bad block must not be hidden by an earlier finite winner.
        bad = torch.cat((center.repeat(9, 1), torch.tensor([[1e20, 0., 0.]])))
        with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 5), \
             patch.object(data, "spatial_squared_distance_key",
                          side_effect=AssertionError("refinement before finite gate")):
            with self.assertRaisesRegex(data.DataError, "non-finite distance"):
                data._cpu_unsorted_large_grid_representative(
                    bad, torch.zeros_like(bad, dtype=torch.long),
                    torch.arange(len(bad)), 0, len(bad), 32)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_unsorted_long_run_production_selectors(self):
        # Actual raw scan size and normal network capacity. Dense and
        # sparse encodable equal-capacity scans reject real near budgets.
        # Dense over-capacity retains the original occupied-grid draw.
        # Wide unencodable grids reuse integer discovery without a rank.
        from itertools import permutations, product

        cap, seed = 8192, 29901
        before = torch.get_rng_state().clone()
        cases = (("dense-equal", 32, cap), ("dense-over", 32, 9000),
                 ("sparse-equal", 4096, cap), ("wide-equal", 2**24, cap))
        for label, res, count in cases:
            with self.subTest(selector=label):
                wide = label.startswith("wide")
                ids = torch.arange(count - 2 if wide else count)
                if label.startswith("dense"):
                    keys = torch.stack((ids//1024-16, ids//32%32-16,
                                        ids%32-16), -1)
                elif label.startswith("sparse"):
                    keys = torch.stack(((ids//100-50)*31, (ids%100-50)*31,
                                        ids*37%3000-1500), -1)
                else:
                    keys = torch.stack((ids//128-60, ids%128-64, ids%7-3), -1)
                centers = (keys.float()+.5)*2/res
                shifts = torch.tensor([[a*s, b*t, c*u]
                                       for a,b,c in permutations((1,2,3))
                                       for s,t,u in product((-1,1), repeat=3)],
                                      dtype=torch.float32)/(8*res)
                per = 25
                cloud = (centers[:, None]+shifts[:per]).reshape(-1, 3)
                # Make the overlong grid one of the actual selected ranks.
                long_slot = (int(torch.randperm(count, generator=
                             torch.Generator().manual_seed(seed))[:cap].min())
                             if count > cap else 0)
                cloud = torch.cat((cloud,
                                   (centers[long_slot]+shifts[:per]).repeat(2800,1)))
                if wide:
                    cloud = torch.cat((cloud, torch.tensor(
                        [[-.75, -.75, -.75], [.75, .75, .75]])))
                cloud = cloud[torch.randperm(len(cloud), generator=
                              torch.Generator().manual_seed(29902))]
                # Noncontiguous input and mask-excluded nonfinite record.
                cloud = torch.cat((cloud[:17], torch.full((1,3), float("nan")),
                                   cloud[17:])).T.contiguous().T
                mask = torch.ones(len(cloud), dtype=torch.bool)
                mask[17] = False
                valid = cloud[mask]
                rank = data._cpu_grid_rank(data._sampling_grid(valid, res))
                if wide:
                    self.assertIsNone(rank)
                elif label.startswith("sparse"):
                    self.assertGreater(int(rank.max()), 4*len(valid))
                else:
                    self.assertLess(int(rank.max()), 4*len(valid))
                # Independent full numerical sort with original complete
                # sorted-run representative semantics, not the new reducer.
                with patch.object(data, "_CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_UNENCODABLE_SELECTION_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed, mask)
                original_sort = data._stable_ranked_point_order
                sizes = []

                def observe_sort(x, rank, **kwargs):
                    sizes.append(len(x))
                    return original_sort(x, rank, **kwargs)

                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("whole-scan physical sort")), \
                     patch.object(data, "_cpu_unsorted_large_grid_representative",
                                  wraps=data._cpu_unsorted_large_grid_representative) as long, \
                     patch.object(data, "_stable_ranked_point_order", side_effect=observe_sort), \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                    actual = data.spatial_sample(cloud, cap, res, seed, mask)
                long.assert_called_once()
                self.assertEqual(long.call_args.args[4], 70025)
                self.assertGreater(len(sizes), 1)
                self.assertLessEqual(max(sizes), data._CPU_REPRESENTATIVE_BLOCK_POINTS)
                self.assertEqual([c.args[0] for c in draw.call_args_list],
                                 [count] if count > cap else [])
                self.assertEqual(actual.indices.unique().numel(), cap)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(actual.mask.all())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_dense_complete_run_fallback_default_capacity(self):
        # Production default resolution and capacity. Spread occupied
        # cells through a dense rank box with holes; every selected run
        # is complete even though source order is shuffled. Distinct
        # equal-distance coordinates cause actual near-budget rejection.
        from itertools import permutations, product

        res, cap, seed = 32, 8192, 29801
        shifts = torch.tensor([[a*s, b*t, c*u]
                               for a,b,c in permutations((1,2,3))
                               for s,t,u in product((-1,1), repeat=3)],
                              dtype=torch.float32)/(8*res)
        before = torch.get_rng_state().clone()
        for count, per, near_calls in ((6000, 45, 0), (8192, 33, 1),
                                       (9000, 33, 1), (10000, 27, 0),
                                       (8000, 34, 1)):
            with self.subTest(count=count):
                ids = torch.arange(count)*3 % (32**3)
                keys = torch.stack((ids//1024-16, ids//32%32-16,
                                    ids%32-16), dim=-1)
                centers = (keys.float()+.5)*2/res
                cloud = (centers[:, None]+shifts[:per]).reshape(-1, 3)
                # Duplicate identities also belong to the exact complement.
                cloud[1::per] = cloud[::per]
                cloud = cloud[torch.randperm(len(cloud), generator=
                              torch.Generator().manual_seed(29802))]
                cloud = torch.cat((cloud[:19], torch.full((1, 3), float("nan")),
                                   cloud[19:])).T.contiguous().T
                mask = torch.ones(len(cloud), dtype=torch.bool)
                mask[19] = False
                valid = cloud[mask]
                rank = data._cpu_grid_rank(data._sampling_grid(valid, res))
                self.assertIsNotNone(rank)
                self.assertLess(int(rank.max()), min(
                    data._CPU_GRID_OCCUPANCY_MAX_CELLS, 4*len(valid)))
                self.assertEqual(torch.unique(rank).numel(), count)
                # Independent original numeric whole-scan sorter and
                # original full-boundary/complement path.
                with patch.object(data, "_CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_SORTED_RUN_SELECTION_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed, mask)
                original = data._stable_ranked_point_order
                sizes = []

                def observe(points, rank, **kwargs):
                    sizes.append(len(points))
                    return original(points, rank, **kwargs)

                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("whole-scan XYZ sort")), \
                     patch.object(data, "_cpu_materialize_selected_blocks",
                                  side_effect=AssertionError("complete source bank")), \
                     patch.object(data, "_cpu_sparse_random_fill",
                                  side_effect=AssertionError("global physical complement")), \
                     patch.object(data, "_cpu_dense_complete_run_fallback",
                                  wraps=data._cpu_dense_complete_run_fallback) as fallback, \
                     patch.object(data, "_cpu_sort_complete_grid_run_blocks",
                                  wraps=data._cpu_sort_complete_grid_run_blocks) as finish, \
                     patch.object(data, "_cpu_selected_near_from_blocks",
                                  wraps=data._cpu_selected_near_from_blocks) as near, \
                     patch.object(data, "_stable_ranked_point_order", side_effect=observe), \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                    actual = data.spatial_sample(cloud, cap, res, seed, mask)
                fallback.assert_called_once()
                finish.assert_called_once()
                self.assertEqual(near.call_count, near_calls)
                self.assertGreater(len(sizes), 1)
                self.assertLessEqual(max(sizes), data._CPU_REPRESENTATIVE_BLOCK_POINTS)
                self.assertEqual(sum(sizes), min(count, cap)*per)
                expected_draws = ([len(valid)-count] if count < cap else
                                  [count] if count > cap else [])
                self.assertEqual([c.args[0] for c in draw.call_args_list], expected_draws)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertEqual(actual.indices.unique().numel(), cap)
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            cloud[actual.indices].view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(actual.mask.all())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_dense_complete_run_fallback_rejection_and_near_priority(self):
        res, cap, seed = 32, 8192, 29803
        ids = torch.arange(cap)
        keys = torch.stack((ids//1024-16, ids//32%32-16,
                            ids%32-16), dim=-1)
        centers = (keys.float()+.5)*2/res
        before = torch.get_rng_state().clone()
        # Equal-capacity near admission succeeds with repeated coordinates;
        # don't allocate a stable integer permutation in that case.
        easy = centers.repeat((33, 1))
        with patch.object(data, "_cpu_dense_complete_run_fallback",
                          side_effect=AssertionError("near priority lost")), \
             patch.object(data, "_stable_point_order",
                          side_effect=AssertionError("whole-scan sort")):
            selected = data.spatial_sample(easy, cap, res, seed)
        self.assertTrue(torch.equal(selected.indices, ids))

        # Large under-capacity deficit, with one run longer than the
        # physical block. Only its actual complement draws require local
        # physical ordering; the original whole-scan sort is unnecessary.
        crowded = torch.cat((centers[:5000].repeat((40, 1)),
                             centers[:1].repeat(70000, 1)))
        crowded = crowded[torch.randperm(len(crowded), generator=
                            torch.Generator().manual_seed(29804))]
        with patch.object(data, "_CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9):
            expected = data.spatial_sample(crowded, cap, res, seed)
        with patch.object(data, "_stable_point_order",
                          side_effect=AssertionError("whole-scan physical sort")), \
             patch.object(data, "_cpu_long_run_physical_order",
                          wraps=data._cpu_long_run_physical_order) as long_sort, \
             patch.object(torch, "randperm", wraps=torch.randperm) as draw:
            actual = data.spatial_sample(crowded, cap, res, seed)
        long_sort.assert_called_once()
        self.assertEqual(long_sort.call_args.args[1].numel(), 70040)
        self.assertEqual([c.args[0] for c in draw.call_args_list],
                         [len(crowded)-5000])
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_sparse_complete_run_fallback_actual_scan(self):
        # The real sparse rank box is encodable, but far too large for a
        # dense histogram. Distinct equidistant coordinates defeat the
        # bounded near budget; a large deficit or insufficient selected
        # population also declines admission without trying geometry.
        from itertools import permutations, product

        res, cap, seed = 4096, 8192, 29701
        offsets = torch.tensor([[a*s, b*t, c*u]
                                for a,b,c in permutations((1,2,3))
                                for s,t,u in product((-1,1), repeat=3)],
                               dtype=torch.float32) / (8*res)
        before = torch.get_rng_state().clone()
        for count, per, near_calls in ((6000, 45, 0), (8192, 33, 1),
                                       (9000, 33, 1), (10000, 27, 0)):
            with self.subTest(occupied=count):
                ids = torch.arange(count)
                keys = torch.stack(((ids//100-45)*41, (ids%100-50)*37,
                                    ids*43%4000-2000), dim=-1)
                centers = (keys.float()+.5)*2/res
                cloud = (centers[:, None]+offsets[:per]).reshape(-1, 3)
                # Equal points are independent source records, including
                # those eligible for random complement fill.
                cloud[1::per] = cloud[::per]
                cloud = cloud[torch.randperm(len(cloud), generator=
                              torch.Generator().manual_seed(29702))]
                cloud = torch.cat((cloud[:19], torch.full((1, 3), float("nan")),
                                   cloud[19:])).T.contiguous().T
                mask = torch.ones(len(cloud), dtype=torch.bool)
                mask[19] = False
                valid = cloud[mask]
                rank = data._cpu_grid_rank(data._sampling_grid(valid, res))
                self.assertIsNotNone(rank)
                self.assertGreater(int(rank.max()), 2**32)
                self.assertEqual(torch.unique(rank).numel(), count)
                # Independent whole-scan numeric sort and full offset
                # reference, not the new helper with the same mapping.
                with patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_SORTED_RUN_SELECTION_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed, mask)
                sizes = []
                original = data._stable_ranked_point_order

                def observe(points, rank, **kwargs):
                    sizes.append(len(points))
                    return original(points, rank, **kwargs)

                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("whole-scan physical sort")), \
                     patch.object(data, "_cpu_expand_selected_runs",
                                  side_effect=AssertionError("full selected bank")), \
                     patch.object(data, "_cpu_sparse_random_fill",
                                  side_effect=AssertionError("full physical complement")), \
                     patch.object(data, "_cpu_sort_complete_grid_run_blocks",
                                  wraps=data._cpu_sort_complete_grid_run_blocks) as finish, \
                     patch.object(data, "_cpu_selected_near_from_blocks",
                                  wraps=data._cpu_selected_near_from_blocks) as near, \
                     patch.object(data, "_stable_ranked_point_order",
                                  side_effect=observe), \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                    actual = data.spatial_sample(cloud, cap, res, seed, mask)
                finish.assert_called_once()
                self.assertEqual(near.call_count, near_calls)
                self.assertGreater(len(sizes), 1)
                self.assertLessEqual(max(sizes), data._CPU_REPRESENTATIVE_BLOCK_POINTS)
                self.assertEqual(sum(sizes), min(cap, count)*per)
                expected_draws = ([len(valid)-count] if count < cap else
                                  [count] if count > cap else [])
                self.assertEqual([c.args[0] for c in draw.call_args_list], expected_draws)
                self.assertEqual(actual.indices.unique().numel(), cap)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            cloud[actual.indices].view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_sparse_complete_run_fallback_overlong_and_under_rejection(self):
        # A drawn overlong cell uses a local physical sort, not a global
        # fallback. A separate short-run case really rejects near admission
        # for a small deficit and fills from the exact original population.
        from itertools import permutations, product

        res, cap, seed = 4096, 8192, 29703
        offsets = torch.tensor([[a*s, b*t, c*u]
                                for a,b,c in permutations((1,2,3))
                                for s,t,u in product((-1,1), repeat=3)],
                               dtype=torch.float32)/(8*res)
        before = torch.get_rng_state().clone()
        for count, per, long_run in ((6000, 33, True), (8000, 33, False)):
            with self.subTest(overlong=long_run):
                ids = torch.arange(count)
                keys = torch.stack(((ids//100-40)*41, (ids%100-50)*37,
                                    ids*43%4000-2000), dim=-1)
                centers = (keys.float()+.5)*2/res
                cloud = (centers[:, None]+offsets[:per]).reshape(-1,3)
                if long_run:
                    cloud = torch.cat((cloud, centers[:1].repeat(70000,1)))
                cloud = cloud[torch.randperm(len(cloud), generator=
                              torch.Generator().manual_seed(29704))]
                rank = data._cpu_grid_rank(data._sampling_grid(cloud, res))
                self.assertGreater(int(rank.max()), 2**32)
                with patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_SORTED_RUN_SELECTION_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed)
                with patch.object(data, "_stable_point_order",
                                  wraps=data._stable_point_order) as full, \
                     patch.object(data, "_cpu_sort_complete_grid_run_blocks",
                                  wraps=data._cpu_sort_complete_grid_run_blocks) as finish, \
                     patch.object(data, "_cpu_selected_near_from_blocks",
                                  wraps=data._cpu_selected_near_from_blocks) as near, \
                     patch.object(data, "_cpu_long_run_physical_order",
                                  wraps=data._cpu_long_run_physical_order) as long_sort, \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                    actual = data.spatial_sample(cloud, cap, res, seed)
                full.assert_not_called()
                finish.assert_called_once()
                self.assertEqual(long_sort.call_count, int(long_run))
                if long_run:
                    self.assertEqual(long_sort.call_args.args[1].numel(), 70033)
                self.assertEqual(near.call_count, int(not long_run))
                draw.assert_called_once()
                self.assertEqual(draw.call_args.args[0], len(cloud)-count)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_sparse_rank_run_selection_exact_ordinals(self):
        # Long runs span blocks with zero changes, a change can be exactly
        # on a block edge, and the final run can be a singleton. Compare
        # against independent Python integer run boundaries for wide ranks.
        before = torch.get_rng_state().clone()
        generator = torch.Generator().manual_seed(29001)
        cases = ((1,), (1, 1, 1, 1, 1, 1, 1),
                 (1, 3, 13, 1, 8, 2, 1, 4, 1),
                 (22, 1, 1, 1, 19, 1))
        for lengths0 in cases:
            n = sum(lengths0)
            m = len(lengths0)
            starts = [0]
            for length in lengths0[:-1]:
                starts.append(starts[-1] + length)
            keys = [0] + [2**53 + j for j in range(1, m)]
            if m > 1:
                keys[-1] = (1 << 63) - 1
            sorted_keys = torch.repeat_interleave(
                torch.tensor(keys, dtype=torch.int64), torch.tensor(lengths0))
            perm = torch.randperm(n, generator=generator)
            # Noncontiguous views with nonzero storage offset; exact ranks
            # differ above FP64's exact-integer range.
            backing = torch.empty((n, 3), dtype=torch.int64)
            rank = backing[:, 1]
            rank.copy_(sorted_keys[perm])
            order_backing = torch.empty((n, 2), dtype=torch.int64)
            order = order_backing[:, 1]
            order.copy_(torch.argsort(rank, stable=True))
            for block in (1, 4, 7, 100):
                for cap in sorted({1, max(1, m//2), m, m+2}):
                    for seed in (0, 3, 29002):
                        with self.subTest(lengths=lengths0, block=block,
                                          cap=cap, seed=seed):
                            expected = (torch.randperm(
                                m, generator=torch.Generator().manual_seed(seed)
                            )[:cap].sort().values.tolist() if m > cap
                                else list(range(m)))
                            with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", block), \
                                 patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                                count, first, lengths = data._cpu_sparse_rank_run_selection(
                                    rank, order, cap, seed)
                            self.assertEqual(count, m)
                            self.assertEqual(first.tolist(), [starts[j] for j in expected])
                            self.assertEqual(lengths.tolist(), [lengths0[j] for j in expected])
                            self.assertEqual(first.dtype, torch.int64)
                            self.assertEqual(lengths.dtype, torch.int64)
                            self.assertEqual(draw.call_count, int(m > cap))
                            if m > cap:
                                self.assertEqual(draw.call_args.args[0], m)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_sparse_rank_run_selection_default_capacity(self):
        # Wide sparse normalized scans with hundreds of thousands of
        # occupied ranks. Compare actual source identities and sampled bits
        # with the complete stable sort, including real duplicate records.
        cap, count, res, seed = 8192, 330017, 4096, 29004
        g = torch.Generator().manual_seed(29003)
        ids = torch.arange(count)
        keys = torch.stack(((ids//65536)*360-900,
                            ((ids//256)%256)*7-900,
                            (ids%256)*7-900), -1)
        centers = (keys.float()+.5)*2/res
        for duplicates in (False, True):
            with self.subTest(duplicates=duplicates):
                cloud = centers
                if duplicates:
                    extras = centers[torch.randint(0, count, (70001,), generator=g)]
                    extras[::2] += torch.tensor([.125, -.125, 0.])/res
                    cloud = torch.cat((centers, extras))
                cloud = cloud[torch.randperm(len(cloud), generator=g)]
                if duplicates:
                    # Masked-out invalid record must never enter run counts.
                    cloud = torch.cat((cloud[:11], torch.full((1, 3), float("nan")),
                                       cloud[11:])).T.contiguous().T
                    mask = torch.ones(len(cloud), dtype=torch.bool)
                    mask[11] = False
                    valid = cloud[mask]
                else:
                    mask = None
                    valid = cloud
                rank = data._cpu_grid_rank(data._sampling_grid(valid, res))
                self.assertGreater(int(rank.max()), 2**32)
                self.assertEqual(torch.unique(rank).numel(), count)
                before = torch.get_rng_state().clone()
                with patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_SORTED_RUN_SELECTION_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed, mask)
                with patch.object(data, "_cpu_sorted_grid_offsets",
                                  side_effect=AssertionError("full offset bank")), \
                     patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("whole-scan XYZ sort")), \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw, \
                     patch.object(data, "_cpu_sparse_rank_run_selection",
                                  wraps=data._cpu_sparse_rank_run_selection) as select:
                    actual = data.spatial_sample(cloud, cap, res, seed, mask)
                select.assert_called_once()
                draw.assert_called_once()
                self.assertEqual(draw.call_args.args[0], count)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(actual.mask.all())
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            cloud[actual.indices].view(torch.int32)))
                self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_full_sort_run_selection_exact_grid_keys(self):
        # The mixed-radix product cannot be represented in signed int64.
        # Compare each axis exactly even at the endpoints and above 2**53.
        lo, hi = -(1 << 63), (1 << 63) - 1
        keys0 = [(lo, hi, hi), (lo + 1, lo, lo),
                 (0, lo, lo), (0, lo, lo + 1),
                 (0, lo + 1, lo), (0, hi, hi),
                 (hi, lo, lo), (hi, lo, lo + 1), (hi, hi, hi)]
        lengths0 = [1, 3, 13, 1, 8, 2, 1, 4, 1]
        first0 = np.cumsum([0] + lengths0[:-1]).tolist()
        m, n = len(keys0), sum(lengths0)
        generator = torch.Generator().manual_seed(29201)
        before = torch.get_rng_state().clone()
        sorted_keys = torch.repeat_interleave(
            torch.tensor(keys0, dtype=torch.int64), torch.tensor(lengths0), dim=0)
        shuffle = torch.randperm(n, generator=generator)
        # Noncontiguous grid and permutation views.
        grid = torch.empty((n, 6), dtype=torch.int64)[:, 1::2]
        grid.copy_(sorted_keys[shuffle])
        order = torch.empty((n, 2), dtype=torch.long)[:, 1]
        order.copy_(torch.argsort(shuffle, stable=True))
        self.assertIsNone(data._cpu_grid_rank(grid))
        for block in (1, 4, 7, 100):
            for capacity in (1, 4, m, m + 2):
                for seed in (0, 29202):
                    with self.subTest(block=block, capacity=capacity, seed=seed):
                        expected = (torch.randperm(
                            m, generator=torch.Generator().manual_seed(seed)
                        )[:capacity].sort().values.tolist() if m > capacity
                            else list(range(m)))
                        with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", block), \
                             patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                            count, first, lengths = data._cpu_sorted_run_selection(
                                grid, order, capacity, seed)
                        self.assertEqual(count, m)
                        self.assertEqual(first.tolist(), [first0[j] for j in expected])
                        self.assertEqual(lengths.tolist(), [lengths0[j] for j in expected])
                        self.assertEqual(first.dtype, torch.int64)
                        self.assertEqual(lengths.dtype, torch.int64)
                        self.assertEqual(draw.call_count, int(m > capacity))
                        if m > capacity:
                            self.assertEqual(draw.call_args.args[0], m)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_full_sort_run_selection_wide_normalized_scan(self):
        # Real full-sort fallback, not a mock of rank admission: the two
        # outer points make the observed grid box wider than int64 can
        # encode while all input coordinates remain normalized.
        capacity, res, seed = 8192, 2**24, 29203
        generator = torch.Generator().manual_seed(29204)
        ids = torch.arange(300017)
        keys = torch.stack((ids // 1024 - 150, ids % 1024 - 512,
                            ids % 17 - 8), dim=-1)
        centers = (keys.float() + .5) * 2 / res
        outer = torch.tensor([[-.75, -.75, -.75], [.75, .75, .75]])
        before = torch.get_rng_state().clone()
        for duplicates in (False, True):
            with self.subTest(duplicates=duplicates):
                cloud = torch.cat((centers, outer))
                if duplicates:
                    extras = centers[torch.randint(
                        0, len(centers), (70001,), generator=generator)].clone()
                    extras[::2] += torch.tensor([.125, -.125, 0.]) * 2 / res
                    cloud = torch.cat((cloud, extras))
                cloud = cloud[torch.randperm(len(cloud), generator=generator)]
                if duplicates:
                    cloud = torch.cat((cloud[:11], torch.full((1, 3), float("nan")),
                                       cloud[11:])).T.contiguous().T
                    mask = torch.ones(len(cloud), dtype=torch.bool)
                    mask[11] = False
                    valid = cloud[mask]
                else:
                    mask, valid = None, cloud
                self.assertIsNone(data._cpu_grid_rank(data._sampling_grid(valid, res)))
                with patch.object(data, "_CPU_UNENCODABLE_SELECTION_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_SORTED_RUN_SELECTION_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9), \
                     patch.object(data, "_cpu_sorted_grid_offsets",
                                  wraps=data._cpu_sorted_grid_offsets) as old_offsets:
                    expected = data.spatial_sample(cloud, capacity, res, seed, mask)
                old_offsets.assert_called_once()
                with patch.object(data, "_CPU_UNENCODABLE_SELECTION_MIN_POINTS", 10**9), \
                     patch.object(data, "_cpu_sorted_grid_offsets",
                                  side_effect=AssertionError("full boundary bank")), \
                     patch.object(data, "_cpu_sorted_run_selection",
                                  wraps=data._cpu_sorted_run_selection) as select, \
                     patch.object(data, "_cpu_grid_rank",
                                  wraps=data._cpu_grid_rank) as rank_build, \
                     patch.object(data, "_cpu_packed_point_order",
                                  wraps=data._cpu_packed_point_order) as packed, \
                     patch.object(data, "_stable_xyz_order",
                                  side_effect=AssertionError("old wide sorter")), \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                    actual = data.spatial_sample(cloud, capacity, res, seed, mask)
                rank_build.assert_called_once()
                packed.assert_called_once()
                self.assertIsNone(packed.call_args.args[1])
                select.assert_called_once()
                self.assertEqual(select.call_args.args[0].shape, valid.shape)
                draw.assert_called_once()
                self.assertEqual(draw.call_args.args[0], len(centers) + 2)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(actual.mask.all())
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            cloud[actual.indices].view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


    def test_cpu_unencodable_selected_runs_actual_scan(self):
        # The production threshold and capacity are intentional. The
        # observed grid box is unencodable, but every physical row is
        # normalized. Preserve duplicate identities and nontrivial cell
        # competition after masking a nonfinite padding row.
        n, cap, res, seed = 300019, 8192, 2**24, 29401
        g = torch.Generator().manual_seed(29402)
        ids = torch.arange(n)
        keys = torch.stack((ids // 1024 - 150, ids % 1024 - 512,
                            ids % 17 - 8), dim=-1)
        centers = (keys.float() + .5) * 2 / res
        outer = torch.tensor([[-.75, -.75, -.75], [.75, .75, .75]])
        before = torch.get_rng_state().clone()
        for competing in (False, True):
            with self.subTest(competing=competing):
                cloud = torch.cat((centers, outer))
                if competing:
                    extra = centers[torch.randint(0, n, (85003,), generator=g)].clone()
                    # Exact duplicate and closer/farther and equidistant
                    # coordinate contenders; no record may be truncated.
                    extra[1::3] += torch.tensor([.25, 0., 0.]) * 2 / res
                    extra[2::3] -= torch.tensor([.25, 0., 0.]) * 2 / res
                    # Additional cells with two equidistant noncentral
                    # contenders. Keep both complete records and let
                    # the original physical order break the tie.
                    cloud[:n:13] += torch.tensor([.25, 0., 0.]) * 2 / res
                    tie = centers[::13] - torch.tensor([.25, 0., 0.]) * 2 / res
                    cloud = torch.cat((cloud, extra, tie))
                cloud = cloud[torch.randperm(len(cloud), generator=g)]
                if competing:
                    cloud = torch.cat((cloud[:17], torch.full((1, 3), float("nan")),
                                       cloud[17:])).T.contiguous().T
                    mask = torch.ones(len(cloud), dtype=torch.bool)
                    mask[17] = False
                    valid = cloud[mask]
                else:
                    valid, mask = cloud, None
                self.assertIsNone(data._cpu_grid_rank(data._sampling_grid(valid, res)))
                with patch.object(data, "_CPU_UNENCODABLE_SELECTION_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed, mask)
                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("full physical sort")), \
                     patch.object(data, "_stable_ranked_point_order",
                                  wraps=data._stable_ranked_point_order) as selected_sort, \
                     patch.object(data, "_cpu_grid_rank",
                                  wraps=data._cpu_grid_rank) as rank_build, \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                    actual = data.spatial_sample(cloud, cap, res, seed, mask)
                rank_build.assert_called_once()
                draw.assert_called_once()
                self.assertEqual(draw.call_args.args[0], n + 2)
                if competing:
                    selected_sort.assert_called_once()
                    total = selected_sort.call_args.args[0].shape[0]
                    self.assertGreater(total, cap)
                    self.assertLessEqual(total, len(valid) // 4)
                    # Compact ordinal is not a packed physical grid key.
                    compact = selected_sort.call_args.args[1]
                    self.assertEqual(int(compact.min()), 0)
                    self.assertEqual(int(compact.max()), cap - 1)
                else:
                    selected_sort.assert_not_called()
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            cloud[actual.indices].view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_unencodable_selection_rejection_and_compact_numeric_order(self):
        # Exercise the same production code at smaller sizes so all
        # rejection/acceptance branches and a selected subnormal can
        # be tested without repeatedly sorting huge arrays.
        res, seed = 2**24, 29403
        g = torch.Generator().manual_seed(29404)
        outer = torch.tensor([[-.75, -.75, -.75], [.75, .75, .75]])
        ids = torch.arange(62)
        keys = torch.stack((ids + 1, ids % 7, ids % 5), dim=-1)
        centers = (keys.float() + .5) * 2 / res
        sub = torch.tensor([1, 0, -2147483648], dtype=torch.int32).view(torch.float32)
        # Grid zero has three distinct stored rows, including a subnormal
        # and signs of zero; repeat identities and use the old numeric
        # sorter on both paths where the packed encoder refuses.
        base = torch.cat((outer, centers, torch.zeros(1, 3), sub[None],
                          torch.tensor([[-0., 0., 0.]])))
        # The complete 65 occupied runs: the heavily repeated grid is
        # the first one, whose draw inclusion can be chosen explicitly.
        count = 65
        cap = 32
        while not bool((torch.randperm(count, generator=torch.Generator().manual_seed(seed))[:cap] == 0).any()):
            seed += 1
        heavy = torch.cat((base, outer[:1].repeat(500, 1)))
        # Balanced data have a low selected density for cap=8. Find a
        # local seed selecting grid zero (ordinal 1, since outer first).
        compact_seed = 29405
        while not bool((torch.randperm(count, generator=torch.Generator().manual_seed(compact_seed))[:8] == 1).any()):
            compact_seed += 1
        balanced = base.repeat((8, 1))
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SORTED_RUN_SELECTION_MIN_POINTS", 1), \
             patch.object(data, "_CPU_REPRESENTATIVE_MIN_POINTS", 1), \
             patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 17), \
             patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_BLOCK_POINTS", 19):
            # Equal and selected-overlong runs use the bounded reducer.
            # Under capacity also admits a long run, whether or not it
            # receives an extra record.
            for cloud, capacity, draw_seed, accepted, long_run in (
                    (balanced, 8, compact_seed, True, False),
                    (balanced, count, seed, True, True),
                    (balanced, count + 5, seed, True, None),
                    (heavy, cap, seed, True, True)):
                cloud = cloud[torch.randperm(len(cloud), generator=g)]
                with self.subTest(capacity=capacity, accepted=accepted):
                    self.assertIsNone(data._cpu_grid_rank(data._sampling_grid(cloud, res)))
                    with patch.object(data, "_CPU_UNENCODABLE_SELECTION_MIN_POINTS", 10**9):
                        expected = data.spatial_sample(cloud, capacity, res, draw_seed)
                    with patch.object(data, "_CPU_UNENCODABLE_SELECTION_MIN_POINTS", 1), \
                         patch.object(data, "_stable_point_order",
                                      wraps=data._stable_point_order) as fallback, \
                         patch.object(data, "_cpu_select_unencodable_over_capacity",
                                      wraps=data._cpu_select_unencodable_over_capacity) as trial, \
                         patch.object(data, "_cpu_unsorted_large_grid_representative",
                                      wraps=data._cpu_unsorted_large_grid_representative) as long:
                        actual = data.spatial_sample(cloud, capacity, res, draw_seed)
                    trial.assert_called_once()
                    if long_run is not None:
                        self.assertEqual(long.call_count, int(long_run))
                    self.assertEqual(fallback.call_count, 0 if accepted else 1)
                    self.assertTrue(torch.equal(actual.indices, expected.indices))
                    self.assertTrue(torch.equal(actual.mask, expected.mask))
                    self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_unencodable_dense_complete_run_blocks_actual_scan(self):
        # A valid wide normalized grid with many occupied cells, each
        # containing several complete repeated/competing records. The
        # selected density is deliberately above the EC-294 compact gate.
        res, cap, seed = 2**24, 8192, 29501
        before = torch.get_rng_state().clone()
        for count in (10000, cap):
            with self.subTest(occupied=count):
                ids = torch.arange(count - 2)
                keys = torch.stack((ids // 128 - 60, ids % 128 - 64,
                                    ids % 7 - 3), dim=-1)
                centers = (keys.float() + .5) * 2 / res
                cloud = centers.repeat((43, 1))
                cloud[::2, 0] += .25 * 2 / res
                cloud[1::2, 0] -= .25 * 2 / res
                cloud[::5, 1] += .125 * 2 / res
                cloud = torch.cat((cloud, torch.tensor(
                    [[-.75, -.75, -.75], [.75, .75, .75]])))
                cloud = cloud[torch.randperm(
                    len(cloud), generator=torch.Generator().manual_seed(29502))]
                cloud = torch.cat((cloud[:23], torch.full((1, 3), float("nan")),
                                   cloud[23:])).T.contiguous().T
                mask = torch.ones(len(cloud), dtype=torch.bool)
                mask[23] = False
                valid = cloud[mask]
                self.assertIsNone(data._cpu_grid_rank(data._sampling_grid(valid, res)))
                with patch.object(data, "_CPU_UNENCODABLE_SELECTION_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed, mask)
                block_sizes = []
                original_sort = data._stable_ranked_point_order

                def observe_sort(points, rank, **kwargs):
                    block_sizes.append(len(points))
                    return original_sort(points, rank, **kwargs)

                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("full physical sort")), \
                     patch.object(data, "_cpu_expand_selected_runs",
                                  side_effect=AssertionError("complete selected bank")), \
                     patch.object(data, "_stable_ranked_point_order",
                                  side_effect=observe_sort), \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                    actual = data.spatial_sample(cloud, cap, res, seed, mask)
                self.assertGreater(len(block_sizes), 1)
                self.assertLessEqual(max(block_sizes), data._CPU_REPRESENTATIVE_BLOCK_POINTS)
                self.assertGreater(sum(block_sizes), len(valid) // 4)
                if count == cap:
                    draw.assert_not_called()
                    self.assertEqual(sum(block_sizes), len(valid))
                else:
                    draw.assert_called_once()
                    self.assertEqual(draw.call_args.args[0], count)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_unencodable_complete_run_blocks_numeric_and_rejection(self):
        # Small exact worksets exercise nonadjacent runs, a full-size
        # run, a partial final workset, and numeric fallback for a stored
        # subnormal. Grid order is stable source order, not XYZ order.
        res = 2**24
        outer = torch.tensor([[-.75, -.75, -.75], [.75, .75, .75]])
        keys = torch.tensor([[0, 0, 0], [1, 0, 0], [2, 0, 0],
                             [3, 0, 0], [4, 0, 0], [5, 0, 0]])
        centers = (keys.float() + .5) * 2 / res
        sub = torch.tensor([1, 0, -2147483648],
                           dtype=torch.int32).view(torch.float32)
        cloud = torch.cat((outer[:1], centers[0:1].repeat(3, 1),
                           torch.zeros(1, 3), sub[None],
                           torch.tensor([[-0., 0., 0.]]),
                           centers[1:2].repeat(2, 1),
                           centers[2:3].repeat(7, 1),
                           centers[3:4].repeat(3, 1),
                           centers[4:5].repeat(4, 1),
                           centers[5:6].repeat(1, 1), outer[1:]))
        # Equal-distance contenders on opposite sides of a real center.
        cloud[9, 0] += .25 * 2 / res
        cloud[10, 0] -= .25 * 2 / res
        cloud = cloud[torch.randperm(
            len(cloud), generator=torch.Generator().manual_seed(29503))]
        grid = data._sampling_grid(cloud, res)
        self.assertIsNone(data._cpu_grid_rank(grid))
        keys_np = grid.numpy()
        integer_order = torch.from_numpy(np.lexsort(
            (keys_np[:, 2], keys_np[:, 1], keys_np[:, 0])).astype(np.int64, copy=False))
        offsets = data._cpu_sorted_grid_offsets(grid, integer_order, None)
        lengths = torch.diff(offsets, append=offsets.new_tensor([len(cloud)]))
        # Select a gapped subset including grid zero and the seven-row
        # grid, with the final singleton. The skipped grids must not enter
        # any representative or affect the selected stable order.
        selected = torch.tensor([0, 1, 3, 5, 7])
        first, chosen_lengths = offsets[selected], lengths[selected]
        full_order = data._stable_point_order(cloud, grid, packed_rank=None)
        full_offsets = data._cpu_sorted_grid_offsets(grid, full_order, None)
        with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 7):
            expected = full_order[data._cpu_grid_run_representatives(
                cloud, grid, full_order, full_offsets[selected], chosen_lengths, res)]
            with patch.object(data, "_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS", 1), \
                 patch.object(data, "_stable_xyz_order",
                              wraps=data._stable_xyz_order) as numeric:
                actual = data._cpu_sort_complete_grid_run_blocks(
                    cloud, grid, integer_order, first, chosen_lengths, res)
            # The selected grid-zero subnormal rejects bit ordering
            # locally, without imposing different ordering on any cell.
            self.assertGreaterEqual(numeric.call_count, 1)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(cloud[actual].view(torch.int32),
                                        cloud[expected].view(torch.int32)))
        with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 6), \
             patch.object(data, "_cpu_unsorted_large_grid_representative",
                          wraps=data._cpu_unsorted_large_grid_representative) as long:
            actual = data._cpu_sort_complete_grid_run_blocks(
                cloud, grid, integer_order, first, chosen_lengths, res)
        long.assert_called_once()
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(cloud[actual].view(torch.int32),
                                    cloud[expected].view(torch.int32)))

    def test_cpu_unencodable_under_capacity_complete_run_fill_actual_scan(self):
        # A real normalized grid whose integer box cannot be packed into
        # int64. One missing grid and a substantial deficit both require
        # the original complement population, not another occupied-grid draw.
        res, cap, seed = 2**24, 8192, 29601
        before = torch.get_rng_state().clone()
        for count, repeat, long_rows in ((8191, 33, 0), (6002, 51, 0),
                                         (6002, 34, 70000)):
            with self.subTest(occupied=count, long_rows=long_rows):
                ids = torch.arange(count - 2)
                keys = torch.stack((ids // 128 - 60, ids % 128 - 64,
                                    ids % 7 - 3), dim=-1)
                centers = (keys.float() + .5) * 2 / res
                cloud = centers.repeat((repeat, 1))
                cloud[::3, 0] += .25 * 2 / res
                cloud[1::3, 0] -= .25 * 2 / res
                cloud[::5, 1] += .125 * 2 / res
                if long_rows:
                    long = centers[:1].repeat(long_rows, 1)
                    long[::2, 0] += .25 * 2 / res
                    long[1::3, 1] -= .25 * 2 / res
                    cloud = torch.cat((cloud, long))
                cloud = torch.cat((cloud, torch.tensor(
                    [[-.75, -.75, -.75], [.75, .75, .75]])))
                cloud = cloud[torch.randperm(
                    len(cloud), generator=torch.Generator().manual_seed(29602))]
                cloud = torch.cat((cloud[:19], torch.full((1, 3), float("nan")),
                                   cloud[19:])).T.contiguous().T
                mask = torch.ones(len(cloud), dtype=torch.bool)
                mask[19] = False
                valid = cloud[mask]
                self.assertIsNone(data._cpu_grid_rank(data._sampling_grid(valid, res)))
                # Independent old stable full XYZ sort and explicit run
                # boundaries, not the new complement-block mapping.
                with patch.object(data, "_CPU_UNENCODABLE_SELECTION_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_SORTED_RUN_SELECTION_MIN_POINTS", 10**9), \
                     patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed, mask)
                block_sizes = []
                original_sort = data._stable_ranked_point_order

                def observe_sort(points, rank, **kwargs):
                    block_sizes.append(len(points))
                    return original_sort(points, rank, **kwargs)

                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("full physical sort")), \
                     patch.object(data, "_cpu_expand_selected_runs",
                                  side_effect=AssertionError("full selected bank")), \
                     patch.object(data, "_cpu_sparse_random_fill",
                                  side_effect=AssertionError("full physical complement")), \
                     patch.object(data, "_stable_ranked_point_order",
                                  side_effect=observe_sort), \
                     patch.object(data, "_cpu_long_run_physical_order",
                                  wraps=data._cpu_long_run_physical_order) as long_sort, \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                    actual = data.spatial_sample(cloud, cap, res, seed, mask)
                draw.assert_called_once()
                self.assertEqual(draw.call_args.args[0], len(valid) - count)
                self.assertGreater(len(block_sizes), 1)
                self.assertLessEqual(max(block_sizes), data._CPU_REPRESENTATIVE_BLOCK_POINTS)
                self.assertEqual(long_sort.call_count, int(bool(long_rows)))
                local_long = long_rows + repeat if long_rows else 0
                if long_rows:
                    self.assertEqual(long_sort.call_args.args[1].numel(), local_long)
                self.assertEqual(sum(block_sizes) + local_long, len(valid))
                self.assertEqual(actual.indices.unique().numel(), cap)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_unencodable_complete_run_fill_boundaries_and_rejection(self):
        # Explicit complement oracle: mixed singleton/competing runs,
        # adjacent representative exclusions, signed zero, subnormal and
        # repeated source rows. Small blocks force exact boundary mapping.
        res = 2**24
        keys = torch.tensor([[0, 0, 0], [1, 0, 0], [2, 0, 0],
                             [3, 0, 0], [4, 0, 0], [5, 0, 0]])
        centers = (keys.float() + .5) * 2 / res
        sub = torch.tensor([1, 0, -2147483648], dtype=torch.int32).view(torch.float32)
        cloud = torch.cat((torch.tensor([[-.75, -.75, -.75]]),
                           centers[0:1].repeat(3, 1), torch.zeros(1, 3),
                           sub[None], torch.tensor([[-0., 0., 0.]]),
                           centers[1:2], centers[2:3].repeat(7, 1),
                           centers[3:4], centers[4:5].repeat(4, 1),
                           centers[5:6], torch.tensor([[.75, .75, .75]])))
        cloud[8, 0] += .25 * 2 / res
        cloud[9, 0] -= .25 * 2 / res
        cloud = cloud[torch.randperm(
            len(cloud), generator=torch.Generator().manual_seed(29603))]
        grid = data._sampling_grid(cloud, res)
        self.assertIsNone(data._cpu_grid_rank(grid))
        keys_np = grid.numpy()
        integer_order = torch.from_numpy(np.lexsort(
            (keys_np[:, 2], keys_np[:, 1], keys_np[:, 0])).astype(np.int64, copy=False))
        offsets = data._cpu_sorted_grid_offsets(grid, integer_order, None)
        lengths = torch.diff(offsets, append=offsets.new_tensor([len(cloud)]))
        # Independent unbounded numerical stable XYZ order and explicit
        # complement (including every duplicate except its representative).
        full_order = data._stable_point_order(cloud, grid, packed_rank=None)
        groups = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
        ordered_centers = (grid[full_order].float() + .5) * 2 / res
        reps = data._grid_representatives(cloud[full_order], ordered_centers,
                                          groups, len(lengths))
        keep = torch.ones(len(cloud), dtype=torch.bool)
        keep[reps] = False
        complement = torch.arange(len(cloud))[keep]
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 7), \
             patch.object(data, "_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS", 1):
            for fill in (1, 3, len(complement) - 1, len(complement)):
                for seed in (29604, 29605, 29606):
                    with self.subTest(fill=fill, seed=seed):
                        drawn = torch.randperm(len(complement),
                            generator=torch.Generator().manual_seed(seed))[:fill]
                        expected = full_order[torch.cat((reps, complement[drawn])).sort().values]
                        actual = data._cpu_sort_complete_grid_run_blocks(
                            cloud, grid, integer_order, offsets, lengths, res,
                            fill=fill, seed=seed)
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(torch.equal(cloud[actual].view(torch.int32),
                                                    cloud[expected].view(torch.int32)))
        with patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 6), \
             patch.object(data, "_CPU_COMPLETE_RUN_SORT_PACKED_MIN_POINTS", 1):
            for fill in (1, 3, len(complement) - 1, len(complement)):
                for seed in (29604, 29605, 29606):
                    drawn = torch.randperm(len(complement),
                        generator=torch.Generator().manual_seed(seed))[:fill]
                    expected = full_order[torch.cat((reps, complement[drawn])).sort().values]
                    actual = data._cpu_sort_complete_grid_run_blocks(
                        cloud, grid, integer_order, offsets, lengths, res,
                        fill=fill, seed=seed)
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(cloud[actual].view(torch.int32),
                                                cloud[expected].view(torch.int32)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_full_sort_run_selection_dense_rejection_and_fill(self):
        # Default resolution/capacity. In the skewed case, the selected
        # population is too dense for a complete compact sort, but below
        # the near-replay minimum; dense admission genuinely declines.
        # Under capacity, a large deficit exceeds the compact fill gate.
        capacity, res, seed = 8192, 32, 29205
        ids = torch.arange(32**3)
        keys = torch.stack((ids // 1024 - 16, ids // 32 % 32 - 16,
                            ids % 32 - 16), dim=-1)
        centers = (keys.float() + .5) * 2 / res
        heavy = int(torch.randperm(len(centers),
                    generator=torch.Generator().manual_seed(seed))[0])
        over = torch.cat((centers, centers[heavy:heavy+1].repeat(235000, 1)))
        under = centers[:5000].repeat((55, 1))
        # Equal-capacity representative branch, tested with an explicit
        # rejected admission (which may succeed on this easy geometry).
        equal = centers[:capacity].repeat((33, 1))
        before = torch.get_rng_state().clone()
        generator = torch.Generator().manual_seed(29206)
        for kind, cloud in (("over", over), ("under", under), ("equal", equal)):
            with self.subTest(kind=kind), patch.object(
                    data, "_CPU_DENSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9):
                cloud = cloud[torch.randperm(len(cloud), generator=generator)]
                grid = data._sampling_grid(cloud, res)
                rank = data._cpu_grid_rank(grid)
                self.assertIsNotNone(rank)
                if kind != "equal":
                    self.assertIsNone(data._cpu_select_over_capacity(
                        cloud, grid, rank, capacity, res, seed))
                    selector = patch.object(data, "_cpu_select_over_capacity",
                                            wraps=data._cpu_select_over_capacity)
                else:
                    selector = patch.object(data, "_cpu_select_over_capacity",
                                            return_value=None)
                with selector:
                    with patch.object(data, "_CPU_SORTED_RUN_SELECTION_MIN_POINTS", 10**9):
                        expected = data.spatial_sample(cloud, capacity, res, seed)
                    with patch.object(data, "_cpu_sorted_grid_offsets",
                                      side_effect=AssertionError("full boundary bank")), \
                         patch.object(data, "_cpu_sorted_run_selection",
                                      wraps=data._cpu_sorted_run_selection) as select, \
                         patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                        actual = data.spatial_sample(cloud, capacity, res, seed)
                select.assert_called_once()
                self.assertEqual(select.call_args.args[0].ndim, 1)
                # A rejected dense trial may have used its own local draw,
                # followed by the exact same fallback draw. Complement fill
                # uses the remaining population, equal capacity draws none.
                expected_draws = ([len(centers)] * 2 if kind == "over" else
                                  [len(cloud) - 5000] if kind == "under" else [])
                self.assertEqual([c.args[0] for c in draw.call_args_list], expected_draws)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(actual.mask.all())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_sparse_run_expansion_block_boundaries(self):
        # A stable permutation is not the sorted source index itself.
        # Exercise long runs, adjacent runs, holes and the final run.
        order = torch.randperm(83, generator=torch.Generator().manual_seed(27701))
        for first, lengths in (
                ([0, 4, 25, 29, 67, 82], [4, 17, 4, 29, 15, 1]),
                ([0, 21, 50], [21, 29, 33]),
                ([7], [69]),
                ([3, 9, 12, 82], [1, 1, 2, 1])):
            starts = torch.tensor(first)
            counts = torch.tensor(lengths)
            total = sum(lengths)
            expected = torch.cat([order[a:a+b] for a, b in zip(first, lengths)])
            for block in (1, 4, 7, 17, 64, total):
                with self.subTest(first=first, block=block), \
                     patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_BLOCK_POINTS", block), \
                     patch.object(torch, "repeat_interleave",
                                  wraps=torch.repeat_interleave) as expand:
                    actual = data._cpu_expand_selected_runs(
                        order, starts, counts, total)
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(actual.is_contiguous())
                    self.assertNotEqual(actual.data_ptr(), order.data_ptr())
                    self.assertTrue(all(call.kwargs["output_size"] <= block
                                        for call in expand.call_args_list))
                    for _ in range(2):
                        pieces = list(data._cpu_sparse_selected_blocks(
                            order, starts, counts, total, block))
                        self.assertTrue(all(0 < p.numel() <= block for p in pieces))
                        self.assertTrue(torch.equal(torch.cat(pieces), expected))
            for threshold in (total, total + 1):
                with patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_MIN_POINTS", threshold):
                    self.assertTrue(torch.equal(expected,
                        data._cpu_expand_selected_runs(order, starts, counts, total)))

    def test_cpu_sparse_run_expansion_real_sampling(self):
        # Real sparse rank path with complete selected runs, a wide rank,
        # both near admission and full selected sorting, stable duplicates
        # and source indices under a noncontiguous explicit mask.
        res, cap, seed = 4096, 5, 27702
        keys = torch.arange(-20, 20)[:, None] * torch.tensor([89, 83, 71])
        centers = (keys.float() + .5) * 2 / res
        rows = []
        for i, center in enumerate(centers):
            delta = torch.tensor([.125, -.125, 0.]) / res
            far = center + torch.tensor([.75, .75, -.75]) / res
            rows.extend([far] * (20 + i % 7) + [center+delta, center-delta, center-delta])
        cloud = torch.stack(rows)
        cloud = cloud[torch.randperm(len(cloud),
                      generator=torch.Generator().manual_seed(27703))]
        cloud = torch.cat((cloud, torch.full((1, 3), float("nan")))).T.contiguous().T
        mask = torch.ones(len(cloud), dtype=torch.bool)
        mask[-1] = False
        ids = mask.nonzero().flatten()
        rank = data._cpu_grid_rank(data._sampling_grid(cloud[ids], res))
        self.assertGreater(int(rank.max()), 2**32)
        ref = ids[self.reference(cloud[ids].numpy(), cap, res, seed)]
        rng = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_BLOCK_POINTS", 7), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 11):
            for near_threshold in (1, 10**9):
                with self.subTest(near_threshold=near_threshold), \
                     patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", near_threshold):
                    with patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_MIN_POINTS", 10**9):
                        expected = data.spatial_sample(cloud, cap, res, seed, mask)
                    with patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_MIN_POINTS", 1), \
                         patch.object(data, "_cpu_expand_selected_runs",
                                      wraps=data._cpu_expand_selected_runs) as expand:
                        actual = data.spatial_sample(cloud, cap, res, seed, mask)
                    expand.assert_called_once()
                    self.assertTrue(torch.equal(actual.indices, ref))
                    self.assertTrue(torch.equal(actual.indices, expected.indices))
                    self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                expected.points.view(torch.int32)))
                    self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_cpu_sparse_run_expansion_default_capacity(self):
        # A legal finer grid and actual threshold, default 8192 capacity.
        # 40,000 cells each with 40 records: the selected 327,680-record
        # population requires multiple production expansion blocks.
        res, cap = 4096, 8192
        ids = torch.arange(40000)
        keys = torch.stack((ids // 200 - 100,
                            (ids % 200)*19 - 1900,
                            (ids*43 % 4000) - 2000), dim=-1)
        centers = (keys.float() + .5) * 2 / res
        generator = torch.Generator().manual_seed(27704)
        cloud = centers.repeat_interleave(40, dim=0)
        cloud += (torch.rand(cloud.shape, generator=generator)-.5) / res
        cloud[1::40] = cloud[::40]
        cloud = cloud[torch.randperm(len(cloud), generator=generator)]
        state = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 10**9), \
             patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_MIN_POINTS", 10**9):
            expected = data.spatial_sample(cloud, cap, res, 27705)
        with patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 10**9), \
             patch.object(data, "_cpu_expand_selected_runs",
                          wraps=data._cpu_expand_selected_runs) as expand:
            actual = data.spatial_sample(cloud, cap, res, 27705)
        expand.assert_called_once()
        self.assertEqual(expand.call_args.args[3], cap*40)
        self.assertGreaterEqual(cap*40, data._CPU_SPARSE_RUN_EXPANSION_MIN_POINTS)
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    cloud[actual.indices].view(torch.int32)))
        # Actual production EC-279 route: a full 327680-record bank
        # must not be materialized when the compact near set succeeds.
        with patch.object(data, "_cpu_expand_selected_runs",
                          side_effect=AssertionError("unexpected full sparse bank")), \
             patch.object(data, "_cpu_selected_near_from_blocks",
                          wraps=data._cpu_selected_near_from_blocks) as near:
            streamed = data.spatial_sample(cloud, cap, res, 27705)
        near.assert_called_once()
        self.assertEqual(near.call_args.args[4], cap * 40)
        self.assertTrue(torch.equal(streamed.indices, expected.indices))
        self.assertTrue(torch.equal(streamed.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(streamed.mask, expected.mask))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_cpu_sparse_streamed_admission_and_full_sort_fallback(self):
        res, cap = 4096, 5
        keys = torch.arange(-20, 20)[:, None] * torch.tensor([89, 83, 71])
        centers = (keys.float() + .5) * 2 / res
        # The center cell has the same binary-scaled rounded FP32
        # distance reversal as the dense admission regression.
        pair = torch.tensor([[.026985999196767807, .015474237501621246,
                              .03189665824174881],
                             [.026986001059412956, .015474236570298672,
                              .03189665824174881]]) / 128
        rows = []
        for i, center in enumerate(centers):
            far = center + torch.tensor([.75, -.75, .75]) / res
            if i == 20:
                candidates = [pair[1], pair[0], pair[0].clone()]
            elif i % 3 == 0:
                left = center + torch.tensor([-.125, .125, 0.]) / res
                right = center + torch.tensor([.125, -.125, 0.]) / res
                candidates = [right, left, left.clone()]
            else:
                candidates = [center]
            rows.extend([far] * (24 + i % 7) + candidates)
        seed = next(i for i in range(100) if 20 in torch.randperm(
            len(keys), generator=torch.Generator().manual_seed(i))[:cap])
        g = torch.Generator().manual_seed(27901)
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 7), \
             patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SPARSE_RUN_EXPANSION_BLOCK_POINTS", 11):
            cloud = torch.stack(rows)
            cloud = cloud[torch.randperm(len(cloud), generator=g)]
            cloud = torch.cat((cloud[:17], torch.full((1, 3), float("nan")),
                               cloud[17:])).T.contiguous().T
            mask = torch.ones(len(cloud), dtype=torch.bool)
            mask[17] = False
            valid = mask.nonzero().flatten()
            rank = data._cpu_grid_rank(data._sampling_grid(cloud[valid], res))
            self.assertGreater(int(rank.max()), 2**32)
            ref = valid[self.reference(cloud[valid].numpy(), cap, res, seed)]
            with patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 10**9):
                expected = data.spatial_sample(cloud, cap, res, seed, mask)
            with patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 1), \
                 patch.object(data, "_cpu_expand_selected_runs",
                              side_effect=AssertionError("unexpected full sparse bank")):
                actual = data.spatial_sample(cloud, cap, res, seed, mask)
            self.assertTrue(torch.equal(actual.indices, ref))
            self.assertTrue(torch.equal(actual.indices, expected.indices))
            self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                        expected.points.view(torch.int32)))
            self.assertTrue(torch.equal(actual.mask, expected.mask))

            # Both distinct equidistant coordinates qualify. Even full
            # duplicate compression cannot fit two keys per seven rows.
            # Restore the original complete selected run population.
            twins = torch.stack((centers - torch.tensor([.125, 0., 0.])/res,
                                 centers + torch.tensor([.125, 0., 0.])/res), dim=1)
            dense = twins[:, torch.arange(7) % 2].reshape(-1, 3)
            dense = dense[torch.randperm(len(dense), generator=g)]
            for points, threshold, expand_count, near_count in (
                    (dense, 1, 1, 1),
                    (dense, 10**9, 1, 1),
                    (centers, 1, 0, 0)):
                with self.subTest(threshold=threshold, count=len(points)), \
                     patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", threshold):
                    with patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 10**9):
                        expected = data.spatial_sample(points, cap, res, seed)
                    with patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 1), \
                         patch.object(data, "_cpu_expand_selected_runs",
                                      wraps=data._cpu_expand_selected_runs) as expand, \
                         patch.object(data, "_cpu_selected_near_from_blocks",
                                      wraps=data._cpu_selected_near_from_blocks) as near:
                        actual = data.spatial_sample(points, cap, res, seed)
                    self.assertEqual(expand.call_count, expand_count)
                    self.assertEqual(near.call_count, near_count)
                    if expand_count:
                        self.assertEqual(expand.call_args.args[3], 7 * cap)
                    self.assertEqual(actual.indices.tolist(),
                                     self.reference(points.numpy(), cap, res, seed))
                    self.assertTrue(torch.equal(actual.indices, expected.indices))
                    self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                expected.points.view(torch.int32)))
                    self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_cpu_sparse_streamed_admission_late_nonfinite(self):
        # Inconsistent internal geometry, not valid public input: a
        # nonselected overflow must be ignored; a late selected overflow
        # must be rejected before the all-duplicate candidate budget can
        # abort its second pass.
        count, per, cap, seed = 12, 17, 2, 27902
        rank = torch.arange(count).repeat_interleave(per) * (1 << 33)
        grid = torch.zeros((count * per, 3), dtype=torch.long)
        xyz = torch.zeros_like(grid, dtype=torch.float32)
        chosen = torch.randperm(count, generator=torch.Generator().manual_seed(seed))[:cap]
        absent = next(i for i in range(count) if i not in chosen.tolist())
        xyz[absent * per, 0] = torch.finfo(torch.float32).max
        with patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 5):
            actual = data._cpu_select_sparse_over_capacity(xyz, grid, rank, cap, 32, seed)
            self.assertEqual(actual.tolist(), (chosen.sort().values * per).tolist())
            xyz[(int(chosen.max()) + 1) * per - 1, 0] = torch.finfo(torch.float32).max
            with patch.object(data, "_cpu_expand_selected_runs",
                              side_effect=AssertionError("unexpected partial fallback")):
                with self.assertRaisesRegex(data.DataError, "non-finite distance"):
                    data._cpu_select_sparse_over_capacity(xyz, grid, rank, cap, 32, seed)

    def test_cpu_duplicate_near_recovery_preserves_competitors(self):
        # The first admitted coordinate in cell 0 has the smaller
        # rounded distance, but the other coordinate is truly nearer.
        # Its copies dominate the admission budget across blocks.
        pair = torch.tensor([[.026985999196767807, .015474237501621246,
                              .03189665824174881],
                             [.026986001059412956, .015474236570298672,
                              .03189665824174881]])
        center = torch.full((3,), 1/32)
        self.assertEqual(int((pair-center).square().sum(-1).argmin()), 1)
        self.assertEqual(int((pair.double()-center.double()).square().sum(-1).argmin()), 0)
        # Cell 1: zero signs are numerical ties, not distinct geometry.
        # Cell 2: a late competitor has the same physical distance but
        # must win by XYZ order rather than by the first source index.
        xyz = torch.cat((
            pair[1:].repeat(40, 1),
            torch.tensor([[.0625, 0., 0.], [.0625, -0., 0.]]).repeat(20, 1),
            torch.tensor([[.15625+.0078125, .03125, .03125]]).repeat(40, 1),
            pair[:1].repeat(2, 1),
            torch.tensor([[.15625-.0078125, .03125, .03125]]),
        ))
        grid = data._sampling_grid(xyz, 32)
        rank = data._cpu_grid_rank(grid)
        ranks = rank.unique(sorted=True)
        lengths = torch.bincount(rank)
        source = torch.arange(len(xyz))
        # Test source-order replay as well as sparse rank-order replay.
        for order in (source, torch.argsort(rank, stable=True)):
            with self.subTest(rank_ordered=not torch.equal(order, source)), \
                 patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
                 patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 7):
                candidates, counts = data._cpu_selected_near_candidates(
                    xyz, grid, rank, order, ranks, 32)
                expected = order[torch.isin(order, torch.tensor([0, 40, 80, 120, 121, 122]))]
                self.assertTrue(torch.equal(candidates, expected))
                self.assertEqual(counts.tolist(), [3, 1, 2])
                actual = data._cpu_finish_near_candidates(
                    xyz, grid, rank, candidates, counts, ranks, 32)
                full = data._cpu_sort_selected_representatives(
                    xyz, grid, rank, order, lengths, 32)
                self.assertEqual(actual.tolist(), [120, 40, 122])
                self.assertTrue(torch.equal(actual, full))
                self.assertFalse(bool(torch.signbit(xyz[actual[1], 1])))

    def test_cpu_duplicate_near_recovery_streaming_default_capacity(self):
        # Exercise the actual production thresholds in both occupancy
        # paths. 40,000 occupied grids, 40 records each. One later
        # equidistant contender per grid plus many identical coordinates.
        # Every selected run overflows the ordinary admission budget.
        cap, seed = 8192, 28002
        for res, sparse in ((64, False), (4096, True)):
            with self.subTest(sparse=sparse):
                ids = torch.arange(40000)
                if sparse:
                    keys = torch.stack((ids // 200 - 100,
                                        (ids % 200)*19 - 1900,
                                        (ids*43 % 4000) - 2000), dim=-1)
                else:
                    keys = torch.stack((ids // 1600 - 12,
                                        (ids // 40) % 40 - 20,
                                        ids % 40 - 20), dim=-1)
                centers = (keys.float() + .5) * 2 / res
                shift = torch.tensor([.125, 0., 0.]) / res
                cloud = (centers + shift).repeat_interleave(40, dim=0)
                # Preserve the first repeated family's earliest source;
                # introduce the lexicographically smaller competitor at
                # the end of every second run, and scramble whole runs
                # (not within-run source ties) independently of sampling.
                cloud[39::80] = centers[::2] - shift
                gen = torch.Generator().manual_seed(28001)
                perm = torch.randperm(len(centers), generator=gen)
                cloud = cloud.view(-1, 40, 3)[perm].reshape(-1, 3)
                rank = data._cpu_grid_rank(data._sampling_grid(cloud, res))
                self.assertEqual(int(rank.max()) >= data._CPU_GRID_OCCUPANCY_MAX_CELLS,
                                 sparse)
                state = torch.get_rng_state().clone()
                with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed)
                with patch.object(data, "_cpu_expand_selected_runs",
                                  side_effect=AssertionError("unexpected sparse full bank")), \
                     patch.object(data, "_cpu_materialize_selected_blocks",
                                  side_effect=AssertionError("unexpected dense full bank")), \
                     patch.object(data, "_cpu_finish_near_candidates",
                                  wraps=data._cpu_finish_near_candidates) as finish:
                    actual = data.spatial_sample(cloud, cap, res, seed)
                finish.assert_called_once()
                candidates, counts = finish.call_args.args[3:5]
                self.assertEqual(len(counts), cap)
                self.assertGreater(int((counts == 2).sum()), 0)
                self.assertGreater(int((counts == 1).sum()), 0)
                self.assertLessEqual(len(candidates), 2 * cap)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            cloud[actual.indices].view(torch.int32)))
                self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_cpu_multi_family_near_recovery_exact_source_identity(self):
        pair = torch.tensor([[.026985999196767807, .015474237501621246,
                              .03189665824174881],
                             [.026986001059412956, .015474236570298672,
                              .03189665824174881]])
        # The rounded minimum is the wrong competitor in cell 0.
        # Other cells contain signed-zero and exact distance ties.
        twins = torch.tensor([[.1015625, -0., .03125],
                              [.0859375, 0., .03125],
                              [.1015625, 0., .03125],
                              [.0859375, -0., .03125]])
        xyz = torch.cat((pair.flip(0), twins,
                         torch.tensor([[.15625, .03125, .03125]])))
        xyz = xyz.repeat(64, 1)
        grid = data._sampling_grid(xyz, 32)
        rank = data._cpu_grid_rank(grid)
        ranks = rank.unique(sorted=True)
        lengths = torch.bincount(rank)
        source = torch.arange(len(xyz))
        for order in (source, torch.argsort(rank, stable=True)):
            with self.subTest(rank_ordered=not torch.equal(source, order)), \
                 patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
                 patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 13), \
                 patch.object(data, "_cpu_distinct_near_candidates",
                              wraps=data._cpu_distinct_near_candidates) as recover:
                candidates, counts = data._cpu_selected_near_candidates(
                    xyz, grid, rank, order, ranks, 32)
                recover.assert_called_once()
                self.assertEqual(candidates.tolist(), [0, 1, 2, 3, 6])
                self.assertEqual(counts.tolist(), [2, 2, 1])
                actual = data._cpu_finish_near_candidates(
                    xyz, grid, rank, candidates, counts, ranks, 32)
                full = data._cpu_sort_selected_representatives(
                    xyz, grid, rank, order, lengths, 32)
                self.assertEqual(actual.tolist(), [1, 3, 6])
                self.assertTrue(torch.equal(actual, full))
                self.assertFalse(bool(torch.signbit(xyz[actual[1], 1])))

        # A subnormal coordinate may compare differently under CPU
        # denormal modes; this recovery deliberately declines that case.
        # Build the stored subnormal via its bits, not a float conversion.
        with_subnormal = xyz.clone()
        with_subnormal.view(torch.int32)[2::7, 1] = 1
        with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 13):
            self.assertIsNone(data._cpu_selected_near_candidates(
                with_subnormal, grid, rank, source, ranks, 32))
            actual = data._cpu_selected_grid_representatives(
                with_subnormal, grid, rank, source, lengths, ranks, 32)
            full = data._cpu_sort_selected_representatives(
                with_subnormal, grid, rank, source, lengths, 32)
            self.assertTrue(torch.equal(actual, full))

    def test_cpu_multi_family_tiered_union_exact_budget(self):
        # Many small unequal batches introduce new keys between duplicates
        # of old keys. A key can be owned by any occupied size tier.
        rows, members = [], []
        for i in range(127):
            for group in (2, 0, 1):
                rows.extend(((float(i + 1), -0., 0.),
                             (1., 0., -0.),
                             (float(max(1, i // 2)), 0., 0.)))
                members.extend((group, group, group))
            if i % 3 == 0:
                rows.append((float(i + 1), .125, 0.))
                members.append(1)
        points = torch.tensor(rows, dtype=torch.float32)
        group = torch.tensor(members, dtype=torch.long)
        source = torch.arange(len(rows), dtype=torch.long)
        # Independent exact numeric tuple reference (signed zeros compare
        # equal). Coordinates of different grid ordinals are distinct keys.
        expected = {}
        for idx, (cell, xyz) in enumerate(zip(members, rows)):
            expected.setdefault((cell, *xyz), idx)
        ids = sorted(expected.values())
        lengths = [sum(key[0] == cell for key in expected) for cell in range(3)]
        budget = len(ids)

        # Both source producers satisfy monotone source order within each
        # rank; sparse runs can visit ranks out of global source order.
        for order in (source, torch.argsort(group, stable=True)):
            with self.subTest(rank_ordered=not torch.equal(source, order)):
                def near_blocks():
                    start = 0
                    i = 0
                    while start < len(order):
                        end = min(len(order), start + (1, 11, 4, 23, 7)[i % 5])
                        take = order[start:end]
                        yield take, group[take], points[take]
                        start, i = end, i + 1

                actual, counts = data._cpu_distinct_near_candidates(
                    near_blocks, 3, budget)
                self.assertEqual(actual.tolist(), ids)
                self.assertEqual(counts.tolist(), lengths)
                self.assertIsNone(data._cpu_distinct_near_candidates(
                    near_blocks, 3, budget - 1))

    def test_cpu_multi_family_tiered_range_pruning_and_overlap(self):
        # Incoming sorted keys often cover grids disjoint from every
        # occupied tier, especially in sparse rank replay. Later source
        # blocks may return to an earlier grid or straddle a tier range:
        # interval pruning must not drop genuinely new coordinates or
        # replace the original source of any exact duplicate.
        records = []
        for cell in range(1, 140):
            records.extend((
                (cell, (float(cell), 0., 0.)),
                (cell, (float(cell), .25, -0.)),
                (cell, (float(cell), .25, 0.))))
        # Revisit lower and middle grid ranks after high ranks have
        # populated several tiers; interleave old and new same-grid XYZ.
        for cell in (0, 2, 70, 139, 3, 70, 1, 0, 139, 2, 3, 70):
            records.extend((
                (cell, (float(cell), -0., 0.)),
                (cell, (float(cell), .25, 0.)),
                (cell, (float(cell), .5, .125))))
        group = torch.tensor([item[0] for item in records], dtype=torch.long)
        points = torch.tensor([item[1] for item in records], dtype=torch.float32)
        expected_first = {}
        for index, (cell, coordinates) in enumerate(records):
            expected_first.setdefault((cell, *coordinates), index)
        expected = sorted(expected_first.values())
        expected_counts = [
            sum(key[0] == cell for key in expected_first) for cell in range(140)
        ]
        budget = len(expected)

        for order in (torch.arange(len(records)),
                      torch.argsort(group, stable=True)):
            with self.subTest(rank_ordered=not torch.equal(
                    order, torch.arange(len(records)))):
                def near_blocks():
                    start, block_index = 0, 0
                    while start < len(order):
                        end = min(len(order), start +
                                  (3, 19, 5, 11, 7)[block_index % 5])
                        selected = order[start:end]
                        yield selected, group[selected], points[selected]
                        start, block_index = end, block_index + 1

                actual, counts = data._cpu_distinct_near_candidates(
                    near_blocks, 140, budget)
                self.assertEqual(actual.tolist(), expected)
                self.assertEqual(counts.tolist(), expected_counts)
                self.assertIsNone(data._cpu_distinct_near_candidates(
                    near_blocks, 140, budget - 1))

    def test_cpu_under_capacity_near_fill_default_capacity(self):
        # Small deficit at the actual input capacity. Compare exact source
        # identities, not just sampled coordinate sets, against the prior
        # full-sort branch for dense and wide sparse occupied grids.
        cap, count, n, seed = 8192, 8000, 400000, 28701
        for res in (32, 4096):
            with self.subTest(res=res):
                ids = torch.arange(count)
                keys = (torch.stack((ids//1024-4, (ids//32)%32-16, ids%32-16), -1)
                        if res == 32 else
                        torch.stack(((ids//100-40)*17, (ids%100)*37-1850,
                                     ids*43%4000-2000), -1))
                g = torch.Generator().manual_seed(28702)
                centers = (keys.float()+.5)*2/res
                cloud = torch.cat((centers, centers[torch.randint(
                    0, count, (n-count,), generator=g)] +
                    (torch.rand((n-count, 3), generator=g)-.5)/res))
                # Preserve duplicates in the fill population, including
                # a competing pair at the same distance from its center.
                cloud[count+1::11] = cloud[count::11][:len(cloud[count+1::11])]
                heavy = count//2
                rows = ((data._sampling_grid(cloud, res) == keys[heavy])
                        .all(-1).nonzero().flatten())
                shift = torch.tensor([.125, 0., 0.])/res
                cloud[rows] = centers[heavy]+shift
                cloud[rows[1::2]] = centers[heavy]-shift
                cloud = cloud[torch.randperm(n, generator=g)]
                before = torch.get_rng_state().clone()
                with patch.object(data, "_cpu_under_capacity_near_fill",
                                  return_value=None), \
                     patch.object(data, "_CPU_SPARSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed)
                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("whole-scan XYZ sort")), \
                     patch.object(data, "_cpu_materialize_selected_blocks",
                                  wraps=data._cpu_materialize_selected_blocks) as bank, \
                     patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                    actual = data.spatial_sample(cloud, cap, res, seed)
                bank.assert_called_once()
                self.assertLessEqual(bank.call_args.args[1], n//4)
                draw.assert_called_once()
                self.assertEqual(draw.call_args.args[0], n-count)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertEqual(actual.indices.unique().numel(), cap)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_under_capacity_near_fill_exact_ordinals(self):
        # A singleton run contributes zero complement ordinals; repeated
        # draws from a grid and coincident identities must all
        # agree with the independent stable-order reference. Invalid masked
        # records and noncontiguous storage exercise source index mapping.
        count, cap, res = 16, 19, 32
        centers = (torch.arange(count).float()+.5)*2/res
        cloud = torch.stack((centers, torch.full_like(centers, .03125),
                             torch.full_like(centers, .03125)), -1)
        bank = [cloud]
        for j in range(1, count):
            offsets = torch.tensor([-.015625, -.0078125, 0., .0078125, .015625])
            x = cloud[j].repeat(20, 1)
            x[:, 0] += offsets.repeat(4)
            bank.append(x)
        cloud = torch.cat(bank)
        cloud = cloud[torch.randperm(len(cloud), generator=
                      torch.Generator().manual_seed(28703))]
        cloud = torch.cat((cloud[:7], torch.full((1, 3), float("nan")),
                           cloud[7:])).T.contiguous().T
        mask = torch.ones(len(cloud), dtype=torch.bool)
        mask[7] = False
        valid = mask.nonzero().flatten()
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 13), \
             patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1):
            for seed in range(28704, 28714):
                expected = valid[self.reference(cloud[valid].numpy(), cap, res, seed)]
                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("whole-scan XYZ sort")):
                    actual = data.spatial_sample(cloud, cap, res, seed, mask)
                self.assertTrue(torch.equal(actual.indices, expected))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            cloud[expected].view(torch.int32)))
                self.assertTrue(actual.mask.all())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_under_capacity_near_fill_fallback(self):
        # A large deficit, a skewed touched-run bound, or rejected near
        # admission must preserve the old full-sort and one local draw.
        res, count, seed = 32, 16, 28714
        centers = (torch.arange(count).float()+.5)*2/res
        centers = torch.stack((centers, torch.full_like(centers, .03125),
                               torch.full_like(centers, .03125)), -1)
        normal = centers.repeat(32, 1)
        skew = torch.cat((normal, centers[:1].repeat(1000, 1)))
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1):
            for cloud, cap, reject, near_calls in (
                    (normal, 21, False, 0), (skew, 17, False, 0),
                    (normal, 17, True, 1)):
                with self.subTest(cap=cap, reject=reject):
                    expected = self.reference(cloud.numpy(), cap, res, seed)
                    with patch.object(data, "_cpu_all_occupied_representatives",
                                      return_value=None) as near, \
                         patch.object(data, "_stable_point_order",
                                      wraps=data._stable_point_order) as full, \
                         patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                        actual = data.spatial_sample(cloud, cap, res, seed)
                    self.assertEqual(near.call_count, near_calls)
                    full.assert_called_once()
                    draw.assert_called_once()
                    self.assertEqual(draw.call_args.args[0], len(cloud)-count)
                    self.assertTrue(torch.equal(actual.indices, torch.as_tensor(expected)))
                    self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                cloud[actual.indices].view(torch.int32)))

            # Exercise real candidate-budget rejection, not only the
            # injected failure above: 48 different equidistant XYZ rows
            # in each occupied grid cannot fit the quarter-scan budget.
            from itertools import permutations, product
            shifts = torch.tensor([[a*s, b*t, c*u]
                                   for a,b,c in permutations((1,2,3))
                                   for s,t,u in product((-1,1), repeat=3)],
                                  dtype=torch.float32)/(8*res)
            crowded = (centers[:, None, :] + shifts).reshape(-1, 3)
            expected = self.reference(crowded.numpy(), 17, res, seed)
            with patch.object(data, "_cpu_all_occupied_representatives",
                              wraps=data._cpu_all_occupied_representatives) as near, \
                 patch.object(data, "_stable_point_order",
                              wraps=data._stable_point_order) as full:
                actual = data.spatial_sample(crowded, 17, res, seed)
            near.assert_called_once()
            full.assert_called_once()
            self.assertTrue(torch.equal(actual.indices, torch.as_tensor(expected)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_exact_capacity_near_replay_default_capacity(self):
        # No grid draw and no fill: every occupied grid contributes one
        # representative. Both dense and wide sparse discovery must avoid
        # the whole-cloud XYZ sort when the complete near set fits.
        cap, seed, n = 8192, 28602, 400000
        for res in (32, 4096):
            with self.subTest(res=res):
                ids = torch.arange(cap)
                keys = (torch.stack((ids//1024-4, (ids//32)%32-16, ids%32-16), -1)
                        if res == 32 else
                        torch.stack(((ids//100-41)*17, (ids%100)*37-1850,
                                     ids*43%4000-2000), -1))
                g = torch.Generator().manual_seed(28601)
                centers = (keys.float()+.5)*2/res
                cloud = torch.cat((centers, centers[torch.randint(
                    0, cap, (n-cap,), generator=g)] +
                    (torch.rand((n-cap, 3), generator=g)-.5)/res))
                # A pair of equal-distance near coordinates with repeated
                # identities in one grid; remove its exact-center record.
                heavy = cap//2
                shift = torch.tensor([.125, 0., 0.])/res
                members = (data._sampling_grid(cloud, res) == keys[heavy]).all(-1)
                rows = members.nonzero().flatten()
                cloud[rows] = centers[heavy]+shift
                cloud[rows[1::2]] = centers[heavy]-shift
                cloud = cloud[torch.randperm(n, generator=g)]
                rank = data._cpu_grid_rank(data._sampling_grid(cloud, res))
                self.assertEqual(torch.unique(rank).numel(), cap)
                self.assertEqual(int(rank.max()) >= data._CPU_GRID_OCCUPANCY_MAX_CELLS,
                                 res != 32)
                before = torch.get_rng_state().clone()
                with patch.object(data, "_cpu_all_occupied_representatives",
                                  return_value=None), \
                     patch.object(data, "_CPU_SPARSE_COMPLETE_RUN_SORT_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed)
                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("whole-scan XYZ sort")), \
                     patch.object(data, "_cpu_materialize_selected_blocks",
                                  side_effect=AssertionError("full selected bank")), \
                     patch.object(data, "_cpu_expand_selected_runs",
                                  side_effect=AssertionError("full selected runs")), \
                     patch.object(torch, "randperm",
                                  side_effect=AssertionError("unnecessary draw")), \
                     patch.object(data, "_cpu_all_occupied_representatives",
                                  wraps=data._cpu_all_occupied_representatives) as exact, \
                     patch.object(data, "_cpu_selected_near_from_blocks",
                                  wraps=data._cpu_selected_near_from_blocks) as near:
                    actual = data.spatial_sample(cloud, cap, res, seed)
                exact.assert_called_once()
                near.assert_called_once()
                self.assertEqual(near.call_args.args[4], n)
                self.assertEqual(near.call_args.args[5].numel(), cap)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(actual.mask.all())
                winner = (cloud == centers[heavy]-shift).all(-1).nonzero().flatten()[0]
                self.assertEqual(int(actual.indices[heavy]), int(winner))
                self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_exact_capacity_rejection_and_random_fill(self):
        # An intentionally small threshold exposes the same path with
        # independent binary-fraction reference values, genuine distinct
        # equidistant candidates, masked invalid rows and wide rank keys.
        from itertools import permutations, product
        offsets = torch.tensor([[a*s,b*t,c*u]
                                for a,b,c in permutations((1,2,3))
                                for s,t,u in product((-1,1), repeat=3)],
                               dtype=torch.float32)
        cap, seed = 2, 28603
        before = torch.get_rng_state().clone()
        for res, stride in ((32, 1), (4096, 2047)):
            with self.subTest(res=res):
                keys = torch.tensor([[-stride,-stride,-stride],
                                     [stride,stride,stride]])
                centers = (keys.float()+.5)*2/res
                cloud = torch.cat((centers[:1]+offsets/(8*res),
                                   centers[1:].repeat(8,1)))
                cloud = cloud[torch.randperm(len(cloud), generator=
                              torch.Generator().manual_seed(seed))]
                cloud = torch.cat((cloud[:5], torch.full((1,3), float("nan")),
                                   cloud[5:])).T.contiguous().T
                mask = torch.ones(len(cloud), dtype=torch.bool)
                mask[5] = False
                valid = mask.nonzero().flatten()
                with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 7), \
                     patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
                     patch.object(data, "_cpu_materialize_selected_blocks",
                                  side_effect=AssertionError("full selected bank")), \
                     patch.object(data, "_cpu_expand_selected_runs",
                                  side_effect=AssertionError("full selected runs")):
                    for capacity, threshold, calls in ((cap,1,1), (cap,57,0), (cap+1,1,0)):
                        expected = valid[self.reference(cloud[valid].numpy(),
                                                        capacity, res, seed)]
                        with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", threshold), \
                             patch.object(data, "_cpu_selected_near_from_blocks",
                                          wraps=data._cpu_selected_near_from_blocks) as near, \
                             patch.object(data, "_stable_point_order",
                                          wraps=data._stable_point_order) as full:
                            actual = data.spatial_sample(cloud, capacity, res, seed, mask)
                        self.assertEqual(near.call_count, calls)
                        full.assert_called_once()
                        self.assertEqual(full.call_args.args[0].shape[0], len(valid))
                        self.assertTrue(torch.equal(actual.indices, expected))
                        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                    cloud[expected].view(torch.int32)))
                        self.assertTrue(actual.mask.all())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_exact_capacity_replay_checks_late_nonfinite(self):
        # Internal inconsistent grid injection, not valid public input.
        # A late overflow in any occupied grid must be detected before
        # duplicate recovery or budget rejection can return a result.
        xyz = torch.zeros((48,3))
        grid = torch.zeros((48,3), dtype=torch.long)
        xyz[-1, 0] = torch.finfo(torch.float32).max
        for stride in (1, 1 << 33):
            with self.subTest(stride=stride):
                rank = torch.arange(len(xyz)) % 2 * stride
                with patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 7), \
                     patch.object(data, "_cpu_finish_near_candidates",
                                  side_effect=AssertionError("partial result")):
                    with self.assertRaisesRegex(data.DataError, "non-finite distance"):
                        data._cpu_select_over_capacity(xyz, grid, rank, 2, 32, 28604)

    def test_cpu_skewed_occupancy_near_replay_default_capacity(self):
        # A selected giant grid holds almost the whole input, but only
        # two distinct near families compete. Both density gates used to
        # force full XYZ sorting before considering the candidate budget.
        cap, seed = 8192, 28401
        for res, sparse in ((32, False), (4096, True)):
            with self.subTest(sparse=sparse):
                ids = torch.arange(10000)
                if sparse:
                    keys = torch.stack(((ids//100-50)*17,
                                        (ids%100)*37-1850,
                                        ids*43%4000-2000), -1)
                else:
                    keys = torch.stack((ids//1024-5,
                                        (ids//32)%32-16, ids%32-16), -1)
                centers = (keys.float()+.5)*2/res
                chosen = torch.randperm(len(keys), generator=torch.Generator().manual_seed(
                    seed))[:cap].sort().values
                heavy = int(chosen[len(chosen)//2])
                center = centers[heavy]
                shift = torch.tensor([.125, 0., 0.])/res
                families = torch.stack((center+shift, center-shift,
                                        center+torch.tensor([.75, .75, .75])/res))
                # Both near families independently exceed the budget:
                # even the cheap first-family collapse must fall through
                # to the exact multi-family union. Far points remain in
                # the complete finite-distance/minimum pass.
                giant = families[(torch.arange(400000)%5)//2]
                cloud = torch.cat((centers[:heavy], centers[heavy+1:], giant))
                cloud = cloud[torch.randperm(len(cloud), generator=torch.Generator().manual_seed(
                    28402))]
                rank = data._cpu_grid_rank(data._sampling_grid(cloud, res))
                self.assertEqual(int(rank.max()) >= data._CPU_GRID_OCCUPANCY_MAX_CELLS, sparse)
                before = torch.get_rng_state().clone()
                with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed)
                with patch.object(data, "_stable_point_order",
                                  side_effect=AssertionError("whole-scan XYZ sort")), \
                     patch.object(data, "_cpu_materialize_selected_blocks",
                                  side_effect=AssertionError("full dense selected bank")), \
                     patch.object(data, "_cpu_expand_selected_runs",
                                  side_effect=AssertionError("full sparse selected bank")), \
                     patch.object(data, "_cpu_selected_near_from_blocks",
                                  wraps=data._cpu_selected_near_from_blocks) as near, \
                     patch.object(data, "_cpu_distinct_near_candidates",
                                  wraps=data._cpu_distinct_near_candidates) as recover, \
                     patch.object(data, "_cpu_finish_near_candidates",
                                  wraps=data._cpu_finish_near_candidates) as finish:
                    actual = data.spatial_sample(cloud, cap, res, seed)
                near.assert_called_once()
                recover.assert_called_once()
                finish.assert_called_once()
                self.assertEqual(near.call_args.args[4], 400000+cap-1)
                candidates, counts = finish.call_args.args[3:5]
                self.assertEqual(candidates.numel(), cap+1)
                expected_counts = torch.ones(cap, dtype=torch.long)
                expected_counts[len(chosen)//2] = 2
                self.assertTrue(torch.equal(counts, expected_counts))
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            cloud[actual.indices].view(torch.int32)))
                # The negative shift is the lexicographically first of
                # the two exactly equidistant coordinates, not an
                # arbitrary duplicate or the first rounded minimum.
                winner = (cloud == families[1]).all(dim=-1).nonzero().flatten()[0]
                self.assertEqual(int(actual.indices[len(chosen)//2]), int(winner))
                self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_skewed_occupancy_replay_rejection_preserves_full_fallback(self):
        # 48 genuinely distinct equal-distance offsets within a single
        # selected grid. They cannot fit the original quarter budget.
        # The high-density path must return to the whole-scan sorter,
        # not materialize a second full selected bank or truncate ties.
        from itertools import permutations, product
        cap, seed = 2, 28403
        chosen = torch.randperm(8, generator=torch.Generator().manual_seed(
            seed))[:cap].sort().values
        heavy = int(chosen[0])
        offsets = torch.tensor([[a*s, b*t, c*u]
                                for a,b,c in permutations((1,2,3))
                                for s,t,u in product((-1,1), repeat=3)],
                               dtype=torch.float32)
        before = torch.get_rng_state().clone()
        for res, stride, sparse in ((32, 1, False), (4096, 257, True)):
            with self.subTest(sparse=sparse):
                keys = torch.arange(-4,4)[:, None]*stride*torch.tensor([1,1,1])
                centers = (keys.float()+.5)*2/res
                giant = centers[heavy] + offsets/(8*res)
                cloud = torch.cat((centers[:heavy], centers[heavy+1:], giant))
                cloud = cloud[torch.randperm(len(cloud), generator=torch.Generator().manual_seed(
                    28404))]
                cloud = torch.cat((cloud[:7], torch.full((1,3), float("nan")),
                                   cloud[7:])).T.contiguous().T
                mask = torch.ones(len(cloud), dtype=torch.bool)
                mask[7] = False
                valid = mask.nonzero().flatten()
                rank = data._cpu_grid_rank(data._sampling_grid(cloud[valid], res))
                self.assertEqual(int(rank.max()) >= data._CPU_GRID_OCCUPANCY_MAX_CELLS, sparse)
                self.assertEqual(int(rank.max()) > 2**32-1, sparse)
                expected = valid[self.reference(cloud[valid].numpy(), cap, res, seed)]
                with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_PACKED_ORDER_MIN_POINTS", 1), \
                     patch.object(data, "_stable_xyz_order",
                                  side_effect=AssertionError("packed fallback did not sort")), \
                     patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SPARSE_SELECTED_SCAN_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 7), \
                     patch.object(data, "_cpu_expand_selected_runs",
                                  side_effect=AssertionError("full sparse selected bank")), \
                     patch.object(data, "_cpu_materialize_selected_blocks",
                                  side_effect=AssertionError("full dense selected bank")):
                    for threshold, calls in ((1,1), (50,0)):
                        with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", threshold), \
                             patch.object(data, "_cpu_selected_near_from_blocks",
                                          wraps=data._cpu_selected_near_from_blocks) as near, \
                             patch.object(data, "_stable_point_order",
                                          wraps=data._stable_point_order) as full:
                            actual = data.spatial_sample(cloud, cap, res, seed, mask)
                        self.assertEqual(near.call_count, calls)
                        if calls:
                            self.assertEqual(near.call_args.args[4], 49)
                        full.assert_called_once()
                        self.assertEqual(full.call_args.args[0].shape[0], len(valid))
                        self.assertTrue(torch.equal(actual.indices, expected))
                        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                    cloud[expected].view(torch.int32)))
                        self.assertTrue(actual.mask.all())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_multi_family_near_recovery_default_capacity(self):
        # Two exact repeated coordinate families in each cell. Actual
        # default-capacity selected populations cross the admission gate.
        cap, seed = 8192, 28101
        for res, sparse in ((64, False), (4096, True)):
            with self.subTest(sparse=sparse):
                ids = torch.arange(40000)
                if sparse:
                    keys = torch.stack(((ids // 200 - 100)*3,
                                        (ids % 200)*19 - 1900,
                                        (ids*43 % 4000) - 2000), dim=-1)
                else:
                    keys = torch.stack((ids // 1600 - 12,
                                        (ids // 40) % 40 - 20,
                                        ids % 40 - 20), dim=-1)
                centers = (keys.float() + .5) * 2 / res
                shift = torch.tensor([.125, 0., 0.]) / res
                pairs = torch.stack((centers + shift, centers - shift), dim=1)
                cloud = pairs[:, torch.arange(40) % 2].reshape(-1, 3)
                # Interleave all source identities, rather than keeping
                # each repeated family together in dense replay blocks.
                gen = torch.Generator().manual_seed(28102)
                cloud = cloud[torch.randperm(len(cloud), generator=gen)]
                rank = data._cpu_grid_rank(data._sampling_grid(cloud, res))
                self.assertEqual(int(rank.max()) >= data._CPU_GRID_OCCUPANCY_MAX_CELLS,
                                 sparse)
                if sparse:
                    self.assertGreater(int(rank.max()), 2**32)
                state = torch.get_rng_state().clone()
                with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, cap, res, seed)
                with patch.object(data, "_cpu_expand_selected_runs",
                                  side_effect=AssertionError("unexpected sparse full bank")), \
                     patch.object(data, "_cpu_materialize_selected_blocks",
                                  side_effect=AssertionError("unexpected dense full bank")), \
                     patch.object(data, "_cpu_distinct_near_candidates",
                                  wraps=data._cpu_distinct_near_candidates) as recover, \
                     patch.object(data, "_cpu_finish_near_candidates",
                                  wraps=data._cpu_finish_near_candidates) as finish:
                    actual = data.spatial_sample(cloud, cap, res, seed)
                recover.assert_called_once()
                finish.assert_called_once()
                candidates, counts = finish.call_args.args[3:5]
                self.assertEqual(len(candidates), 2 * cap)
                self.assertTrue(bool((counts == 2).all()))
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            cloud[actual.indices].view(torch.int32)))
                self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_cpu_selected_near_candidates_complete_global_band(self):
        # The FP32 rounded minimum is the wrong point for this pair.
        # Keep both contenders and their repeated identities across
        # admission blocks; distant records must not enter XYZ sorting.
        pair = torch.tensor([[.026985999196767807, .015474237501621246,
                              .03189665824174881],
                             [.026986001059412956, .015474236570298672,
                              .03189665824174881]])
        center = torch.full((3,), 1/32)
        self.assertEqual(int((pair-center).square().sum(-1).argmin()), 1)
        self.assertEqual(int((pair.double()-center.double()).square().sum(-1).argmin()), 0)
        far = torch.tensor([[0., 0., 0.], [.062, .062, .062]])
        # Include a second cell with equal-distance distinct points, signed
        # zero at the boundary of the first, and arbitrary source ordering.
        second = torch.tensor([[.078125, .03125, .03125],
                               [.109375, .03125, .03125]])
        x = torch.cat((far.repeat(20, 1), pair.repeat(3, 1),
                       (far + torch.tensor([.0625, 0., 0.])).repeat(20, 1),
                       second.repeat(3, 1)))
        x[0, 0] = -0.
        x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(27503))]
        grid = data._sampling_grid(x, 32)
        rank = data._cpu_grid_rank(grid)
        positions = torch.arange(len(x))
        ranks = rank.unique(sorted=True)
        lengths = torch.bincount(rank)
        with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 7):
            candidates, counts = data._cpu_selected_near_candidates(
                x, grid, rank, positions, ranks, 32)
            # Independent construction of the complete admitted source set.
            exact_centers = (grid.float() + .5) / 16
            dist = (x - exact_centers).square().sum(-1)
            expected = torch.zeros(len(x), dtype=torch.bool)
            for key in ranks:
                member = rank == key
                minimum = dist[member].min()
                expected |= member & (dist <= data._grid_distance_cutoff(minimum))
            self.assertTrue(torch.equal(candidates, positions[expected]))
            self.assertEqual(counts.tolist(), [6, 6])
            chosen = data._cpu_selected_grid_representatives(
                x, grid, rank, positions, lengths, ranks, 32)
        ref = []
        for key in ranks:
            rows = (rank == key).nonzero().flatten().tolist()
            ref.append(min(rows, key=lambda i: (
                float((x[i].double() - exact_centers[i].double()).square().sum()),
                tuple(x[i].tolist()), i)))
        self.assertEqual(chosen.tolist(), ref)

    def test_cpu_selected_near_sampling_dense_sparse_and_fallback(self):
        # Exercise both production occupancy selectors, masks and original
        # source identities. Sparse ranks exceed uint32; every selected
        # cell is complete before the minimum/admission passes.
        for res, keys in (
                (32, torch.arange(-12, 12)[:, None] * torch.tensor([1, 0, 0])),
                (4096, torch.arange(-12, 12)[:, None] * torch.tensor([89, 83, 71]))):
            with self.subTest(res=res):
                centers = (keys.float() + .5) * 2 / res
                rows = []
                for i, center in enumerate(centers):
                    far = center + torch.tensor([.75, -.75, .75]) / res
                    near = center + torch.tensor([-.125, .125, 0.]) / res
                    tie = center + torch.tensor([.125, -.125, 0.]) / res
                    rows.extend([far] * 24 + [near, tie, near])
                cloud = torch.stack(rows)
                cloud = cloud[torch.randperm(len(cloud),
                    generator=torch.Generator().manual_seed(27504))]
                cloud = torch.cat((cloud, torch.full((1, 3), float("nan")))).T.contiguous().T
                mask = torch.ones(len(cloud), dtype=torch.bool)
                mask[-1] = False
                valid = mask.nonzero().flatten()
                cap, seed = 4, 27505
                ref = valid[self.reference(cloud[valid].numpy(), cap, res, seed)]
                state = torch.get_rng_state().clone()
                # The first fixture has a small dense rank span; the
                # second must use sparse rank ordering and lookup.
                cells = 1 << 20 if res == 32 else 0
                with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_GRID_OCCUPANCY_MAX_CELLS", cells), \
                     patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 13):
                    with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 10**9):
                        expected = data.spatial_sample(cloud, cap, res, seed, mask)
                    with patch.object(data, "_stable_ranked_point_order",
                                      wraps=data._stable_ranked_point_order) as sorter:
                        actual = data.spatial_sample(cloud, cap, res, seed, mask)
                    sorter.assert_called_once()
                    self.assertEqual(len(sorter.call_args.args[0]), 3*cap)
                    self.assertTrue(torch.equal(actual.indices, ref))
                    self.assertTrue(torch.equal(actual.indices, expected.indices))
                    self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                                expected.points.view(torch.int32)))
                    self.assertTrue(torch.equal(actual.mask, expected.mask))
                    # Two distinct equidistant coordinates per seven rows:
                    # all-family recovery still exceeds the original budget.
                    pair = torch.stack((centers - torch.tensor([.125, 0., 0.])/res,
                                        centers + torch.tensor([.125, 0., 0.])/res), dim=1)
                    duplicates = pair[:, torch.arange(7) % 2].reshape(-1, 3)
                    with patch.object(data, "_stable_ranked_point_order",
                                      wraps=data._stable_ranked_point_order) as sorter:
                        full = data.spatial_sample(duplicates, cap, res, seed)
                    self.assertEqual(len(sorter.call_args.args[0]), 7*cap)
                    self.assertEqual(full.indices.tolist(),
                                     self.reference(duplicates.numpy(), cap, res, seed))
                self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_cpu_selected_near_singletons_and_competitors(self):
        # Wide exact int64 ranks, deliberately scrambled source order,
        # duplicates and true geometric ties. A complete
        # admission pass proves singleton grids; competing groups must
        # retain all their records and the original stable tie rule.
        res = 32
        keys = torch.arange(12)[:, None] * torch.tensor([4099, 4093, 4001])
        keys[1, 0] = 0
        centers = (keys.float() + .5) * 2 / res
        rows = []
        for i, center in enumerate(centers):
            far = center + torch.tensor([.75, -.75, .75]) / res
            if i == 0:
                # FP32 squared distances invert the true order.
                pair = torch.tensor([[.026985999196767807, .015474237501621246,
                                      .03189665824174881],
                                     [.026986001059412956, .015474236570298672,
                                      .03189665824174881]])
                self.assertEqual(int((pair - center).square().sum(-1).argmin()), 1)
                self.assertEqual(int((pair.double() - center.double()).square().sum(-1).argmin()), 0)
                rows.extend([far] * 20 + list(pair))
            elif i == 1:
                zero = center.clone()
                zero[0] = 0.
                negative_zero = zero.clone()
                negative_zero[0] = -0.
                rows.extend([far] * 20 + [zero, negative_zero])
            elif i in (2, 9):
                left = center + torch.tensor([-.125, .125, 0.]) / res
                right = center + torch.tensor([.125, -.125, 0.]) / res
                rows.extend([far] * 20 + [right, left, left.clone()])
            else:
                rows.extend([far] * 20 + [center])
        cloud = torch.stack(rows)
        cloud = cloud[torch.randperm(len(cloud),
                      generator=torch.Generator().manual_seed(27601))]
        grid = data._sampling_grid(cloud, res)
        rank = data._cpu_grid_rank(grid)
        self.assertGreater(int(rank.max()), 2**32)
        ranks, lengths = torch.unique(rank, sorted=True, return_counts=True)
        positions = torch.arange(len(cloud))
        # Compare the new path with the original full admitted sort,
        # including the bounded run kernel for a competing workset.
        with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 7), \
             patch.object(data, "_CPU_REPRESENTATIVE_MIN_POINTS", 1), \
             patch.object(data, "_CPU_REPRESENTATIVE_BLOCK_POINTS", 2):
            candidates, counts = data._cpu_selected_near_candidates(
                cloud, grid, rank, positions, ranks, res)
            self.assertEqual(counts.tolist(), [2, 2, 3, 1, 1, 1, 1, 1, 1, 3, 1, 1])
            expected = data._cpu_sort_selected_representatives(
                cloud, grid, rank, candidates, counts, res)
            with patch.object(data, "_stable_ranked_point_order",
                              wraps=data._stable_ranked_point_order) as sorter:
                actual = data._cpu_selected_grid_representatives(
                    cloud, grid, rank, positions, lengths, ranks, res)
            sorter.assert_called_once()
            self.assertEqual(len(sorter.call_args.args[0]), 10)
        self.assertTrue(torch.equal(actual, expected))
        for slot, key in enumerate(ranks):
            ids = (rank == key).nonzero().flatten().tolist()
            self.assertEqual(int(actual[slot]), min(ids, key=lambda i: (
                float((cloud[i].double() - centers[slot].double()).square().sum()),
                tuple(cloud[i].tolist()), i)))

    def test_cpu_selected_near_all_singletons_and_finite_gate(self):
        # Dense and sparse production occupancy routes. Neither may
        # sort XYZ or evaluate the compact representative kernel when
        # there is one admitted record per selected grid.
        for res, keys in (
                (32, torch.arange(-12, 12)[:, None] * torch.tensor([1, 0, 0])),
                (4096, torch.arange(-12, 12)[:, None] * torch.tensor([89, 83, 71]))):
            with self.subTest(res=res):
                centers = (keys.float() + .5) * 2 / res
                far = centers + torch.tensor([.75, -.75, .75]) / res
                cloud = torch.cat((far.repeat_interleave(20, dim=0), centers))
                cloud = cloud[torch.randperm(len(cloud),
                    generator=torch.Generator().manual_seed(27602))]
                cloud = torch.cat((cloud, torch.full((1, 3), float("nan")))).T.contiguous().T
                mask = torch.ones(len(cloud), dtype=torch.bool)
                mask[-1] = False
                cap, seed = 4, 27603
                valid = mask.nonzero().flatten()
                reference = valid[self.reference(cloud[valid].numpy(), cap, res, seed)]
                state = torch.get_rng_state().clone()
                cells = 1 << 20 if res == 32 else 0
                with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_GRID_OCCUPANCY_MAX_CELLS", cells), \
                     patch.object(data, "_CPU_SPARSE_OCCUPANCY_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
                     patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 7):
                    with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 10**9):
                        expected = data.spatial_sample(cloud, cap, res, seed, mask)
                    with patch.object(data, "_stable_ranked_point_order",
                                      wraps=data._stable_ranked_point_order) as sorter, \
                         patch.object(data, "_grid_representatives",
                                      wraps=data._grid_representatives) as geom:
                        actual = data.spatial_sample(cloud, cap, res, seed, mask)
                    sorter.assert_not_called()
                    geom.assert_not_called()
                self.assertTrue(torch.equal(actual.indices, reference))
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
                self.assertTrue(torch.equal(state, torch.get_rng_state()))

        # A late non-finite distance must still be rejected by the first
        # complete-run scan, even if all earlier records suggest one winner.
        # Inject directly at the internal helper boundary: a valid public
        # grid is not constructed from these inconsistent inputs.
        cloud = torch.zeros((16, 3))
        cloud[-1, 0] = torch.finfo(torch.float32).max
        grid = torch.zeros_like(cloud, dtype=torch.long)
        rank = torch.zeros(len(cloud), dtype=torch.long)
        with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 3):
            with self.assertRaisesRegex(data.DataError, "non-finite distance"):
                data._cpu_selected_grid_representatives(
                    cloud, grid, rank, torch.arange(len(cloud)),
                    torch.tensor([len(cloud)]), torch.tensor([0]), 32)

    def test_cpu_selected_near_default_large_scan(self):
        # Actual default input capacity and resolution, above admission
        # threshold. Compare exact output with the real full selected sort.
        n = 1200000
        cloud = (torch.rand((n, 3),
                 generator=torch.Generator().manual_seed(27501)) - .5) * 1.8
        cloud[1::31] = cloud[::31][:len(cloud[1::31])]
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 10**9), \
             patch.object(data, "_stable_ranked_point_order",
                          wraps=data._stable_ranked_point_order) as full:
            expected = data.spatial_sample(cloud, 8192, 32, 27502)
        with patch.object(data, "_stable_ranked_point_order",
                          wraps=data._stable_ranked_point_order) as compact:
            actual = data.spatial_sample(cloud, 8192, 32, 27502)
        full.assert_called_once()
        compact.assert_called_once()
        original_size = len(full.call_args.args[0])
        compact_size = len(compact.call_args.args[0])
        self.assertGreaterEqual(original_size, data._CPU_SELECTED_NEAR_MIN_POINTS)
        self.assertGreater(compact_size, 0)
        self.assertLess(compact_size, 8192)
        self.assertLessEqual(compact_size, original_size // 4)
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_cpu_dense_occupied_selection_exact_ordinals(self):
        # Non-contiguous histogram with holes on both sides of block
        # boundaries, whole empty blocks, multiplicities, and a partial
        # final block. Counts are occupancy, not sampling weights.
        block = 17
        counts = np.zeros(2 * 101, dtype=np.int64)[::2]
        counts[[0, 1, 16, 17, 18, 51, 67, 68, 99, 100]] = [
            1, 700, 2, 31, 1, 3, 8, 1, 4, 900]
        seed = 29101
        before = torch.get_rng_state().clone()
        for histogram in (counts, np.ones(101, dtype=np.int64),
                          np.zeros(101, dtype=np.int64)):
            occupied = np.flatnonzero(histogram)
            for capacity in (1, 3, 10, 11, 25, 26, 101):
                with self.subTest(occupied=occupied.size, capacity=capacity):
                    expected = occupied
                    if occupied.size > capacity:
                        ordinals = torch.randperm(
                            occupied.size,
                            generator=torch.Generator().manual_seed(seed)
                        )[:capacity].sort().values.numpy()
                        expected = occupied[ordinals]
                    original = np.flatnonzero

                    def bounded_nonzero(values):
                        if capacity <= histogram.size // 4:
                            self.assertLessEqual(values.size, block)
                        return original(values)

                    with patch.object(data, "_CPU_DENSE_OCCUPANCY_MIN_CELLS", 1), \
                         patch.object(data, "_CPU_DENSE_OCCUPANCY_BLOCK_CELLS", block), \
                         patch.object(np, "flatnonzero", side_effect=bounded_nonzero), \
                         patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                        count, selected = data._cpu_dense_occupied_selection(
                            histogram, capacity, seed)
                    self.assertEqual(count, occupied.size)
                    np.testing.assert_array_equal(selected, expected)
                    self.assertEqual(selected.dtype, np.int64)
                    if occupied.size > capacity:
                        draw.assert_called_once()
                        self.assertEqual(draw.call_args.args[0], occupied.size)
                    else:
                        draw.assert_not_called()
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_cpu_dense_occupied_selection_real_sampling(self):
        # Actual normalized scans with >262144 histogram cells and a
        # dense encodable box. Use default capacity and a legal larger
        # grid resolution to exercise the unpatched production policy.
        res, capacity, seed = 128, 8192, 29102
        keys = torch.cartesian_prod(
            torch.arange(-40, 40), torch.arange(-40, 40),
            torch.arange(-32, 32))
        centers = (keys.float() + .5) * 2 / res
        hole_mask = torch.arange(len(centers)) % 7 != 1
        base = centers[hole_mask]
        # Include exact duplicate source records and genuinely competing
        # coordinates in the same cells, with source order shuffled.
        extra = base[::5].clone()
        extra[1::2, 0] += .125 / res
        mixed = torch.cat((base, extra))
        mixed = mixed[torch.randperm(
            len(mixed), generator=torch.Generator().manual_seed(29103))]
        mixed = torch.cat((mixed[:23], torch.full((1, 3), float("nan")), mixed[23:]))
        mixed = mixed.T.contiguous().T
        mask = torch.ones(len(mixed), dtype=torch.bool)
        mask[23] = False
        before = torch.get_rng_state().clone()
        for cloud, valid in ((centers, None), (mixed, mask)):
            with self.subTest(points=len(cloud)):
                # Complete stable ordering is the original general
                # sampling rule, independent of the dense optimization.
                with patch.object(data, "_cpu_select_over_capacity", return_value=None), \
                     patch.object(data, "_CPU_SORTED_RUN_SELECTION_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(cloud, capacity, res, seed, valid)
                # Observe storage without retaining it in mock call args.
                # The int64 histogram must be dead before source replay.
                import weakref
                original_select = data._cpu_dense_occupied_selection
                original_materialize = data._cpu_materialize_selected_blocks
                histograms = []

                def observe_select(counts, cap, local_seed):
                    self.assertGreaterEqual(counts.size,
                                            data._CPU_DENSE_OCCUPANCY_MIN_CELLS)
                    histograms.append(weakref.ref(counts))
                    return original_select(counts, cap, local_seed)

                def observe_materialize(source_blocks, total):
                    self.assertEqual(len(histograms), 1)
                    self.assertIsNone(histograms[0]())
                    return original_materialize(source_blocks, total)

                with patch.object(data, "_cpu_dense_occupied_selection",
                                  new=observe_select), \
                     patch.object(data, "_cpu_materialize_selected_blocks",
                                  new=observe_materialize), \
                     patch.object(data, "_cpu_select_sparse_over_capacity",
                                  side_effect=AssertionError("unexpected sparse route")):
                    actual = data.spatial_sample(cloud, capacity, res, seed, valid)
                self.assertEqual(len(histograms), 1)
                self.assertIsNone(histograms[0]())
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_cpu_dense_selected_source_block_replay(self):
        # Sparse hits within a dense lookup table, including empty source
        # blocks, adjacent hits, the final record, and a noncontiguous rank
        # view. The stream must be re-iterable, exact and bounded.
        rank = np.array([2, 4, 4, 0, 0, 0, 0, 0, 0, 0, 4, 4,
                         2, 3, 3, 2, 4, 0, 4], dtype=np.int64)
        backing = np.zeros((len(rank), 2), dtype=np.int64)
        backing[:, 0] = rank
        keep = np.array([False, False, True, False, True])
        expected = torch.from_numpy(np.flatnonzero(keep[rank]))
        with patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 3):
            def blocks():
                return data._cpu_dense_selected_blocks(backing[:, 0], keep)
            for _ in range(2):
                pieces = list(blocks())
                self.assertTrue(all(0 < len(piece) <= 3 for piece in pieces))
                self.assertTrue(torch.equal(torch.cat(pieces), expected))
            actual = data._cpu_materialize_selected_blocks(blocks, len(expected))
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual.dtype, torch.long)
        self.assertTrue(torch.equal(torch.from_numpy(backing[:, 0]), torch.from_numpy(rank)))

    def test_cpu_dense_streamed_admission_and_full_sort_fallback(self):
        # Selected rows occur throughout the scan. Include a rounded
        # FP32 distance reversal, actual ties, repeated identities and
        # an invalid masked source row. Use the pre-EC-278 selector as
        # a direct production reference by disabling the new route.
        res = 32
        keys = torch.arange(12)[:, None] * torch.tensor([1, 0, 0])
        centers = (keys.float() + .5) * 2 / res
        pair = torch.tensor([[.026985999196767807, .015474237501621246,
                              .03189665824174881],
                             [.026986001059412956, .015474236570298672,
                              .03189665824174881]])
        rows = []
        for i, center in enumerate(centers):
            far = center + torch.tensor([.75, -.75, .75]) / res
            if i == 0:
                candidates = list(pair) + [pair[0]]
            elif i % 3 == 0:
                left = center + torch.tensor([-.125, .125, 0.]) / res
                right = center + torch.tensor([.125, -.125, 0.]) / res
                candidates = [right, left, left.clone()]
            else:
                candidates = [center]
            rows.extend([far] * 24 + candidates)
        cloud = torch.stack(rows)
        cloud = cloud[torch.randperm(len(cloud), generator=torch.Generator().manual_seed(27801))]
        cloud = torch.cat((cloud[:17], torch.full((1, 3), float("nan")), cloud[17:]))
        cloud = cloud.T.contiguous().T
        mask = torch.ones(len(cloud), dtype=torch.bool)
        mask[17] = False
        valid = mask.nonzero().flatten()
        cap = 4
        # Choose a deterministic local seed that actually selects the
        # reversal cell, so the stream is tested against its true winner.
        seed = next(i for i in range(100) if 0 in torch.randperm(
            len(keys), generator=torch.Generator().manual_seed(i))[:cap])
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_GRID_RANK_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 11):
            with patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 10**9):
                expected = data.spatial_sample(cloud, cap, res, seed, mask)
            with patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 1), \
                 patch.object(data, "_cpu_materialize_selected_blocks",
                              side_effect=AssertionError("unexpected full bank")):
                actual = data.spatial_sample(cloud, cap, res, seed, mask)
            ref = valid[self.reference(cloud[valid].numpy(), cap, res, seed)]
            self.assertTrue(torch.equal(actual.indices, ref))
            self.assertTrue(torch.equal(actual.indices, expected.indices))
            self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                        expected.points.view(torch.int32)))
            self.assertTrue(torch.equal(actual.mask, expected.mask))

            # Two distinct equidistant coordinates per seven rows:
            # distinct candidates themselves exceed the admission budget.
            # Replay the full selected population, not a truncated prefix.
            twins = torch.stack((centers - torch.tensor([.125, 0., 0.])/res,
                                 centers + torch.tensor([.125, 0., 0.])/res), dim=1)
            dense = twins[:, torch.arange(7) % 2].reshape(-1, 3)
            dense = dense[torch.randperm(len(dense), generator=torch.Generator().manual_seed(27802))]
            with patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 10**9):
                expected = data.spatial_sample(dense, cap, res, seed)
            with patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 1), \
                 patch.object(data, "_cpu_materialize_selected_blocks",
                              wraps=data._cpu_materialize_selected_blocks) as full, \
                 patch.object(data, "_stable_ranked_point_order",
                              wraps=data._stable_ranked_point_order) as sorter:
                actual = data.spatial_sample(dense, cap, res, seed)
            full.assert_called_once()
            sorter.assert_called_once()
            self.assertEqual(full.call_args.args[1], 7 * cap)
            self.assertEqual(len(sorter.call_args.args[0]), 7 * cap)
            self.assertTrue(torch.equal(actual.indices, expected.indices))
            self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                        expected.points.view(torch.int32)))
            self.assertTrue(torch.equal(actual.mask, expected.mask))

            # Selected singleton runs bypass distance work, and admission
            # below its threshold also uses the same full-bank fallback.
            for points, threshold in ((centers, 1), (dense, 10**9)):
                with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", threshold), \
                     patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 10**9):
                    expected = data.spatial_sample(points, cap, res, seed)
                with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", threshold), \
                     patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 1):
                    actual = data.spatial_sample(points, cap, res, seed)
                self.assertTrue(torch.equal(actual.indices, expected.indices))
                self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                            expected.points.view(torch.int32)))
                self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_cpu_dense_streamed_admission_late_nonfinite(self):
        # Internal inconsistent grid injection (not a valid public grid):
        # a later selected record overflows the distance, while a large
        # non-selected record must never participate. The first traversal
        # must finish finite checking before admitting any winner.
        xyz = torch.zeros((32, 3))
        xyz[3, 0] = torch.finfo(torch.float32).max
        rank = torch.zeros(len(xyz), dtype=torch.long)
        rank[3] = 1
        grid = torch.zeros_like(xyz, dtype=torch.long)
        keep = np.array([True, False])
        ranks = torch.tensor([0])
        with patch.object(data, "_CPU_SELECTED_NEAR_MIN_POINTS", 1), \
             patch.object(data, "_CPU_SELECTED_NEAR_BLOCK_POINTS", 5):
            def blocks():
                return data._cpu_dense_selected_blocks(rank.numpy(), keep)
            # All selected points are duplicates: recovery keeps the
            # earliest selected source, ignoring the nonselected overflow.
            candidates, counts = data._cpu_selected_near_from_blocks(
                xyz, grid, rank, blocks, 31, ranks, 32)
            self.assertEqual(candidates.tolist(), [0])
            self.assertEqual(counts.tolist(), [1])
            xyz[-1, 0] = torch.finfo(torch.float32).max
            with self.assertRaisesRegex(data.DataError, "non-finite distance"):
                data._cpu_selected_near_from_blocks(
                    xyz, grid, rank, blocks, 31, ranks, 32)

    def test_cpu_dense_streamed_admission_default_capacity(self):
        # Real default capacity/resolution, dense occupancy and a
        # multi-block selected population well above the admission gate.
        cloud = (torch.rand((1200000, 3), generator=torch.Generator().manual_seed(27803))
                 - .5) * 1.8
        cloud[1::31] = cloud[::31][:len(cloud[1::31])]
        before = torch.get_rng_state().clone()
        with patch.object(data, "_CPU_DENSE_SELECTED_SCAN_MIN_POINTS", 10**9):
            expected = data.spatial_sample(cloud, 8192, 32, 27804)
        with patch.object(data, "_cpu_materialize_selected_blocks",
                          side_effect=AssertionError("unexpected full selected bank")), \
             patch.object(data, "_cpu_selected_near_from_blocks",
                          wraps=data._cpu_selected_near_from_blocks) as near:
            actual = data.spatial_sample(cloud, 8192, 32, 27804)
        near.assert_called_once()
        self.assertGreaterEqual(near.call_args.args[4], data._CPU_SELECTED_NEAR_MIN_POINTS)
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        self.assertTrue(torch.equal(actual.points.view(torch.int32),
                                    expected.points.view(torch.int32)))
        self.assertTrue(torch.equal(actual.mask, expected.mask))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_near_grid_center_distance_ordering(self):
        # Ordinary coordinates, default grid resolution. Test both false
        # ties and actual reversal of unequal rounded squared distances.
        center = torch.full((3,), 1/32)
        previous = torch.nextafter(center[0], torch.tensor(-float("inf")))
        cases = (
            (torch.tensor([[previous.item(), .01, .02],
                           [center[0].item(), .01, .02]]), 1),
            (torch.tensor([[.026985999196767807, .015474237501621246,
                            .03189665824174881],
                           [.026986001059412956, .015474236570298672,
                            .03189665824174881]]), 0),
            # Coordinate subtraction itself rounds to the same delta.
            (torch.tensor([[2.**-31, .01, .02],
                           [2.**-30, .01, .02]]), 1),
        )
        # Many separate real cells in an ordinary normalized scan. Moving
        # only x one representable step toward the center must improve
        # the squared distance, even if the other axes dominate the norm.
        generator = torch.Generator().manual_seed(7401)
        grid = torch.cartesian_prod(torch.arange(-8, 8), torch.arange(-8, 8),
                                    torch.arange(-4, 4))
        centers = (grid.float() + .5) / 16
        offset = (torch.rand(centers.shape, generator=generator)*.8 + .1)/32
        left = centers - offset
        nearer = left.clone()
        nearer[:, 0] = torch.nextafter(left[:, 0], centers[:, 0])
        pair = torch.stack((left, nearer), dim=1)
        reference = (pair.double() - centers[:, None].double()).square().sum(-1)
        ordinary = (pair - centers[:, None]).square().sum(-1)
        self.assertTrue((reference[:, 1] < reference[:, 0]).all())
        self.assertGreater(int((ordinary[:, 0] == ordinary[:, 1]).sum()), 0)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for i, (x, index) in enumerate(cases):
                exact = (x.double() - center.double()).square().sum(-1)
                self.assertEqual(exact.argmin().item(), index)
                native = (x - center).square().sum(-1)
                self.assertEqual(native.argmin().item(), 1-index)
                for ordered, expected in ((x, index), (x.flip(0), 1-index)):
                    with self.subTest(device=device, case=i, expected=expected):
                        result = data.spatial_sample(ordered.to(device), 1, 32, 17)
                        self.assertEqual(result.indices.cpu().tolist(), [expected])
                        torch.testing.assert_close(result.points.cpu(),
                                                   ordered[expected:expected+1],
                                                   atol=0., rtol=0.)
            xyz = pair.reshape(-1, 3).to(device)
            with torch.autocast(device, dtype=torch.bfloat16,
                                enabled=(device == "cpu" or torch.cuda.is_bf16_supported())):
                out = data.spatial_sample(xyz, len(grid), 32, 7401)
            expected = torch.arange(1, len(xyz), 2)
            torch.testing.assert_close(out.indices.cpu(), expected, atol=0, rtol=0)
            torch.testing.assert_close(out.points.cpu(), nearer, atol=0., rtol=0.)
            self.assertTrue(out.mask.all())


    def test_refined_grid_candidates_across_sampling_adapters(self):
        from rgformer.generation import sample_inference_input
        c = torch.full((3,), 1/32)
        lower = torch.nextafter(c[0], torch.tensor(-float("inf")))
        x = torch.tensor([
            [lower.item(), .01, .02], [c[0].item(), .01, .02],
            [c[0].item(), .01, .02],  # independent duplicate record
            [-.125, -.02, -.02],
            [.20, .01, .02],
        ])
        # Exact equal distance with permuted signed offsets. The earlier
        # grid/XYZ record wins regardless of input order or chunking.
        tied = c + torch.tensor([.125, 0., 0.]) + torch.tensor([
            [-.015625, .0078125, .00390625],
            [.0078125, -.015625, .00390625],
        ])
        x = torch.cat((x, tied))
        seed = 43
        input_seed = data.derive_seed(seed, "input")
        state = torch.get_rng_state().clone()
        # Force candidates of one group to cross the internal temporary
        # chunk boundary. Compare the real public sampling result against
        # an independent stable FP64 distance reference.
        with patch("rgformer.data._GRID_REFINEMENT_CHUNK", 1):
            for cap in (1, 3, 4, 6, 7, 9):
                expected = self.reference(x.numpy(), cap, 32, input_seed)
                a = data.spatial_sample(x, cap, 32, input_seed)
                self.assertEqual(a.indices[a.mask].tolist(), expected)
                torch.testing.assert_close(a.points[a.mask], x[expected],
                                           atol=0., rtol=0.)
                self.assertTrue((a.indices[~a.mask] == 0).all())
                self.assertTrue((a.points[~a.mask] == 0).all())
            expected = self.reference(x.numpy(), 4, 32, input_seed)
            cfg = {"data": {"num_points": 4, "sampling": {"grid_resolution": 32}},
                   "sampling_seed": seed}
            direct = sample_inference_input(x, cfg)
            self.assertEqual(direct.indices.tolist(), expected)
            # The exact same sampler supplies GPU hierarchy anchors, with
            # independent source identities and invalid padding isolated.
            pad = torch.full((1, 3), float("nan"))
            batch = torch.stack((torch.cat((x, pad)), torch.cat((x.flip(0), pad))))
            mask = torch.ones(batch.shape[:2], dtype=torch.bool)
            mask[:, -1] = False
            b = data.sample_batched(batch, mask, 4, 32, input_seed)
            for i in range(2):
                torch.testing.assert_close(b.points[i], direct.points,
                                           atol=0., rtol=0.)
                torch.testing.assert_close(b.points[i], batch[i, b.indices[i]],
                                           atol=0., rtol=0.)
            # Real read-only training and evaluation datasets must agree
            # with independent inference for the same scan and saved seed.
            with tempfile.TemporaryDirectory() as td:
                path = Path(td)
                scan = path / "near_ties.txt"
                np.savetxt(scan, x.numpy(), fmt="%.17g")
                db = path / "index.sqlite3"
                with closing(sqlite3.connect(db)) as con, con:
                    con.executescript((DB.parent / "schema.sql").read_text())
                    con.execute("INSERT INTO metadata VALUES(1,'near-ties',1,.02)")
                    con.execute("INSERT INTO samples VALUES(0,'sample',?,?)",
                                (str(scan), str(DB.parent / "references/sample_001.json")))
                with data.SnapshotIndex(db) as index:
                    train = data.PlateDataset(index, 4, 32, seed)[0]
                    source = data.fixed_evaluation_source(index, 1, seed)
                    evaluate = data.EvaluationDataset(index, 4, 32, seed, source)[0]
                    for sample in (train, evaluate):
                        torch.testing.assert_close(sample["points"], direct.points,
                                                   atol=0., rtol=0.)
                        torch.testing.assert_close(sample["point_mask"], direct.mask)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
