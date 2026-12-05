"""EC-12: independent deployment and normalized geometry file round trips."""
from contextlib import redirect_stderr
from copy import deepcopy
import gc
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch

import evaluate
import infer
import rgformer.export as result_export
import rgformer.inference as inference_impl
from rgformer.checkpoint import atomic_save_checkpoint, CheckpointError
from rgformer.data import read_geometry_json, read_xyz
from rgformer.export import (
    INFERENCE_FILENAMES, _write_exclusive, prediction_document,
    write_inference_geometry_exports, write_json_result, write_plate_ply,
    write_prediction_json, write_xyz_ply,
)
from rgformer.geometry import Plate
from rgformer.generation import GenerationResult
from rgformer.metrics import parameters_from_plates
from rgformer.model import RGFormer, run_inference
from tests.checkpoint_files import make_last
from tests.training_engine import smoke_config

ROOT = Path(__file__).resolve().parents[1]


def read_ply(path):
    """Independent PLY reader for this file contract using Python struct.

    Check actual bytes, header counts, scalar types and triangle index lists;
    no reuse of writer dtype, face templates or corner implementation.
    """
    with Path(path).open("rb") as stream:
        if stream.readline() != b"ply\n":
            raise AssertionError("not PLY")
        if stream.readline() != b"format binary_little_endian 1.0\n":
            raise AssertionError("unexpected PLY encoding")
        lines = []
        while True:
            raw = stream.readline()
            if not raw:
                raise AssertionError("unterminated PLY header")
            line = raw.decode("ascii").strip()
            if line == "end_header":
                break
            lines.append(line)
        n = int(next(x.split()[-1] for x in lines if x.startswith("element vertex ")))
        m = int(next(x.split()[-1] for x in lines if x.startswith("element face ")))
        assert all("property double " + axis in lines for axis in "xyz")
        assert "property list uchar int vertex_indices" in lines
        colored = "property uchar red" in lines
        fmt = struct.Struct("<dddBBB" if colored else "<ddd")
        vertices = [fmt.unpack(stream.read(fmt.size)) for _ in range(n)]
        facefmt = struct.Struct("<Biii")
        faces = [facefmt.unpack(stream.read(facefmt.size)) for _ in range(m)]
        assert all(f[0] == 3 for f in faces)
        assert stream.read() == b""
        coords = np.asarray([v[:3] for v in vertices], dtype=np.float64).reshape(n, 3)
        rgb = (np.asarray([v[3:] for v in vertices], dtype=np.uint8).reshape(n, 3)
               if colored else None)
        triangles = np.asarray([f[1:] for f in faces], dtype=np.int64).reshape(m, 3)
        return coords, triangles, rgb


def geometry():
    angle = 0.37
    c, s = np.cos(angle), np.sin(angle)
    # Non-symmetric column-axis rotation with a nontrivial normal.
    r = np.array([[0., 0., 1.], [c, -s, 0.], [s, c, 0.]])
    return dict(center=np.array([[.1234567890123456, -2., .3], [-3., .5, 2.]]),
                rotation=np.stack([r, np.eye(3)]),
                extent=np.array([[2., .9], [1.1, 3.]]),
                thickness=np.array([[.075], [.21]]))


def plate_snapshots(parameters):
    """Build the independent CPU FP32 snapshots returned by generation."""
    return tuple(Plate(*(torch.tensor(parameters[key][i:i + 1], dtype=torch.float32)
                         for key in ("center", "rotation", "extent", "thickness")))
                 for i in range(len(parameters["center"])))


class TestPLYGeometry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)

    def test_solid_midplane_topology_and_rotation(self):
        params = geometry()
        for mid, count, nfaces in ((False, 8, 12), (True, 4, 2)):
            path = self.out / ("mid.ply" if mid else "solid.ply")
            # Force separate chunks so plate indices must retain their offsets.
            with patch("rgformer.export._CHUNK", 1):
                write_plate_ply(path, params, midplanes=mid, color_by_patch=True)
            vertices, faces, rgb = read_ply(path)
            self.assertEqual(vertices.shape, (2 * count, 3))
            self.assertEqual(faces.shape, (2 * nfaces, 3))
            self.assertTrue(np.all(rgb[:count] == rgb[0]))
            self.assertTrue(np.all(rgb[count:] == rgb[count]))
            self.assertFalse(np.array_equal(rgb[0], rgb[count]))
            for i in range(2):
                v = vertices[i*count:(i+1)*count]
                f = faces[i*nfaces:(i+1)*nfaces] - i*count
                self.assertTrue(np.all((f >= 0) & (f < count)))
                center = params["center"][i]
                r = params["rotation"][i]
                size = np.r_[params["extent"][i], params["thickness"][i]]
                # Independent local-axis coordinate check for all corner signs.
                local = (v - center) @ r
                np.testing.assert_allclose(np.abs(local[:, :2]),
                                           np.broadcast_to(size[:2]/2, (count, 2)), atol=1e-14)
                np.testing.assert_allclose(np.abs(local[:, 2]), 0 if mid else size[2]/2, atol=1e-14)
                self.assertEqual(len(np.unique(v, axis=0)), count)
                a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
                normals = np.cross(b-a, c-a)
                directions = np.broadcast_to(r[:, 2], normals.shape) if mid else (a+b+c)/3-center
                self.assertTrue(np.all(np.sum(normals*directions, axis=1) > 0))
                if not mid:
                    # Closed manifold: each undirected triangle edge twice,
                    # with opposite directions; no extra duplicated faces.
                    from collections import Counter
                    edges = Counter((int(x), int(y)) for face in f
                                    for x, y in zip(face, np.roll(face, -1)))
                    self.assertTrue(all(n == 1 and edges[y, x] == 1
                                        for (x, y), n in edges.items()))

    def test_ordered_native_corners_and_palette_across_chunks(self):
        # A general non-symmetric rotation (all three axes oblique) and
        # non-square plates with distinct thicknesses. Cross both the
        # export chunk and palette cycle, and retain the stored FP64 input.
        def rotation(x, y, z):
            cx, sx = np.cos(x), np.sin(x)
            cy, sy = np.cos(y), np.sin(y)
            cz, sz = np.cos(z), np.sin(z)
            rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            return rz @ ry @ rx

        n = 15
        params = dict(
            center=np.array([[.1234567890123456 + i/10, -2.3, .17]
                             for i in range(n)]),
            rotation=np.stack([rotation(.2+i*.02, -.37, .61) for i in range(n)]),
            extent=np.array([[1.2 + i/20, .71] for i in range(n)]),
            thickness=np.array([[.013 + i/1000] for i in range(n)]))
        planar = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        for mid in (True, False):
            signs = [(a, b, 0) for a, b in planar] if mid else [
                (a, b, h) for h in (-1, 1) for a, b in planar]
            count = len(signs)
            expected = []
            for i in range(n):
                c, r = params["center"][i], params["rotation"][i]
                lengths = np.r_[params["extent"][i], params["thickness"][i]]
                # Independent explicit column-axis sum for each corner.
                for sign in signs:
                    expected.append(c + sum(r[:, j] * (sign[j]*lengths[j]/2)
                                            for j in range(3)))
            first = self.out / f"ordered_{mid}.ply"
            second = self.out / f"ordered_chunked_{mid}.ply"
            write_plate_ply(first, params, midplanes=mid, color_by_patch=True)
            with patch("rgformer.export._CHUNK", 4):
                write_plate_ply(second, params, midplanes=mid, color_by_patch=True)
            vertices, faces, rgb = read_ply(second)
            np.testing.assert_allclose(vertices, expected, rtol=2e-15, atol=2e-15)
            # Each group owns its own indices and RGB, even at chunk/tail
            # and palette boundaries.
            colors = rgb.reshape(n, count, 3)
            for i in range(n):
                f = faces[i*(2 if mid else 12):(i+1)*(2 if mid else 12)]
                self.assertTrue(np.all((f >= i*count) & (f < (i+1)*count)))
                np.testing.assert_array_equal(colors[i], np.broadcast_to(colors[i, 0], (count, 3)))
            self.assertFalse(np.array_equal(colors[11, 0], colors[12, 0]))
            np.testing.assert_array_equal(colors[12], colors[0])
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_native_vertex_overflow_aborts_after_valid_chunk(self):
        # Ordinary FP64 arithmetic no longer repairs unrepresentable or
        # sub-ULP corner expressions. Actual nonfinite serialized geometry
        # is an error even after an earlier valid chunk was written.
        params = geometry()
        params["center"][1, 0] = np.finfo(np.float64).max
        params["extent"][1, 0] = np.finfo(np.float64).max
        for mid in (True, False):
            path = self.out / f"overflow_{mid}.ply"
            with patch("rgformer.export._CHUNK", 1):
                with self.assertRaisesRegex(FloatingPointError, "non-finite PLY vertex"):
                    write_plate_ply(path, params, midplanes=mid)
            self.assertFalse(path.exists())
            self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

    def test_atomic_result_publication_failure_and_late_conflict(self):
        failed = self.out / "failed.json"

        def partial_then_fail(stream):
            stream.write("partial result")
            raise RuntimeError("injected writer failure")

        with self.assertRaisesRegex(RuntimeError, "injected writer failure"):
            _write_exclusive(failed, partial_then_fail, mode="w", encoding="utf-8")
        self.assertFalse(failed.exists())
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

        raced = self.out / "raced.json"

        def create_competing_result(stream):
            stream.write("our result")
            raced.write_bytes(b"other process result")

        with self.assertRaises(FileExistsError):
            _write_exclusive(raced, create_competing_result, mode="w", encoding="utf-8")
        self.assertEqual(raced.read_bytes(), b"other process result")
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

        # A late conflict must also be preserved by the real JSON entry point.
        document = {"value": 1}
        with self.assertRaises(FileExistsError):
            write_json_result(raced, document)
        self.assertEqual(raced.read_bytes(), b"other process result")

        # Exhausted temporary-name collisions must never remove another file.
        collision = self.out / ".rgformer-result-fixed.tmp"
        collision.write_bytes(b"keep")
        fixed_uuid = type("FixedUUID", (), {"hex": "fixed"})()
        with patch("rgformer._publication.uuid.uuid4", return_value=fixed_uuid):
            with self.assertRaisesRegex(FileExistsError, "could not reserve"):
                _write_exclusive(self.out / "unreserved.json", lambda stream: None, mode="w")
        self.assertEqual(collision.read_bytes(), b"keep")

        sync_failure = self.out / "sync-failure.json"
        with patch("rgformer._publication.os.fsync", side_effect=OSError("injected fsync failure")):
            with self.assertRaisesRegex(OSError, "injected fsync failure"):
                write_json_result(sync_failure, document)
        self.assertFalse(sync_failure.exists())
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [collision])

        if os.name != "nt":
            # If a POSIX filesystem permits linking but rejects temp unlink,
            # the already-published complete file remains a successful result.
            orphaned = self.out / "orphan-cleanup.json"
            original_unlink = Path.unlink

            def reject_temp_unlink(candidate, *args, **kwargs):
                if candidate.name.startswith(".rgformer-result-"):
                    raise PermissionError("injected temp unlink failure")
                return original_unlink(candidate, *args, **kwargs)

            with patch.object(Path, "unlink", reject_temp_unlink):
                with self.assertLogs("rgformer.export", level="WARNING") as captured:
                    write_json_result(orphaned, document)
            self.assertEqual(json.loads(orphaned.read_text(encoding="utf-8")), document)
            self.assertEqual(len(captured.records), 1)
            self.assertIn("could not remove temporary file", captured.output[0])
            for leftover in self.out.glob(".rgformer-result-*.tmp"):
                original_unlink(leftover)

    def test_ply_writer_failure_does_not_publish_partial_file(self):
        params = geometry()
        path = self.out / "interrupted.ply"
        with patch("rgformer.export._vertices", side_effect=RuntimeError("injected vertex failure")):
            with self.assertRaisesRegex(RuntimeError, "injected vertex failure"):
                write_plate_ply(path, params)
        self.assertFalse(path.exists())
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

    def test_json_result_streams_without_full_encode_and_preserves_bytes(self):
        patches = [
            {"patch_id": i, "step": i + 1,
             "center": [i / 10.0, -0.25, 0.5],
             "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
             "length": 1.25, "width": 0.75, "thickness": 0.0125}
            for i in range(1024)
        ]
        document = {"label": "归一化预测", "patches": patches, "termination": "eos"}
        expected = (json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2)
                    + "\n").encode("utf-8")
        path = self.out / "streamed.json"
        # JSONEncoder.encode is the whole-document path used by json.dumps.
        # json.dump must instead consume iterencode chunks into the temp file.
        with patch.object(json.JSONEncoder, "encode",
                          side_effect=AssertionError("whole-document encoding used")):
            write_json_result(path, document)
        self.assertEqual(path.read_bytes(), expected)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), document)
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

    def test_json_stream_failure_cleans_partial_temporary_file(self):
        document = {"written_before_failure": [1, 2, 3], "invalid": float("nan")}
        path = self.out / "invalid-stream.json"
        with self.assertRaises(ValueError):
            write_json_result(path, document)
        self.assertFalse(path.exists())
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

    def test_prediction_writer_preserves_schema_bytes_and_order(self):
        # Include empty EOS/diagnostic results, one ADD, and a longer sequence.
        # Float32 promotion and negative zero must retain the old JSON spelling.
        base = geometry()
        cases = ((0, np.float64), (1, np.float32), (1025, np.float64))
        for count, dtype in cases:
            params = {key: value[np.arange(count) % len(value)].astype(dtype)
                      for key, value in base.items()}
            if count:
                params["center"][0, 0] = -0.0
            for termination in ("eos", "timeout", "cancelled", "numerical_error",
                                "resource_error", "runtime_error"):
                with self.subTest(count=count, dtype=dtype, termination=termination):
                    path = self.out / f"prediction-{count}-{termination}.json"
                    expected = prediction_document(params, termination)
                    write_prediction_json(path, params, termination)
                    self.assertEqual(path.read_bytes(), (
                        json.dumps(expected, ensure_ascii=False, allow_nan=False, indent=2)
                        + "\n").encode("utf-8"))
                    record = read_geometry_json(path, reference=False)
                    self.assertEqual(record.document["termination"], termination)
                    self.assertEqual([p["patch_id"] for p in record.document["patches"]],
                                     list(range(count)))
                    self.assertEqual([p["step"] for p in record.document["patches"]],
                                     list(range(1, count + 1)))
                    for key in params:
                        np.testing.assert_array_equal(record.parameters[key], params[key])
                    if count:
                        self.assertTrue(np.signbit(record.parameters["center"][0, 0]))

    def test_prediction_writer_consumes_bounded_batches(self):
        params = {key: value[np.arange(5) % len(value)]
                  for key, value in geometry().items()}
        expected = prediction_document(params, "timeout")
        original_patches = result_export._prediction_patches
        original_encode = json.JSONEncoder.encode
        encoded = []

        def encode(encoder, value):
            if isinstance(value, list):
                self.assertLessEqual(len(value), 2)
                self.assertGreater(len(value), 0)
                encoded.extend(item["patch_id"] for item in value)
            else:
                self.assertNotIn("patches", value)
            return original_encode(encoder, value)

        def patches(arrays):
            for i, item in enumerate(original_patches(arrays)):
                # Before consuming another batch, previous patches must
                # already have been encoded, not accumulated in a document.
                if i % 2 == 0:
                    self.assertEqual(encoded, list(range(i)))
                yield item

        path = self.out / "streamed.json"
        with patch.object(result_export, "_PREDICTION_JSON_CHUNK", 2), \
             patch.object(result_export, "_prediction_patches", side_effect=patches), \
             patch.object(json.JSONEncoder, "encode", encode):
            write_prediction_json(path, params, "timeout")
        self.assertEqual(encoded, list(range(5)))
        self.assertEqual(path.read_bytes(), (
            json.dumps(expected, ensure_ascii=False, allow_nan=False, indent=2)
            + "\n").encode("utf-8"))

    def test_plate_snapshot_exports_match_parameter_bank(self):
        # Independent inference can serialize its existing CPU FP32 Plate
        # snapshots directly. Every batch must retain the exact promoted
        # float64 values, global ADD indices, JSON spelling and PLY bytes.
        plates = plate_snapshots(geometry())
        parameters = parameters_from_plates(plates)
        with patch("rgformer.export._PREDICTION_JSON_CHUNK", 1), \
             patch("rgformer.export._CHUNK", 1):
            expected_json = self.out / "expected.json"
            actual_json = self.out / "actual.json"
            write_prediction_json(expected_json, parameters, "timeout")
            write_prediction_json(actual_json, plates, "timeout")
            self.assertEqual(actual_json.read_bytes(), expected_json.read_bytes())
            document = json.loads(actual_json.read_text(encoding="utf-8"))
            self.assertEqual([p["patch_id"] for p in document["patches"]], [0, 1])
            self.assertEqual([p["step"] for p in document["patches"]], [1, 2])

            for midplanes in (False, True):
                expected = self.out / f"expected-{midplanes}.ply"
                actual = self.out / f"actual-{midplanes}.ply"
                write_plate_ply(expected, parameters, midplanes=midplanes,
                                color_by_patch=True)
                write_plate_ply(actual, plates, midplanes=midplanes,
                                color_by_patch=True)
                self.assertEqual(actual.read_bytes(), expected.read_bytes())

    def test_combined_inference_exports_reuse_chunks_and_match_legacy_bytes(self):
        plates = plate_snapshots(geometry())
        parameters = parameters_from_plates(plates)
        expected_json = self.out / "expected-combined.json"
        expected_solid = self.out / "expected-combined.ply"
        expected_mid = self.out / "expected-combined-mid.ply"
        actual_json = self.out / "actual-combined.json"
        actual_solid = self.out / "actual-combined.ply"
        actual_mid = self.out / "actual-combined-mid.ply"
        write_prediction_json(expected_json, parameters, "timeout")
        write_plate_ply(expected_solid, parameters, color_by_patch=True)
        write_plate_ply(expected_mid, parameters, midplanes=True, color_by_patch=True)

        original = result_export._plate_parameter_arrays
        converted = []

        def convert(batch):
            converted.append(len(batch))
            return original(batch)

        with patch("rgformer.export._CHUNK", 1), \
             patch("rgformer.export._PREDICTION_JSON_CHUNK", 1), \
             patch.object(result_export, "_plate_parameter_arrays", side_effect=convert):
            write_inference_geometry_exports(
                actual_json, actual_solid, plates, "timeout",
                midplanes_path=actual_mid, color_by_patch=True)
        self.assertEqual(converted, [1, 1])
        self.assertEqual(actual_json.read_bytes(), expected_json.read_bytes())
        self.assertEqual(actual_solid.read_bytes(), expected_solid.read_bytes())
        self.assertEqual(actual_mid.read_bytes(), expected_mid.read_bytes())

    def test_combined_inference_export_failure_and_late_conflict(self):
        plates = list(plate_snapshots(geometry()))
        plates[1] = Plate(
            torch.tensor([[float("nan"), 0., 0.]], dtype=torch.float32),
            plates[1].rotation, plates[1].extent, plates[1].thickness)
        patches = self.out / "group-invalid.json"
        solid = self.out / "group-invalid.ply"
        mid = self.out / "group-invalid-mid.ply"
        with patch("rgformer.export._CHUNK", 1):
            with self.assertRaisesRegex(ValueError, "non-finite export geometry"):
                write_inference_geometry_exports(
                    patches, solid, plates, "timeout", midplanes_path=mid)
        self.assertFalse(patches.exists())
        self.assertFalse(solid.exists())
        self.assertFalse(mid.exists())
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

        valid = plate_snapshots(geometry())
        conflict = self.out / "foreign-mid.ply"
        conflict.write_bytes(b"foreign midplane")
        patches = self.out / "group-late.json"
        solid = self.out / "group-late.ply"
        with self.assertRaises(FileExistsError):
            write_inference_geometry_exports(
                patches, solid, valid, "timeout", midplanes_path=conflict)
        self.assertTrue(patches.is_file())
        self.assertTrue(solid.is_file())
        self.assertEqual(conflict.read_bytes(), b"foreign midplane")
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

    def test_plate_snapshot_export_late_failure_is_atomic(self):
        parameters = geometry()
        plates = list(plate_snapshots(parameters))
        plates[1] = Plate(
            torch.tensor([[float("nan"), 0., 0.]], dtype=torch.float32),
            plates[1].rotation, plates[1].extent, plates[1].thickness)
        json_path = self.out / "invalid-plates.json"
        ply_path = self.out / "invalid-plates.ply"
        with patch("rgformer.export._PREDICTION_JSON_CHUNK", 1):
            with self.assertRaisesRegex(ValueError, "non-finite export geometry"):
                write_prediction_json(json_path, plates, "timeout")
        with patch("rgformer.export._CHUNK", 1):
            with self.assertRaisesRegex(ValueError, "non-finite export geometry"):
                write_plate_ply(ply_path, plates)
        self.assertFalse(json_path.exists())
        self.assertFalse(ply_path.exists())
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

    def test_empty_plate_snapshot_sequence_exports(self):
        json_path = self.out / "empty-plates.json"
        ply_path = self.out / "empty-plates.ply"
        write_prediction_json(json_path, (), "eos")
        write_plate_ply(ply_path, ())
        self.assertEqual(json.loads(json_path.read_text()) ["patches"], [])
        vertices, faces, _ = read_ply(ply_path)
        self.assertEqual((vertices.shape, faces.shape), ((0, 3), (0, 3)))
        group_json = self.out / "empty-group.json"
        group_ply = self.out / "empty-group.ply"
        group_mid = self.out / "empty-group-mid.ply"
        write_inference_geometry_exports(
            group_json, group_ply, (), "eos", midplanes_path=group_mid)
        self.assertEqual(json.loads(group_json.read_text())["patches"], [])
        self.assertEqual(read_ply(group_ply)[0].shape, (0, 3))
        self.assertEqual(read_ply(group_mid)[0].shape, (0, 3))

    def test_prediction_writer_validation_and_atomic_failure(self):
        params = geometry()
        path = self.out / "prediction.json"
        # Identical validation contract, including a late invalid plate.
        invalid = []
        for key, index, value in (("center", (1, 2), float("inf")),
                                  ("extent", (1, 0), 0.),
                                  ("thickness", (1, 0), -1.)):
            bad = deepcopy(params)
            bad[key][index] = value
            invalid.append((bad, "eos"))
        invalid += [(dict(params, rotation=params["rotation"][:1]), "eos"),
                    (dict(params, center=params["center"][:, :2]), "eos"),
                    (params, "input_error")]
        for bad, termination in invalid:
            with self.assertRaises(ValueError):
                write_prediction_json(path, bad, termination)
            self.assertEqual(list(self.out.iterdir()), [])

        original_patches = result_export._prediction_patches

        def invalid_patch(arrays):
            for i, item in enumerate(original_patches(arrays)):
                if i == 1:
                    item["length"] = float("nan")
                yield item

        # Fail after encoding at least one valid patch. Never publish a
        # syntactically truncated or non-finite final JSON.
        with patch.object(result_export, "_PREDICTION_JSON_CHUNK", 1), \
             patch.object(result_export, "_prediction_patches", side_effect=invalid_patch):
            with self.assertRaises(ValueError):
                write_prediction_json(path, params, "timeout")
        self.assertEqual(list(self.out.iterdir()), [])

        def racing_patches(arrays):
            for i, item in enumerate(original_patches(arrays)):
                if i == 1:
                    path.write_bytes(b"foreign result")
                yield item

        with patch.object(result_export, "_PREDICTION_JSON_CHUNK", 1), \
             patch.object(result_export, "_prediction_patches", side_effect=racing_patches):
            with self.assertRaises(FileExistsError):
                write_prediction_json(path, params, "timeout")
        self.assertEqual(path.read_bytes(), b"foreign result")
        self.assertEqual(list(self.out.iterdir()), [path])

    def test_schema_empty_uncolored_exclusive(self):
        params = geometry()
        doc = prediction_document(params, "timeout")
        self.assertEqual([p["step"] for p in doc["patches"]], [1, 2])
        self.assertEqual([p["patch_id"] for p in doc["patches"]], [0, 1])
        path = self.out / "patches.json"
        write_json_result(path, doc)
        record = read_geometry_json(path, reference=False)
        self.assertEqual(record.document["termination"], "timeout")
        for key in params:
            np.testing.assert_array_equal(record.parameters[key], params[key])
        empty = {k: v[:0] for k, v in params.items()}
        for mid in (False, True):
            path = self.out / f"empty_{mid}.ply"
            write_plate_ply(path, empty, midplanes=mid)
            v, f, rgb = read_ply(path)
            self.assertEqual((v.shape, f.shape, rgb), ((0, 3), (0, 3), None))
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_plate_ply(path, params)
            self.assertEqual(path.read_bytes(), before)
        self.assertEqual(prediction_document(empty, "eos")["patches"], [])
        bad = deepcopy(params)
        bad["thickness"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            write_plate_ply(self.out/"bad.ply", bad)
        self.assertFalse((self.out/"bad.ply").exists())

    def test_all_original_xyz_and_reference_option(self):
        scan = ROOT/"examples/database/scans/sample_004.txt"
        xyz = read_xyz(scan).numpy()
        self.assertGreater(len(xyz), 64)
        self.assertLess(len(np.unique(xyz, axis=0)), len(xyz))
        cloud = self.out/"input.ply"
        with patch("rgformer.export._CHUNK", 7):
            write_xyz_ply(cloud, xyz)
        v, f, rgb = read_ply(cloud)
        np.testing.assert_array_equal(v, xyz)
        self.assertEqual(len(f), 0)
        self.assertIsNone(rgb)

        cfg = self.out/"rules.yaml"
        cfg.write_text("evaluation: {surface_grid_size: 4}\n", encoding="utf-8")
        pred = self.out/"pred.json"
        ref = self.out/"ref.json"
        doc = prediction_document(geometry(), "eos")
        write_json_result(pred, doc)
        doc.pop("generation")
        doc.pop("termination")
        for item in doc["patches"]:
            item.pop("step")
        write_json_result(ref, doc)
        result = self.out/"evaluation"
        args = ["--config", str(cfg), "--prediction", str(pred),
                "--reference", str(ref), "--output", str(result)]
        self.assertEqual(evaluate.main(args + ["--export-reference"]), 0)
        self.assertEqual(set(p.name for p in result.iterdir()), {"metrics.json", "reference.ply"})
        self.assertEqual(json.loads((result/"metrics.json").read_text())["F"], 1.)
        v, f, _ = read_ply(result/"reference.ply")
        self.assertEqual((len(v), len(f)), (16, 24))
        np.testing.assert_allclose(v[:8].mean(axis=0), geometry()["center"][0], atol=1e-15)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluate.main(["--config", str(cfg), "--checkpoint", "absent",
                           "--output", str(result), "--export-reference"])

    def test_staged_xyz_preserves_bytes_and_releases_source(self):
        # Noncontiguous FP32 input, duplicate point, signed zero, smallest
        # subnormal, and a short final vertex chunk. The PLY must promote
        # the original stored values, and never keep the source alive.
        owner = np.zeros((10, 6), dtype=np.float32)
        xyz = owner[:, ::2]
        xyz[:, 0] = np.arange(10, dtype=np.float32) / 16
        xyz[:, 1] = -0.0
        xyz[:, 2] = np.nextafter(np.float32(0), np.float32(1))
        xyz[1] = xyz[0]
        expected = np.ascontiguousarray(xyz, dtype="<f8")
        source = weakref.ref(xyz)
        storage = weakref.ref(owner)
        path = self.out / "staged.ply"
        original_finite = np.isfinite

        def bounded_finite(values, *args, **kwargs):
            # All finite checks must use the vertex chunk, not the scan.
            self.assertLessEqual(np.asarray(values).size, 9)
            return original_finite(values, *args, **kwargs)

        with patch.object(result_export, "_CHUNK", 3), \
             patch.object(result_export.np, "isfinite", new=bounded_finite):
            with result_export._stage_xyz_ply(path, xyz) as publish:
                del xyz, owner
                gc.collect()
                self.assertIsNone(source())
                self.assertIsNone(storage())
                self.assertFalse(path.exists())
                self.assertEqual(len(list(self.out.glob(".rgformer-result-*.tmp"))), 1)
                publish()
        payload = path.read_bytes().split(b"end_header\n", 1)[1]
        self.assertEqual(payload, expected.tobytes())
        vertices, faces, color = read_ply(path)
        self.assertEqual(vertices.astype("<f8").tobytes(), expected.tobytes())
        self.assertEqual(len(faces), 0)
        self.assertIsNone(color)
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

    def test_staged_xyz_failure_or_abandonment_has_no_partial_publication(self):
        xyz = np.arange(30, dtype=np.float32).reshape(10, 3) / 32
        abandoned = self.out / "abandoned.ply"
        with result_export._stage_xyz_ply(abandoned, xyz):
            self.assertFalse(abandoned.exists())
        self.assertFalse(abandoned.exists())
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

        cancelled = self.out / "cancelled.ply"
        with self.assertRaises(KeyboardInterrupt):
            with result_export._stage_xyz_ply(cancelled, xyz):
                raise KeyboardInterrupt("cancel before publication")
        self.assertFalse(cancelled.exists())
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

        raced = self.out / "raced.ply"
        with self.assertRaises(FileExistsError):
            with result_export._stage_xyz_ply(raced, xyz) as publish:
                raced.write_bytes(b"other owner's file")
                publish()
        self.assertEqual(raced.read_bytes(), b"other owner's file")
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])

        # Invalid coordinates occur after several valid chunks have been
        # written privately; preserve the public writer's ValueError.
        invalid = self.out / "invalid.ply"
        xyz[-1, 1] = np.nan
        with patch.object(result_export, "_CHUNK", 3):
            with self.assertRaisesRegex(ValueError, "expected finite original XYZ"):
                write_xyz_ply(invalid, xyz)
        self.assertFalse(invalid.exists())
        self.assertEqual(list(self.out.glob(".rgformer-result-*.tmp")), [])


class TestRealInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = smoke_config()
        cfg["evaluation"].update(sample_count=1, surface_grid_size=4)
        cls.payload = make_last(cfg, ema=True)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root/"moved and renamed.pt"
        self.scan = self.root/"new scan.txt"
        # No reference or database is available through the deployment API.
        self.scan.write_bytes((ROOT/"examples/database/scans/sample_004.txt").read_bytes())

    def deploy(self, out, **overrides):
        with patch("rgformer.data.SnapshotIndex.__init__", side_effect=AssertionError("DB access")), \
             patch("rgformer.config.read_yaml", side_effect=AssertionError("YAML access")), \
             patch.object(RGFormer, "initialize_for_training", side_effect=AssertionError("h0 access")):
            return run_inference(checkpoint=self.model, input_path=self.scan,
                                 output=out, device="cpu", **overrides)

    def test_batch_cli_reuses_checkpoint_and_preserves_per_scan_geometry(self):
        atomic_save_checkpoint(self.model, self.payload)
        scans = self.root / "批量 scans"
        scans.mkdir()
        (scans / "A.txt").write_bytes(self.scan.read_bytes())
        (scans / "b malformed.txt").write_text("invalid scan\n", encoding="utf-8")
        (scans / "C.TXT").write_text("0 0 0\n0.1 0.2 0.3\n", encoding="utf-8")
        (scans / "ignored.json").write_text("{}", encoding="utf-8")
        (scans / "nested").mkdir()
        (scans / "nested" / "ignored.txt").write_text("0 0 0\n", encoding="utf-8")
        output = self.root / "batch results"
        original_decode = RGFormer.decode_step

        def decode(model, memory, state, prev_plate=None):
            prediction, next_state = original_decode(model, memory, state, prev_plate=prev_plate)
            # Real geometry and incremental state; force one ADD then EOS
            # solely to exercise the nonempty export path for both objects.
            logits = torch.full_like(prediction.eos_logits, -5. if prev_plate is None else 5.)
            return prediction._replace(eos_logits=logits), next_state

        with patch.object(RGFormer, "decode_step", new=decode), \
             patch.object(inference_impl, "load_checkpoint_model",
                          wraps=inference_impl.load_checkpoint_model) as load:
            code = infer.main([
                "--checkpoint", str(self.model), "--input-dir", str(scans),
                "--output", str(output), "--device", "cpu", "--timeout-seconds", "10",
            ])
            self.assertEqual(code, 1)  # malformed object is never a successful batch
            self.assertEqual(load.call_count, 1)
        report = json.loads((output / "batch.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "completed")
        self.assertEqual([report[key] for key in ("sample_count", "attempted_count",
                         "eos_count", "nonempty_eos_count", "failed_count",
                         "not_attempted_count")], [3, 3, 2, 2, 1, 0])
        rows = report["samples"]
        self.assertEqual([Path(row["input"]).name for row in rows],
                         ["A.txt", "b malformed.txt", "C.TXT"])
        self.assertEqual([row["status"] for row in rows], ["eos", "input_error", "eos"])
        self.assertEqual(rows[1]["error_type"], "DataError")
        self.assertIsNone(rows[1]["run_json"])
        self.assertFalse((output / rows[1]["output"] / "run.json").exists())
        for row in (rows[0], rows[2]):
            item = output / row["output"]
            self.assertEqual(row["plate_count"], 1)
            record = json.loads((output / row["run_json"]).read_text(encoding="utf-8"))
            self.assertEqual(record["input"], str(Path(row["input"]).resolve()))
            self.assertEqual(record["device"], "cpu")
            self.assertEqual(record["termination"], "eos")
            self.assertEqual(record["decode_steps"], 2)
            np.testing.assert_array_equal(read_ply(item / "input_xyz.ply")[0],
                                          read_xyz(row["input"]).numpy())
            single = self.root / ("single-" + row["output"])
            with patch.object(RGFormer, "decode_step", new=decode):
                result = run_inference(checkpoint=self.model, input_path=Path(row["input"]),
                                       output=single, device="cpu", timeout_seconds=10.)
            self.assertEqual((result.termination, result.plate_count), ("eos", 1))
            for name in ("patches.json", "model.ply", "midplanes.ply", "input_xyz.ply"):
                self.assertEqual((item / name).read_bytes(), (single / name).read_bytes())
        old = (output / "batch.json").read_bytes()
        with patch.object(inference_impl, "load_checkpoint_model",
                          side_effect=AssertionError("must reject output before loading")):
            with self.assertRaises(FileExistsError):
                inference_impl.run_batch_inference(
                    checkpoint=self.model, input_dir=scans, output=output, device="cpu")
            with self.assertRaises(FileExistsError):
                self.deploy(output)
        self.assertEqual((output / "batch.json").read_bytes(), old)

    def test_batch_failure_boundaries(self):
        atomic_save_checkpoint(self.model, self.payload)
        scans = self.root / "scans"
        scans.mkdir()
        for name in ("a.txt", "b.txt", "c.txt"):
            (scans / name).write_bytes(self.scan.read_bytes())
        snapshot = plate_snapshots(geometry())[0]
        timeout = GenerationResult((snapshot,), "timeout", .1, 1,
                                   None, "generation time guard expired", True)
        unsafe = GenerationResult((), "runtime_error", .1, 1,
                                  "RuntimeError", "unsafe device context", False)
        with patch.object(inference_impl, "generate", side_effect=[timeout, unsafe]) as generate:
            out = self.root / "aborted batch"
            report = inference_impl.run_batch_inference(
                checkpoint=self.model, input_dir=scans, output=out, device="cpu")
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(report["status"], "aborted")
        self.assertEqual(report["failed_count"], 2)
        self.assertEqual(report["not_attempted_count"], 1)
        self.assertEqual([row["termination"] for row in report["samples"]],
                         ["timeout", "runtime_error", None])
        self.assertEqual(len(read_ply(out / "000001" / "model.ply")[0]), 8)
        self.assertFalse((out / "000003").exists())
        self.assertEqual(json.loads((out / "batch.json").read_text()), report)

        # Cancellation before any sample must not look like completed EOS.
        out = self.root / "cancelled batch"
        with patch.object(inference_impl, "generate",
                          side_effect=AssertionError("generated after cancellation")):
            report = inference_impl.run_batch_inference(
                checkpoint=self.model, input_dir=scans, output=out,
                device="cpu", cancelled=lambda: True)
        self.assertEqual(report["status"], "cancelled")
        self.assertEqual(report["attempted_count"], 0)
        self.assertEqual(report["not_attempted_count"], 3)
        self.assertEqual(set(p.name for p in out.iterdir()), {"batch.json"})

    def test_real_empty_eos_defaults_optional_files_and_conflict(self):
        payload = deepcopy(self.payload)
        payload["inference_config"]["runtime"]["sample_timeout_seconds"] = 10.
        atomic_save_checkpoint(self.model, payload)
        out = self.root/"empty"
        result = self.deploy(out)
        self.assertTrue(result.normal_eos)
        self.assertEqual(result.plate_count, 0)
        run = json.loads((out/"run.json").read_text())
        self.assertEqual(run["checkpoint"], str(self.model))
        self.assertEqual(run["weights_kind"], "raw")  # last defaults to raw
        self.assertEqual(run["timeout_seconds"], 10.)
        self.assertEqual(run["eos_threshold"], payload["inference_config"]["infer"]["eos_threshold"])
        self.assertEqual(run["input_point_count"], 100)
        self.assertLess(run["sampled_point_count"], run["input_point_count"])
        self.assertEqual(set(p.name for p in out.iterdir()), set(INFERENCE_FILENAMES))
        self.assertEqual(len(read_ply(out/"model.ply")[0]), 0)
        np.testing.assert_array_equal(read_ply(out/"input_xyz.ply")[0],
                                      read_xyz(self.scan).numpy())
        self.assertEqual(read_geometry_json(out/"patches.json", reference=False).document["patches"], [])

        # Even disabled optional names conflict before model or TXT access.
        payload["inference_config"]["infer"].update(export_midplanes=False,
                      export_input_xyz=False, color_by_patch=False)
        atomic_save_checkpoint(self.model, payload)
        disabled = self.root/"disabled"
        disabled.mkdir()
        (disabled/"unrelated.txt").write_text("preserve")
        (disabled/"midplanes.ply").write_bytes(b"existing")
        with patch("rgformer.inference.load_checkpoint_model", side_effect=AssertionError("loaded")):
            with self.assertRaises(FileExistsError):
                self.deploy(disabled)
        self.assertEqual((disabled/"midplanes.ply").read_bytes(), b"existing")
        new = self.root/"no_optional"
        self.deploy(new, weights="ema", eos_threshold=.8, timeout_seconds=20.)
        run = json.loads((new/"run.json").read_text())
        self.assertEqual(run["weights_kind"], "ema")
        self.assertEqual(run["eos_threshold"], .8)
        self.assertEqual(run["timeout_seconds"], 20.)
        self.assertEqual(set(p.name for p in new.iterdir()), {"model.ply", "patches.json", "run.json"})
        self.assertIsNone(read_ply(new/"model.ply")[2])
        self.assertEqual(torch.load(self.model, weights_only=True)["inference_config"],
                         payload["inference_config"])

    def test_inference_exports_cpu_snapshots_without_full_parameter_bank(self):
        payload = deepcopy(self.payload)
        payload["inference_config"]["runtime"]["sample_timeout_seconds"] = 10.
        atomic_save_checkpoint(self.model, payload)
        source = geometry()
        snapshot = plate_snapshots(source)[0]
        generated = GenerationResult((snapshot,), "timeout", 0.01, 1,
                                     "TimeoutError", "injected timeout", True)
        out = self.root / "snapshot-export"
        # Exercise the real model loading, input preparation, namespace and
        # file writers, while making any attempt to construct the former
        # full-sequence FP64 bank fail immediately.
        with patch.object(inference_impl, "generate", return_value=generated), \
             patch.object(inference_impl, "parameters_from_plates",
                          side_effect=AssertionError("full parameter bank"), create=True):
            result = self.deploy(out)
        self.assertIs(result, generated)
        record = json.loads((out / "patches.json").read_text(encoding="utf-8"))
        self.assertEqual(record["termination"], "timeout")
        self.assertEqual(len(record["patches"]), 1)
        self.assertEqual(record["patches"][0]["patch_id"], 0)
        vertices, faces, _ = read_ply(out / "model.ply")
        self.assertEqual((vertices.shape, faces.shape), ((8, 3), (12, 3)))
        mid_vertices, mid_faces, _ = read_ply(out / "midplanes.ply")
        self.assertEqual((mid_vertices.shape, mid_faces.shape), ((4, 3), (2, 3)))
        run = json.loads((out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["plate_count"], 1)
        self.assertEqual(run["termination"], "timeout")

    def test_inference_releases_full_scan_before_real_generation(self):
        original_text = self.scan.read_bytes()
        expected = read_xyz(self.scan).numpy().copy()
        original_generate = inference_impl.generate
        original_decode = RGFormer.decode_step
        for enabled in (True, False):
            with self.subTest(export_input_xyz=enabled):
                self.scan.write_bytes(original_text)
                payload = deepcopy(self.payload)
                payload["inference_config"]["infer"]["export_input_xyz"] = enabled
                atomic_save_checkpoint(self.model, payload)
                out = self.root / f"scan-lifetime-{enabled}"
                snapshots = []
                calls = 0
                observed = False

                def tracked_read(path):
                    # Use the real strict reader, then give the test a
                    # known NumPy allocation backing the real CPU tensor.
                    # Check both tensor identity and the underlying storage,
                    # not merely the Python name of a torch tensor/view.
                    owner = read_xyz(path).numpy().copy()
                    tensor = torch.from_numpy(owner)
                    snapshots.append((weakref.ref(owner), weakref.ref(tensor)))
                    return tensor

                def observe_generate(*args, **kwargs):
                    nonlocal observed
                    observed = True
                    gc.collect()
                    self.assertEqual(len(snapshots), 1)
                    self.assertTrue(all(ref() is None for ref in snapshots[0]))
                    self.assertFalse((out / "input_xyz.ply").exists())
                    self.assertEqual(len(list(out.glob(".rgformer-result-*.tmp"))),
                                     int(enabled))
                    # A second read here would export a different input.
                    # Keep the snapshot actually used by the sampler.
                    self.scan.write_text("0 0 0\n", encoding="utf-8")
                    return original_generate(*args, **kwargs)

                def decode(model, *args, **kwargs):
                    nonlocal calls
                    prediction, state = original_decode(model, *args, **kwargs)
                    calls += 1
                    # Real predict/accept/continue, then real EOS decision.
                    return prediction._replace(eos_logits=torch.full_like(
                        prediction.eos_logits, -5. if calls == 1 else 5.)), state

                with patch.object(inference_impl, "read_xyz", new=tracked_read), \
                     patch.object(inference_impl, "generate", new=observe_generate), \
                     patch.object(RGFormer, "decode_step", new=decode):
                    result = self.deploy(out, timeout_seconds=10.)
                self.assertTrue(observed)
                self.assertEqual((calls, result.termination, result.plate_count),
                                 (2, "eos", 1))
                self.assertEqual(len(snapshots), 1)
                run = json.loads((out / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(run["input_point_count"], len(expected))
                self.assertLess(run["sampled_point_count"], len(expected))
                if enabled:
                    np.testing.assert_array_equal(read_ply(out / "input_xyz.ply")[0],
                                                  expected)
                else:
                    self.assertFalse((out / "input_xyz.ply").exists())
                self.assertEqual(list(out.glob(".rgformer-result-*.tmp")), [])
                self.assertFalse((out / ".rgformer-inference.lock").exists())

    def test_input_stage_failure_precedes_generation_and_late_conflict_is_exclusive(self):
        atomic_save_checkpoint(self.model, self.payload)
        failed = self.root / "stage-failed"
        with patch.object(result_export, "_write_vertices",
                          side_effect=OSError("injected input PLY write failure")), \
             patch.object(inference_impl, "generate",
                          side_effect=AssertionError("generated without input export")):
            with self.assertRaisesRegex(OSError, "injected input PLY write failure"):
                self.deploy(failed)
        self.assertEqual(list(failed.iterdir()), [])

        out = self.root / "stage-conflict"
        original_generate = inference_impl.generate

        def collide(*args, **kwargs):
            self.assertFalse((out / "input_xyz.ply").exists())
            self.assertEqual(len(list(out.glob(".rgformer-result-*.tmp"))), 1)
            (out / "input_xyz.ply").write_bytes(b"late external result")
            return original_generate(*args, **kwargs)

        with patch.object(inference_impl, "generate", new=collide):
            with self.assertRaises(FileExistsError):
                self.deploy(out, timeout_seconds=10.)
        self.assertEqual((out / "input_xyz.ply").read_bytes(),
                         b"late external result")
        self.assertEqual(json.loads((out / "patches.json").read_text())["termination"],
                         "eos")
        self.assertTrue((out / "model.ply").exists())
        self.assertFalse((out / "run.json").exists())
        self.assertEqual(list(out.glob(".rgformer-result-*.tmp")), [])
        self.assertFalse((out / ".rgformer-inference.lock").exists())

    def test_competing_inferences_rejected_before_model_load(self):
        atomic_save_checkpoint(self.model, self.payload)
        out = self.root/"shared inference"
        out.mkdir()
        unrelated = out/"notes.txt"
        unrelated.write_bytes(b"keep")
        marker = out/".rgformer-inference.lock"
        original_write = inference_impl.write_inference_geometry_exports
        original_decode = RGFormer.decode_step
        calls = 0
        competed = False

        def decode(model, *args, **kwargs):
            nonlocal calls
            prediction, state = original_decode(model, *args, **kwargs)
            calls += 1
            # A real ADD followed by EOS, without changing geometry.
            return prediction._replace(eos_logits=torch.full_like(
                prediction.eos_logits, -5. if calls == 1 else 5.)), state

        def publish(patches_path, model_path, plates, termination, **options):
            nonlocal competed
            path = Path(patches_path)
            if path.name == "patches.json" and not competed:
                competed = True
                self.assertTrue(marker.is_file())
                self.assertFalse(path.exists())
                with self.assertRaisesRegex(FileExistsError, "inference directory already reserved"):
                    self.deploy(out, weights="ema", timeout_seconds=10.)
                # CLI uses the same adapter, and must reject without
                # starting a second generation or removing the active marker.
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    status = infer.main(["--checkpoint", str(self.model), "--input",
                                         str(self.scan), "--output", str(out), "--weights", "ema",
                                         "--device", "cpu"])
                self.assertEqual(status, 1)
                self.assertIn("inference directory already reserved", stderr.getvalue())
                self.assertTrue(marker.is_file())
                self.assertFalse(path.exists())
            return original_write(patches_path, model_path, plates, termination, **options)

        with patch.object(inference_impl, "load_checkpoint_model",
                          wraps=inference_impl.load_checkpoint_model) as load, \
             patch.object(inference_impl, "write_inference_geometry_exports",
                          side_effect=publish), \
             patch.object(RGFormer, "decode_step", decode):
            result = self.deploy(out, weights="raw", timeout_seconds=10.)
        self.assertTrue(competed)
        self.assertEqual(load.call_count, 1)
        self.assertEqual((calls, result.termination, result.plate_count), (2, "eos", 1))
        self.assertFalse(marker.exists())
        self.assertEqual(unrelated.read_bytes(), b"keep")
        self.assertEqual(set(p.name for p in out.iterdir()), set(INFERENCE_FILENAMES) | {"notes.txt"})
        run = json.loads((out/"run.json").read_text())
        self.assertEqual((run["weights_kind"], run["plate_count"], run["termination"]),
                         ("raw", 1, "eos"))
        doc = read_geometry_json(out/"patches.json", reference=False)
        expected = prediction_document(
            {key: tensor.numpy() for key, tensor in result.plates[0].as_dict().items()},
            result.termination)
        self.assertEqual((out/"patches.json").read_bytes(), (
            json.dumps(expected, ensure_ascii=False, allow_nan=False, indent=2)
            + "\n").encode("utf-8"))
        for key, tensor in result.plates[0].as_dict().items():
            np.testing.assert_array_equal(doc.parameters[key][0], tensor[0].numpy())
        self.assertEqual(len(read_ply(out/"model.ply")[0]), 8)
        self.assertEqual(len(read_ply(out/"midplanes.ply")[0]), 4)
        np.testing.assert_array_equal(read_ply(out/"input_xyz.ply")[0],
                                      read_xyz(self.scan).numpy())

    def test_inference_reservation_rechecks_after_prior_publication(self):
        atomic_save_checkpoint(self.model, self.payload)
        out = self.root/"late publication"
        marker = out / ".rgformer-inference.lock"
        real_open = Path.open
        entered = False

        def competing_open(path, *args, **kwargs):
            nonlocal entered
            if path == marker and args == ("x",) and not entered:
                entered = True
                # Another run completes just before this claim is acquired.
                self.assertTrue(self.deploy(out, weights="ema", timeout_seconds=10.).normal_eos)
            return real_open(path, *args, **kwargs)

        with patch.object(Path, "open", competing_open), \
             patch.object(inference_impl, "load_checkpoint_model",
                          wraps=inference_impl.load_checkpoint_model) as load:
            with self.assertRaisesRegex(FileExistsError, "result already exists"):
                self.deploy(out, weights="raw", timeout_seconds=10.)
        self.assertTrue(entered)
        self.assertEqual(load.call_count, 1)
        self.assertEqual(set(p.name for p in out.iterdir()), set(INFERENCE_FILENAMES))
        self.assertEqual(json.loads((out/"run.json").read_text())["weights_kind"], "ema")

    def test_inference_reservation_failure_and_group_export_retry(self):
        atomic_save_checkpoint(self.model, self.payload)
        out = self.root/"retry"
        out.mkdir()
        marker = out/".rgformer-inference.lock"
        marker.write_bytes(b"foreign reservation")
        with patch.object(inference_impl, "load_checkpoint_model",
                          side_effect=AssertionError("loaded before reservation")):
            with self.assertRaisesRegex(FileExistsError, "already reserved"):
                self.deploy(out)
        self.assertEqual(marker.read_bytes(), b"foreign reservation")
        marker.unlink()  # Test owns this deliberately seeded stale marker.

        for error in (OSError("injected load failure"), KeyboardInterrupt("stop")):
            with patch.object(inference_impl, "load_checkpoint_model", side_effect=error):
                with self.assertRaises(type(error)):
                    self.deploy(out)
            self.assertEqual(list(out.iterdir()), [])
        # No result was published: the namespace is available again.
        self.assertTrue(self.deploy(out, timeout_seconds=10.).normal_eos)
        self.assertFalse(marker.exists())

        partial = self.root/"partial export"
        with patch.object(inference_impl, "write_inference_geometry_exports",
                          side_effect=OSError("injected mesh failure")):
            with self.assertRaisesRegex(OSError, "injected mesh failure"):
                self.deploy(partial, timeout_seconds=10.)
        # The grouped writer stages all geometry files before publishing any;
        # an export failure leaves no misleading partial geometry set.
        self.assertEqual(list(partial.iterdir()), [])
        self.assertTrue(self.deploy(partial, timeout_seconds=10.).normal_eos)

    def test_actual_add_and_partial_numerical_error(self):
        atomic_save_checkpoint(self.model, self.payload)
        original = RGFormer.decode_step
        for terminal, expected in ((5., "eos"), (float("nan"), "numerical_error")):
            calls = 0
            def action_only(model, *args, **kwargs):
                nonlocal calls
                output, state = original(model, *args, **kwargs)
                calls += 1
                return output._replace(eos_logits=torch.full_like(
                    output.eos_logits, -5. if calls <= 2 else terminal)), state
            out = self.root/expected
            with patch.object(RGFormer, "decode_step", action_only):
                result = self.deploy(out, timeout_seconds=10.)
            self.assertEqual(result.termination, expected)
            self.assertEqual((calls, result.plate_count), (3, 2))
            doc = read_geometry_json(out/"patches.json", reference=False)
            self.assertEqual(doc.document["termination"], expected)
            self.assertEqual([p["step"] for p in doc.document["patches"]], [1, 2])
            for i, plate in enumerate(result.plates):
                for key, tensor in plate.as_dict().items():
                    np.testing.assert_array_equal(doc.parameters[key][i], tensor[0].numpy())
            v, f, _ = read_ply(out/"model.ply")
            self.assertEqual((len(v), len(f)), (16, 24))
            self.assertEqual(len(read_ply(out/"midplanes.ply")[0]), 8)
            run = json.loads((out/"run.json").read_text())
            self.assertEqual(run["termination"], expected)
            self.assertEqual(run["plate_count"], 2)
            if expected != "eos":
                self.assertEqual(run["error_type"], "FloatingPointError")
                self.assertIn("EOS", run["error_message"])

    def test_optional_exports_leave_real_generated_geometry_unchanged(self):
        # Run the same real network and two accepted ADDs with and without
        # the optional visualizations. Only the terminal decision is
        # controlled; no fake geometry or replacement generator is used.
        original = RGFormer.decode_step
        documents = []
        for enabled in (True, False):
            payload = deepcopy(self.payload)
            payload["inference_config"]["infer"].update(
                export_midplanes=enabled, export_input_xyz=enabled,
                color_by_patch=enabled)
            atomic_save_checkpoint(self.model, payload)
            calls = 0

            def actions(model, *args, **kwargs):
                nonlocal calls
                decoded, state = original(model, *args, **kwargs)
                calls += 1
                return decoded._replace(eos_logits=torch.full_like(
                    decoded.eos_logits, -5. if calls <= 2 else 5.)), state

            out = self.root / f"visualizations-{enabled}"
            with patch.object(RGFormer, "decode_step", actions):
                result = self.deploy(out, timeout_seconds=10.)
            self.assertTrue(result.normal_eos)
            self.assertEqual((calls, result.plate_count), (3, 2))
            documents.append((out / "patches.json").read_bytes())
            vertices, faces, colors = read_ply(out / "model.ply")
            self.assertEqual((len(vertices), len(faces)), (16, 24))
            self.assertEqual(colors is not None, enabled)
            if enabled:
                self.assertTrue((out / "midplanes.ply").is_file())
                self.assertTrue((out / "input_xyz.ply").is_file())
                baseline = vertices, faces
            else:
                self.assertFalse((out / "midplanes.ply").exists())
                self.assertFalse((out / "input_xyz.ply").exists())
                np.testing.assert_array_equal(vertices, baseline[0])
                np.testing.assert_array_equal(faces, baseline[1])
        self.assertEqual(documents[0], documents[1])

    def test_runtime_restore_failure_keeps_primary_cancel_and_partial_result(self):
        from contextlib import contextmanager
        from rgformer.generation import generation_session
        from rgformer.geometry import Plate
        atomic_save_checkpoint(self.model, self.payload)
        plate = Plate.from_mapping({
            "center": torch.zeros(1, 3),
            "rotation": torch.eye(3)[None],
            "extent": torch.ones(1, 2),
            "thickness": torch.ones(1, 1) * .02,
        })
        @contextmanager
        def failing_session(model, cfg):
            with generation_session(model, cfg):
                yield model
            raise RuntimeError("injected restore failure")
        for term in ("cancelled", "timeout", "eos"):
            with self.subTest(termination=term):
                out = self.root / ("restore_" + term)
                primary = GenerationResult((plate,), term, .2, 2,
                                           None, "primary stop" if term != "eos" else None,
                                           term != "cancelled")
                with patch("rgformer.inference.generation_session", failing_session), \
                     patch("rgformer.inference.generate", return_value=primary):
                    result = self.deploy(out)
                expected = term if term != "eos" else "runtime_error"
                self.assertEqual(result.termination, expected)
                self.assertEqual(result.plate_count, 1)
                self.assertFalse(result.recoverable)
                run = json.loads((out / "run.json").read_text())
                self.assertEqual(run["previous_generation_termination"], term)
                self.assertEqual(run["runtime_restore_error"]["error_message"], "injected restore failure")
                self.assertEqual(run["failure_phase"], "runtime_restore")
                self.assertEqual(json.loads((out / "patches.json").read_text())["termination"], expected)

    def test_failure_exit_codes_and_preparation_diagnostics(self):
        atomic_save_checkpoint(self.model, self.payload)
        # Use the actual public CLI with explicit CPU, not an adapter that
        # would conflict with the EC-431 device parameter.
        for name, flags, status in (("timeout", ["--timeout-seconds", "1e-9"], 1),
                                    ("eos", [], 0)):
            out = self.root/name
            with redirect_stderr(io.StringIO()):
                code = infer.main(["--checkpoint", str(self.model), "--input", str(self.scan),
                                   "--output", str(out), "--device", "cpu"] + flags)
            self.assertEqual(code, status)
            self.assertEqual(json.loads((out/"run.json").read_text())["termination"], name)
        cancelled = self.root/"cancelled"
        result = self.deploy(cancelled, cancelled=lambda: True)
        self.assertEqual(result.termination, "cancelled")
        self.assertEqual(result.plate_count, 0)
        with patch("rgformer.model.run_inference", return_value=result), redirect_stderr(io.StringIO()):
            self.assertEqual(infer.main(["--checkpoint", str(self.model), "--input", str(self.scan),
                                         "--output", str(self.root/"cli")]), 130)
        failed = self.root/"sampling_failure"
        with patch("rgformer.inference.sample_inference_input", side_effect=MemoryError("no memory")):
            result = self.deploy(failed)
        self.assertEqual(result.termination, "resource_error")
        run = json.loads((failed/"run.json").read_text())
        self.assertEqual(run["failure_phase"], "sampling")
        self.assertEqual(run["error_type"], "MemoryError")
        self.assertIsNone(run["sampled_point_count"])
        self.assertEqual(run["elapsed_seconds"], 0.)
        np.testing.assert_array_equal(read_ply(failed / "input_xyz.ply")[0],
                                      read_xyz(self.scan).numpy())
        self.assertEqual(list(failed.glob(".rgformer-result-*.tmp")), [])
