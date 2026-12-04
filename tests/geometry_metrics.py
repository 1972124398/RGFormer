"""Direct geometric references and real independent evaluation I/O (EC-09)."""
from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
import weakref
from unittest.mock import patch

import numpy as np
import torch

import evaluate
from rgformer.config import load_json_evaluation_config
from rgformer.data import GEOMETRY_METADATA, derive_seed, read_geometry_json
from rgformer.export import write_json_result
from rgformer.geometry import Plate
from rgformer.metrics import (GeometryChunks, GeometryEvaluationError,
                              evaluate_geometry, parameters_from_plates,
                              run_json_evaluation)


ROOT = Path(__file__).resolve().parents[1]
GEOM = ROOT / "examples" / "geometry"
REF = ROOT / "examples" / "database" / "references" / "sample_001.json"
SMALL = GeometryChunks(points=3, plates=1, corners=2)


def geometry(*plates):
    """(center, full L/W/h, rotation matrix) tuples; no production conversion."""
    return {
        "center": np.array([p[0] for p in plates], dtype=np.float64).reshape(-1, 3),
        "rotation": np.array([p[2] for p in plates], dtype=np.float64).reshape(-1, 3, 3),
        "extent": np.array([p[1][:2] for p in plates], dtype=np.float64).reshape(-1, 2),
        "thickness": np.array([[p[1][2]] for p in plates], dtype=np.float64).reshape(-1, 1),
    }


def board(center=(0, 0, 0), sizes=(2, 2, .25), rotation=None):
    return (center, sizes, np.eye(3) if rotation is None else rotation)


def rules(**overrides):
    result = load_json_evaluation_config(ROOT / "config.yaml")
    result.update(overrides)
    return result


def rotation(a, b):
    """Non-symmetric two-axis rotation, independent of model parameterization."""
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    return np.array([[ca, -sa, 0.], [sa, ca, 0.], [0., 0., 1.]]) @ np.array(
        [[cb, 0., sb], [0., 1., 0.], [-sb, 0., cb]])


def scalar_reference(pred, ref, cfg):
    """Small literal §7 reference: loops over points and individual boards."""
    g = cfg["surface_grid_size"]
    corners = [c + R @ np.array([u*size[0]/2, v*size[1]/2, 0.])
               for c, size, R in ref for u in (-1, 1) for v in (-1, 1)]
    D = max(math.dist(a, b) for a in corners for b in corners)
    eps = D * cfg["surface_tolerance_ratio"]

    def dist(point, b):
        c, sizes, R = b
        q = R.T @ (point-c)
        return math.sqrt(max(abs(q[0])-sizes[0]/2, 0.)**2 +
                         max(abs(q[1])-sizes[1]/2, 0.)**2 + q[2]**2)

    def direction(src, dst):
        hits, distances, total = [], [], []
        for c, sizes, R in src:
            weight = sizes[0]*sizes[1]/(g*g)
            for i in range(g):
                for j in range(g):
                    x = c + R @ np.array([((i+.5)/g-.5)*sizes[0],
                                          ((j+.5)/g-.5)*sizes[1], 0.])
                    nearest = min(dist(x, b) for b in dst)
                    hits.append(weight*int(nearest <= eps))
                    distances.append(weight*nearest)
                    total.append(weight)
        return math.fsum(hits)/math.fsum(total), math.fsum(distances)/math.fsum(total)

    C, forward = direction(ref, pred)
    Q, reverse = direction(pred, ref)
    mean = (forward+reverse)/2
    return dict(C=C, Q=Q, F=2*C*Q/(C+Q) if C+Q else 0.,
                mean_distance=mean, mean_normalized_distance=mean/D,
                reference_diameter=D, surface_tolerance=eps)


def scalar_volume(pred, ref, cfg):
    joint = pred+ref
    # Independent seed computation, exactly one [K,3] draw per board.
    import hashlib
    digest = hashlib.sha256(f'{cfg["seed"]}:eval_integral'.encode()).digest()
    seed = int.from_bytes(digest[:8], "little") & ((1 << 63)-1)
    rng = np.random.Generator(np.random.PCG64(seed))
    K = cfg["volume_samples_per_plate"]

    def member(x, b):
        c, size, R = b
        q = R.T @ (x-c)
        return all(abs(v) <= s/2 for v, s in zip(q, size))

    union, intersection = 0., 0.
    for i, (c, size, R) in enumerate(joint):
        volume = math.prod(size)
        local = (rng.random((K, 3))-.5)*np.array(size)
        m = n = 0
        for point in local:
            x = c+R @ point
            if any(member(x, b) for b in joint[:i]):
                continue
            m += 1
            n += int(any(member(x, b) for b in pred) and any(member(x, b) for b in ref))
        union += volume*m/K
        intersection += volume*n/K
    return intersection/union



class TestSurfaceMetrics(unittest.TestCase):

    def test_native_finite_rectangle_distance_and_inclusive_faces(self):
        from rgformer import metrics

        # The x/y half extents are different. Test the center, both signed
        # faces, edge and corner exterior, and positive/negative normal gaps.
        points = np.array([[0., 0., 0.], [2., 1., 0.], [-2., -1., 0.],
                           [3., .5, 0.], [5., 5., 0.], [0., 0., -.75],
                           [-5., -5., 12.], [2., 1., .25]])
        centers = np.zeros((1, 3))
        frames = np.eye(3)[None]
        half = np.array([[2., 1.]])
        distances = metrics._surface_distances(points, centers, frames, half)
        expected = np.array([0., 0., 0., 1., 5., .75, 13., .25])
        np.testing.assert_array_equal(distances[:, 0], expected)
        np.testing.assert_array_equal(distances[:, 0] <= .25,
                                      [True, True, True, False, False, False, False, True])
        self.assertEqual(distances.dtype, np.float64)
        # Neither geometry nor the source samples are mutated.
        np.testing.assert_array_equal(points[-1], [2., 1., .25])
        np.testing.assert_array_equal(half, [[2., 1.]])
        self.assertEqual(metrics._surface_distances(points[:0], centers, frames, half).shape,
                         (0, 1))

    def test_native_local_frames_match_independent_world_oracle(self):
        from rgformer import metrics

        rng = np.random.default_rng(408)
        source_center = np.array([.37, -.92, 1.3])
        source_frame = rotation(.41, -.72)
        centers = rng.uniform(-3., 3., (7, 3))
        frames = np.array([rotation(.13 + i*.22, -.31 + i*.19) for i in range(7)])
        half = rng.uniform(.2, 2., (7, 2))
        points = rng.uniform(-2., 2., (41, 3))
        points[:, 2] = 0.
        q = metrics._local_coordinates(source_center, points, source_frame, centers, frames)
        expected = np.array([[(source_center + source_frame @ x - c) @ R
                              for c, R in zip(centers, frames)] for x in points])
        np.testing.assert_allclose(q, expected, atol=3e-15, rtol=3e-15)
        c, r = metrics._local_transform(source_center, source_frame, centers, frames)
        distance = metrics._surface_distances(points, c, r, half)
        expected_distance = np.sqrt(np.square(np.maximum(
            np.abs(expected[..., :2]) - half, 0.)).sum(axis=-1) + expected[..., 2]**2)
        np.testing.assert_allclose(distance, expected_distance, atol=3e-15, rtol=3e-15)

    def test_native_same_frame_and_signed_permutation_keep_local_offsets(self):
        from rgformer import metrics

        # Generated frames use stored FP32 axes. Their own local geometry
        # is not distorted by a float64 Gram matrix or common translation.
        frame = rotation(.47, -.83).astype(np.float32).astype(np.float64)
        perm = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        frames = np.stack([frame, frame @ perm])
        center = np.full(3, 2.**40)
        points = np.array([[2.e-7, -3.e-7, 0.], [-2.e-7, 1.e-7, 0.]])
        q = metrics._local_coordinates(center, points, frame,
                                       np.repeat(center[None], 2, axis=0), frames)
        np.testing.assert_array_equal(q[:, 0], points)
        np.testing.assert_array_equal(q[:, 1], points @ perm)
        # Merely close axes are not snapped to a shared frame.
        close = rotation(.47, -.83 + 1.e-6)
        relative = metrics._relative_frame(frame, close[None])[0]
        np.testing.assert_allclose(relative, frame.T @ close, rtol=2e-15, atol=2e-15)
        self.assertGreater(abs(relative[0, 2]), 1.e-8)












    def test_all_bundled_analytic_cases(self):
        cases = json.loads((GEOM/"cases.json").read_text(encoding="utf-8"))
        cfg = rules(volume_iou=True, surface_tolerance_ratio=cases["surface_tolerance_ratio"])
        for case in cases["cases"]:
            with self.subTest(case=case["case"]):
                pred = read_geometry_json(GEOM/case["prediction"], reference=False)
                ref = read_geometry_json(GEOM/case["reference"])
                actual = evaluate_geometry(pred.parameters, ref.parameters, cfg,
                                           termination=pred.document.get("termination"))
                for key, expected in case["expected"].items():
                    if expected is None:
                        self.assertIsNone(actual[key])
                    else:
                        self.assertAlmostEqual(actual[key], expected, places=12)

    def test_unequal_areas_reference_diameter_and_finite_edges(self):
        a = board()
        b = board((4, 0, 0), (1, 1, .25))
        got = evaluate_geometry(geometry(a), geometry(a, b), rules(surface_grid_size=2),
                                chunks=SMALL)
        self.assertAlmostEqual(got["C"], .8)
        self.assertEqual(got["Q"], 1.)
        self.assertAlmostEqual(got["F"], 8/9)
        self.assertAlmostEqual(got["mean_distance"], .3)
        self.assertAlmostEqual(got["reference_diameter"], math.hypot(5.5, 1.5))
        self.assertAlmostEqual(got["mean_normalized_distance"], .3/math.hypot(5.5, 1.5))

    def test_rotated_unequal_sets_vs_literal_reference_and_chunks(self):
        R = rotation(.45, -.81)
        ref = [board((.1, .2, -.1), (2., .8, .3), R),
               board((1.3, -.1, .4), (.6, 1.3, .2), rotation(-.3, .4))]
        pred = [board((.16, .3, -.15), (1.5, .65, .1), R),
                board((.7, .8, -.1), (.9, .7, .4), rotation(.8, .1)),
                board((1.3, -.1, .4), (.6, 1.3, .25), ref[1][2])]
        cfg = rules(surface_grid_size=7, surface_tolerance_ratio=.08)
        expected = scalar_reference(pred, ref, cfg)
        for chunks in (GeometryChunks(), SMALL, GeometryChunks(11, 2, 5)):
            actual = evaluate_geometry(geometry(*pred), geometry(*ref), cfg, chunks=chunks)
            for k, v in expected.items():
                self.assertAlmostEqual(actual[k], v, places=13, msg=k)

    def test_split_merge_and_duplicates_no_surface_penalty(self):
        ref = geometry(board(sizes=(4, 2, .25)))
        a, b = board((-1, 0, 0), (2, 2, .25)), board((1, 0, 0), (2, 2, .25))
        for pred in (geometry(a, b), geometry(a, b, b)):
            for x, y in ((pred, ref), (ref, pred)):
                got = evaluate_geometry(x, y, rules(surface_grid_size=5, volume_iou=True,
                                                     volume_samples_per_plate=127))
                self.assertEqual((got["C"], got["Q"], got["F"], got["volume_iou"]),
                                 (1., 1., 1., 1.))
                self.assertEqual(got["mean_distance"], 0.)

    def test_exact_threshold_inclusive_thickness_irrelevant(self):
        ref = geometry(board(sizes=(3, 4, .125)))
        pred = geometry(board((0, 0, .125), (3, 4, .5)))
        cfg = rules(surface_grid_size=3, surface_tolerance_ratio=.025)
        got = evaluate_geometry(pred, ref, cfg)
        self.assertEqual(got["surface_tolerance"], .125)
        self.assertEqual((got["C"], got["Q"], got["F"]), (1., 1., 1.))
        self.assertAlmostEqual(got["mean_distance"], .125)
        self.assertNotIn("volume_iou", got)
        cfg["surface_tolerance_ratio"] = math.nextafter(.025, 0.)
        got = evaluate_geometry(pred, ref, cfg)
        self.assertEqual(got["F"], 0.)

    def test_failure_metrics_do_not_score_partial_or_infer_eos(self):
        ref = geometry(board())
        cfg = rules(volume_iou=True)
        for termination in ("timeout", "cancelled", "numerical_error",
                            "resource_error", "runtime_error", "unknown_non_eos"):
            with self.subTest(termination=termination), patch(
                    "rgformer.metrics._surface_direction", side_effect=AssertionError("partial scoring")), patch(
                    "rgformer.metrics._volume_integral", side_effect=AssertionError("partial IoU")):
                got = evaluate_geometry(ref, ref, cfg, termination=termination)
                self.assertEqual(got["geometry_status"], "generation_failed")
                self.assertEqual((got["C"], got["Q"], got["F"], got["volume_iou"]), (0.,)*4)
                self.assertIsNone(got["mean_distance"])
                self.assertIsNone(got["mean_normalized_distance"])
        for termination in (None, "eos"):
            got = evaluate_geometry(geometry(), ref, cfg, termination=termination)
            self.assertEqual(got["geometry_status"], "empty_prediction")
            self.assertEqual(got["F"], 0.)
            self.assertIsNone(got["mean_distance"])
        scored = evaluate_geometry(geometry(board((0, 0, 5))), ref, cfg)
        self.assertEqual(scored["geometry_status"], "scored")
        self.assertEqual(scored["F"], 0.)
        self.assertAlmostEqual(scored["mean_distance"], 5.)

    def test_cpu_generation_snapshot_promotion_and_reference_precision(self):
        # Distinction below one FP32 ULP would disappear if the reference were
        # reconstructed from training_tensors() instead of original JSON.
        offset = 2.0**-30
        ref = geometry(board((0, 0, 1.+offset)))
        pred = geometry(board((0, 0, 1.)))
        snapshot = Plate.from_mapping({k: torch.tensor(v, dtype=torch.float32)
                                       for k, v in pred.items()})
        promoted = parameters_from_plates((snapshot,))
        self.assertTrue(all(v.dtype == np.float64 for v in promoted.values()))
        self.assertEqual(evaluate_geometry(promoted, ref, rules())["mean_distance"], offset)
        promoted["center"][0, 2] = 7.
        self.assertEqual(snapshot.center[0, 2].item(), 1.)
        self.assertEqual(parameters_from_plates(())["rotation"].shape, (0, 3, 3))

    def test_snapshot_promotion_direct_bank_preserves_stored_bits(self):
        # Noncontiguous sources, distinct ADD rows, signed zero, subnormal
        # FP32 values and a wide normal value. Compare to independent
        # per-snapshot promotion/concatenation (the former implementation).
        tiny = float(np.nextafter(np.float32(0), np.float32(1)))
        snapshots = tuple(Plate(
            torch.tensor([[i, 7., -0., 7., tiny, 7.]], dtype=torch.float32)[:, ::2],
            torch.eye(3, dtype=torch.float32).unsqueeze(0).transpose(-1, -2),
            torch.tensor([[2.**100, 7., 1.+2.**-23, 7.]], dtype=torch.float32)[:, ::2],
            torch.tensor([[.25 + i*.125]], dtype=torch.float32))
            for i in range(17))
        expected = {key: np.concatenate([
            getattr(p, key).detach().numpy().astype(np.float64)
            for p in snapshots], axis=0) for key in snapshots[0].as_dict()}
        with patch("rgformer.metrics.np.concatenate",
                   side_effect=AssertionError("second complete parameter bank")):
            actual = parameters_from_plates(snapshots)
        for key, array in actual.items():
            self.assertEqual(array.dtype, np.float64)
            self.assertTrue(array.flags.c_contiguous and array.flags.owndata)
            self.assertEqual(array.tobytes(), expected[key].tobytes(), key)
        actual["center"][0, 0] = 999.
        self.assertEqual(snapshots[0].center[0, 0].item(), 0.)
        snapshots[-1].extent[0, 0] = 3.
        self.assertEqual(actual["extent"][-1, 0], 2.**100)

    def test_snapshot_promotion_cancellation_and_invalid_late_plate(self):
        source = Plate.from_mapping({k: torch.tensor(v, dtype=torch.float32)
                                     for k, v in geometry(board()).items()})
        count = 0

        def cancelled():
            nonlocal count
            count += 1
            return count == 3

        with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
            parameters_from_plates((source,)*5, cancelled=cancelled)
        self.assertEqual(count, 3)
        count = 0
        with patch("rgformer.metrics.np.empty",
                   side_effect=AssertionError("allocation after cancellation")):
            with self.assertRaises(KeyboardInterrupt):
                parameters_from_plates((source,), cancelled=lambda: True)
        empty = parameters_from_plates((), cancelled=cancelled)
        self.assertEqual(count, 0)
        self.assertEqual({k: v.shape for k, v in empty.items()},
                         {"center": (0, 3), "rotation": (0, 3, 3),
                          "extent": (0, 2), "thickness": (0, 1)})
        invalid = Plate(source.center, source.rotation.double(),
                        source.extent, source.thickness)
        with self.assertRaisesRegex(ValueError, "FP32"):
            parameters_from_plates((source, invalid))
        multiple = Plate(*(v.expand(2, *v.shape[1:]) for v in source.as_dict().values()))
        with self.assertRaisesRegex(ValueError, "one accepted CPU plate"):
            parameters_from_plates((source, multiple))

    def test_sub_ulp_extents_survive_common_translation(self):
        # Scale an ordinary rotated model by an exact binary factor. All
        # dimensions remain positive and FP32-representable even though its
        # corners round to the center in absolute float64 world coordinates.
        r = [board((0., 0., 0.), (2., 1., .4), rotation(.41, -.27)),
             board((0., 0., 0.), (.7, 1.2, .3), rotation(-.21, .5))]
        p = [board((0., 0., 0.), (1.5, .8, .2), rotation(.32, -.23)),
             board((0., 0., 0.), (.6, 1.1, .4), rotation(-.21, .5))]
        cfg = rules(surface_grid_size=7, surface_tolerance_ratio=.08,
                    volume_iou=True, volume_samples_per_plate=137, seed=731)
        expected = scalar_reference(p, r, cfg)
        expected["volume_iou"] = scalar_volume(p, r, cfg)
        scale = 2.**-56
        for key in ("mean_distance", "reference_diameter", "surface_tolerance"):
            expected[key] *= scale
        for shift in ((1., 1., 1.), (0., 0., 0.)):
            def small(boards):
                return geometry(*[board(shift, tuple(scale*x for x in sizes), R)
                                  for _, sizes, R in boards])
            for chunks in (GeometryChunks(), SMALL, GeometryChunks(11, 3, 5)):
                with self.subTest(shift=shift, chunks=chunks):
                    got = evaluate_geometry(small(p), small(r), cfg, chunks=chunks)
                    self.assertEqual(got["geometry_status"], "scored")
                    for key, value in expected.items():
                        self.assertTrue(math.isclose(got[key], value, rel_tol=2e-13,
                                                     abs_tol=0.), (key, got[key], value))

    def test_center_separation_and_local_offsets_both_contribute(self):
        # Center separations are exact multiples of the ULP at 1. The
        # rotated local midpoint/corner offsets need not be multiples.
        r = [board((0., 0., 0.), (2., 1.1, .4), rotation(.2, -.3)),
             board((1., 1., 0.), (.9, 1.2, .5), rotation(-.3, .4))]
        p = [board((0., 0., 1.), (1.6, 1., .3), rotation(.2, -.3)),
             board((1., 1., 0.), (.7, 1.1, .45), rotation(-.3, .4))]
        cfg = rules(surface_grid_size=7, surface_tolerance_ratio=.12,
                    volume_iou=True, volume_samples_per_plate=137, seed=42)
        expected = scalar_reference(p, r, cfg)
        expected["volume_iou"] = scalar_volume(p, r, cfg)
        scale = 2.**-51
        for key in ("mean_distance", "reference_diameter", "surface_tolerance"):
            expected[key] *= scale
        def shifted(boards):
            return geometry(*[board(tuple(1. + scale*x for x in center),
                                    tuple(scale*x for x in sizes), R)
                              for center, sizes, R in boards])
        for chunks in (SMALL, GeometryChunks()):
            got = evaluate_geometry(shifted(p), shifted(r), cfg, chunks=chunks)
            for key, value in expected.items():
                self.assertTrue(math.isclose(got[key], value, rel_tol=2e-13,
                                             abs_tol=0.), (key, got[key], value))

    def test_area_volume_ratios_survive_common_binary_scale(self):
        # Independent ordinary-scale scalar reference. A positive uniform
        # change of units preserves C/Q/F/IoU and normalized distance.
        ref = [board((0., 0., 0.), (2., 1., .4), rotation(.41, -.27)),
               board((1., .3, .2), (.7, 1.2, .3), rotation(-.21, .5))]
        pred = [board((.1, 0., .1), (1.5, .8, .2), rotation(.32, -.23)),
                board((1., .3, .2), (.6, 1.1, .4), rotation(-.21, .5))]
        cfg = rules(surface_grid_size=7, surface_tolerance_ratio=.08,
                    volume_iou=True, volume_samples_per_plate=137, seed=731)
        expected = scalar_reference(pred, ref, cfg)
        expected["volume_iou"] = scalar_volume(pred, ref, cfg)
        for exponent in (-600, -400, 400, 600):
            factor = math.ldexp(1., exponent)
            def scaled(boards):
                return geometry(*[board(tuple(factor*x for x in c),
                                        tuple(factor*x for x in sizes), R)
                                  for c, sizes, R in boards])
            for chunks in (GeometryChunks(), SMALL):
                with self.subTest(exponent=exponent, chunks=chunks):
                    actual = evaluate_geometry(scaled(pred), scaled(ref), cfg,
                                               chunks=chunks)
                    self.assertEqual(actual["geometry_status"], "scored")
                    for k, v in expected.items():
                        if k in ("mean_distance", "reference_diameter", "surface_tolerance"):
                            v *= factor
                        self.assertTrue(math.isclose(actual[k], v, rel_tol=3e-13,
                                                     abs_tol=0.), (k, actual[k], v))

    def test_tiny_area_weight_can_have_representable_distance_contribution(self):
        # Relative area 2^-1100 underflows, but its distance-weighted
        # contribution 2^-600 does not. The big board matches exactly.
        large = board(sizes=(2.**100, 2.**100, 1.))
        small = board((2.**500, 0., 0.), (2.**-450, 2.**-450, 1.))
        for chunks in (SMALL, GeometryChunks()):
            with self.subTest(chunks=chunks):
                got = evaluate_geometry(geometry(large), geometry(large, small),
                                        rules(surface_grid_size=3), chunks=chunks)
                self.assertEqual(got["C"], 1.)
                self.assertEqual(got["Q"], 1.)
                self.assertTrue(math.isclose(got["mean_distance"], 2.**-601,
                                             rel_tol=2e-15, abs_tol=0.))
                # The normalized ratio itself really is below float64 range.
                self.assertEqual(got["mean_normalized_distance"], 0.)

    def test_small_positive_coverages_do_not_erase_f_score(self):
        shared = board(sizes=(2.**-300, 2.**-300, 1.))
        pred = geometry(shared, board((4., 0., 0.), (1., 1., 1.)))
        ref = geometry(shared, board((-4., 0., 0.), (1., 1., 1.)))
        cfg = rules(surface_grid_size=3, surface_tolerance_ratio=.01)
        got = evaluate_geometry(pred, ref, cfg, chunks=SMALL)
        self.assertEqual(got["C"], 2.**-600)
        self.assertEqual(got["Q"], 2.**-600)
        self.assertEqual(got["F"], 2.**-600)


    def test_identical_rotated_thin_plates_preserve_source_local_coordinates(self):
        # Exact same stored frame: by the rotation contract, R^T R is I.
        # Evaluate both original FP64 rotations and rotations produced by
        # the actual FP32 network parameterization, promoted without repair.
        from rgformer.geometry import rotation_6d_to_matrix
        raw = torch.tensor([[.31, -.74, .55, .29, .61, .72]], dtype=torch.float32)
        R32 = rotation_6d_to_matrix(raw)[0].numpy().astype(np.float64)
        cfg = rules(surface_grid_size=7, surface_tolerance_ratio=1.e-18,
                    volume_iou=True, volume_samples_per_plate=257, seed=731)
        # Signed axis exchange is a right-handed D4-equivalent frame:
        # u'=v, v'=u, n'=-n; extents are swapped, thickness is unchanged.
        for R, h in ((rotation(.45, -.81), 2.**-55), (R32, 1.e-7)):
            a = board((.25, -.5, .75), (2., .8, h), R)
            equivalent = board(a[0], (.8, 2., h), R[:, [1, 0, 2]] * [1., 1., -1.])
            ref = geometry(a)
            for prediction in (geometry(a), geometry(equivalent), geometry(a, equivalent)):
                for chunks in (GeometryChunks(), GeometryChunks(31, 1, 3)):
                    with self.subTest(h=h, count=len(prediction["center"]), chunks=chunks):
                        got = evaluate_geometry(prediction, ref, cfg, chunks=chunks)
                        self.assertEqual(got["geometry_status"], "scored")
                        self.assertEqual((got["C"], got["Q"], got["F"], got["volume_iou"]),
                                         (1., 1., 1., 1.))
                        self.assertEqual(got["mean_distance"], 0.)
                        self.assertEqual(got["mean_normalized_distance"], 0.)

    def test_shared_normal_and_nested_thickness_preserve_first_cover_integral(self):
        # Exact common normal, different in-plane axes. A thin material
        # interval must not acquire a spurious normal component from u/v.
        R = rotation(.45, -.81)
        turn = np.array([[.6, -.8, 0.], [.8, .6, 0.], [0., 0., 1.]])
        S = R @ turn
        np.testing.assert_array_equal(R[:, 2], S[:, 2])
        cfg = rules(surface_grid_size=7, surface_tolerance_ratio=1.e-18,
                    volume_iou=True, volume_samples_per_plate=313, seed=907)
        h = 2.**-54
        # The small square is strictly inside the large square in both
        # local frames. Its thick interval is half as wide. The prediction
        # is first in the joint list. The second board's PCG64 samples
        # must exclude exactly those lying inside the first board.
        p = board((0., 0., 0.), (.5, .5, h/2), S)
        r = board((0., 0., 0.), (2., 2., h), R)
        seed = derive_seed(cfg["seed"], "eval_integral")
        rng = np.random.Generator(np.random.PCG64(seed))
        K = cfg["volume_samples_per_plate"]
        rng.random((K, 3))  # all first-board samples belong to both boards
        local = (rng.random((K, 3)) - .5) * np.array(r[1])
        # Independent in-plane change of basis and exact shared normal.
        in_small = ((np.abs(local[:, :2] @ turn[:2, :2]) <= .25).all(axis=1)
                    & (np.abs(local[:, 2]) <= h/4))
        small_volume = math.prod(p[1])
        large_volume = math.prod(r[1])
        expected = small_volume / (small_volume + large_volume *
                                   int((~in_small).sum()) / K)
        for chunks in (GeometryChunks(), GeometryChunks(29, 1, 2)):
            with self.subTest(chunks=chunks):
                got = evaluate_geometry(geometry(p), geometry(r), cfg, chunks=chunks)
                self.assertEqual(got["Q"], 1.)
                self.assertAlmostEqual(got["volume_iou"], expected, places=15)

    def test_exact_frame_still_preserves_real_center_and_extent_differences(self):
        # Reusing an exactly shared axis is not center alignment or geometry
        # deduplication. Actual center shifts and finite rectangle edges
        # must still contribute to the distances and material membership.
        R = rotation(.45, -.81)
        cfg = rules(surface_grid_size=5, surface_tolerance_ratio=.01,
                    volume_iou=True, volume_samples_per_plate=257, seed=321)
        ref = board((0., 0., 0.), (2., 1., .125), R)
        pred = board(tuple(.25 * R[:, 2]), (2., 1., .125), R)
        got = evaluate_geometry(geometry(pred), geometry(ref), cfg, chunks=SMALL)
        self.assertEqual((got["C"], got["Q"], got["F"], got["volume_iou"]), (0.,)*4)
        self.assertAlmostEqual(got["mean_distance"], .25, places=14)
        angle = 1.e-10
        # An exactly shared y-axis does NOT make the other two axes equal.
        tilted = board((0., 0., 0.), (2., 2., .125), rotation(0., angle))
        flat = board((0., 0., 0.), (2., 2., .125))
        strict = rules(surface_grid_size=4, surface_tolerance_ratio=1.e-14)
        got = evaluate_geometry(geometry(tilted), geometry(flat), strict, chunks=SMALL)
        self.assertEqual((got["C"], got["Q"], got["F"]), (0.,)*3)
        self.assertTrue(math.isclose(got["mean_distance"], .5 * math.sin(angle),
                                     rel_tol=1.e-14, abs_tol=0.))
        # Same center/frame but a finite rectangle that covers just half
        # the midplane. An odd grid has a midpoint on the inclusive edge.
        # Use independent scalar scoring for these ordinary dimensions.
        narrow = board((0., 0., 0.), (1., 1., .125), R)
        cfg["surface_tolerance_ratio"] = .03
        expected = scalar_reference([narrow], [ref], cfg)
        expected["volume_iou"] = scalar_volume([narrow], [ref], cfg)
        got = evaluate_geometry(geometry(narrow), geometry(ref), cfg, chunks=SMALL)
        for key, value in expected.items():
            self.assertAlmostEqual(got[key], value, places=13, msg=key)

    def test_subnormal_distances_survive_point_and_direction_means(self):
        # Parallel equal rectangles: every nearest distance is exactly
        # the smallest positive float64. Both directional means equal d.
        s = math.ldexp(1., -1020)
        d = math.ulp(0.)
        cfg = rules(surface_grid_size=3, surface_tolerance_ratio=.01,
                    volume_iou=False)
        ref = geometry(board(sizes=(s, s, s)))
        pred = geometry(board(center=(0., 0., d), sizes=(s, s, s)))
        for chunk in (1, 4, 9):
            with self.subTest(chunk=chunk):
                result = evaluate_geometry(pred, ref, cfg, chunks=GeometryChunks(
                    points=chunk, plates=1, corners=3))
                self.assertEqual(result["mean_distance"], d)
                self.assertEqual(result["mean_normalized_distance"], d / math.hypot(s, s))
                self.assertEqual(result["C"], 1.)
                self.assertEqual(result["Q"], 1.)
                self.assertEqual(result["F"], 1.)

    def test_normalized_distance_before_absolute_rounding(self):
        # Two equal-area reference boards at z=0 and z=d, one prediction
        # at z=0. Forward mean=d/2, reverse=0, symmetric mean=d/4.
        # The absolute result rounds to zero, but d/(4*D) is representable.
        s = math.ldexp(1., -1020)
        d = math.ulp(0.)
        cfg = rules(surface_grid_size=3, surface_tolerance_ratio=.01,
                    volume_iou=False)
        ref = geometry(board(sizes=(s, s, s)),
                       board(center=(0., 0., d), sizes=(s, s, s)))
        pred = geometry(board(sizes=(s, s, s)))
        expected = (d / math.hypot(s, s)) / 4
        for chunks in (SMALL, GeometryChunks(points=9, plates=2, corners=8)):
            with self.subTest(chunks=chunks):
                result = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                self.assertEqual(result["mean_distance"], 0.)
                self.assertGreater(result["mean_normalized_distance"], 0.)
                self.assertEqual(result["mean_normalized_distance"], expected)
                self.assertEqual(result["F"], 1.)

    def test_large_finite_distances_survive_integral_sum(self):
        # Every nearest distance equals the largest finite float64.
        # The point sum and the sum of two directions cannot be represented,
        # but their average and its normalized distance can.
        d = float(np.finfo(np.float64).max)
        cfg = rules(surface_grid_size=3, volume_iou=False)
        ref = geometry(board())
        pred = geometry(board(center=(0., 0., d)))
        for chunk in (1, 4, 9):
            with self.subTest(chunk=chunk):
                result = evaluate_geometry(pred, ref, cfg, chunks=GeometryChunks(
                    points=chunk, plates=1, corners=3))
                # Finite float64 sum/ratio may differ by ordinary rounding
                # at the largest representable value, but cannot be Inf.
                self.assertLessEqual(abs(result["mean_distance"] - d), math.ulp(d))
                expected = d / math.hypot(2., 2.)
                self.assertLessEqual(abs(result["mean_normalized_distance"] - expected),
                                     2 * math.ulp(expected))
                self.assertEqual(result["F"], 0.)



    def test_surface_dense_default_workspaces_preserve_reached_minimum(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(343))
        n = 128
        points = rng.uniform(-.9, .9, (1024, 3))
        points[:, 2] = 0.
        centers = rng.uniform(-.2, .2, (n, 3))
        frames = np.array([rotation(.12+j*.003, -.2+j*.002) for j in range(n)])
        c, r = metrics._local_transform(
            np.zeros(3), rotation(.37, -.64), centers, frames)
        h = np.ones((n, 2))
        upper = np.full(len(points), .8)
        original = metrics._surface_distances
        calls = []
        def observe(p, center, *args):
            calls.append((len(p), len(center)))
            return original(p, center, *args)

        # Real default-size banks: all targets remain possible improvers.
        # The second bank also contains an interval-uncertain but finite
        # exact rectangle; do not discard it merely because it is far away.
        for mixed in (False, True):
            cc, rr = c.copy(), r.copy()
            if mixed:
                cc[-1] = [np.finfo(np.float64).max, 0., 0.]
                rr[-1] = np.eye(3)
            bank = cc, rr, h
            lower = metrics._surface_tile_lower(points, *bank)
            self.assertEqual(bool(np.isneginf(lower).any()), mixed)
            self.assertTrue((lower <= upper.max()).all())
            expected = np.minimum(upper, original(points, *bank).min(axis=1))
            self.assertTrue((expected < upper).all())
            calls.clear()
            with patch.object(metrics, "_surface_distances", new=observe):
                actual = metrics._surface_block_minimum(
                    points, upper.copy(), cc, rr, h, None)
            np.testing.assert_array_equal(actual.view(np.uint64),
                                          expected.view(np.uint64))
            self.assertEqual(calls, [(512, n), (512, n)])
            self.assertEqual(sum(a*b for a,b in calls), len(points)*n)

    def test_surface_dense_two_axis_slabs_keep_late_failures_and_cancel(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(343))
        points = rng.uniform(-.4, .4, (73, 3))
        points[:, 2] = 0.
        n = 23
        c = rng.uniform(-.5, .5, (n, 3))
        r = np.repeat(np.eye(3)[None], n, axis=0)
        h = np.full((n, 2), .12)
        c[0] = 0.
        h[0] = .5
        points[0] = [.12, 0., 0.]
        original = metrics._surface_distances
        calls = []
        def observe(p, center, *args):
            calls.append((len(p), len(center)))
            return original(p, center, *args)
        budget = 97
        with (patch.object(metrics, "_SURFACE_DENSE_MAX_PAIRS", budget),
              patch.object(metrics, "_surface_distances", new=observe)):
            calls.clear()
            current = np.full(len(points), .5)
            expected = np.minimum(current, original(
                points, c, r, h).min(axis=1))
            actual = metrics._surface_block_minimum(
                points, current, c, r, h, None)
            np.testing.assert_array_equal(actual.view(np.uint64),
                                          expected.view(np.uint64))
            self.assertTrue((actual == 0.).all())
            self.assertLessEqual(max(a*b for a,b in calls), budget)
            self.assertEqual(sum(a*b for a,b in calls), len(points)*n)
            self.assertTrue(all(a < len(points) and b < n for a,b in calls))
            self.assertGreater(len(set(calls)), 1)

            calls.clear()
            current = np.full(len(points), .5)
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._surface_block_minimum(
                    points, current, c, r, h, lambda: len(calls) >= 2)
            self.assertEqual(len(calls), 2)
            np.testing.assert_array_equal(current, .5)

            # A far reached target can fail even after an earlier exact
            # zero. Do not publish an incomplete dense minimum.
            c[-1] = [1.275e308, 1.275e308, 0.]
            calls.clear()
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                with self.assertRaisesRegex(GeometryEvaluationError, "finite rectangle distance"):
                    metrics._surface_block_minimum(
                        points, current, c, r, h, None)
            self.assertGreater(len(calls), 1)
            np.testing.assert_array_equal(current, .5)

            # A real coordinate overflow in the last point slab, rather
            # than a norm overflow in the first slab.
            c[-1] = [1.3e308, 0., 0.]
            points[:, 0] = 0.
            points[-1, 0] = 8.e307
            h[0, 0] = 1.e308
            calls.clear()
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                with self.assertRaisesRegex(GeometryEvaluationError, "local coordinates"):
                    metrics._surface_block_minimum(
                        points, current, c, r, h, None)
            self.assertGreater(len(calls), 1)
            np.testing.assert_array_equal(current, .5)
            self.assertLessEqual(max(a*b for a,b in calls), budget)

    def test_surface_dense_slabs_preserve_single_seed_and_finite_faces(self):
        from rgformer import metrics
        points = np.zeros((35, 3))
        points[:, 0] = np.resize([1., -1., 0.], len(points))
        c = np.array([[0., 0., 0.], [0., 0., 2.**-57]])
        r = np.repeat(np.eye(3)[None], 2, axis=0)
        h = np.ones((2, 2))
        c[0, 0] = .125
        bank = c, r, h
        original = metrics._surface_distances
        expected = original(points, *bank).min(axis=1)
        self.assertGreater(expected[0], 0.)
        self.assertEqual(expected[1], 0.)
        calls = []
        def observe(p, center, *args):
            calls.append((len(p), len(center)))
            return original(p, center, *args)
        with (patch.object(metrics, "_SURFACE_DENSE_MAX_PAIRS", 13),
              patch.object(metrics, "_surface_distances", new=observe)):
            actual = metrics._surface_block_minimum(
                points, np.full(len(points), np.inf), c, r, h, None)
            np.testing.assert_array_equal(actual.view(np.uint64),
                                          expected.view(np.uint64))
            self.assertLessEqual(max(a*b for a,b in calls), 13)
            self.assertEqual(sum(a*b for a,b in calls), len(points)*2)

            # Real single-target _SurfaceDistance seed (no other blocks).
            source = metrics._PlateSet.read(geometry(board()))
            target = metrics._PlateSet.read(geometry(
                board((.1, -.2, .3), (2., 2., .25), rotation(.2, -.3))))
            search = metrics._SurfaceDistance(source, 0, target, 128, None)
            c0,r0,h0 = search._get_block(0)
            expected_seed = original(points, c0,r0,h0)[:, 0]
            calls.clear()
            actual_seed = search.nearest(points)
            np.testing.assert_array_equal(actual_seed.view(np.uint64),
                                          expected_seed.view(np.uint64))
            self.assertEqual(calls, [(13, 1), (13, 1), (9, 1)])

    def test_surface_dense_slabs_preserve_shared_rotated_integral(self):
        from rgformer import metrics
        a = board((.1, -.2, .05), (2., 1.4, .5), rotation(.25, -.15))
        b = board((.9, .1, .1), (1.3, .9, .4), rotation(-.2, .35))
        c = board((.1, -.2, .05), (.7, .4, .2), a[2])
        d = board((2.4, .1, .3), (.8, 1., .6), rotation(.3, .1))
        pred, ref = [a, a, b, d], [c, b, d, d]
        cfg = rules(volume_iou=False, surface_grid_size=9)
        chunks = GeometryChunks(81, 8, 5)
        baseline = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                     chunks=chunks)
        calls = []
        original = metrics._surface_distances
        def observe(p, center, *args):
            calls.append((len(p), len(center)))
            return original(p, center, *args)
        with (patch.object(metrics, "_SURFACE_DENSE_MAX_PAIRS", 37),
              patch.object(metrics, "_surface_distances", new=observe)):
            actual = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                       chunks=chunks)
        self.assertEqual(actual, baseline)
        reference = scalar_reference(pred, ref, cfg)
        for key, value in reference.items():
            self.assertAlmostEqual(actual[key], value, places=13, msg=key)
        self.assertGreater(len(calls), 1)
        self.assertLessEqual(max(a*b for a,b in calls), 37)

    def test_surface_bounds_preserve_unpruned_point_minimum(self):
        from rgformer import metrics
        # Compare every point and every target bound to the actual original
        # narrow phase, not merely aggregate F or an epsilon classification.
        # Include different orientations, exact shared axes, touching/near
        # edges, public translations and widely separated float64 scales.
        R = rotation(.37, -.64)
        axes = R[:, [1, 0, 2]].copy()
        axes[:, 2] *= -1
        for exponent in (-450, 0, 450):
            scale = math.ldexp(1., exponent)
            c = np.array([2.**35, -2.**34, 2.**33]) * scale
            src = geometry(board(c, (2*scale, scale, .2*scale), R))
            specs = [
                board(c + np.array([5., -3., 2.])*scale,
                      (2*scale, scale, .1*scale), rotation(-.7, .3)),
                board(c + .125*scale*R[:, 2],
                      (scale, 2*scale, .1*scale), axes),
                board(c + .5*scale*R[:, 0],
                      (scale, scale, .1*scale), R),
                board(c + 3.*scale*R[:, 1],
                      (scale, scale, .1*scale), R),
                board(c, (scale, scale, .1*scale), R),
                board(c, (2*scale, scale, .1*scale), rotation(.37, -.64+1.e-10)),
            ]
            # Include the actual source rectangle edges as well as midpoints.
            uv = np.array([(u, v, 0.) for u in (-1., -.75, -.5, 0., .5, .75, 1.)
                           for v in (-.5, -.25, 0., .25, .5)]) * scale
            source = metrics._PlateSet.read(src)
            for order in (specs, specs[::-1]):
                target = metrics._PlateSet.read(geometry(*order))
                for chunk in (1, 2, 16):
                    with self.subTest(exponent=exponent, chunk=chunk):
                        search = metrics._SurfaceDistance(source, 0, target, chunk, None)
                        expected = np.full(len(uv), np.inf)
                        for b, first in zip(search.blocks, range(0, len(target), chunk)):
                            sl = slice(first, first+chunk)
                            q = metrics._local_coordinates(
                                source.center[0], uv, source.rotation[0],
                                target.center[sl], target.rotation[sl])
                            q[:, :, :2] = np.maximum(
                                np.abs(q[:, :, :2])-target.extent[None, sl, :]*.5, 0.)
                            rounded = np.hypot(np.hypot(q[..., 0], q[..., 1]), q[..., 2])
                            self.assertTrue(np.all(b[3] <= rounded.min(axis=0)))
                            # Compare pruning with the current compensated
                            # narrow phase, not the high-only diagnostic.
                            c0, r0, h0, bound = b
                            distances = metrics._surface_distances(uv, c0, r0, h0)
                            self.assertTrue(np.all(bound <= distances.min(axis=0)))
                            np.minimum(expected, distances.min(axis=1), out=expected)
                        np.testing.assert_array_equal(search.nearest(uv), expected)
                        np.testing.assert_array_equal(
                            np.concatenate([search.nearest(uv[i:i+3])
                                            for i in range(0, len(uv), 3)]), expected)

        # A subnormal *positive* normal distance must never be treated as
        # zero, even if another target's conservative bound rounds to zero.
        s = math.ldexp(1., -1020)
        d = math.ulp(0.)
        source = metrics._PlateSet.read(geometry(board(sizes=(s, s, s))))
        target = metrics._PlateSet.read(geometry(
            board((0., 0., 3*d), (s, s, s)),
            board((0., 0., d), (s, s, s))))
        points = np.array([[0., 0., 0.], [s*.25, -s*.25, 0.]])
        search = metrics._SurfaceDistance(source, 0, target, 1, None)
        np.testing.assert_array_equal(search.nearest(points), np.full(2, d))

    def test_surface_nonzero_minimum_prunes_separated_target_pairs(self):
        from rgformer import metrics
        n, g, offset = 12, 7, .125
        source = metrics._PlateSet.read(geometry(*[
            board((8.*i, 0., 0.)) for i in range(n)]))
        target = metrics._PlateSet.read(geometry(*[
            board((8.*i, 0., offset)) for i in reversed(range(n))]))
        # Nonzero distances are important: a zero-only shortcut or an
        # epsilon-hit shortcut would not implement this exact minimum.
        for chunks in (GeometryChunks(points=11, plates=3, corners=8),
                       GeometryChunks(points=1024, plates=128, corners=8)):
            pairs = transforms = 0
            original = metrics._local_box_residual
            original_transform = metrics._local_transform
            def observe(local, center_local, relative, half, *args, **kwargs):
                nonlocal pairs
                pairs += len(local)*len(center_local)
                return original(local, center_local, relative, half, *args, **kwargs)
            def observe_transform(c, R, centers, rotations, **kwargs):
                nonlocal transforms
                transforms += len(centers)
                return original_transform(c, R, centers, rotations, **kwargs)
            with (patch.object(metrics, "_local_box_residual", side_effect=observe),
                  patch.object(metrics, "_local_transform", side_effect=observe_transform)):
                hit, mean = metrics._surface_direction(
                    source, target, g=g, epsilon=.25, chunks=chunks)
            self.assertEqual(hit, 1.)
            self.assertEqual(math.ldexp(*mean), offset)
            self.assertEqual(pairs, n*g*g)
            self.assertEqual(transforms, n*n)

    def test_surface_planar_tiles_reduce_strip_pairs(self):
        from rgformer import metrics

        # Real default midpoint grid and default-size target block: a
        # broad source with small, spatially distributed target plates.
        rng = np.random.Generator(np.random.PCG64(325))
        grid = (np.arange(16, dtype=np.float64) + .5) - 8.
        local = np.array([(x, y, 0.) for x in grid for y in grid])
        source_doc = geometry(board(sizes=(16., 16., .02)))
        specs = [
            board((x, y, .15 + .025 * ((i + j) % 5)), (.4, .4, .02),
                  rotation(.17 + .03 * (i % 7), .11 + .02 * (j % 5))
                  if (i * 8 + j) % 3 == 0 else None)
            for i, x in enumerate(np.linspace(-7.5, 7.5, 16))
            for j, y in enumerate(np.linspace(-7.5, 7.5, 8))
        ]
        target_doc = geometry(*(specs[i] for i in rng.permutation(len(specs))))
        source = metrics._PlateSet.read(source_doc)
        target = metrics._PlateSet.read(target_doc)
        search = metrics._SurfaceDistance(source, 0, target, 128, None)
        original = metrics._surface_distances
        exact = np.full(len(local), np.inf)
        for c, r, h, _ in search.blocks:
            np.minimum(exact, original(local, c, r, h).min(axis=1),
                       out=exact)

        # Reconstruct just the former one-axis work partition. Both
        # comparisons use the same actual transforms and distance kernel.
        def strips(points, cancelled, bank=None, nearest=None):
            axis = int(np.argmax(np.ptp(points[:, :2], axis=0)))
            order = np.argsort(points[:, axis], kind="stable")
            for start in range(0, len(order), metrics._SURFACE_TILE_POINTS):
                metrics._check_cancelled(cancelled)
                yield order[start:start + metrics._SURFACE_TILE_POINTS], bank

        pairs = [0, 0]

        def counted(which):
            def call(p, c, r, h, *args):
                pairs[which] += len(p) * len(h)
                return original(p, c, r, h, *args)
            return call

        with (patch.object(metrics, "_surface_point_tiles", new=strips),
              patch.object(metrics, "_surface_distances", new=counted(0))):
            previous = search.nearest(local)
        with (patch.object(metrics, "_SURFACE_TREE_MIN_LEAVES", 10**9),
              patch.object(metrics, "_surface_distances", new=counted(1))):
            actual = search.nearest(local)
        np.testing.assert_array_equal(actual.view(np.uint64), exact.view(np.uint64))
        np.testing.assert_array_equal(actual.view(np.uint64), previous.view(np.uint64))
        self.assertGreater(exact.min(), 0.)
        self.assertGreater(np.ptp(exact), 0.)
        self.assertLess(pairs[1], .8 * pairs[0])

        # The real shared evaluator must keep all metric values, including
        # its original reduction order, with an odd grid and a point tail.
        cfg = rules(volume_iou=False, surface_grid_size=17)
        chunks = GeometryChunks(points=257, plates=128, corners=64)
        with patch.object(metrics, "_surface_point_tiles", new=strips):
            expected = evaluate_geometry(target_doc, source_doc, cfg, chunks=chunks)
        with (patch.object(metrics, "_SURFACE_TILE_MIN_PAIRS", 10**12),
              patch.object(metrics, "_SURFACE_DENSE_MIN_PAIRS", 10**12)):
            dense = evaluate_geometry(target_doc, source_doc, cfg, chunks=chunks)
        self.assertEqual(evaluate_geometry(target_doc, source_doc, cfg, chunks=chunks),
                         expected)
        self.assertEqual(expected, dense)

    def test_surface_planar_tiles_partition_tails_and_narrow_regions(self):
        from rgformer import metrics

        rng = np.random.Generator(np.random.PCG64(32502))
        # Odd and non-power-of-two sizes, repeated coordinates and signed
        # zero must retain every original index, with no extra leaf budget.
        for count in (33, 65, 97, 129, 257, 289):
            local = np.column_stack((rng.integers(-8, 9, size=(count, 2)),
                                     np.zeros(count))).astype(np.float64)
            local[::7, 0] = -0.
            local = local[rng.permutation(count)]
            groups = [ids for ids, _ in metrics._surface_point_tiles(local, None)]
            self.assertEqual(len(groups), math.ceil(count / metrics._SURFACE_TILE_POINTS))
            self.assertTrue(all(0 < len(ids) <= metrics._SURFACE_TILE_POINTS
                                for ids in groups))
            np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(count))
            repeat = [ids for ids, _ in metrics._surface_point_tiles(local, None)]
            for a, b in zip(groups, repeat):
                np.testing.assert_array_equal(a, b)

        # For long narrow strips, avoid recursive sorting and preserve the
        # former single-axis contiguous chunks, including the final tail.
        local = np.column_stack((np.arange(97, dtype=np.float64),
                                 rng.uniform(-.01, .01, 97), np.zeros(97)))
        local = local[rng.permutation(len(local))]
        order = np.argsort(local[:, 0], kind="stable")
        expected = [order[i:i+32] for i in range(0, len(order), 32)]
        actual = [ids for ids, _ in metrics._surface_point_tiles(local, None)]
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(len(actual), len(expected))

        # Cancellation is cooperative both during partitioning and while
        # yielding contiguous narrow-region leaves.
        cancelled = False
        tiles = metrics._surface_point_tiles(local, lambda: cancelled)
        next(tiles)
        cancelled = True
        with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
            next(tiles)

    def test_surface_diagonal_projection_prunes_exact_pairs(self):
        from rgformer import metrics
        # Many targets are separated diagonally, but neither individual
        # axis alone establishes that they are farther than the real
        # nearest parallel plate. Exercise the actual search (including
        # its unchanged global seed and block screening).
        source_doc = geometry(board(sizes=(2., 2., .1)))
        target_doc = geometry(board((0., 0., 1.), (2., 2., .1)), *[
            board((sx*(1.78+.001*j), sy*(1.78+.001*j), 0.), (.1,.1,.1))
            for sx, sy in ((1,1), (1,-1), (-1,1), (-1,-1))
            for j in range(31)])
        source = metrics._PlateSet.read(source_doc)
        target = metrics._PlateSet.read(target_doc)
        points = np.array([((i+.5)/8-1, (j+.5)/8-1, 0.)
                           for i in range(16) for j in range(16)])
        original = metrics._surface_distances
        counts = [0, 0]
        # Isolate the EC-326 tile improvement from the later whole-source
        # screening improvement, which could otherwise reject these
        # targets before reaching the local tiles at all.
        source_lower = metrics._surface_source_lower
        def original_source(*args):
            axis, _ = source_lower(*args)
            return axis, axis

        def single_axis(planar, normal):
            return np.nextafter(np.maximum(planar.max(axis=1), normal), 0.)
        def observed(mode):
            def call(local, c, r, h, *args, **kwargs):
                counts[mode] += len(local)*len(h)
                return original(local, c, r, h, *args, **kwargs)
            return call

        with (patch.object(metrics, "_surface_source_lower", new=original_source),
              patch.object(metrics, "_surface_residual_lower", side_effect=single_axis),
              patch.object(metrics, "_surface_distances", side_effect=observed(0))):
            baseline = metrics._SurfaceDistance(source, 0, target, 128, None).nearest(points)
        with (patch.object(metrics, "_surface_source_lower", new=original_source),
              patch.object(metrics, "_surface_distances", side_effect=observed(1))):
            search = metrics._SurfaceDistance(source, 0, target, 128, None)
            actual = search.nearest(points)
        c, r, h, _ = search.blocks[0]
        expected = original(points, c, r, h).min(axis=1)
        np.testing.assert_array_equal(actual.view(np.uint64), baseline.view(np.uint64))
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        np.testing.assert_array_equal(actual, np.ones(len(points)))
        self.assertLess(counts[1], counts[0] // 2)

        # Compare complete shared evaluation, including unchanged reverse
        # direction, reference scale and weighted reductions.
        cfg = rules(volume_iou=False, surface_grid_size=16)
        with patch.object(metrics, "_surface_source_lower", new=original_source):
            with patch.object(metrics, "_surface_residual_lower", side_effect=single_axis):
                previous = evaluate_geometry(target_doc, source_doc, cfg)
            self.assertEqual(evaluate_geometry(target_doc, source_doc, cfg), previous)

    def test_surface_whole_source_projection_prunes_same_size_targets(self):
        from rgformer import metrics
        # Similar-sized targets never need the small-target point tiles.
        # The real seed overlaps the source in one axis, but its distance
        # to some source points is larger than either distractor-axis gap.
        source_doc = geometry(board(sizes=(2., 2., .1)))
        target_doc = geometry(board((.9, 0., .1), (2., 2., .1)), *[
            board((sx*(2.7+.0005*j), sy*(2.7+.0005*j), 0.), (2.,2.,.1))
            for sx, sy in ((1,1), (1,-1), (-1,1), (-1,-1))
            for j in range(31)])
        source = metrics._PlateSet.read(source_doc)
        target = metrics._PlateSet.read(target_doc)
        points = np.array([((i+.5)/8-1, (j+.5)/8-1, 0.)
                           for i in range(16) for j in range(16)])
        original = metrics._surface_distances

        def old_source(c, r, h, source_half):
            lower, certain = metrics._local_abs_lower(c,r,source_half)
            with np.errstate(under="ignore"):
                planar = np.maximum(np.maximum(lower[:,:2],0.)-h,0.)
                axis = np.nextafter(np.maximum(planar.max(axis=1),
                                               np.maximum(lower[:,2],0.)),0.)
            axis = np.where(certain,axis,0.)
            return axis, axis

        pairs = [0, 0]
        def count(mode):
            def call(local,c,r,h,*args):
                pairs[mode] += len(local)*len(h)
                return original(local,c,r,h,*args)
            return call

        with (patch.object(metrics,"_surface_source_lower",new=old_source),
              # Isolate EC-327 from EC-328's later query-chunk screening.
              patch.object(metrics,"_surface_tile_lower",return_value=None),
              patch.object(metrics,"_surface_distances",new=count(0))):
            previous = metrics._SurfaceDistance(source,0,target,128,None)
            baseline = previous.nearest(points)
        with patch.object(metrics,"_surface_distances",new=count(1)):
            search = metrics._SurfaceDistance(source,0,target,128,None)
            actual = search.nearest(points)
        c,r,h,_ = search.blocks[0]
        dense = original(points,c,r,h).min(axis=1)
        self.assertEqual(previous.seed, search.seed)
        self.assertEqual(search.seed, (0,0))
        self.assertTrue(np.all(search._bounds >= previous._bounds))
        np.testing.assert_array_equal(actual.view(np.uint64),baseline.view(np.uint64))
        np.testing.assert_array_equal(actual.view(np.uint64),dense.view(np.uint64))
        self.assertGreater(np.ptp(actual),0.)
        self.assertEqual(pairs, [len(points)*len(target), len(points)])

        # Streaming and a non-full target tail: exactly the same original
        # global seed, bounds, and per-point distances after reconstruction.
        with patch.object(metrics,"_SURFACE_STREAM_TARGETS",0):
            streamed = metrics._SurfaceDistance(source,0,target,11,None)
            self.assertTrue(streamed._streamed)
            np.testing.assert_array_equal(streamed._bounds,search._bounds)
            tiled = np.concatenate([streamed.nearest(points[i:i+19])
                                    for i in range(0,len(points),19)])
            np.testing.assert_array_equal(tiled.view(np.uint64),dense.view(np.uint64))

        # Use the real shared scorer in both directions, with the same
        # formal rule and odd midpoint grid / partial point and plate blocks.
        cfg = rules(volume_iou=False,surface_grid_size=5)
        chunks = GeometryChunks(points=17,plates=11,corners=64)
        with patch.object(metrics,"_surface_source_lower",new=old_source):
            expected = evaluate_geometry(target_doc,source_doc,cfg,chunks=chunks)
        self.assertEqual(evaluate_geometry(target_doc,source_doc,cfg,chunks=chunks),expected)

    def test_surface_dense_query_interval_prunes_same_size_targets(self):
        from rgformer import metrics
        # All physical source/target rectangles touch or overlap in their
        # planar projections. Only the actual midpoint support establishes
        # that the side boards cannot improve the real seed's distance.
        src_doc = geometry(board())
        target_doc = geometry(board((0.,0.,.01)), *[
            board((2. if j % 2 else -2., 0., .01)) for j in range(124)])
        source = metrics._PlateSet.read(src_doc)
        target = metrics._PlateSet.read(target_doc)
        index = np.arange(256)
        points = np.zeros((256,3))
        points[:,:2] = ((np.column_stack((index//16,index%16))+.5)/16-.5)*2.
        original = metrics._surface_distances
        pairs = [0,0]
        def count(mode):
            def call(local,c,r,h,*args):
                pairs[mode] += len(local)*len(h)
                return original(local,c,r,h,*args)
            return call

        # In this comparable-size block, suppressing the new interval
        # pass recovers EC-327's original dense fallback exactly.
        with (patch.object(metrics,"_surface_tile_lower",return_value=None),
              patch.object(metrics,"_surface_distances",new=count(0))):
            previous = metrics._SurfaceDistance(source,0,target,128,None)
            expected = previous.nearest(points)
        with patch.object(metrics,"_surface_distances",new=count(1)):
            search = metrics._SurfaceDistance(source,0,target,128,None)
            actual = search.nearest(points)
        c,r,h,_ = search.blocks[0]
        dense = original(points,c,r,h).min(axis=1)
        self.assertEqual(search.seed,previous.seed)
        np.testing.assert_array_equal(search._bounds,previous._bounds)
        np.testing.assert_array_equal(actual.view(np.uint64),expected.view(np.uint64))
        np.testing.assert_array_equal(actual.view(np.uint64),dense.view(np.uint64))
        np.testing.assert_array_equal(actual,np.full(len(points),.01))
        self.assertEqual(pairs,[len(points)*len(target),len(points)])

        # Shared bidirectional scorer with odd grid and non-full query
        # chunks. These comparisons retain the source-board weights and
        # also exercise the small-block fallback when it is appropriate.
        for cfg,chunks in (
                (rules(surface_grid_size=16),GeometryChunks()),
                (rules(surface_grid_size=17),GeometryChunks(points=145,plates=128))):
            with patch.object(metrics,"_surface_tile_lower",return_value=None):
                expected = evaluate_geometry(target_doc,src_doc,cfg,chunks=chunks)
            self.assertEqual(evaluate_geometry(target_doc,src_doc,cfg,chunks=chunks),
                             expected)

    def test_surface_dense_query_interval_keeps_rotated_and_uncertain_rows(self):
        from rgformer import metrics
        # Real mixed rotations and their low words, partial compaction,
        # and exact equality to the unpruned point/target calculation.
        rng = np.random.default_rng(328)
        frame = rotation(.37,-.64)
        local = rng.uniform(-.4,.4,(256,3))
        local[:,2] = 0.
        local[0,:2] = 0.
        centers = np.vstack((rng.uniform(-.2,.2,(8,3)),
                             rng.uniform(4.,5.,(56,3))))
        rotations = np.array([rotation(.37+.01*j,-.64+.002*j)
                              for j in range(len(centers))])
        c,r = metrics._local_transform(
            np.zeros(3),frame,centers,rotations)
        h = np.ones((len(c),2))
        upper = np.full(len(local),.25)
        original = metrics._surface_distances
        expected = np.minimum(upper,original(local,c,r,h).min(axis=1))
        pairs = []
        def observe(p,c,r,h,*args):
            pairs.append(len(p)*len(h))
            return original(p,c,r,h,*args)
        with patch.object(metrics,"_surface_distances",new=observe):
            actual = metrics._surface_block_minimum(
                local,upper.copy(),c,r,h,None)
        np.testing.assert_array_equal(actual.view(np.uint64),expected.view(np.uint64))
        self.assertTrue(np.any(actual < upper))
        self.assertGreater(sum(pairs),0)
        self.assertLess(sum(pairs),len(local)*len(c))

        # Strict equality cannot reject a potentially competitive target.
        # EC-332 also retains an uncertain norm without disabling the
        # certificates for unrelated targets in the reached dense block.
        r = np.broadcast_to(np.eye(3),(64,3,3)).copy()
        c = np.full((64,3),0.)
        c[:,0] = 4.
        c[0] = [0.,0.,.25]
        h = np.ones((64,2))
        pairs.clear()
        with patch.object(metrics,"_surface_distances",new=observe):
            actual = metrics._surface_block_minimum(local,upper.copy(),c,r,h,None)
        np.testing.assert_array_equal(actual,upper)
        self.assertEqual(pairs,[len(local)])

        c[-1] = [np.finfo(np.float64).max,0.,0.]
        pairs.clear()
        with (np.errstate(over="ignore",invalid="ignore",under="ignore"),
              patch.object(metrics,"_surface_distances",new=observe)):
            actual = metrics._surface_block_minimum(local,upper.copy(),c,r,h,None)
        np.testing.assert_array_equal(actual,upper)
        self.assertEqual(pairs,[2*len(local)])
        c[-1] = [1.275e308,1.275e308,0.]
        with np.errstate(over="ignore",invalid="ignore",under="ignore"):
            with self.assertRaisesRegex(GeometryEvaluationError,"finite rectangle distance"):
                metrics._surface_block_minimum(local,upper.copy(),c,r,h,None)

        # Cancellation between the real interval and the new rejection
        # decision must propagate even if all distances would be skipped.
        c[:] = [4.,4.,0.]
        calls = 0
        def cancelled():
            nonlocal calls
            calls += 1
            return calls >= 2
        with patch.object(metrics,"_surface_distances",new=observe):
            pairs.clear()
            with self.assertRaisesRegex(KeyboardInterrupt,"geometry evaluation cancelled"):
                metrics._surface_block_minimum(local,upper.copy(),c,r,h,cancelled)
        self.assertEqual(pairs,[])

    def test_surface_whole_source_projection_preserves_seed_and_range_errors(self):
        from rgformer import metrics
        # Even when the improved rejection order differs, the original
        # first seed remains unchanged across block boundaries.
        source = metrics._PlateSet.read(geometry(board(sizes=(2.,2.,.1))))
        target = metrics._PlateSet.read(geometry(
            board((2.8,2.8,0.),(2.,2.,.1)),
            board((0.,0.,1.),(2.,2.,.1))))
        search = metrics._SurfaceDistance(source,0,target,1,None)
        self.assertEqual(search.seed,(0,0))
        self.assertGreater(search._bounds[0],search._bounds[1])
        points = np.array([[-.9,-.9,0.],[.9,.9,0.],[0.,0.,0.]])
        np.testing.assert_array_equal(search.nearest(points),np.ones(len(points)))

        # Certify whole-source bounds against the real compensated kernel
        # for full source extents, random interior points, mixed rotations,
        # tails and small/large finite scales.
        rng = np.random.default_rng(327)
        frame = rotation(.37,-.64)
        for exponent in (-1020,-450,0,450,1017):
            with self.subTest(exponent=exponent):
                scale = math.ldexp(1.,exponent)
                source_half = np.array([.4,.3,0.])*scale
                local = np.vstack((rng.uniform(-1.,1.,(31,3))*source_half,
                                   [[sx*source_half[0],sy*source_half[1],0.]
                                    for sx in (-1,1) for sy in (-1,1)]))
                centers = rng.uniform(-2.,2.,(64,3))*scale
                frames = np.array([frame if j%3==0 else rotation(
                    float(rng.uniform(-1,1)),float(rng.uniform(-1,1)))
                    for j in range(len(centers))])
                c,r = metrics._local_transform(
                    np.zeros(3),frame,centers,frames)
                h = np.full((len(c),2),.03*scale)
                old,lower = metrics._surface_source_lower(c,r,h,source_half)
                actual = metrics._surface_distances(local,c,r,h)
                self.assertTrue(np.any(lower>old))
                self.assertTrue(np.all(lower>=old))
                self.assertTrue(np.all(lower<=actual.min(axis=0)))

        # A finite axis bound and even a finite improved projection do
        # not certify a finite Euclidean upper range. The unsafe row
        # retains the original bound; a different safe row can improve.
        c = np.array([[2.8,2.8,0.],[1.275e308,1.275e308,0.]])
        r = np.broadcast_to(np.eye(3),(2,3,3))
        h = np.ones((2,2))
        old,lower = metrics._surface_source_lower(c,r,h,np.array([1.,1.,0.]))
        self.assertGreater(lower[0],old[0])
        self.assertEqual(lower[1],old[1])
        self.assertTrue(np.isfinite(lower).all())

        # Real previously visited overflow: the old seed has a smaller
        # lower bound but a larger actual point-wise upper bound than the
        # unsafe row's single-axis bound. The new projection would skip
        # that row without its independent finite-range certification.
        frame = rotation(0.,math.pi/4)
        source = metrics._PlateSet.read(geometry(board(sizes=(2.e307,2.e307,1.))))
        target = metrics._PlateSet.read(geometry(
            board(frame[:,2]*1.175e308,(2.e307,2.e307,1.),frame),
            board((1.275e308,1.275e308,0.),(2.,2.,1.))))
        local = np.array([[-9.e306,-9.e306,0.],[9.e306,9.e306,0.]])
        with np.errstate(over="ignore",invalid="ignore",under="ignore"):
            search = metrics._SurfaceDistance(source,0,target,2,None)
            self.assertEqual(search.seed,(0,0))
            with self.assertRaisesRegex(GeometryEvaluationError,"finite rectangle distance"):
                search.nearest(local)

    def test_surface_diagonal_projection_keeps_bounds_and_range_fallback(self):
        from rgformer import metrics
        # Exercise two- and three-axis strengthening, axes aligned with
        # a face, true zero, tiny components and finite large residuals.
        rows = np.array([[1.,1.,0.], [1.,0.,1.], [0.,1.,1.], [1.,1.,1.],
                         [1.,0.,0.], [0.,0.,0.], [1.,1.e-16,0.]])
        for exponent in (-1074, -1022, -450, 0, 450, 1022):
            with self.subTest(exponent=exponent):
                values = np.ldexp(rows, exponent)
                got = metrics._surface_residual_lower(values[:,:2], values[:,2])
                old = np.nextafter(values.max(axis=1), 0.)
                self.assertTrue(np.all(got >= old))
                self.assertTrue(np.all(got <= metrics._norm3(values)))
                if exponent == -1074:
                    np.testing.assert_array_equal(got, old)
                else:
                    self.assertTrue(np.all(got[:4] > old[:4]))
                np.testing.assert_array_equal(got[4:], old[4:])
        # Check the real compensated local transform and rectangle kernel
        # on mixed frames, normal offsets and broad exponents.
        rng = np.random.default_rng(326)
        R = rotation(.37, -.64)
        for exponent in (-1020, -450, 0, 450, 1017):
            scale = math.ldexp(1., exponent)
            local = rng.uniform(-.2,.2,(32,3))*scale
            local[:,2] = 0.
            centers = rng.uniform(-2.,2.,(64,3))*scale
            frames = np.array([R if j%3 == 0 else rotation(
                float(rng.uniform(-1,1)), float(rng.uniform(-1,1)))
                for j in range(len(centers))])
            c,r = metrics._local_transform(
                np.zeros(3),R,centers,frames)
            h = np.full((len(centers),2),.03*scale)
            lower = metrics._surface_tile_lower(local,c,r,h)
            self.assertIsNotNone(lower)
            actual = metrics._surface_distances(local,c,r,h)
            self.assertTrue(np.all(lower <= actual.min(axis=0)))
        # Range uncertainty still invokes the established dense fallback;
        # the new projection must not turn an uncertain tile into a reject.
        c = np.full((32,3),np.finfo(np.float64).max)
        r = np.broadcast_to(np.eye(3),(32,3,3)).copy()
        h = np.full((32,2),.01)
        local = np.zeros((32,3))
        with patch.object(metrics, "_surface_residual_lower", wraps=metrics._surface_residual_lower) as project:
            self.assertIsNone(metrics._surface_tile_lower(local,c,r,h))
        project.assert_not_called()

    def test_surface_tile_bounds_and_full_minimum(self):
        from rgformer import metrics
        rng = np.random.default_rng(11002)
        R = rotation(.37, -.64)
        # Every candidate bound must enclose the original rounded narrow
        # phase. Exercise nonidentical frames, exact shared/opposite axes,
        # finite edges, a large common translation and extreme units.
        for exponent in (-1020, -450, 0, 450):
            scale = math.ldexp(1., exponent)
            c = np.array([2.**25, -2.**24, 2.**23]) * scale
            src = metrics._PlateSet.read(geometry(board(
                c, (2*scale, .5*scale, .02*scale), R)))
            specs = []
            for j in range(40):
                delta = rng.uniform(-1,1,3) * scale
                Rt = (R if j % 3 == 0 else
                      rotation(float(rng.uniform(-1,1)),float(rng.uniform(-1,1))))
                specs.append(board(c + delta,
                    (.03*scale,.04*scale,.02*scale), Rt))
            target = metrics._PlateSet.read(geometry(*specs))
            center_local, relative = metrics._local_transform(
                src.center[0],src.rotation[0],target.center,target.rotation)
            half = target.extent * .5
            uv = rng.uniform(-.2,.2,(32,3)) * scale
            uv[:,2] = 0.
            uv[0,:2] = -0.
            lower = metrics._surface_tile_lower(uv,center_local,relative,half)
            with self.subTest(exponent=exponent):
                self.assertIsNotNone(lower)
                actual = metrics._surface_distances(uv,center_local,relative,half)
                self.assertTrue(np.all(lower <= actual.min(axis=0)))

        # A real refinement block with rotated relative coefficients,
        # enough small targets to enter the new path, and the original
        # exact point order. Compare all minima to the unpruned kernel.
        src = metrics._PlateSet.read(geometry(board((0.,0.,0.),(2.,.5,.02),R)))
        targets = geometry(*[
            board((float(rng.uniform(-1.,1.)),float(rng.uniform(-.25,.25)),
                   float(rng.uniform(-.01,.01))),
                  (.035,.04,.02),
                  rotation(float(rng.uniform(-.7,.7)),float(rng.uniform(-.3,.3))))
            for _ in range(127)],
            board((0.,0.,0.),(.04,.04,.02),R))
        target = metrics._PlateSet.read(targets)
        c0, r0 = metrics._local_transform(src.center[0],src.rotation[0],
                                          target.center,target.rotation)
        h0 = target.extent*.5
        local = rng.uniform(-1.,1.,(256,3))*np.array([1.,.25,0.])
        local[0] = 0.
        upper = np.full(len(local),2.)
        exhaustive = np.minimum(upper,metrics._surface_distances(
            local,c0,r0,h0).min(axis=1))
        with patch.object(metrics,"_surface_tile_lower",
                          wraps=metrics._surface_tile_lower) as screen:
            actual = metrics._surface_block_minimum(
                local,upper.copy(),c0,r0,h0,None)
        self.assertGreater(screen.call_count,0)
        np.testing.assert_array_equal(actual,exhaustive)
        self.assertTrue(np.any(actual==0.))
        self.assertTrue(np.any(actual>0.))

        # Actual split/merge evaluation, not only synthetic lower bounds.
        # There are positive distances and varying nearest targets; no
        # zero-only or tolerance-based shortcut can produce this result.
        source = geometry(board((0.,0.,0.),(2.,.5,.02)))
        tiles = [board(((i+.5)/16-1,(j+.5)/16-.25,
                        .002+.0001*((i+j)%7)),(.06,.06,.02))
                 for i in range(32) for j in range(8)]
        target = geometry(*(tiles[i] for i in rng.permutation(len(tiles))))
        cfg = rules(volume_iou=False,surface_grid_size=16)
        original = metrics._surface_distances
        pairs = [0,0]
        def observe(mode):
            def call(local,c,r,h,*args,**kwargs):
                pairs[mode] += len(local)*len(h)
                return original(local,c,r,h,*args,**kwargs)
            return call
        with (patch.object(metrics,"_SURFACE_TILE_MIN_PAIRS",10**12),
              patch.object(metrics,"_SURFACE_DENSE_MIN_PAIRS",10**12),
              patch.object(metrics,"_surface_distances",side_effect=observe(0))):
            expected = evaluate_geometry(target,source,cfg)
        with patch.object(metrics,"_surface_distances",side_effect=observe(1)):
            actual = evaluate_geometry(target,source,cfg)
        self.assertEqual(actual,expected)
        self.assertGreater(actual["mean_distance"],0.)
        self.assertLess(pairs[1],pairs[0])
        # Compare individual minima (and order) for a source whose
        # target order is shuffled.
        sset = metrics._PlateSet.read(source)
        tset = metrics._PlateSet.read(target)
        points = np.array([((i+.5)/8-1,(j+.5)/32-.25,0.)
                           for i in range(16) for j in range(16)])
        for chunk in (64,128,257):
            search = metrics._SurfaceDistance(sset,0,tset,chunk,None)
            exhaustive = np.full(len(points),np.inf)
            for c,r,h,_ in search.blocks:
                np.minimum(exhaustive,original(points,c,r,h).min(axis=1),
                           out=exhaustive)
            np.testing.assert_array_equal(search.nearest(points),exhaustive)
        # Directional values retain the existing point chunk/reduction
        # conventions. Different outer chunks can have ordinary rounding.
        for chunks in (GeometryChunks(points=128,plates=64,corners=32),
                       GeometryChunks(points=1024,plates=128,corners=512)):
            with (patch.object(metrics,"_SURFACE_TILE_MIN_PAIRS",10**12),
                  patch.object(metrics,"_SURFACE_DENSE_MIN_PAIRS",10**12)):
                expected = evaluate_geometry(target,source,cfg,chunks=chunks)
            self.assertEqual(evaluate_geometry(target,source,cfg,chunks=chunks),
                             expected)

    def test_surface_tile_uncertain_ranges_and_cancel(self):
        from rgformer import metrics
        local = np.column_stack((np.linspace(-1.,1.,256),
                                 np.zeros((256,2))))
        c = np.zeros((64,3),dtype=np.float64)
        r = np.broadcast_to(np.eye(3),(64,3,3)).copy()
        h = np.full((64,2),.01)
        c[:,0] = np.finfo(np.float64).max
        # Outward rounding at the range boundary is uncertain even when
        # the actual narrow phase remains finite. All candidates must be
        # visited, and no newly chosen seed may hide an invalid transform.
        self.assertIsNone(metrics._surface_tile_lower(local[:32],c,r,h))
        nearest = np.full(len(local),1.)
        original = metrics._surface_distances
        pairs = 0
        def observe(p,c,r,h,*args,**kwargs):
            nonlocal pairs
            pairs += len(p)*len(h)
            return original(p,c,r,h,*args,**kwargs)
        with (np.errstate(over="raise",invalid="raise",under="ignore"),
              patch.object(metrics,"_surface_distances",side_effect=observe)):
            actual = metrics._surface_block_minimum(
                local,nearest.copy(),c,r,h,None)
        np.testing.assert_array_equal(actual,nearest)
        self.assertEqual(pairs,len(local)*len(h))
        # Actual overflow must still fail instead of returning the
        # existing finite nearest value from an uncertain interval.
        bad = local * 1.e307
        with np.errstate(over="raise",invalid="raise",under="ignore"):
            with self.assertRaises((FloatingPointError,GeometryEvaluationError)):
                metrics._surface_block_minimum(bad,nearest.copy(),c,r,h,None)

        # Cancellation after a real tile seed transform must not publish
        # partial midpoint integration results.
        c[:,0] = np.linspace(-1.,1.,len(c))
        c[:,2] = .002
        pairs = 0
        with patch.object(metrics,"_surface_distances",side_effect=observe):
            with self.assertRaisesRegex(KeyboardInterrupt,"geometry evaluation cancelled"):
                metrics._surface_block_minimum(
                    local,nearest.copy(),c,r,h,lambda: pairs > 0)
        self.assertGreater(pairs,0)

    def test_surface_candidate_tree_inherits_certified_target_banks(self):
        from rgformer import metrics

        # The incoming upper bounds are real distances to an already
        # visited large parallel rectangle, not synthetic lower bounds.
        rng = np.random.Generator(np.random.PCG64(331))
        R = rotation(.17, -.21)
        source_doc = geometry(board((0., 0., 0.), (16., 16., .02), R))
        source = metrics._PlateSet.read(source_doc)
        grid = np.arange(16, dtype=np.float64) + .5 - 8.
        points = np.array([(x, y, 0.) for x in grid for y in grid])
        specs = []
        for i, x in enumerate(np.linspace(-7.5, 7.5, 16)):
            for j, y in enumerate(np.linspace(-7.5, 7.5, 8)):
                delta = R @ np.array([x, y, .12 + .03 * ((i + j) % 5)])
                frame = (rotation(.17 + .03 * (i % 7), -.21 + .02 * (j % 5))
                         if (i * 8 + j) % 3 == 0 else R)
                specs.append(board(delta, (.4, .4, .02), frame))
        target_doc = geometry(*(specs[i] for i in rng.permutation(len(specs))))
        target = metrics._PlateSet.read(target_doc)
        seed = metrics._PlateSet.read(geometry(
            board(R @ np.array([0., 0., .5]), (16., 16., .02), R)))
        upper = metrics._SurfaceDistance(source, 0, seed, 128, None).nearest(points)
        c, r = metrics._local_transform(
            source.center[0], R, target.center, target.rotation)
        h = target.extent * .5
        bank = c, r, h
        exact_kernel = metrics._surface_distances
        screen_kernel = metrics._surface_tile_lower
        expected = np.minimum(upper, exact_kernel(points, *bank).min(axis=1))
        self.assertTrue(np.any(expected < upper))
        self.assertTrue(np.any(expected == upper))
        self.assertTrue(np.all(expected > 0.))

        def measured():
            screens, exact = [], []

            def observe_screen(p, c, *args):
                screens.append((len(p), len(c)))
                return screen_kernel(p, c, *args)

            def observe_exact(p, c, *args):
                exact.append((len(p), len(c)))
                return exact_kernel(p, c, *args)

            with (patch.object(metrics, "_surface_tile_lower", new=observe_screen),
                  patch.object(metrics, "_surface_distances", new=observe_exact)):
                actual = metrics._surface_block_minimum(
                    points, upper.copy(), *bank, None)
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
            return screens, exact

        with patch.object(metrics, "_SURFACE_TREE_MIN_LEAVES", 10**9):
            old_screens, old_exact = measured()
        new_screens, new_exact = measured()
        self.assertEqual(old_screens, [(32, 128)] * 8)
        self.assertEqual(new_screens[0], (256, 128))
        self.assertTrue(any(p == 32 and b < 128 for p, b in new_screens))
        self.assertLess(sum(b for _, b in new_screens),
                        sum(b for _, b in old_screens))
        self.assertLessEqual(sum(p*b for p, b in new_exact),
                             sum(p*b for p, b in old_exact))

        # Full shared evaluator: the odd midpoint grid and non-full outer
        # chunk must preserve both directional distances and reductions.
        prediction = geometry(board(R @ np.array([0., 0., .5]),
                                    (16., 16., .02), R),
                              *(specs[i] for i in rng.permutation(len(specs))))
        cfg = rules(volume_iou=False, surface_grid_size=17)
        chunks = GeometryChunks(points=257, plates=128, corners=64)
        with patch.object(metrics, "_SURFACE_TREE_MIN_LEAVES", 10**9):
            previous = evaluate_geometry(prediction, source_doc, cfg, chunks=chunks)
        self.assertEqual(evaluate_geometry(prediction, source_doc, cfg, chunks=chunks),
                         previous)

    def test_surface_candidate_tree_empty_equal_and_uncertain_subtrees(self):
        from rgformer import metrics

        # A broad, odd-length planar group whose every candidate is
        # demonstrably worse than a previously reached parallel plane.
        rng = np.random.Generator(np.random.PCG64(33102))
        points = np.column_stack((rng.uniform(-4., 4., (257, 2)), np.zeros(257)))
        c = np.zeros((128, 3))
        c[:, 2] = 2.
        r = np.repeat(np.eye(3)[None], 128, axis=0)
        h = np.full((128, 2), .1)
        bank = c, r, h
        upper = np.full(len(points), .25)
        with (patch.object(metrics.np, "argsort", wraps=np.argsort) as sort,
              patch.object(metrics, "_surface_tile_lower",
                           wraps=metrics._surface_tile_lower) as screen,
              patch.object(metrics, "_surface_distances",
                           wraps=metrics._surface_distances) as narrow):
            actual = metrics._surface_block_minimum(
                points, upper.copy(), *bank, None)
        np.testing.assert_array_equal(actual, upper)
        self.assertEqual(screen.call_count, 1)
        self.assertEqual(sort.call_count, 0)
        self.assertEqual(narrow.call_count, 0)

        # Preserve equality at the actual outward bound, not just strictly
        # closer candidates. The three transform arrays travel together
        # through a partial bank on an odd partition.
        c[0:3] = [-1., 0., 0.]
        h[0:3] = .25
        c[2, 2] = .25
        points[:3] = [[1.25, 0., 0.], [1., 0., 0.], [1.25, 0., 0.]]
        bounds = metrics._surface_tile_lower(points, *bank)
        upper[:] = bounds[2]
        self.assertTrue(np.isfinite(upper).all())
        # For equality to exercise the parent screen on this bank, use a
        # finite bound that admits target 2 exactly. Other targets at z=2
        # are strictly worse.
        self.assertTrue(np.all(bounds[3:] > upper[0]))
        leaves = list(metrics._surface_point_tiles(points, None, bank, upper))
        self.assertTrue(leaves)
        for _, child in leaves:
            np.testing.assert_array_equal(child[0], c[:3])
            np.testing.assert_array_equal(child[1], r[:3])
            np.testing.assert_array_equal(child[2], h[:3])
        np.testing.assert_array_equal(np.sort(np.concatenate([ids for ids, _ in leaves])),
                                      np.arange(len(points)))
        expected = np.minimum(upper, metrics._surface_distances(points, *bank).min(axis=1))
        np.testing.assert_array_equal(metrics._surface_block_minimum(
            points, upper.copy(), *bank, None), expected)

        # One uncertain row must survive every parent/leaf screen.
        # The independently certified distant rows need not follow it.
        c[:] = [0., 0., 2.]
        c[-1] = [np.finfo(np.float64).max, 0., 2.]
        upper.fill(.25)
        lower = metrics._surface_tile_lower(points, *bank)
        self.assertTrue(np.all(lower[:-1] > upper[0]))
        self.assertEqual(lower[-1], -np.inf)
        with (np.errstate(over="raise", invalid="raise", under="ignore"),
              patch.object(metrics, "_surface_distances",
                           wraps=metrics._surface_distances) as narrow):
            actual = metrics._surface_block_minimum(
                points, upper.copy(), *bank, None)
        np.testing.assert_array_equal(actual, upper)
        self.assertEqual(sum(len(call.args[0]) * len(call.args[1])
                             for call in narrow.call_args_list), len(points))

        # A real overflowing local coordinate in a reached row must fail.
        c[-1, 0] = 1.3e308
        wide = np.column_stack((np.linspace(-8.e307, 8.e307, len(points)),
                                np.zeros((len(points), 2))))
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                metrics._surface_block_minimum(wide, upper.copy(), *bank,
                                               None)

        # Cancellation immediately after an all-reject parent screen must
        # propagate even though no sort or narrow phase would follow.
        c[:] = [0., 0., 2.]
        with patch.object(metrics, "_surface_tile_lower",
                          wraps=metrics._surface_tile_lower) as screen:
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._surface_block_minimum(
                    points, upper.copy(), *bank, lambda: screen.call_count > 0)

    def test_surface_mixed_certificates_preserve_full_uncertain_leaf(self):
        from rgformer import metrics

        # Use real local transforms, with general rotations,
        # with interleaved safe far, competitive and uncertain targets.
        rng = np.random.Generator(np.random.PCG64(332))
        points = np.column_stack((rng.uniform(-1., 1., (257, 2)), np.zeros(257)))
        points[0] = [0., 0., 0.]
        centers = np.zeros((128, 3))
        centers[:, 2] = 4.
        frame = rotation(.37, -.64)
        rotations = np.array([rotation(.37 + .001*j, -.64 + .002*j)
                              for j in range(len(centers))])
        centers = centers @ frame.T
        c, r = metrics._local_transform(
            np.zeros(3), frame, centers, rotations)
        h = np.full((len(c), 2), .04)
        # Keep a real near rectangle and two uncertain rows in distinct
        # positions. The near rectangle can improve nonzero minima.
        c[17] = [0., 0., .01]
        c[3] = [np.finfo(np.float64).max, 0., 0.]
        c[102] = [-np.finfo(np.float64).max, 0., 0.]
        # A large local rectangle keeps the competitive row in every leaf;
        # the other small rectangles still admit the spatial tree.
        h[17] = 2.
        bank = c, r, h
        # Compare the mixed bounds against independently computed rows:
        # each certified result must be identical to its isolated value.
        lower = metrics._surface_tile_lower(points, *bank)
        uncertain = np.array([3, 102])
        np.testing.assert_array_equal(np.flatnonzero(np.isneginf(lower)), uncertain)
        for j in (0, 17, 63, 127):
            isolated = tuple(a[j:j+1] for a in bank)
            np.testing.assert_array_equal(
                lower[j:j+1], metrics._surface_tile_lower(points, *isolated))
        all_uncertain = tuple(a[uncertain] for a in bank)
        self.assertIsNone(metrics._surface_tile_lower(points, *all_uncertain))

        upper = np.full(len(points), .25)
        upper[::3] = 0.
        original = metrics._surface_distances
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            exact = original(points, *bank)
            expected = np.minimum(upper, exact.min(axis=1))
            self.assertTrue(np.any(expected < upper))
            seen = []
            def observe(p, *candidate):
                # The mixed fallback must not seed, drop zero minima, or
                # misalign the three arrays while compacting the bank.
                for a, b in zip(candidate, bank):
                    np.testing.assert_array_equal(a, b[[3, 17, 102]])
                seen.extend(p.copy())
                return original(p, *candidate)
            with patch.object(metrics, "_surface_distances", new=observe):
                actual = metrics._surface_block_minimum(
                    points, upper.copy(), *bank, None)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        np.testing.assert_array_equal(
            np.array(sorted(map(tuple, seen))), np.array(sorted(map(tuple, points))))

        # An uncertain row whose exact coordinate norm really overflows
        # must still raise, even when a point already has a zero minimum.
        c[3] = [1.275e308, 1.275e308, 0.]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            with self.assertRaisesRegex(GeometryEvaluationError, "finite rectangle distance"):
                metrics._surface_block_minimum(
                    points, np.zeros(len(points)), *bank, None)

    def test_surface_certified_upper_bands_reduce_dense_pairs(self):
        from rgformer import metrics

        # A genuine seed covers half a default midpoint grid. Its large
        # distances on the uncovered half used to keep all distant
        # parallel rectangles for every point in the dense query block.
        source_doc = geometry(board(sizes=(16., 16., .02)))
        specs = [board((-4., 0., .125), (8., 16., .02)),
                 board((0., 0., 2.), (16., 16., .02))]
        specs.extend(board((0., 0., 4.5 + j/256.), (16., 16., .02))
                     for j in range(126))
        target_doc = geometry(*specs)
        source = metrics._PlateSet.read(source_doc)
        target = metrics._PlateSet.read(target_doc)
        axis = np.arange(16, dtype=np.float64) + .5 - 8.
        points = np.array([(x, y, 0.) for x in axis for y in axis])
        search = metrics._SurfaceDistance(source, 0, target, 128, None)
        self.assertEqual(search.seed, (0, 0))
        c, r, h, _ = search.blocks[0]
        bank = c, r, h
        kernel = metrics._surface_distances
        expected = kernel(points, *bank).min(axis=1)
        self.assertGreater(np.ptp(expected), 0.)

        def measured():
            calls = []

            def observe(p, *b):
                calls.append((len(p), len(b[2])))
                return kernel(p, *b)

            with patch.object(metrics, "_surface_distances", new=observe):
                result = search.nearest(points)
            np.testing.assert_array_equal(result.view(np.uint64),
                                          expected.view(np.uint64))
            return calls

        with patch.object(metrics, "_SURFACE_UPPER_MIN_PAIRS", 10**12):
            old = measured()
        actual = measured()
        self.assertEqual(old, [(256, 1), (256, 127)])
        self.assertEqual(actual, [(256, 1), (208, 2), (48, 127)])
        self.assertLess(sum(p*b for p, b in actual), sum(p*b for p, b in old))

        # Exercise the actual shared scorer, including a non-full outer
        # point chunk, both directional reductions and the original seed.
        cfg = rules(volume_iou=False, surface_grid_size=17)
        chunks = GeometryChunks(points=257, plates=128, corners=64)
        with patch.object(metrics, "_SURFACE_UPPER_MIN_PAIRS", 10**12):
            previous = evaluate_geometry(target_doc, source_doc, cfg, chunks=chunks)
        self.assertEqual(evaluate_geometry(target_doc, source_doc, cfg, chunks=chunks),
                         previous)

    def test_surface_certified_upper_bands_reduce_rotated_leaf_pairs(self):
        from rgformer import metrics

        # A narrow 65-point strip yields two full leaves and an odd tail.
        # A real previously visited plane supplies the upper bound; each
        # leaf's real nearest-bound seed tightens different points by very
        # different amounts. Use mixed frames to exercise BOTH low words.
        frame = rotation(.31, -.23)
        points = np.column_stack((np.arange(65, dtype=np.float64) - 32.,
                                  np.zeros((65, 2))))
        source = metrics._PlateSet.read(geometry(
            board((0., 0., 0.), (65., 1., .02), frame)))
        visited = metrics._PlateSet.read(geometry(
            board(frame @ np.array([0., 0., 40.]), (65., 1., .02), frame)))
        upper = metrics._SurfaceDistance(source, 0, visited, 128, None).nearest(points)
        specs = [board(frame @ np.array([0., 0., 2.]), (.08, .08, .02), frame)]
        for j in range(127):
            specs.append(board(frame @ np.array([0., 0., 21. + j/128.]),
                               (.08, .08, .02),
                               rotation(.31 + .001*j, -.23 - .002*j)))
        target = metrics._PlateSet.read(geometry(*specs))
        c, r = metrics._local_transform(
            source.center[0], frame, target.center, target.rotation)
        h = target.extent * .5
        bank = c, r, h
        kernel = metrics._surface_distances
        exact = np.minimum(upper, kernel(points, *bank).min(axis=1))

        def measured():
            calls = []

            def observe(p, *b):
                calls.append((len(p), len(b[2])))
                # Every compact bank must retain the target rows and
                # both compensation words, in the original order.
                for i in range(len(b[2])):
                    match = np.flatnonzero((c == b[0][i]).all(axis=1))
                    self.assertEqual(len(match), 1)
                    for original, actual in zip(bank, b):
                        np.testing.assert_array_equal(actual[i], original[match[0]])
                return kernel(p, *b)

            with patch.object(metrics, "_surface_distances", new=observe):
                actual = metrics._surface_block_minimum(
                    points, upper.copy(), *bank, None)
            np.testing.assert_array_equal(actual.view(np.uint64), exact.view(np.uint64))
            return calls

        with patch.object(metrics, "_SURFACE_UPPER_MIN_PAIRS", 10**12):
            old = measured()
        new = measured()
        self.assertLess(sum(p*b for p, b in new), .8 * sum(p*b for p, b in old))

    def test_surface_certified_upper_bands_keep_equal_and_cancel(self):
        from rgformer import metrics

        # Interleave close and far queries. Construct a real visited
        # rectangle whose low-band distance equals an actual certified
        # candidate bound. Equality must remain a possible improver.
        points = np.zeros((64, 3))
        points[1::2, 0] = 32.
        c = np.zeros((64, 3))
        c[:, 2] = np.r_[1., np.linspace(20., 25., 63)]
        r = np.broadcast_to(np.eye(3), (64, 3, 3)).copy()
        h = np.full((64, 2), 64.)
        bank = c, r, h
        lower = metrics._surface_tile_lower(points, *bank)
        seed_c = np.array([[0., 0., lower[0]]])
        seed_r = np.eye(3)[None]
        seed_h = np.array([[.5, .5]])
        kernel = metrics._surface_distances
        upper = kernel(points, seed_c, seed_r, seed_h)[:, 0]
        self.assertEqual(upper[0], lower[0])
        self.assertGreater(upper[1], lower.max())
        expected = np.minimum(upper, kernel(points, *bank).min(axis=1))
        calls = []

        def observe(p, *b):
            calls.append((p.copy(), b[0].copy()))
            return kernel(p, *b)

        with patch.object(metrics, "_surface_distances", new=observe):
            actual = metrics._surface_certified_minimum(
                points, upper.copy(), bank, lower, None)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(calls[0][0], points[::2])
        np.testing.assert_array_equal(calls[0][1], c[:1])
        np.testing.assert_array_equal(calls[1][0], points[1::2])
        np.testing.assert_array_equal(calls[1][1], c)

        # The new branch checks cancellation between the two exact bands.
        calls.clear()
        with patch.object(metrics, "_surface_distances", new=observe):
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._surface_certified_minimum(
                    points, upper.copy(), bank, lower, lambda: bool(calls))
        self.assertEqual(len(calls), 1)


    def test_surface_upper_split_uses_rank_counts_not_range_midpoint(self):
        from rgformer import metrics

        # The actual seed covers half the source. Its rightmost queries
        # dominate the range midpoint, which is above every candidate
        # lower bound. The rank-optimal split still rejects most pairs.
        source = metrics._PlateSet.read(geometry(board(sizes=(16., 16., .02))))
        specs = [board((-4., 0., .125), (8., 16., .02)),
                 board((0., 0., .25), (16., 16., .02))]
        specs.extend(board((0., 0., 1. + j/512.), (16., 16., .02))
                     for j in range(126))
        target = metrics._PlateSet.read(geometry(*specs))
        axis = np.arange(16, dtype=np.float64) + .5 - 8.
        points = np.array([(x, y, 0.) for x in axis for y in axis])
        # Interleave the groups to test original query order independently
        # of the scalar sorting. The actual search still uses the same seed.
        points = points[np.random.default_rng(334).permutation(len(points))]
        search = metrics._SurfaceDistance(source, 0, target, 128, None)
        self.assertEqual(search.seed, (0, 0))
        c, r, h, _ = search.blocks[0]
        bank = c, r, h
        kernel = metrics._surface_distances
        upper = kernel(points, *metrics._surface_select_targets(bank, slice(0, 1)))[:, 0]
        other = metrics._surface_select_targets(bank, slice(1, None))
        lower = metrics._surface_tile_lower(points, *other)
        midpoint = upper.min() + (upper.max() - upper.min()) * .5
        self.assertGreater(midpoint, lower.max())
        candidates = np.unique(upper)[:-1]
        savings = [np.count_nonzero(upper <= u) * np.count_nonzero(lower > u)
                   for u in candidates]
        pivot = candidates[int(np.argmax(savings))]
        self.assertEqual(max(savings), 18144)
        calls = []

        def observe(p, *b):
            calls.append((p.copy(), b[0].copy()))
            return kernel(p, *b)

        expected = kernel(points, *bank).min(axis=1)
        with patch.object(metrics, "_surface_distances", new=observe):
            actual = search.nearest(points)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        self.assertEqual([(len(p), len(b)) for p, b in calls],
                         [(256, 1), (144, 1), (112, 127)])
        np.testing.assert_array_equal(calls[1][0], points[upper <= pivot])
        np.testing.assert_array_equal(calls[1][1], other[0][lower <= pivot])
        np.testing.assert_array_equal(calls[2][0], points[upper > pivot])
        np.testing.assert_array_equal(calls[2][1], other[0])

    def test_surface_upper_refinement_reduces_staircase_pairs(self):
        from rgformer import metrics

        # Actual half-source seed and parallel rectangles at a staircase
        # of distances: a single optimal two-band cut still leaves many
        # high-band pairs that cannot improve their individual uppers.
        source_doc = geometry(board(sizes=(16., 16., .02)))
        specs = [board((-4., 0., .125), (8., 16., .02))]
        specs.extend(board((0., 0., .25 + 7.*j/126), (16., 16., .02))
                     for j in range(127))
        target_doc = geometry(*specs)
        source = metrics._PlateSet.read(source_doc)
        target = metrics._PlateSet.read(target_doc)
        axis = np.arange(16, dtype=np.float64) + .5 - 8.
        points = np.array([(x, y, 0.) for x in axis for y in axis])
        points = points[np.random.default_rng(335).permutation(len(points))]
        search = metrics._SurfaceDistance(source, 0, target, 128, None)
        self.assertEqual(search.seed, (0, 0))
        c, r, h, _ = search.blocks[0]
        bank = c, r, h
        kernel = metrics._surface_distances
        expected = kernel(points, *bank).min(axis=1)
        upper = kernel(points, *metrics._surface_select_targets(
            bank, slice(0, 1)))[:, 0]
        other = metrics._surface_select_targets(bank, slice(1, None))
        lower = metrics._surface_tile_lower(points, *other)
        self.assertTrue(np.isfinite(lower).all())

        def measured():
            calls = []

            def observe(p, *b):
                calls.append((p.copy(), b[0].copy()))
                return kernel(p, *b)

            with patch.object(metrics, "_surface_distances", new=observe):
                actual = search.nearest(points)
            np.testing.assert_array_equal(actual.view(np.uint64),
                                          expected.view(np.uint64))
            return calls

        with patch.object(metrics, "_SURFACE_UPPER_MAX_BANDS", 2):
            old = measured()
        new = measured()
        self.assertEqual([(len(p), len(b)) for p, b in old],
                         [(256, 1), (144, 5), (112, 127)])
        self.assertEqual([(len(p), len(b)) for p, b in new],
                         [(256, 1), (144, 5), (48, 59), (32, 95), (32, 127)])
        pivots = metrics._surface_upper_plan(upper, lower, None)
        self.assertEqual(len(pivots), 3)
        groups = np.searchsorted(pivots, upper, side="left")
        for i, (p, b) in enumerate(new[1:]):
            np.testing.assert_array_equal(p, points[groups == i])
            candidates = other[0][lower <= pivots[i]] if i < len(pivots) else other[0]
            np.testing.assert_array_equal(b, candidates)

        # Both callers continue to use the shared bidirectional scorer.
        cfg = rules(volume_iou=False)
        with patch.object(metrics, "_SURFACE_UPPER_MAX_BANDS", 2):
            previous = evaluate_geometry(target_doc, source_doc, cfg)
        self.assertEqual(evaluate_geometry(target_doc, source_doc, cfg), previous)

    def test_surface_upper_refinement_preserves_rotation_and_cancel(self):
        from rgformer import metrics

        # Mixed real rotated target frames, non-full point group and
        # interleaved queries. Verify every compact bank retains both
        # original compensation words and that a later band can cancel.
        frame = rotation(.31, -.23)
        source = metrics._PlateSet.read(geometry(
            board(sizes=(16., 16., .02), rotation=frame)))
        seed = metrics._PlateSet.read(geometry(
            board(frame @ np.array([-4., 0., .125]), (8., 16., .02), frame)))
        specs = [board(frame @ np.array([0., 0., .25 + 7.*j/126]),
                       (16., 16., .02),
                       rotation(.31 + .0001*(j+1), -.23 - .0002*(j+1)))
                 for j in range(127)]
        target = metrics._PlateSet.read(geometry(*specs))
        axis = np.arange(16, dtype=np.float64) + .5 - 8.
        points = np.array([(x, y, 0.) for x in axis for y in axis] + [(2.25, 0., 0.)])
        points = points[np.random.default_rng(336).permutation(len(points))]
        upper = metrics._SurfaceDistance(source, 0, seed, 128, None).nearest(points)
        c, r = metrics._local_transform(
            source.center[0], frame, target.center, target.rotation)
        bank = c, r, target.extent*.5
        lower = metrics._surface_tile_lower(points, *bank)
        self.assertTrue(np.isfinite(lower).all())
        pivots = metrics._surface_upper_plan(upper, lower, None)
        self.assertGreaterEqual(len(pivots), 2)
        self.assertLessEqual(len(pivots), 3)
        kernel = metrics._surface_distances
        exact = np.minimum(upper, kernel(points, *bank).min(axis=1))
        groups = np.searchsorted(pivots, upper, side="left")
        planned = [(points[groups == i],
                    metrics._surface_select_targets(bank, lower <= pivot))
                   for i, pivot in enumerate(pivots) if np.any(lower <= pivot)]
        planned.append((points[groups == len(pivots)], bank))
        calls = []

        def observe(p, *b):
            expected_points, expected_bank = planned[len(calls)]
            np.testing.assert_array_equal(p, expected_points)
            for actual, original in zip(b, expected_bank):
                np.testing.assert_array_equal(actual, original)
            calls.append(len(p))
            return kernel(p, *b)

        with patch.object(metrics, "_surface_distances", new=observe):
            actual = metrics._surface_certified_minimum(
                points, upper.copy(), bank, lower, None)
        self.assertEqual(len(calls), len(planned))
        np.testing.assert_array_equal(actual.view(np.uint64), exact.view(np.uint64))

        calls.clear()
        with patch.object(metrics, "_surface_distances", new=observe):
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._surface_certified_minimum(
                    points, upper.copy(), bank, lower, lambda: len(calls) >= 2)
        self.assertEqual(len(calls), 2)


    def test_surface_upper_split_empty_low_bank_and_unselective_fallback(self):
        from rgformer import metrics

        # All low points are already strictly closer to the real visited
        # seed than to any remaining rectangle. A dense high band suffices.
        points = np.zeros((64, 3))
        points[1::2, 0] = 8.
        c = np.zeros((64, 3))
        c[:, 2] = np.linspace(1., 2., 64)
        r = np.broadcast_to(np.eye(3), (64, 3, 3)).copy()
        h = np.full((64, 2), 16.)
        bank = c, r, h
        lower = metrics._surface_tile_lower(points, *bank)
        kernel = metrics._surface_distances
        upper = kernel(points, np.array([[0., 0., .125]]), np.eye(3)[None],
                       np.array([[.5, .5]]))[:, 0]
        exact = np.minimum(upper, kernel(points, *bank).min(axis=1))
        calls = []

        def observe(p, *b):
            calls.append(p.copy())
            return kernel(p, *b)

        with patch.object(metrics, "_surface_distances", new=observe):
            result = metrics._surface_certified_minimum(
                points, upper.copy(), bank, lower, None)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(calls[0], points[1::2])
        np.testing.assert_array_equal(result.view(np.uint64), exact.view(np.uint64))

        # All candidates may improve even the low group: no split. The
        # known bounds again come from a real previously visited plane.
        upper = kernel(points, np.array([[0., 0., 3.]]), np.eye(3)[None],
                       np.array([[.5, .5]]))[:, 0]
        exact = np.minimum(upper, kernel(points, *bank).min(axis=1))
        calls.clear()
        with patch.object(metrics, "_surface_distances", new=observe):
            result = metrics._surface_certified_minimum(
                points, upper.copy(), bank, lower, None)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(calls[0], points)
        np.testing.assert_array_equal(result.view(np.uint64), exact.view(np.uint64))


    def test_surface_moderate_bank_uses_certified_upper_bands(self):
        from rgformer import metrics

        # Default midpoint grid, normalized-size source and only 24
        # target plates. The original tree admission forced a dense
        # 23-target query even though the real seed provides tight uppers.
        source_doc = geometry(board(sizes=(1., 1., .02)))
        specs = [board((-.25, 0., .01), (.5, 1., .02))]
        specs.extend(board((0., 0., .025 + .018*j), (1., 1., .02))
                     for j in range(23))
        target_doc = geometry(*specs)
        source = metrics._PlateSet.read(source_doc)
        target = metrics._PlateSet.read(target_doc)
        axis = (np.arange(16, dtype=np.float64) + .5)/16 - .5
        points = np.array([(x, y, 0.) for x in axis for y in axis])
        points = points[np.random.default_rng(336).permutation(len(points))]
        search = metrics._SurfaceDistance(source, 0, target, 128, None)
        self.assertEqual(search.seed, (0, 0))
        c, r, h, _ = search.blocks[0]
        kernel = metrics._surface_distances
        expected = kernel(points, c, r, h).min(axis=1)
        calls = []

        def observe(q, *bank):
            calls.append((len(q), len(bank[2])))
            return kernel(q, *bank)

        with (patch.object(metrics, "_SURFACE_DENSE_MIN_PAIRS",
                           metrics._SURFACE_TILE_MIN_PAIRS),
              patch.object(metrics, "_surface_distances", new=observe)):
            previous = search.nearest(points)
        self.assertEqual(calls, [(256, 1), (256, 23)])
        old_pairs = sum(p*b for p, b in calls)
        calls.clear()
        with (patch.object(metrics, "_surface_distances", new=observe),
              patch.object(metrics, "_surface_point_tiles",
                           side_effect=AssertionError("unexpected spatial tree"))):
            actual = search.nearest(points)
        np.testing.assert_array_equal(actual.view(np.uint64),
                                      previous.view(np.uint64))
        np.testing.assert_array_equal(actual.view(np.uint64),
                                      expected.view(np.uint64))
        self.assertLess(sum(p*b for p, b in calls), old_pairs * .6)

        # A genuine mixed-frame moderate bank retains both compensation
        # words, and an odd grid with a non-full chunk uses the same scorer.
        frame = rotation(.31, -.23)
        rotated_source = geometry(board(sizes=(1., 1., .02), rotation=frame))
        rotated_specs = [board(frame @ np.asarray(specs[0][0]),
                               specs[0][1], frame)]
        rotated_specs.extend(board(frame @ np.asarray(b[0]), b[1],
                                   rotation(.31+.0001*j, -.23-.0002*j))
                             for j, b in enumerate(specs[1:], 1))
        rotated_target = geometry(*rotated_specs)
        search = metrics._SurfaceDistance(
            metrics._PlateSet.read(rotated_source), 0,
            metrics._PlateSet.read(rotated_target), 128, None)
        c, r, h, _ = search.blocks[0]
        expected = kernel(points, c, r, h).min(axis=1)
        np.testing.assert_array_equal(search.nearest(points).view(np.uint64),
                                      expected.view(np.uint64))
        cfg = rules(volume_iou=False, surface_grid_size=17)
        chunks = GeometryChunks(points=257, plates=128, corners=64)
        with patch.object(metrics, "_SURFACE_DENSE_MIN_PAIRS",
                          metrics._SURFACE_TILE_MIN_PAIRS):
            previous = evaluate_geometry(rotated_target, rotated_source,
                                         cfg, chunks=chunks)
        self.assertEqual(evaluate_geometry(rotated_target, rotated_source,
                                           cfg, chunks=chunks), previous)

    def test_surface_short_active_bank_keeps_mixed_ranges_and_dense_fallback(self):
        from rgformer import metrics

        # Short active chunks formerly bypassed all query screening.
        # Keep equality, every reached uncertain row, and original
        # point order. A genuine overflowing norm must still fail.
        points = np.zeros((20, 3), dtype=np.float64)
        points[:, 0] = np.linspace(-.4, .4, len(points))
        c = np.zeros((128, 3), dtype=np.float64)
        c[:, 0] = 4.
        c[0] = [0., 0., .25]
        c[-1] = [np.finfo(np.float64).max, 0., 0.]
        r = np.broadcast_to(np.eye(3), (len(c), 3, 3)).copy()
        h = np.ones((len(c), 2))
        upper = np.full(len(points), .25)
        kernel = metrics._surface_distances
        calls = []

        def observe(q, *bank):
            calls.append((q.copy(), bank[0].copy()))
            return kernel(q, *bank)

        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            expected = np.minimum(upper, kernel(points, c, r, h).min(axis=1))
            with patch.object(metrics, "_surface_distances", new=observe):
                actual = metrics._surface_block_minimum(
                    points, upper.copy(), c, r, h, None)
        np.testing.assert_array_equal(actual.view(np.uint64),
                                      expected.view(np.uint64))
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(calls[0][0], points)
        np.testing.assert_array_equal(calls[0][1], c[[0, -1]])

        c[-1] = [1.275e308, 1.275e308, 0.]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            with self.assertRaisesRegex(GeometryEvaluationError,
                                        "finite rectangle distance"):
                metrics._surface_block_minimum(
                    points, upper.copy(), c, r, h, None)
        c[-1] = [4., 0., 0.]
        calls.clear()
        checks = 0

        def cancelled():
            nonlocal checks
            checks += 1
            return checks >= 2

        with patch.object(metrics, "_surface_distances", new=observe):
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._surface_block_minimum(
                    points, upper.copy(), c, r, h, cancelled)
        self.assertEqual(calls, [])

        # Small work and nonplanar points still go directly to the
        # original dense narrow phase; no accidental 2D projection.
        nonplanar = points.copy()
        nonplanar[:, 2] = .01
        for q, current in ((points[:7], upper[:7]), (nonplanar, upper)):
            with patch.object(metrics, "_surface_tile_lower",
                              side_effect=AssertionError("unexpected screen")):
                actual = metrics._surface_block_minimum(
                    q, current.copy(), c, r, h, None)
            expected = np.minimum(current, kernel(q, c, r, h).min(axis=1))
            np.testing.assert_array_equal(actual.view(np.uint64),
                                          expected.view(np.uint64))

    def test_surface_streamed_large_target_bank_and_release(self):
        from rgformer import metrics
        n = 4099  # actual default admission and a non-full final block
        centers = np.zeros((n, 3), dtype=np.float64)
        centers[:, 0] = (np.arange(n) + 1) * 8.
        centers[:, 2] = .125
        centers[-1, 0] = 0.
        target = metrics._PlateSet.read({
            "center": centers,
            "rotation": np.broadcast_to(np.eye(3), (n, 3, 3)).copy(),
            "extent": np.full((n, 2), 2.),
            "thickness": np.full((n, 1), .25),
        })
        source = metrics._PlateSet.read(geometry(board(), board((8., 0., 0.))))
        refs = []
        transformed = 0
        original = metrics._local_transform

        def observe(c, R, centers, rotations, **kwargs):
            nonlocal transformed
            result = original(c, R, centers, rotations, **kwargs)
            transformed += len(centers)
            refs.append(weakref.ref(result[1]))
            return result

        points = np.array([[0., 0., 0.], [.5, -.5, 0.]])
        with patch.object(metrics, "_local_transform", new=observe):
            search = metrics._SurfaceDistance(source, 0, target, 128, None)
            self.assertTrue(search._streamed)
            self.assertEqual(search.seed, ((n - 1) // 128, (n - 1) % 128))
            self.assertEqual(search._bounds.nbytes, n * 8)
            self.assertEqual(sum(ref() is not None for ref in refs), 1)
            np.testing.assert_array_equal(search.nearest(points), [.125, .125])
            # No rejected transform block is rebuilt.
            self.assertEqual(transformed, n)
            del search
        self.assertTrue(all(ref() is None for ref in refs))

        # Production directional integration must release one source's
        # bank before entering the next source's transform sweep.
        previous = []
        started_second = False

        def observe_sources(c, R, centers, rotations, **kwargs):
            nonlocal started_second
            if c[0] == 8. and not started_second:
                self.assertTrue(previous)
                self.assertTrue(all(ref() is None for ref in previous))
                started_second = True
            result = original(c, R, centers, rotations, **kwargs)
            if c[0] == 0.:
                previous.append(weakref.ref(result[1]))
            return result

        with patch.object(metrics, "_local_transform", new=observe_sources):
            coverage, distance = metrics._surface_direction(
                source, target, g=3, epsilon=.125, chunks=GeometryChunks())
        self.assertTrue(started_second)
        self.assertEqual(coverage, 1.)
        self.assertEqual(math.ldexp(*distance), .125)

    def test_surface_streamed_rebuild_preserves_exact_point_minimum(self):
        from rgformer import metrics
        # Many target blocks survive a broad source's lower bound. Exercise
        # actual reconstruction, eviction and the independent seed across
        # repeated point chunks, with shared and non-shared rotated axes.
        for rotated in (False, True):
            with self.subTest(rotated=rotated):
                frame = rotation(.37, -.22) if rotated else np.eye(3)
                source = metrics._PlateSet.read(geometry(
                    board(sizes=(100., 4., .25), rotation=frame)))
                targets = []
                for i in range(37):
                    R = (rotation(.1 + i*.03, -.2)
                         if rotated and i % 3 == 1 else frame)
                    c = frame @ np.array([(i - 18) * 2., 0., .125])
                    targets.append(board(c, (1., 1., .25), R))
                target = metrics._PlateSet.read(geometry(*targets))
                points = np.column_stack((np.linspace(-38., 38., 79),
                                          np.full(79, .2), np.zeros(79)))
                eager = metrics._SurfaceDistance(source, 0, target, 4, None)
                expected = np.full(len(points), np.inf)
                for c, R, h, _ in eager.blocks:
                    direct = metrics._surface_distances(points, c, R, h)
                    np.minimum(expected, direct.min(axis=1), out=expected)
                np.testing.assert_array_equal(eager.nearest(points), expected)

                original = metrics._local_transform
                calls = 0
                def observe(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    return original(*args, **kwargs)

                with (patch.object(metrics, "_SURFACE_STREAM_TARGETS", 0),
                      patch.object(metrics, "_local_transform", new=observe)):
                    streamed = metrics._SurfaceDistance(source, 0, target, 4, None)
                    self.assertTrue(streamed._streamed)
                    self.assertEqual(streamed.seed, eager.seed)
                    np.testing.assert_array_equal(streamed._bounds, eager._bounds)
                    actual = streamed.nearest(points)
                    np.testing.assert_array_equal(actual.view(np.uint64),
                                                  expected.view(np.uint64))
                    self.assertGreater(calls, 10)  # at least one real rebuild
                    self.assertLessEqual(len(streamed._cache),
                                         metrics._SURFACE_BLOCK_CACHE)
                    self.assertNotIn(streamed.seed[0], streamed._cache)
                    tiled = np.concatenate([streamed.nearest(points[i:i+11])
                                            for i in range(0, len(points), 11)])
                    np.testing.assert_array_equal(tiled.view(np.uint64),
                                                  expected.view(np.uint64))

                # Exercise the shared production scoring entry, not only
                # the internal nearest helper.
                params = geometry(*targets)
                src_params = geometry(board(sizes=(100., 4., .25), rotation=frame))
                chunks = GeometryChunks(points=7, plates=4, corners=8)
                cfg = rules(volume_iou=False, surface_grid_size=5)
                expected_metrics = evaluate_geometry(params, src_params, cfg, chunks=chunks)
                with patch.object(metrics, "_SURFACE_STREAM_TARGETS", 0):
                    actual_metrics = evaluate_geometry(params, src_params, cfg, chunks=chunks)
                self.assertEqual(actual_metrics, expected_metrics)

    def test_surface_streamed_late_validation_and_cooperative_cancel(self):
        from rgformer import metrics
        source = metrics._PlateSet.read(geometry(board((1.e308, 0., 0.))))
        # A zero-distance first seed must not suppress a later invalid
        # transform during the complete pre-scoring validation sweep.
        targets = [board((1.e308, 0., 0.)) for _ in range(19)]
        targets.append(board((-1.e308, 0., 0.)))
        target = metrics._PlateSet.read(geometry(*targets))
        calls = 0
        original = metrics._local_transform

        def observe(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        with (patch.object(metrics, "_SURFACE_STREAM_TARGETS", 0),
              patch.object(metrics, "_local_transform", new=observe),
              np.errstate(over="raise", invalid="raise", under="ignore")):
            with self.assertRaises(FloatingPointError):
                metrics._SurfaceDistance(source, 0, target, 2, None)
            self.assertEqual(calls, 10)
            calls = 0
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._SurfaceDistance(source, 0, target, 2, lambda: calls >= 3)
            self.assertEqual(calls, 3)

        # Interrupt a real cache-miss reconstruction in nearest(), after
        # a successfully validated target set and a real seed query.
        source = metrics._PlateSet.read(geometry(board(sizes=(100., 4., .25))))
        target = metrics._PlateSet.read(geometry(*[
            board((float(i), 0., .125), (1., 1., .25)) for i in range(20)]))
        calls = 0
        with (patch.object(metrics, "_SURFACE_STREAM_TARGETS", 0),
              patch.object(metrics, "_local_transform", new=observe)):
            search = metrics._SurfaceDistance(source, 0, target, 2, lambda: calls > 10)
            self.assertEqual(calls, 10)
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                search.nearest(np.array([[18., .2, 0.]]))
            self.assertEqual(calls, 11)

    def test_surface_partial_zero_and_cooperative_cancel(self):
        from rgformer import metrics
        source = metrics._PlateSet.read(geometry(board()))
        target = metrics._PlateSet.read(geometry(
            board((-.5, 0., 0.), (1., 2., .25)),
            board((.5, 0., .125), (1., 2., .25))))
        points = np.array([[-.75, 0., 0.], [-.25, 0., 0.],
                           [.25, 0., 0.], [.75, 0., 0.]])
        original = metrics._local_box_residual
        pairs = 0
        def observe(local, center_local, relative, half, *args, **kwargs):
            nonlocal pairs
            pairs += len(local)*len(center_local)
            return original(local, center_local, relative, half, *args, **kwargs)
        with patch.object(metrics, "_local_box_residual", side_effect=observe):
            search = metrics._SurfaceDistance(source, 0, target, 2, None)
            np.testing.assert_array_equal(search.nearest(points), [0., 0., .125, .125])
        self.assertEqual(pairs, 6)  # only two unresolved points see target 2
        # Cancel after the first real seed point transform. This is a true
        # midplane integration interruption, not a geometry failure score.
        pairs = 0
        with patch.object(metrics, "_local_box_residual", side_effect=observe):
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                evaluate_geometry(geometry(board()),
                                  geometry(board((-.5, 0., 0.), (1., 2., .25)),
                                           board((.5, 0., .125), (1., 2., .25))),
                                  rules(volume_iou=False, surface_grid_size=4),
                                  chunks=GeometryChunks(points=4, plates=1, corners=3),
                                  cancelled=lambda: pairs > 0)
        self.assertGreater(pairs, 0)

    @staticmethod
    def _literal_reference_diameter(params):
        """Independent ordinary-coordinate oracle, in bounded distance slabs."""
        from scipy.spatial.distance import cdist
        corners = np.array([
            center + frame @ np.array([a * extent[0] / 2, b * extent[1] / 2, 0.])
            for center, frame, extent in zip(params["center"], params["rotation"],
                                             params["extent"])
            for a in (-1., 1.) for b in (-1., 1.)])
        return max(float(cdist(corners[i:i+128], corners[j:j+128]).max())
                   for i in range(0, len(corners), 128)
                   for j in range(i, len(corners), 128))

    def test_reference_diameter_analytic_rotated_and_translated(self):
        from rgformer import metrics
        R = rotation(.73, -.42)
        one = geometry(board((12., -7., 3.), (3., 4., .25), R))
        translated = geometry(board((2.**55, -2.**55, 2.**55), (3., 4., 17.), R))
        # A single board's middle-plane diagonal ignores thickness and
        # remains intact when world coordinates cannot resolve its corners.
        for params in (one, translated):
            ref = metrics._PlateSet.read(params, reference=True)
            for chunk in (1, 3, 512):
                self.assertAlmostEqual(metrics._reference_diameter(ref, chunk), 5., places=12)
        two = geometry(board((0., 0., 0.), (3., 4., .25), R),
                       board(tuple(R[:, 2]*12.), (3., 4., 9.), R))
        ref = metrics._PlateSet.read(two, reference=True)
        self.assertAlmostEqual(metrics._reference_diameter(ref, 3), 13., places=12)

    def test_reference_diameter_matches_exhaustive_rotated_corners(self):
        from rgformer import metrics
        rng = np.random.default_rng(407)
        plates = [board(tuple(rng.normal(size=3)*3.),
                        tuple(rng.uniform(.05, 2., size=3)),
                        rotation(*rng.uniform(-2., 2., size=2))) for _ in range(91)]
        c, size, R = plates[7]
        equivalent = R[:, [1, 0, 2]].copy()
        equivalent[:, 2] *= -1
        plates.extend([board(c, (size[1], size[0], size[2]), equivalent), plates[7]])
        params = geometry(*plates)
        expected = self._literal_reference_diameter(params)
        perm = rng.permutation(len(plates))
        for order in (params, {k: v[perm] for k, v in params.items()}):
            ref = metrics._PlateSet.read(order, reference=True)
            for chunk in (1, 7, 16, 64, 512, 2048):
                with self.subTest(chunk=chunk):
                    self.assertAlmostEqual(metrics._reference_diameter(ref, chunk), expected,
                                           delta=expected*2.e-14)
        cfg = rules(surface_grid_size=2)
        actual = evaluate_geometry(geometry(), params, cfg, termination="timeout",
                                   chunks=GeometryChunks(corners=16))
        self.assertAlmostEqual(actual["reference_diameter"], expected, delta=expected*2.e-14)
        self.assertEqual(actual["surface_tolerance"],
                         actual["reference_diameter"]*cfg["surface_tolerance_ratio"])
        self.assertEqual(actual["geometry_status"], "generation_failed")

    def test_reference_diameter_large_rotated_bank_matches_direct(self):
        from rgformer import metrics
        rng = np.random.default_rng(408)
        params = geometry(*[
            board(tuple(rng.uniform(-30., 30., size=3)),
                  tuple(rng.uniform(.2, 4., size=3)), rotation(*rng.uniform(-2., 2., 2)))
            for _ in range(700)])
        expected = self._literal_reference_diameter(params)
        ref = metrics._PlateSet.read(params, reference=True)
        for chunk in (127, 512):
            actual = metrics._reference_diameter(ref, chunk)
            self.assertAlmostEqual(actual, expected, delta=expected*2.e-14)

    def test_reference_diameter_large_bank_bounded_and_pruned(self):
        from rgformer import metrics
        rng = np.random.default_rng(409)
        count = 4099
        params = geometry(*[
            board((float(i)*2., 0., 0.), (1.25, .75, .2))
            for i in rng.permutation(count)])
        ref = metrics._PlateSet.read(params, reference=True)
        expected = math.hypot((count-1)*2.+1.25, .75)
        kernel = metrics._corner_block_diameter
        offsets = metrics._reference_corner_offsets
        upper = metrics._corner_block_upper
        pair_counts, slab_counts, row_counts = [], [], []

        def measured(lc, lo, rc, ro):
            pair_counts.append(len(lc)*len(rc))
            return kernel(lc, lo, rc, ro)

        def measured_offsets(extent, rotation):
            slab_counts.append(len(extent))
            return offsets(extent, rotation)

        def measured_upper(left, right):
            result = upper(left, right)
            row_counts.append(result.size)
            return result

        with patch.object(metrics, "_corner_block_diameter", measured), \
                patch.object(metrics, "_reference_corner_offsets", measured_offsets), \
                patch.object(metrics, "_corner_block_upper", measured_upper):
            actual = metrics._reference_diameter(ref, 4096)
        self.assertAlmostEqual(actual, expected, delta=expected*2.e-14)
        self.assertEqual(sum(slab_counts), count)
        self.assertLessEqual(max(slab_counts), metrics._CORNER_BUILD_PLATES)
        self.assertLessEqual(max(pair_counts), metrics._CORNER_DENSE_MAX_PAIRS)
        self.assertLessEqual(max(row_counts), metrics._CORNER_BOUND_ROW)
        self.assertLess(sum(pair_counts), (count*4)**2//20)

    def test_reference_diameter_cancellation_and_invalid_pruned_bank(self):
        from rgformer import metrics
        params = geometry(*[board((float(i)*2., .1*i, 0.), (1., 2., .25))
                            for i in range(100)])
        ref = metrics._PlateSet.read(params, reference=True)
        kernel = metrics._corner_block_diameter
        stop = [False]

        def cancel_after_pair(*args):
            value = kernel(*args)
            stop[0] = True
            return value

        with patch.object(metrics, "_corner_block_diameter", cancel_after_pair):
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._reference_diameter(ref, 16, cancelled=lambda: stop[0])
        # A real nonrepresentable diameter must fail, even on the
        # spatially ordered path and when the prediction is already failed.
        params["center"][0, 0] = -1.e308
        params["center"][-1, 0] = 1.e308
        with self.assertRaisesRegex(GeometryEvaluationError, "diameter"):
            evaluate_geometry(geometry(), params, rules(), termination="timeout",
                              chunks=GeometryChunks(corners=16))

    def test_plate_parameter_bank_contract(self):
        from rgformer import metrics
        params = geometry(board(), board((1., 2., 3.)))
        params["center"][0, 2] = 1.+2.**-40
        ref = metrics._PlateSet.read(params, reference=True)
        self.assertIs(ref.center, params["center"])
        self.assertEqual(ref.center[0, 2], 1.+2.**-40)
        self.assertEqual(ref.sizes.shape, (2, 3))
        converted = metrics._PlateSet.read({k: v.astype(np.float32) for k,v in params.items()})
        self.assertTrue(all(getattr(converted, k).dtype == np.float64 for k in params))
        for key, invalid in (("center", np.zeros((2, 4))),
                             ("rotation", np.eye(3)[None]),
                             ("extent", np.zeros((2, 2))),
                             ("thickness", np.full((2, 1), np.nan)),
                             ("center", np.zeros((2, 3), dtype=bool))):
            with self.subTest(key=key, shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises(GeometryEvaluationError):
                    metrics._PlateSet.read({**params, key: invalid})
        self.assertEqual(len(metrics._PlateSet.read(geometry())), 0)
        with self.assertRaises(GeometryEvaluationError):
            metrics._PlateSet.read(geometry(), reference=True)

    def test_invalid_reference_diameter_not_replaced(self):
        # The true separation itself exceeds float64, not merely the
        # resolution of an absolute corner at a large common translation.
        invalid = geometry(board((1e308, 0., 0.)), board((-1e308, 0., 0.)))
        for pred in (geometry(), geometry(board())):
            with self.assertRaisesRegex(GeometryEvaluationError, "diameter"):
                evaluate_geometry(pred, invalid, rules())
        with self.assertRaises(GeometryEvaluationError):
            evaluate_geometry(geometry(board()), geometry(), rules())
        bad = geometry(board())
        bad["extent"][0, 0] = np.nan
        with self.assertRaises(GeometryEvaluationError):
            evaluate_geometry(bad, geometry(board()), rules())
        with self.assertRaises(GeometryEvaluationError):
            evaluate_geometry(geometry(board((1e308, 0, 0))),
                              geometry(board((-1e308, 0, 0))), rules())


class TestVolumeMetrics(unittest.TestCase):

    def test_native_material_membership_inclusive_faces_and_rotated_boxes(self):
        from rgformer import metrics

        # The signed three-axis residual is shared with surface distance,
        # but the solid's half thickness is an actual inclusive face.
        points = np.array([[0., 0., 0.], [2., 1., .25], [-2., -1., -.25],
                           [2.01, 0., 0.], [0., -1.01, 0.], [0., 0., .26]])
        half = np.array([[2., 1., .25]])
        c = np.zeros((1, 3))
        r = np.eye(3)[None]
        residual = metrics._local_box_residual(points, c, r, half)
        np.testing.assert_array_equal((residual <= 0.).all(axis=-1)[:, 0],
                                      [True, True, True, False, False, False])
        frame = rotation(.42, -.21)
        centers = np.array([[.5, -.25, .1], [-.7, .6, .25]])
        frames = np.stack([rotation(.1, .3), rotation(-.2, -.4)])
        rng = np.random.default_rng(941)
        local = rng.uniform(-1., 1., (127, 3))
        sizes = np.array([[.8, .5, .4], [.45, .75, .6]])
        c, r = metrics._local_transform(np.zeros(3), frame, centers, frames)
        actual = metrics._material_block_hits(local, (c, r, sizes), None)
        expected = np.array([any(np.all(np.abs((frame @ x - center) @ R) <= h)
                                 for center, R, h in zip(centers, frames, sizes))
                             for x in local])
        np.testing.assert_array_equal(actual, expected)





    def test_material_dense_workspaces_bound_real_membership_pairs(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(342))
        n = 9
        points = rng.uniform(-.9, .9, (8193, 3))
        centers = np.vstack((np.zeros((1, 3)), rng.uniform(-.5, .5, (n, 3))))
        frames = np.array([rotation(.27+j*.041, -.31+j*.032)
                           for j in range(n+1)])
        half = np.full((n+1, 3), .4)
        half[0] = 1.
        block = metrics._material_block(centers[0], frames[0], half[0],
                                        centers[1:], frames[1:], half[1:])
        self.assertEqual(len(block[2]), n)
        original = metrics._local_box_residual
        expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(expected.any() and (~expected).any())
        calls = []
        def observe(p, c, *args):
            calls.append((p.copy(), len(c)))
            return original(p, c, *args)
        member = metrics._MaterialMembership(centers, frames, half, 0, n, None)
        with patch.object(metrics, "_local_box_residual", new=observe):
            actual = member.uncovered(points, 1, n+1)
        np.testing.assert_array_equal(actual.view(np.uint64),
                                      points[~expected].view(np.uint64))
        self.assertGreater(len(calls), 1)
        self.assertLessEqual(max(len(p)*b for p, b in calls),
                             metrics._MATERIAL_DENSE_MAX_PAIRS)
        self.assertEqual(sum(len(p)*b for p, b in calls), len(points)*n)
        self.assertTrue(all(b == n for _, b in calls))
        np.testing.assert_array_equal(np.concatenate([p for p, _ in calls]), points)

    def test_material_dense_default_mixed_certificate_preserves_exact_membership(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(342))
        n = 128
        points = rng.uniform(-.9, .9, (1024, 3))
        centers = np.vstack((np.zeros((1, 3)), rng.uniform(-.2, .2, (n, 3))))
        frames = np.array([rotation(.1+j*.003, -.2+j*.002)
                           for j in range(n+1)])
        frames[0] = frames[-1] = np.eye(3)
        big = np.finfo(np.float64).max
        centers[-1] = [-big, 0., 0.]
        half = np.full((n+1, 3), .4)
        half[0] = [big*.5, 1., 1.]
        half[-1] = [big*.5, .4, .4]
        original = metrics._local_box_residual
        calls = []
        def observe(p, c, *args):
            calls.append((len(p), len(c)))
            return original(p, c, *args)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            block = metrics._material_block(centers[0], frames[0], half[0],
                                            centers[1:], frames[1:], half[1:])
            self.assertEqual(len(block[2]), n)
            keep, covered, certain = metrics._material_tile_candidates(points, *block)
            self.assertTrue(keep.all())
            self.assertFalse(covered or certain)
            # The outward interval cannot certify the max-finite center,
            # but the actual exact query is finite. Do not replace it with
            # either a false range error or an early membership return.
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            self.assertTrue(expected.any() and (~expected).any())
            member = metrics._MaterialMembership(centers, frames, half, 0, n, None)
            with patch.object(metrics, "_local_box_residual", new=observe):
                actual = member.uncovered(points, 1, n+1)
        np.testing.assert_array_equal(actual.view(np.uint64),
                                      points[~expected].view(np.uint64))
        self.assertEqual(calls, [(512, n), (512, n)])

    def test_material_dense_two_axis_slabs_preserve_late_errors_and_cancel(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(342))
        points = rng.uniform(-.4, .4, (139, 3))
        n = 43
        c = rng.uniform(-.5, .5, (n, 3))
        r = np.repeat(np.eye(3)[None], n, axis=0)
        h = np.full((n, 3), .12)
        c[0] = 0.
        h[0] = .5
        points[0] = [.12, 0., 0.]
        block = c, r, h
        original = metrics._local_box_residual
        expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(expected.all())
        calls = []
        def observe(p, center, *args):
            calls.append((len(p), len(center)))
            return original(p, center, *args)
        budget = 160
        with (patch.object(metrics, "_MATERIAL_DENSE_MAX_PAIRS", budget),
              patch.object(metrics, "_local_box_residual", new=observe)):
            actual = metrics._material_block_hits(points, block, None)
            np.testing.assert_array_equal(actual, expected)
            # Every target and every point is visited despite full coverage.
            self.assertGreater(len(calls), 1)
            self.assertLessEqual(max(p*b for p,b in calls), budget)
            self.assertEqual(sum(p*b for p,b in calls), len(points)*n)
            self.assertTrue(all(p < len(points) and b < n for p, b in calls))
            self.assertGreater(len(set(calls)), 1)
            calls.clear()
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._material_block_hits(points, block, lambda: len(calls) >= 2)
            self.assertEqual(len(calls), 2)

            # Late target overflows only for a point in a later slab.
            # An earlier target covers the entire bank, but cannot hide it.
            points[:, 0] = 0.
            points[-1, 0] = 8.e307
            h[0, 0] = 1.e308
            c[-1, 0] = 1.3e308
            calls.clear()
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                    metrics._material_block_hits(points, block, None)
            self.assertGreater(len(calls), 1)
            self.assertLessEqual(max(p*b for p,b in calls), budget)

    def test_material_dense_slabs_preserve_shared_rotated_integral(self):
        from rgformer import metrics
        a = board((.1, -.2, .05), (2., 1.4, .5), rotation(.25, -.15))
        b = board((.9, .1, .1), (1.3, .9, .4), rotation(-.2, .35))
        c = board((.1, -.2, .05), (.7, .4, .2), a[2])
        d = board((2.4, .1, .3), (.8, 1., .6), rotation(.3, .1))
        pred, ref = [a, a, b, d], [c, b, d, d]
        cfg = rules(volume_iou=True, volume_samples_per_plate=129,
                    surface_grid_size=3, seed=342)
        chunks = GeometryChunks(129, 8, 5)
        baseline = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                     chunks=chunks)
        calls = []
        original = metrics._local_box_residual
        def observe(p, center, relative, half, *args):
            if half.shape[1] == 3:
                calls.append((len(p), len(center)))
            return original(p, center, relative, half, *args)
        # Use the real shared evaluator and identical PCG64 draws. The
        # small budget exercises both point and target slicing repeatedly.
        with (patch.object(metrics, "_MATERIAL_DENSE_MAX_PAIRS", 37),
              patch.object(metrics, "_local_box_residual", new=observe)):
            actual = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                       chunks=chunks)
        self.assertEqual(actual, baseline)
        self.assertAlmostEqual(actual["volume_iou"], scalar_volume(pred, ref, cfg),
                               places=14)
        self.assertGreater(len(calls), 1)
        self.assertLessEqual(max(p*b for p,b in calls), 37)

    def test_material_certified_suffix_streams_late_coverage_and_all_misses(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(340))
        n = 128
        points = np.column_stack((np.resize([-.5, .5], 1025),
                                  np.zeros(1025), rng.uniform(-.05, .05, 1025)))
        points[:, 1] = points[:, 0]
        points = points[rng.permutation(len(points))]
        centers = np.zeros((n+1, 3))
        frames = np.repeat(np.eye(3)[None], n+1, axis=0)
        half = np.tile([.3, 1.2, .25], (n+1, 1))
        half[0] = [1., 1., .1]
        centers[1:5] = [0., -.5, 0.]
        half[1:5] = [.1, .1, .25]
        centers[5:36, 0] = -.5
        centers[36:, 0] = .5
        original = metrics._local_box_residual
        budget = metrics._MATERIAL_SUFFIX_MAX_PAIRS

        def compare(kind):
            block = metrics._material_block(centers[0], frames[0], half[0],
                                            centers[1:], frames[1:], half[1:])
            keep, covered, certain = metrics._material_tile_candidates(points, *block)
            self.assertTrue(keep.all() and certain)
            self.assertFalse(covered)
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            prefix = (original(points, *(a[:4] for a in block))
                      <= 0.).all(axis=-1).any(axis=1)
            self.assertFalse(prefix.any())
            calls = []
            def observe(p, c, *args):
                calls.append((p.copy(), len(c)))
                return original(p, c, *args)
            def query(cancelled=None):
                return metrics._MaterialMembership(
                    centers, frames, half, 0, n, cancelled).uncovered(points, 1, n+1)
            with (patch.object(metrics, "_MATERIAL_SUFFIX_MAX_PAIRS", 1 << 60),
                  patch.object(metrics, "_MATERIAL_DENSE_MAX_PAIRS", 1 << 60),
                  patch.object(metrics, "_local_box_residual", new=observe)):
                previous = query()
            self.assertEqual([(len(p), b) for p, b in calls],
                             [(len(points), 4), (len(points), n-4)])
            prior_pairs = sum(len(p)*b for p, b in calls)
            calls.clear()
            with patch.object(metrics, "_local_box_residual", new=observe):
                current = query()
            np.testing.assert_array_equal(current.view(np.uint64),
                                          points[~expected].view(np.uint64))
            np.testing.assert_array_equal(current.view(np.uint64),
                                          previous.view(np.uint64))
            self.assertGreater(len(calls), 2)
            self.assertTrue(all(len(p)*b <= budget for p, b in calls[1:]))
            self.assertLessEqual(sum(len(p)*b for p, b in calls), prior_pairs)
            # Each stage keeps the exact source-point order.
            rank = {z: i for i, z in enumerate(points[:, 2])}
            for p, _ in calls:
                ids = [rank[z] for z in p[:, 2]]
                self.assertEqual(ids, sorted(ids))
            if kind == "full":
                self.assertEqual(len(current), 0)
                self.assertLess(sum(len(p)*b for p, b in calls), prior_pairs)
                self.assertLess(len(calls[2][0]), len(calls[1][0]))
                calls.clear()
                with patch.object(metrics, "_local_box_residual", new=observe):
                    with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                        query(lambda: len(calls) >= 2)
                self.assertEqual(len(calls), 2)
            elif kind == "partial":
                self.assertTrue(0 < len(current) < len(points))
                self.assertLess(sum(len(p)*b for p, b in calls), prior_pairs)
            else:
                self.assertEqual(len(current), len(points))
                self.assertEqual(sum(len(p)*b for p, b in calls), prior_pairs)
                self.assertTrue(all(len(p) == len(points) for p, _ in calls))
        compare("full")
        points[::5, :2] = .9
        compare("partial")
        # Correlated coordinates make every candidate interval overlap,
        # while the exact narrow phase rejects every actual point.
        centers[5:] = centers[1]
        half[5:] = half[1]
        compare("none")

    def test_material_certified_suffix_bounded_slabs_keep_contact_and_uncertainty(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(340))
        n = 32
        points = rng.uniform(-.02, .02, (1025, 3))
        points[::2, 0] = -.5
        points[1::2, 0] = .5
        points = points[rng.permutation(len(points))]
        c = np.zeros((n, 3))
        c[:4, 0] = .5
        c[4:, 0] = -.25
        r = np.repeat(np.eye(3)[None], n, axis=0)
        h = np.tile([.25, .25, .25], (n, 1))
        c[4:-1, 1] = .25
        block = c, r, h
        original = metrics._local_box_residual
        # A small test-only budget exercises multiple original-order point
        # slabs, including a non-full final slab, without a huge fixture.
        budget = 512
        for shift in (.001, 0.):
            c[-1, 0] = -.25 + shift
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            self.assertEqual(bool(expected[points[:, 0] > 0].all()),
                             shift <= 0.)
            calls = []
            def observe(p, center, *args):
                calls.append((len(p), len(center)))
                return original(p, center, *args)
            with (patch.object(metrics, "_MATERIAL_SUFFIX_MAX_PAIRS", budget),
                  patch.object(metrics, "_local_box_residual", new=observe)):
                actual = metrics._material_block_hits(points, block, None)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(calls[0], (len(points), 4))
            self.assertGreater(len(calls), 3)
            self.assertTrue(all(p*b <= budget for p, b in calls[1:]))

        # Mixed range certificates must still evaluate the full reached
        # bank, not hide a later overflow behind an earlier exact hit.
        points[:, 0] = np.linspace(-8.e307, 8.e307, len(points))
        points[:, 1:] = 0.
        c.fill(0.)
        c[:4, 0] = [4.e307, -4.e307, 4.e307, -4.e307]
        h.fill(1.)
        h[:4, 0] = 4.1e307
        h[4:, 0] = 1.e308
        c[-1] = [1.3e308, 0., 0.]
        keep, covered, certain = metrics._material_tile_candidates(points, *block)
        self.assertTrue(keep.all())
        self.assertFalse(covered or certain)
        calls.clear()
        with (patch.object(metrics, "_MATERIAL_SUFFIX_MAX_PAIRS", budget),
              patch.object(metrics, "_local_box_residual", new=observe),
              np.errstate(over="raise", invalid="raise", under="ignore")):
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                metrics._material_block_hits(points, block, None)
        self.assertEqual(calls, [(len(points), n)])

    def test_material_certified_suffix_preserves_rotated_shared_integral(self):
        from rgformer import metrics
        # Real relative rotations and translations supply nonzero stored
        # low words. Overlapping/duplicate boards and a tail sample retain
        # the first-cover estimator and the complete shared metrics.
        pred = [board(sizes=(2., 2., .4), rotation=rotation(.01, -.02))]
        ref = [board((-.55, 0., 0.), (.8, 2.4, .5),
                     rotation(.01+.0001*j, -.02-.0001*j)) for j in range(16)]
        ref += [board((.5, 0., 0.), (.7, 2.4, .5),
                      rotation(.012+.0001*j, -.023)) for j in range(16)]
        ref += [ref[0]]
        cfg = rules(volume_iou=True, volume_samples_per_plate=1025,
                    surface_grid_size=1, seed=340)
        chunks = GeometryChunks(1024, 128, 32)
        original = metrics._local_box_residual
        def query(budget):
            calls = []
            def observe(p, c, r, h, *tails):
                if h.shape[1] == 3:
                    calls.append((len(p), len(c)))
                return original(p, c, r, h, *tails)
            with (patch.object(metrics, "_MATERIAL_SUFFIX_MAX_PAIRS", budget),
                  patch.object(metrics, "_local_box_residual", new=observe)):
                result = evaluate_geometry(geometry(*pred), geometry(*ref),
                                           cfg, chunks=chunks)
            return result, calls
        previous, before = query(1 << 60)
        actual, after = query(4096)
        self.assertEqual(actual, previous)
        self.assertTrue(0. < actual["volume_iou"] < 1.)
        self.assertNotEqual(after, before)
        self.assertLessEqual(sum(p*b for p,b in after),
                             sum(p*b for p,b in before))

    def test_material_suffix_rescreen_uses_actual_unresolved_points(self):
        from rgformer import metrics
        # Isolate the historical prefix/re-screen pair-count contract.
        self.enterContext(patch.object(metrics, "_MATERIAL_SUFFIX_MAX_PAIRS", 1 << 60))
        self.enterContext(patch.object(metrics, "_MATERIAL_DENSE_MAX_PAIRS", 1 << 60))
        rng = np.random.Generator(np.random.PCG64(339))
        n = 128
        points = rng.uniform(-.95, .95, (1025, 3))
        points[:, 2] *= .1
        points[::2, 0] = rng.uniform(-.95, -.25, len(points[::2]))
        points[1::2, 0] = rng.uniform(.25, .95, len(points[1::2]))
        points = points[rng.permutation(len(points))]
        centers = np.zeros((n+1, 3))
        centers[1:, 0] = -.6
        frames = np.repeat(np.eye(3)[None], n+1, axis=0)
        half = np.tile([.4, 1.2, .15], (n+1, 1))
        half[0] = [1., 1., .1]
        original = metrics._local_box_residual

        def compare(expected_suffix, expected_kind):
            block = metrics._material_block(
                centers[0], frames[0], half[0], centers[1:],
                frames[1:], half[1:])
            keep, covered, certain = metrics._material_tile_candidates(points, *block)
            self.assertTrue(keep.all() and certain)
            self.assertFalse(covered)
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            prefix = (original(points, *(a[:4] for a in block)) <= 0.).all(axis=-1).any(axis=1)
            self.assertTrue(prefix.any() and (~prefix).any())
            calls = []
            def observe(p, c, *args):
                calls.append((p.copy(), c.copy()))
                return original(p, c, *args)
            def query():
                return metrics._MaterialMembership(
                    centers, frames, half, 0, n, None).uncovered(points, 1, n+1)
            with (patch.object(metrics, "_MATERIAL_SUFFIX_SHRINK_DIVISOR", 0),
                  patch.object(metrics, "_local_box_residual", new=observe)):
                before = query()
            self.assertEqual([(len(p), len(c)) for p, c in calls],
                             [(len(points), 4), (int((~prefix).sum()), n-4)])
            calls.clear()
            with patch.object(metrics, "_local_box_residual", new=observe):
                after = query()
            np.testing.assert_array_equal(before.view(np.uint64),
                                          points[~expected].view(np.uint64))
            np.testing.assert_array_equal(after.view(np.uint64), before.view(np.uint64))
            self.assertEqual([(len(p), len(c)) for p, c in calls],
                             [(len(points), 4)] + ([(int((~prefix).sum()), expected_suffix)]
                                                 if expected_suffix else []))
            np.testing.assert_array_equal(calls[0][0], points)
            if expected_suffix:
                np.testing.assert_array_equal(calls[1][0], points[~prefix])
                np.testing.assert_array_equal(calls[1][1], block[0][-expected_suffix:])
            if expected_kind == "empty":
                self.assertEqual(len(after), int((~prefix).sum()))
            elif expected_kind == "covered":
                self.assertEqual(len(after), 0)
            else:
                self.assertTrue(0 < len(after) < int((~prefix).sum()))

        # Every suffix row touches the original point interval, but none
        # touches the actual unresolved points.
        compare(0, "empty")
        # The right half is strictly covered by one suffix row; the
        # original full point interval could not prove that coverage.
        centers[-1, 0] = .6
        compare(0, "covered")
        # Only the final eight rows can intersect the unresolved points;
        # the narrow phase still distinguishes partial hits exactly.
        centers[-8:, 0] = .45
        half[-8:, 0] = .15
        compare(8, "partial")

    def test_material_suffix_rescreen_keeps_inclusive_contact(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(339))
        n = 128
        points = rng.uniform(-.1, .1, (1025, 3))
        points[::2, 0] = -.5
        points[1::2, 0] = .5
        points[1:6:2, 1:] = 0.
        c = np.zeros((n, 3))
        c[:, 0] = .5
        r = np.repeat(np.eye(3)[None], n, axis=0)
        h = np.tile([.25, .2, .2], (n, 1))
        # Vary the last row's actual local center around an inclusive face.
        c[-1, 0] = -.25
        block = c, r, h
        original = metrics._local_box_residual
        for shift in (.001, 0., -.001):
            c[-1, 0] = -.25 + shift
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            self.assertEqual(bool(expected[1]), shift <= 0.)
            calls = []
            def observe(p, center, relative, half):
                calls.append((len(p), len(center), center.copy(), relative.copy()))
                return original(p, center, relative, half)
            with patch.object(metrics, "_local_box_residual", new=observe):
                actual = metrics._material_block_hits(points, block, None)
            np.testing.assert_array_equal(actual, expected)
            # Strict exterior/interior can be decided by the ordinary
            # interval. Exact contact must reach the actual narrow phase.
            self.assertEqual([(p, b) for p, b, _, _ in calls],
                             ([(len(points), 4), (len(points[1::2]), 1)]
                              if shift == 0. else [(len(points), 4)]))
            if shift == 0.:
                np.testing.assert_array_equal(calls[-1][2], c[-1:])
                np.testing.assert_array_equal(calls[-1][3], r[-1:])

        # The original prefix cancellation check remains and the new
        # suffix screen checks again before any suffix narrow phase.
        c[-1, 0] = -.25
        checks, narrow = [], []
        def cancel():
            checks.append(1)
            return len(checks) == 4
        def observe(p, center, *args):
            narrow.append((len(p), len(center)))
            return original(p, center, *args)
        with patch.object(metrics, "_local_box_residual", new=observe):
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._material_block_hits(points, block, cancel)
        self.assertEqual(narrow, [(len(points), 4)])

    def test_material_suffix_rescreen_preserves_spatial_tree_and_integral(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(339))
        n = 512
        points = np.column_stack((np.resize([-.5, .5], 1025),
                                  np.linspace(-32., 32., 1025),
                                  rng.uniform(-.02, .02, 1025)))
        points = points[rng.permutation(len(points))]
        c = np.zeros((n, 3))
        c[:, 0] = .5
        r = np.repeat(np.eye(3)[None], n, axis=0)
        h = np.tile([.25, 5., .1], (n, 1))
        c[-16:, 0] = -.5
        h[-16:, 0] = .2
        h[-16:, 1] = 1.
        block = c, r, h
        original = metrics._local_box_residual
        expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(expected.any() and (~expected).any())
        calls = []
        def observe(p, center, *args):
            calls.append((len(p), len(center)))
            return original(p, center, *args)
        with (patch.object(metrics, "_MATERIAL_SUFFIX_SHRINK_DIVISOR", 0),
              patch.object(metrics, "_local_box_residual", new=observe)):
            previous = metrics._material_block_hits(points, block, None)
        prior_pairs = sum(p*b for p, b in calls)
        calls.clear()
        with patch.object(metrics, "_local_box_residual", new=observe):
            actual = metrics._material_block_hits(points, block, None)
        np.testing.assert_array_equal(previous, expected)
        np.testing.assert_array_equal(actual, expected)
        self.assertLess(sum(p*b for p, b in calls), prior_pairs)
        self.assertLessEqual(max(p for p, b in calls), metrics._MATERIAL_TILE_POINTS)

        # Real mixed frame transforms, duplicates, partial overlap and
        # first-cover integration, including the last single sample.
        pred = [board(sizes=(2., 2., .4), rotation=rotation(.01, -.02))]
        ref = [board((-.6, 0., 0.), (.8, 2.4, .5),
                     rotation(.01+.0001*j, -.02-.0001*j)) for j in range(19)]
        ref += [ref[0], board((.6, 0., 0.), (.6, 2.4, .5),
                              rotation(.012, -.023))]
        cfg = rules(volume_iou=True, volume_samples_per_plate=1025,
                    surface_grid_size=1, seed=339)
        chunks = GeometryChunks(1024, 128, 32)
        with patch.object(metrics, "_MATERIAL_SUFFIX_SHRINK_DIVISOR", 0):
            previous = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                         chunks=chunks)
        actual = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                   chunks=chunks)
        self.assertEqual(actual, previous)
        self.assertTrue(0. < actual["volume_iou"] < 1.)

    def test_material_certified_prefix_resolves_partial_and_complete_hits(self):
        from rgformer import metrics
        # Isolate the historical prefix/re-screen pair-count contract.
        self.enterContext(patch.object(metrics, "_MATERIAL_SUFFIX_MAX_PAIRS", 1 << 60))
        self.enterContext(patch.object(metrics, "_MATERIAL_DENSE_MAX_PAIRS", 1 << 60))
        rng = np.random.Generator(np.random.PCG64(338))
        n = 128
        points = rng.uniform(-1., 1., (1025, 3))
        points[:, 2] *= .1
        points = points[rng.permutation(len(points))]
        centers = np.zeros((n+1, 3))
        centers[1:5, 0] = [-.45, .45, -.45, .45]
        centers[5:, 0] = rng.uniform(-.6, .6, n-4)
        frames = np.repeat(np.eye(3)[None], n+1, axis=0)
        half = np.tile([.8, 1.2, .15], (n+1, 1))
        half[0] = [1., 1., .1]
        original = metrics._local_box_residual

        def compare(expected_shapes):
            block = metrics._material_block(
                centers[0], frames[0], half[0], centers[1:], frames[1:], half[1:])
            self.assertEqual(len(block[2]), n)
            keep, covered, certain = metrics._material_tile_candidates(points, *block)
            self.assertTrue(keep.all() and certain)
            self.assertFalse(covered)
            expected_hit = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            prefix_hit = (original(points, *(a[:4] for a in block)) <= 0.).all(axis=-1).any(axis=1)
            observed = []
            def observe(p, c, *args):
                observed.append((p.copy(), len(c)))
                return original(p, c, *args)
            with patch.object(metrics, "_local_box_residual", new=observe):
                actual = metrics._MaterialMembership(
                    centers, frames, half, 0, n, None).uncovered(points, 1, n+1)
            np.testing.assert_array_equal(actual.view(np.uint64),
                                          points[~expected_hit].view(np.uint64))
            self.assertEqual([(len(p), b) for p, b in observed],
                             expected_shapes(prefix_hit))
            np.testing.assert_array_equal(observed[0][0], points)
            if len(observed) == 2:
                np.testing.assert_array_equal(observed[1][0], points[~prefix_hit])
            return prefix_hit, expected_hit

        # No single box encloses the full interval, but the first four
        # exact candidates jointly cover every actual source sample.
        prefix, final = compare(lambda h: [(len(points), 4)])
        self.assertTrue(prefix.all() and final.all())

        # Duplicate early boxes cover only part of the source. The suffix
        # can cover more points but must see only the unresolved original
        # points, including the odd tail. Keep a genuinely uncovered set.
        centers[1:5, 0] = -.45
        centers[5:, 0] = .4
        half[5:, 0] = .45
        prefix, final = compare(lambda h: [(len(points), 4),
                                           (int((~h).sum()), n-4)])
        self.assertTrue(0 < prefix.sum() < final.sum() < len(points))

        # A prefix may intersect the point bounding box without containing
        # any actual sample (correlated x/y positions). No-hit must not
        # discard or reorder any source point, nor repeat the prefix.
        points[:, 1] = points[:, 0]
        centers[1:5] = [0., .8, 0.]
        half[1:5] = [.1, .1, .15]
        prefix, final = compare(lambda h: [(len(points), 4), (len(points), n-4)])
        self.assertFalse(prefix.any())
        self.assertTrue(final.any())

    def test_material_certified_prefix_keeps_boundaries_ranges_and_cancel(self):
        from rgformer import metrics
        # Isolate the historical prefix/re-screen pair-count contract.
        self.enterContext(patch.object(metrics, "_MATERIAL_SUFFIX_MAX_PAIRS", 1 << 60))
        self.enterContext(patch.object(metrics, "_MATERIAL_DENSE_MAX_PAIRS", 1 << 60))
        rng = np.random.Generator(np.random.PCG64(338))
        n = 32
        points = rng.uniform(-.5, .5, (1025, 3))
        points[:3] = [[.5, 0., 0.], [.5, 0., 0.], [.5, 0., 0.]]
        c = np.zeros((n, 3))
        c[:4, 0] = [.25, -.25, .25, -.25]
        r = np.repeat(np.eye(3)[None], n, axis=0)
        h = np.full((n, 3), .25)
        h[:4, 1:] = .75
        c[[1, 3], 0] += .001
        # The suffix supplies the actual face contact for some
        # points, but must not turn just-outside prefix faces into hits.
        c[4] = [-.25, 0., 0.]
        h[4] = [.25, .75, .75]
        # The suffix stays at the inclusive face.
        block = c, r, h
        original = metrics._local_box_residual
        expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
        prefix = (original(points, *(a[:4] for a in block)) <= 0.).all(axis=-1).any(axis=1)
        self.assertFalse(prefix[0])
        self.assertTrue(expected[0])
        shapes = []
        def observe(p, center, *args):
            shapes.append((len(p), len(center)))
            return original(p, center, *args)
        with patch.object(metrics, "_local_box_residual", new=observe):
            actual = metrics._material_block_hits(points, block, None)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(shapes, [(len(points), 4), (int((~prefix).sum()), n-4)])

        # Cancel at the prefix boundary, even if its exact union already
        # solved all points; no suffix evaluation may begin.
        points[:] = rng.uniform(-.49, .49, points.shape)
        c[[1, 3], 0] = -.25
        checks = 0
        def cancel():
            nonlocal checks
            checks += 1
            return checks == 3
        shapes.clear()
        with patch.object(metrics, "_local_box_residual", new=observe):
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._material_block_hits(points, block, cancel)
        self.assertEqual(shapes, [(len(points), 4)])

        # The first four boxes jointly cover these points, but the last
        # row has a real finite-range failure. A mixed certificate must
        # execute the original dense bank, not the certified-prefix path.
        points[:, 0] = np.linspace(-8.e307, 8.e307, len(points))
        points[:, 1:] = 0.
        c.fill(0.)
        c[:4, 0] = [4.e307, -4.e307, 4.e307, -4.e307]
        h.fill(1.)
        h[:4, 0] = 4.1e307
        h[4:, 0] = 1.e308
        c[-1] = [1.3e308, 0., 0.]
        keep, covered, certain = metrics._material_tile_candidates(points, *block)
        self.assertTrue(keep.all())
        self.assertFalse(covered or certain)
        self.assertTrue((original(points, *(a[:4] for a in block)) <= 0.).all(axis=-1).any(axis=1).all())
        shapes.clear()
        with (patch.object(metrics, "_local_box_residual", new=observe),
              np.errstate(over="raise", invalid="raise", under="ignore")):
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                metrics._material_block_hits(points, block, None)
        self.assertEqual(shapes, [(len(points), n)])


    def test_material_certified_prefix_inherits_tree_leaf_banks(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(338))
        n = 128
        points = np.column_stack((rng.uniform(-.45,.45,1024),
                                  np.linspace(-32.,32.,1024),
                                  rng.uniform(-.02,.02,1024)))
        points = points[rng.permutation(len(points))]
        c = np.zeros((n,3))
        c[:,0] = np.resize([-.2,.2], n)
        r = np.repeat(np.eye(3)[None],n,axis=0)
        h = np.tile([.3,3.,.1],(n,1))
        block = c,r,h
        original = metrics._local_box_residual
        expected = (original(points,*block) <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(expected.any() and (~expected).any())
        calls = []
        def observe(p,center,*args):
            calls.append((len(p),len(center)))
            return original(p,center,*args)
        with (patch.object(metrics,"_MATERIAL_PREFIX_MIN_PAIRS",10**12),
              patch.object(metrics,"_local_box_residual",new=observe)):
            dense_leaf = metrics._material_block_hits(points,block,None)
        previous = list(calls)
        calls.clear()
        with patch.object(metrics,"_local_box_residual",new=observe):
            actual = metrics._material_block_hits(points,block,None)
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(dense_leaf,expected)
        self.assertTrue(any(b == 4 for p,b in calls))
        self.assertLess(sum(p*b for p,b in calls),sum(p*b for p,b in previous))
        self.assertLessEqual(max(p for p,b in calls),metrics._MATERIAL_TILE_POINTS)

    def test_material_certified_prefix_preserves_rotated_ordered_integral(self):
        from rgformer import metrics
        # Mixed rotations produce real high/low coefficient words.
        # Duplicates and overlapping boxes exercise first-cover order,
        # PCG64 draws, independent reference membership and final tails.
        pred = [board(sizes=(2., 2., .4), rotation=rotation(.37, -.64))]
        ref = [board(((-1 if j%2 else 1)*.4, 0., 0.), (1.7, 2.2, .5),
                     rotation(.37+.004*j, -.64-.003*j)) for j in range(20)]
        ref += [ref[0], ref[1]]
        cfg = rules(volume_iou=True, volume_samples_per_plate=1025,
                    surface_grid_size=1, seed=338)
        chunks = GeometryChunks(1024, 128, 32)
        with patch.object(metrics, "_MATERIAL_PREFIX_MIN_PAIRS", 10**12):
            expected = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                         chunks=chunks)
        actual = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                   chunks=chunks)
        self.assertEqual(actual, expected)
        self.assertTrue(0. < actual["volume_iou"] < 1.)

    def test_material_complete_tile_coverage_skips_dense_and_tree_pairs(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(337))
        n = 128
        points = rng.uniform(-.45, .45, (1025, 3))
        source_rotation = rotation(.37, -.64)
        centers = rng.uniform(-.15, .15, (n, 3))
        frames = np.array([rotation(.11+.007*j, -.22-.003*j)
                           for j in range(n)])
        c, r = metrics._local_transform(
            np.zeros(3), source_rotation, centers, frames)
        h = np.full((n, 3), 1.)
        h[17] = 2.
        original = metrics._local_box_residual
        for use_tree in (False, True):
            if use_tree:
                h[:] = .015
                h[17] = 2.
            block = c, r, h
            keep, covered, _ = metrics._material_tile_candidates(points, *block)
            self.assertTrue(keep[17] and covered)
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            self.assertTrue(expected.all())
            with (patch.object(metrics, "_local_box_residual", wraps=original) as narrow,
                  patch.object(metrics.np, "argsort", wraps=np.argsort) as sort):
                actual = metrics._material_block_hits(points, block, None)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(narrow.call_count, 0)
            self.assertEqual(sort.call_count, 0)

        # The entire root has no single covering box. Spatial subtrees
        # may still be resolved independently. Scramble source point order
        # and retain a non-full final group.
        left = rng.uniform(-.12, .12, (512, 3)) + [-2., 0., 0.]
        right = rng.uniform(-.2, .2, (513, 3)) + [2., 0., 0.]
        points = np.concatenate((left, right))[rng.permutation(1025)]
        c = np.repeat([[0., 4., 0.]], n, axis=0)
        c[0] = [2., 0., 0.]
        c[1] = [-2., 0., 0.]
        r = np.repeat(np.eye(3)[None], n, axis=0)
        h = np.full((n, 3), .02)
        h[0] = .25
        h[1] = .1
        block = c, r, h
        _, covered, _ = metrics._material_tile_candidates(points, *block)
        self.assertFalse(covered)
        expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(expected[points[:, 0] < 0.].all())
        self.assertTrue((~expected).any())
        observed = []
        def observe(local, *args):
            observed.append(local.copy())
            return original(local, *args)
        with patch.object(metrics, "_local_box_residual", new=observe):
            actual = metrics._material_block_hits(points, block, None)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(observed)
        self.assertTrue(all((p[:, 0] > 0.).all() for p in observed))

    def test_material_complete_coverage_keeps_boundary_uncertainty_and_cancel(self):
        from rgformer import metrics
        n = 32
        c = np.repeat([[0., 4., 0.]], n, axis=0)
        c[0] = 0.
        r = np.repeat(np.eye(3)[None], n, axis=0)
        h = np.ones((n, 3))
        block = c, r, h
        points = np.zeros((1024, 3))
        points[:, 0] = 1.
        points[-1, 0] = .5
        original = metrics._local_box_residual
        # A face contact is inclusive but is not a strict-interior certificate.
        for shift in (.001, 0.):
            c[0, 0] = shift
            keep, covered, _ = metrics._material_tile_candidates(points, *block)
            self.assertTrue(keep[0])
            self.assertFalse(covered)
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            self.assertEqual(bool(expected[0]), shift == 0.)
            with patch.object(metrics, "_local_box_residual", wraps=original) as narrow:
                actual = metrics._material_block_hits(points, block, None)
            np.testing.assert_array_equal(actual, expected)
            self.assertGreater(narrow.call_count, 0)
        # A certain covering target plus a range-uncertain target must
        # still execute the old narrow phase and preserve its failure.
        points[:, 0] = np.linspace(0., 8.e307, len(points))
        h[0] = [1.e308, 1., 1.]
        c[-1] = [1.3e308, 4., 0.]
        h[-1, 0] = 1.e308
        keep, covered, _ = metrics._material_tile_candidates(points, *block)
        self.assertTrue(keep[0] and keep[-1])
        self.assertFalse(covered)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                metrics._material_block_hits(points, block, None)

        # Cancellation observed at the completed certificate must precede
        # both dense and spatial-tree successful fast returns.
        points[:, 0] = 0.
        c[-1] = [0., 4., 0.]
        h[:] = 1.
        for tree in (False, True):
            if tree:
                points[:, 0] = np.linspace(-.4, .4, len(points))
                h[1:] = .01
            checks = 0
            def cancel():
                nonlocal checks
                checks += 1
                return checks == 2
            _, covered, _ = metrics._material_tile_candidates(points, *block)
            self.assertTrue(covered)
            with patch.object(metrics, "_local_box_residual", wraps=original) as narrow:
                with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                    metrics._material_block_hits(points, block, cancel)
            self.assertEqual(narrow.call_count, 0)

    def test_material_complete_coverage_preserves_ordered_shared_integral(self):
        from rgformer import metrics
        # Nested and duplicate boards, with a partially overlapping board,
        # exercise first-cover RNG, coverage of later source boards, and
        # independent reference union membership.
        pred = [board(sizes=(2., 2., .4)),
                board((.75, 0., 0.), (2., 2., .4))]
        ref = [board(sizes=(3., 3., .6))]
        ref += [board((.02*j, -.02*j, 0.), (1.8, 1.8, .3),
                      rotation(.01*j, -.003*j)) for j in range(16)]
        ref += [ref[2]]
        cfg = rules(volume_iou=True, volume_samples_per_plate=1025,
                    surface_grid_size=1, seed=337)
        chunks = GeometryChunks(1024, 128, 32)
        with patch.object(metrics, "_MATERIAL_TILE_MIN_PAIRS", 10**12):
            expected = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                         chunks=chunks)
        actual = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                   chunks=chunks)
        self.assertEqual(actual, expected)
        self.assertTrue(0. < actual["volume_iou"] < 1.)
        cfg["volume_samples_per_plate"] = 67
        for p, r in ((pred, ref), (ref[::-1], pred[::-1])):
            expected = scalar_volume(p, r, cfg)
            with (patch.object(metrics, "_MATERIAL_TILE_POINTS", 8),
                  patch.object(metrics, "_MATERIAL_TILE_MIN_PAIRS", 1)):
                actual = evaluate_geometry(geometry(*p), geometry(*r), cfg,
                                           chunks=GeometryChunks(67, 128, 32))
            self.assertAlmostEqual(actual["volume_iou"], expected, places=14)

    def test_material_dense_query_interval_prunes_same_size_targets(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(329))
        n = 128
        centers = np.zeros((n+1, 3))
        centers[1:] = np.resize(
            [[2., 0., 0.], [-2., 0., 0.], [0., 2., 0.], [0., -2., 0.]], (n, 3))
        centers[1:4] = [[1.4, 0., 0.], [-1.4, 0., 0.], [0., 1.5, 0.]]
        frames = np.repeat(np.eye(3)[None], n+1, axis=0)
        half = np.broadcast_to([1., 1., .1], (n+1, 3)).copy()
        points = (rng.random((1024, 3))-.5)*(2*half[0])
        block = metrics._material_block(centers[0], frames[0], half[0],
                                        centers[1:], frames[1:], half[1:])
        self.assertEqual(len(block[2]), n)
        original = metrics._local_box_residual
        expected = points[~(original(points, *block) <= 0.).all(axis=-1).any(axis=1)]
        self.assertTrue(0 < len(expected) < len(points))
        shapes = []
        def observe(p, c, *args):
            shapes.append((len(p), len(c)))
            return original(p, c, *args)
        with patch.object(metrics, "_local_box_residual", new=observe):
            actual = metrics._MaterialMembership(
                centers, frames, half, 0, n, None).uncovered(points, 1, n+1)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        self.assertEqual(shapes, [(len(points), 3)])

        # The entire physical source overlaps/touches these side boxes,
        # yet every actual sample can be outside. The empty mask needs no
        # narrow phase; an exactly touching point restores the candidates.
        sides = tuple(a[3:] for a in block)
        shapes.clear()
        with patch.object(metrics, "_local_box_residual", new=observe):
            hit = metrics._material_block_hits(points, sides, None)
            self.assertFalse(hit.any())
            self.assertEqual(shapes, [])
            contact = points.copy()
            contact[0] = [1., 0., 0.]
            hit = metrics._material_block_hits(contact, sides, None)
        np.testing.assert_array_equal(hit,
            (original(contact, *sides) <= 0.).all(axis=-1).any(axis=1))
        self.assertTrue(hit[0])
        self.assertGreater(sum(p*b for p,b in shapes), 0)

    def test_material_dense_query_interval_preserves_rotation_and_range_errors(self):
        from rgformer import metrics
        rng = np.random.default_rng(329)
        n = 64
        points = rng.uniform(-.4, .4, (1024, 3))
        frame = rotation(.37, -.64)
        centers = np.vstack((rng.uniform(-.2, .2, (8, 3)),
                             rng.uniform(4., 5., (n-8, 3))))
        rotations = np.array([rotation(.37+.01*j, -.64+.002*j)
                              for j in range(n)])
        c, r = metrics._local_transform(
            np.zeros(3), frame, centers, rotations)
        h = np.full((n, 3), .25)
        original = metrics._local_box_residual
        expected = (original(points, c, r, h) <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(expected.any())
        self.assertTrue((~expected).any())
        shapes = []
        def observe(p, c, *args):
            shapes.append((len(p), len(c)))
            return original(p, c, *args)
        with patch.object(metrics, "_local_box_residual", new=observe):
            hit = metrics._material_block_hits(points, (c,r,h), None)
        np.testing.assert_array_equal(hit, expected)
        self.assertEqual(shapes, [(len(points), 8)])

        # A certified rejection in one row must not hide an uncertain
        # row in another, even if an overlapping target covers all points.
        # Keep the original overflow from the exact projection/addition.
        c = np.zeros((n,3))
        c[1:] = [0., 4., 0.]
        c[-1] = [1.3e308, 4., 0.]
        r = np.repeat(np.eye(3)[None], n, axis=0)
        h = np.full((n,3), 2.)
        h[:,0] = 1.e308
        points = np.column_stack((np.linspace(0., 8.e307, 1024),
                                  np.zeros(1024), np.zeros(1024)))
        block = c,r,h
        keep, _, _ = metrics._material_tile_candidates(points, *block)
        self.assertTrue(keep[0] and keep[-1])
        self.assertFalse(keep[1:-1].any())
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                metrics._material_block_hits(points, block, None)

        # Cancellation at the new screen is propagated before the
        # all-rejected fast return.
        c[:] = [0., 4., 0.]
        checks = 0
        def cancelled():
            nonlocal checks
            checks += 1
            return checks == 2
        shapes.clear()
        with patch.object(metrics, "_local_box_residual", new=observe):
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._material_block_hits(points, block, cancelled)
        self.assertEqual(shapes, [])

    def test_material_dense_query_interval_keeps_shared_first_cover_integral(self):
        from rgformer import metrics
        src = board(sizes=(2., 2., .2))
        # Duplicate and overlapping side boards make the first-cover
        # reduction order meaningful. Full chunks and the final tail
        # must still consume the same original RNG positions.
        ref = [board((1.4,0.,0.),(2.,2.,.2)),
               board((-1.4,0.,0.),(2.,2.,.2))]
        ref += [board((2. if j%2 else -2.,0.,0.),(2.,2.,.2)) for j in range(16)]
        cfg = rules(volume_iou=True, volume_samples_per_plate=1025,
                    surface_grid_size=1, seed=329)
        for chunk in (GeometryChunks(1024,128,32), GeometryChunks(137,128,32)):
            # Disable only the material interval work, not the main
            # surface scorer, RNG, or original whole-source candidates.
            with patch.object(metrics, "_MATERIAL_TILE_MIN_PAIRS", 10**12):
                expected = evaluate_geometry(geometry(src), geometry(*ref), cfg,
                                             chunks=chunk)
            with patch.object(metrics, "_material_tile_candidates",
                              wraps=metrics._material_tile_candidates) as screened:
                actual = evaluate_geometry(geometry(src), geometry(*ref), cfg,
                                           chunks=chunk)
            self.assertEqual(actual, expected)
            self.assertTrue(0. < actual["volume_iou"] < 1.)
            if chunk.points == 1024:
                self.assertGreater(screened.call_count, 0)

    def test_material_point_tiles_reduce_pairs_without_changing_membership(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(324))
        n = 128
        centers = np.vstack((np.zeros((1, 3)), rng.uniform(-4., 4., (n, 3))))
        frames = np.broadcast_to(np.eye(3), (n + 1, 3, 3)).copy()
        for j in range(2, n + 1, 7):
            frames[j] = rotation(.31, -.2)
        # Include an exactly representable face contact and repeated box.
        centers[1] = [1., 1., 1.]
        centers[2], frames[2] = centers[1], frames[1]
        half = np.vstack(([5., 5., 5.], np.full((n, 3), .25)))
        points = rng.uniform(-5., 5., (1024, 3))
        points[:4] = [[1.25, 1., 1.], [1., 1., 1.],
                      [1., 1., 1.], [-4.9, -4.9, -4.9]]
        points = points[rng.permutation(len(points))]
        member = metrics._MaterialMembership(centers, frames, half, 0, n, None)
        block = metrics._material_block(centers[0], frames[0], half[0],
                                        centers[1:], frames[1:], half[1:])
        residual = metrics._local_box_residual(points, *block)
        hit = (residual <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(hit.any())
        self.assertTrue((~hit).any())
        original = metrics._local_box_residual
        shapes = []

        def observe(local, center, *args):
            shapes.append((len(local), len(center)))
            return original(local, center, *args)

        with patch.object(metrics, "_local_box_residual", new=observe):
            actual = member.uncovered(points, 1, len(centers))
        np.testing.assert_array_equal(actual, points[~hit])
        self.assertGreater(len(shapes), 1)
        self.assertLessEqual(max(p for p, _ in shapes), metrics._MATERIAL_TILE_POINTS)
        self.assertLess(sum(p*b for p, b in shapes), len(points)*len(block[2]) // 3)
        # A broad overlapping target now certifies complete coverage
        # without running a dense query or constructing spatial tiles.
        broad = (block[0], block[1], np.full_like(block[2], 20.))
        shapes.clear()
        with patch.object(metrics, "_local_box_residual", new=observe):
            got = metrics._material_block_hits(points, broad, None)
        np.testing.assert_array_equal(got, np.ones(len(points), dtype=bool))
        self.assertEqual(shapes, [])

    def test_material_point_tiles_keep_contact_and_uncertain_ranges(self):
        from rgformer import metrics
        # Ordinary points just inside, on, and outside the target face.
        tiny = .001
        points = np.array([[1., 0., 0.], [1., tiny, -tiny], [1., 0., 0.]])
        center = np.zeros((5, 3))
        relative = np.repeat(np.eye(3)[None], 5, axis=0)
        half = np.ones((5, 3))
        center[:4, 0] = [-tiny, tiny, 0., tiny]
        center[4, 1] = 4.
        keep, _, _ = metrics._material_tile_candidates(points, center, relative, half)
        self.assertTrue(keep[[0, 2]].all())
        self.assertFalse(keep[4])
        residual = metrics._local_box_residual(points, center, relative, half)
        membership = (residual <= 0.).all(axis=-1)
        np.testing.assert_array_equal(membership, np.broadcast_to(
            [True, False, True, False, False], membership.shape))
        self.assertFalse(membership[:, ~keep].any())

        # A real reached source/target block has an uncertain local
        # coordinate range. Although y separates these points, the
        # baseline narrow phase raises on the x projection plus center.
        n = 32
        centers = np.zeros((n + 1, 3))
        centers[1] = [-1.3e308, 1., 0.]
        frames = np.repeat(np.eye(3)[None], n + 1, axis=0)
        half = np.full((n + 1, 3), .1)
        half[0] = [8.e307, 5., 5.]
        half[1, 0] = 8.e307
        local = np.column_stack((np.linspace(-8.e307, 8.e307, 1024),
                                 np.full(1024, -1.), np.zeros(1024)))
        member = metrics._MaterialMembership(centers, frames, half, 0, n, None)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            block = metrics._material_block(centers[0], frames[0], half[0],
                                            centers[1:], frames[1:], half[1:])
            self.assertEqual(len(block[2]), n)
            keep, _, _ = metrics._material_tile_candidates(local[-64:], *block)
            self.assertTrue(keep[0])
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                metrics._local_box_residual(local, *block)
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                member.uncovered(local, 1, len(centers))

        # A cancellation is observed inside the newly introduced tile
        # work, rather than only at the next target block.
        checks = 0
        def cancel():
            nonlocal checks
            checks += 1
            return checks == 4
        rng = np.random.Generator(np.random.PCG64(12))
        centers[1:] = rng.uniform(-3., 3., (n, 3))
        half[:] = .1
        half[0] = 5.
        member = metrics._MaterialMembership(centers, frames, half, 0, n, cancel)
        with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
            member.uncovered(rng.uniform(-5., 5., (1024, 3)), 1, len(centers))
        self.assertEqual(checks, 4)

    def test_material_candidate_tree_inherits_compact_target_banks(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(330))
        n = 128
        centers = np.vstack((np.zeros((1, 3)), rng.uniform(-3.8, 3.8, (n, 3))))
        frames = np.repeat(np.eye(3)[None], n+1, axis=0)
        for j in range(2, n+1, 7):
            frames[j] = rotation(.31, -.2)
        centers[1] = [1., 1., 1.]
        centers[2], frames[2] = centers[1], frames[1]
        half = np.vstack(([5., 5., 5.], np.full((n, 3), .25)))
        points = rng.uniform(-5., 5., (1024, 3))
        points[:4] = [[1.25, 1., 1.], [1., 1., 1.],
                      [1., 1., 1.], [-4.9, -4.9, -4.9]]
        points = points[rng.permutation(len(points))]
        block = metrics._material_block(centers[0], frames[0], half[0],
                                        centers[1:], frames[1:], half[1:])
        original = metrics._local_box_residual
        expected = points[~(original(points, *block) <= 0.).all(axis=-1).any(axis=1)]
        self.assertTrue(0 < len(expected) < len(points))
        screened, exact = [], []
        original_screen = metrics._material_tile_candidates

        def observe_screen(p, c, *args):
            screened.append((len(p), len(c)))
            return original_screen(p, c, *args)

        def observe_exact(p, c, *args):
            exact.append((len(p), len(c)))
            return original(p, c, *args)

        def run():
            screened.clear()
            exact.clear()
            with (patch.object(metrics, "_material_tile_candidates", new=observe_screen),
                  patch.object(metrics, "_local_box_residual", new=observe_exact)):
                actual = metrics._MaterialMembership(
                    centers, frames, half, 0, n, None).uncovered(points, 1, n+1)
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
            return list(screened), list(exact)

        # Isolate the pre-tree leaf-only algorithm. The direct dense
        # reference above also verifies the compensated exact membership.
        with patch.object(metrics, "_MATERIAL_TREE_MIN_LEAVES", 10**9):
            old_screen, old_exact = run()
        new_screen, new_exact = run()
        self.assertEqual(old_screen, [(64, n)] * 16)
        self.assertEqual(new_screen[0], (len(points), n))
        self.assertTrue(any(p == 64 and b < n for p, b in new_screen))
        self.assertLess(sum(b for p, b in new_screen),
                        sum(b for p, b in old_screen) * .8)
        self.assertLessEqual(sum(p*b for p, b in new_exact),
                             sum(p*b for p, b in old_exact))
        self.assertLessEqual(max(p for p, _ in new_exact), 64)

    def test_material_candidate_tree_empty_contact_and_uncertain_subtrees(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(331))
        n = 128
        points = rng.uniform(-3., 3., (1025, 3))
        centers = np.zeros((n+1, 3))
        centers[1:] = [4.5, 0., 0.]
        frames = np.repeat(np.eye(3)[None], n+1, axis=0)
        half = np.vstack(([5., 5., 5.], np.full((n, 3), .25)))
        block = metrics._material_block(centers[0], frames[0], half[0],
                                        centers[1:], frames[1:], half[1:])
        self.assertEqual(len(block[2]), n)
        # The whole actual point subtree is certified empty before any
        # median sort or narrow-phase pair calculation.
        with (patch.object(metrics.np, "argsort", wraps=np.argsort) as sort,
              patch.object(metrics, "_material_tile_candidates",
                           wraps=metrics._material_tile_candidates) as screen,
              patch.object(metrics, "_local_box_residual",
                           wraps=metrics._local_box_residual) as narrow):
            actual = metrics._material_block_hits(points, block, None)
        self.assertFalse(actual.any())
        self.assertEqual(screen.call_count, 1)
        self.assertEqual(sort.call_count, 0)
        self.assertEqual(narrow.call_count, 0)

        # Make the odd-length point tree contain inclusive face contact,
        # a just-outside target, and a real inside point.
        # Parent compaction must keep the transform aligned with each row.
        c, r, h = (a.copy() for a in block)
        c[0:3] = [-1., 0., 0.]
        h[0:3] = .25
        c[:3, 0] += [.001, .002, 0.]
        points[:3] = [[1.25, 0., 0.], [1., 0., 0.], [1.25, 0., 0.]]
        mixed = (c, r, h)
        expected = (metrics._local_box_residual(points, *mixed) <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(expected[:3].all())
        self.assertTrue((~expected).any())
        np.testing.assert_array_equal(metrics._material_block_hits(points, mixed, None),
                                      expected)
        # Remove the inside/contact target: the two exterior targets must
        # not be lost when their original indices are compacted.
        c[2] = [-4.5, 0., 0.]
        expected = (metrics._local_box_residual(points, *mixed) <= 0.).all(axis=-1).any(axis=1)
        self.assertFalse(expected[0])
        self.assertTrue(expected[1])
        np.testing.assert_array_equal(metrics._material_block_hits(points, mixed, None),
                                      expected)

        # A row that cannot be certified at an ancestor must survive in
        # the child containing its real overflow. Other targets may hit
        # all points, but that cannot suppress the reached range error.
        c[:] = [0., 4., 0.]
        c[0] = 0.
        c[-1] = [1.3e308, 4., 0.]
        h[:] = .25
        h[0] = [1.e308, 1., 1.]
        h[-1, 0] = 1.e308
        wide = np.column_stack((np.linspace(-8.e307, 8.e307, 1025),
                                np.zeros(1025), np.zeros(1025)))
        keep, _, _ = metrics._material_tile_candidates(wide, *mixed)
        self.assertTrue(keep[0] and keep[-1])
        self.assertFalse(keep[1:-1].any())
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                metrics._material_block_hits(wide, mixed, None)

        # Cancellation during an empty parent screen is propagated rather
        # than returning a successful all-false result.
        checks = 0
        def cancelled():
            nonlocal checks
            checks += 1
            return checks == 2
        with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
            metrics._material_block_hits(points, block, cancelled)

    def test_material_point_tiles_integral_keeps_first_cover_and_rng(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(324))
        large = board((0., 0., 0.), (8., 6., 3.), rotation(.1, -.2))
        small = [board(tuple(rng.uniform([-3., -2., -1.], [3., 2., 1.])),
                       (.6, .5, .4), rotation(.03*j, -.04*j)) for j in range(20)]
        pred = [large, small[0]]
        ref = small + [small[0], small[3]]
        cfg = rules(volume_iou=True, volume_samples_per_plate=1025,
                    surface_grid_size=1, seed=324)
        chunks = GeometryChunks(1024, 128, 32)
        with patch.object(metrics, "_MATERIAL_TILE_MIN_PAIRS", 10**12):
            baseline = evaluate_geometry(geometry(*pred), geometry(*ref), cfg, chunks=chunks)
        with patch.object(metrics, "_material_tile_candidates",
                          wraps=metrics._material_tile_candidates) as tiled:
            actual = evaluate_geometry(geometry(*pred), geometry(*ref), cfg, chunks=chunks)
        self.assertGreater(tiled.call_count, 0)
        self.assertEqual(actual, baseline)
        self.assertGreater(actual["volume_iou"], 0.)
        self.assertLess(actual["volume_iou"], 1.)

        # Independent scalar integration uses the same PCG64 samples,
        # including duplicates and reverse list order. Force smaller
        # work tiles to exercise non-full tails and varying point chunks.
        cfg["volume_samples_per_plate"] = 67
        for p, r in ((pred, ref), (ref[::-1], pred[::-1])):
            expected = scalar_volume(p, r, cfg)
            for chunk in (GeometryChunks(67, 128, 32), GeometryChunks(19, 128, 32)):
                with (patch.object(metrics, "_MATERIAL_TILE_POINTS", 8),
                      patch.object(metrics, "_MATERIAL_TILE_MIN_PAIRS", 1)):
                    actual = evaluate_geometry(geometry(*p), geometry(*r), cfg, chunks=chunk)
                self.assertAlmostEqual(actual["volume_iou"], expected, places=14)












    def test_material_split_bank_reuses_frames_and_exact_size_parts(self):
        from rgformer import metrics
        tiny = np.nextafter(0., 1.)
        huge = np.finfo(np.float64).max
        pred = metrics._PlateSet.read(geometry(
            board((1., 2., 3.), (tiny, 2., huge), rotation(.2, -.3)),
            board((4., 5., 6.), (1., 3., .1), rotation(-.3, .7)),
            board((7., 8., 9.), (2., 1., .2))))
        ref = metrics._PlateSet.read(geometry(
            board((10., 11., 12.), (huge, tiny, .5), rotation(.6, .1)),
            board((13., 14., 15.), (3., 2., .3))), reference=True)
        sizes = np.concatenate((pred.sizes, ref.sizes))
        centers = np.concatenate((pred.center, ref.center))
        frames = np.concatenate((pred.rotation, ref.rotation))
        original = metrics._measure_parts
        seen = []

        def observe(values):
            seen.append(values.copy())
            return original(values)

        with np.errstate(over="raise", invalid="raise", under="ignore"):
            expected_half = sizes * .5
            expected_parts = original(sizes)
            with patch.object(metrics, "_measure_parts", side_effect=observe):
                half, parts = metrics._material_size_bank(pred, ref, 2, None)
        self.assertEqual([len(block) for block in seen], [2, 1, 2])
        np.testing.assert_array_equal(np.concatenate(seen), sizes)
        np.testing.assert_array_equal(half, expected_half)
        for actual, expected in zip(parts, expected_parts):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(half[0, 0], 0.)
        self.assertGreater(parts[0][0], 0.)

        for i in (0, 2, 3, 4):
            member = metrics._MaterialMembership(
                pred.center, pred.rotation, half, i, 3, None,
                reference=(ref.center, ref.rotation))
            np.testing.assert_array_equal(member._source_center, centers[i])
            np.testing.assert_array_equal(member._source_rotation, frames[i])
            for first, end in ((0, 2), (3, 5), (1, 4)):
                c, r = member._target_geometry(first, end)
                np.testing.assert_array_equal(c, centers[first:end])
                np.testing.assert_array_equal(r, frames[first:end])
                if end <= len(pred):
                    self.assertTrue(np.shares_memory(c, pred.center))
                    self.assertTrue(np.shares_memory(r, pred.rotation))
                elif first >= len(pred):
                    self.assertTrue(np.shares_memory(c, ref.center))
                    self.assertTrue(np.shares_memory(r, ref.rotation))
                else:
                    # Only the actual cross-boundary block owns copies.
                    self.assertFalse(np.shares_memory(c, pred.center))
                    self.assertFalse(np.shares_memory(c, ref.center))
                    self.assertEqual(len(c), end - first)

    def test_material_split_bank_preserves_first_cover_samples_and_integral(self):
        from rgformer import metrics
        a = board((.1, -.2, .05), (2., 1.4, .5), rotation(.25, -.15))
        b = board((.9, .1, .1), (1.3, .9, .4), rotation(-.2, .35))
        c = board((.1, -.2, .05), (.7, .4, .2), a[2])
        d = board((2.4, .1, .3), (.8, 1., .6), rotation(.3, .1))
        e = board((.3, -.15, .12), (1.1, .6, .2), rotation(-.5, .4))
        cfg = rules(volume_iou=True, volume_samples_per_plate=67,
                    surface_grid_size=3, seed=345)
        samples, seed = cfg["volume_samples_per_plate"], cfg["seed"]
        real = metrics._MaterialMembership
        trace = []
        split_modes = []

        class ObservedMembership(real):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                split_modes.append(self._reference is not None)

            def uncovered(self, local, start, stop):
                result = super().uncovered(local, start, stop)
                trace.append((self.source, start, stop,
                              local.copy(), result.copy()))
                return result

        def reject_full_sizes(_):
            raise AssertionError("full source size bank should not be read")

        # EC-344 joined-bank estimator, with the same unchanged single-bank
        # membership kernel. Observe its actual sample order and every query.
        def joined(pred, ref, chunks):
            center = np.concatenate((pred.center, ref.center))
            frames = np.concatenate((pred.rotation, ref.rotation))
            sizes = np.concatenate((pred.sizes, ref.sizes))
            half = sizes * .5
            measures = metrics._measure_parts(sizes)
            rng = np.random.Generator(np.random.PCG64(
                derive_seed(seed, "eval_integral")))
            union, intersection = [], []
            for i in range(len(center)):
                m = ObservedMembership(
                    center, frames, half, i, chunks.plates, None,
                    reuse=samples > chunks.points)
                u = v = 0
                for start in range(0, samples, chunks.points):
                    n = min(chunks.points, samples-start)
                    local = (rng.random((n, 3), dtype=np.float64)-.5)*sizes[i]
                    unique = m.uncovered(local, 0, i)
                    u += len(unique)
                    if i < len(pred) and len(unique):
                        v += len(unique)-len(m.uncovered(unique, len(pred), len(center)))
                union.append(u/samples)
                intersection.append(v/samples)
            return metrics._measure_ratio(metrics._measure_sum(measures, intersection),
                                          metrics._measure_sum(measures, union))

        for p, r in (([a, a, b], [c, b, d, e, d]),
                     ([d, c], [a, b, a, e])):
            for strided in (False, True):
                pred_doc, ref_doc = geometry(*p), geometry(*r)
                if strided:
                    # Mixed original layout is a supported public mapping.
                    # Its frame bank takes the old concatenation fallback.
                    for key in ("center", "rotation", "extent"):
                        ref_doc[key] = np.asfortranarray(ref_doc[key])
                pred = metrics._PlateSet.read(pred_doc)
                ref = metrics._PlateSet.read(ref_doc, reference=True)
                for chunks in (GeometryChunks(), GeometryChunks(13, 4, 3),
                               GeometryChunks(67, 2, 3)):
                    with self.subTest(strided=strided, chunks=chunks):
                        trace.clear()
                        split_modes.clear()
                        expected = joined(pred, ref, chunks)
                        original_trace = trace[:]
                        trace.clear()
                        split_modes.clear()
                        with (patch.object(metrics, "_MaterialMembership",
                                           new=ObservedMembership),
                              patch.object(metrics._PlateSet, "sizes",
                                           new=property(reject_full_sizes))):
                            actual = metrics._volume_integral(
                                pred, ref, samples=samples, seed=seed,
                                chunks=chunks)
                        self.assertEqual(actual, expected)
                        self.assertEqual(split_modes, [not strided]*(len(p)+len(r)))
                        self.assertEqual(len(trace), len(original_trace))
                        for old, new in zip(original_trace, trace):
                            self.assertEqual(old[:3], new[:3])
                            np.testing.assert_array_equal(old[3], new[3])
                            np.testing.assert_array_equal(old[4], new[4])
                        scored = evaluate_geometry(pred_doc, ref_doc, cfg, chunks=chunks)
                        self.assertEqual(scored["volume_iou"], expected)
                        self.assertAlmostEqual(actual, scalar_volume(p, r, cfg), places=14)

    def test_material_split_bank_keeps_cross_boundary_range_errors_and_cancel(self):
        from rgformer import metrics
        big = np.finfo(np.float64).max * .75
        pred = metrics._PlateSet.read(geometry(
            board((big, 0., 0.)), board((big, 0., 0.))))
        ref = metrics._PlateSet.read(geometry(
            board((-big, 0., 0.)), board((big, 0., 0.))))
        points = np.zeros((7, 3), dtype=np.float64)
        half, _ = metrics._material_size_bank(pred, ref, 2, None)
        centers = np.concatenate((pred.center, ref.center))
        frames = np.concatenate((pred.rotation, ref.rotation))
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for split_bank in (False, True):
                for plate_chunk in (1, 2):
                    member = metrics._MaterialMembership(
                        pred.center if split_bank else centers,
                        pred.rotation if split_bank else frames,
                        half, 3, plate_chunk, None,
                        reference=(ref.center, ref.rotation) if split_bank else None)
                    if plate_chunk == 1:
                        # First block covers all points, so the overflowing
                        # later block is not reached in either implementation.
                        self.assertEqual(len(member.uncovered(points, 1, 3)), 0)
                        self.assertNotIn((2, 3), member.blocks)
                    else:
                        # A single cross-boundary original range must not be
                        # split into separately short-circuiting queries.
                        with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                            member.uncovered(points, 1, 3)
                        self.assertNotIn((1, 3), member.blocks)
                        self.assertNotIn((1, 3), member._empty_ranges)
                    member.cancelled = lambda: True
                    with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                        member.uncovered(points, 1, 3)
        checks = 0

        def cancel_preparation():
            nonlocal checks
            checks += 1
            return checks == 3

        with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
            metrics._volume_integral(pred, ref, samples=7, seed=345,
                                     chunks=GeometryChunks(3, 1, 2),
                                     cancelled=cancel_preparation)
        self.assertEqual(checks, 3)

    def test_cooperative_cancel_inside_volume_integral(self):
        # Score identical real boxes; stop during the actual material loop.
        # Counting is tied to the real local-coordinate function, not to
        # simulated metrics or wall time.
        from rgformer import metrics
        cfg = rules(volume_iou=True, surface_grid_size=2, volume_samples_per_plate=17)
        pred = geometry(board(), board(center=(.5, 0., 0.)))
        ref = geometry(board())
        baseline = evaluate_geometry(pred, ref, cfg, chunks=SMALL)
        self.assertEqual(baseline, evaluate_geometry(
            pred, ref, cfg, chunks=SMALL, cancelled=lambda: False))
        in_volume = False
        calls = 0
        original = metrics._volume_integral
        def integral(*args, **kwargs):
            nonlocal in_volume
            in_volume = True
            return original(*args, **kwargs)
        def cancelled():
            nonlocal calls
            if in_volume:
                calls += 1
                return calls >= 3
            return False
        with patch("rgformer.metrics._volume_integral", side_effect=integral):
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                evaluate_geometry(pred, ref, cfg, chunks=SMALL, cancelled=cancelled)
        self.assertEqual(calls, 3)


    def test_ordered_joint_union_matches_literal_pcg64(self):
        pred = [board((.15, 0., .04), (2., .8, .5), rotation(.1, .2)),
                board((.5, .15, .1), (1., 1., .4), rotation(-.2, .15))]
        ref = [board((0, 0, 0), (1.8, 1., .4), rotation(.3, -.1)),
               board((.6, .2, .1), (1., .6, .5))]
        cfg = rules(volume_iou=True, volume_samples_per_plate=137,
                    surface_grid_size=3, seed=731)
        state = np.random.get_state()
        for p, r in ((pred, ref), (pred[::-1], ref[::-1]), (ref, pred)):
            expected = scalar_volume(p, r, cfg)
            for chunks in (GeometryChunks(), SMALL, GeometryChunks(17, 3, 5)):
                actual = evaluate_geometry(geometry(*p), geometry(*r), cfg, chunks=chunks)
                self.assertAlmostEqual(actual["volume_iou"], expected, places=14)
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])

    def test_first_cover_skips_resolved_points_without_changing_integral(self):
        from rgformer import metrics
        # A duplicated prediction, an entirely contained reference, partial
        # overlap and a reference-only region exercise both estimator cases.
        a = board((.1, -.2, .05), (2., 1.4, .5), rotation(.25, -.15))
        b = board((.9, .1, .1), (1.3, .9, .4), rotation(-.2, .35))
        c = board((.1, -.2, .05), (.7, .4, .2), a[2])
        d = board((2.4, .1, .3), (.8, 1., .6), rotation(.3, .1))
        pred = [a, a, b]
        ref = [c, b, d, d]
        cfg = rules(volume_iou=True, volume_samples_per_plate=193,
                    surface_grid_size=3, seed=183)
        for p, r in ((pred, ref), (pred[::-1], ref[::-1]), (ref, pred)):
            expected = scalar_volume(p, r, cfg)
            self.assertGreater(expected, 0.)
            self.assertLess(expected, 1.)
            for chunks in (GeometryChunks(), GeometryChunks(19, 2, 5),
                           GeometryChunks(37, 1, 7)):
                with self.subTest(chunks=chunks, prediction_first=p[0][0]):
                    actual = evaluate_geometry(geometry(*p), geometry(*r), cfg,
                                               chunks=chunks)
                    self.assertAlmostEqual(actual["volume_iou"], expected, places=14)

        # Observe the real membership transforms of a fully repeated solid.
        # One first prediction queries reference, later duplicates are
        # eliminated by the first earlier box. No source consumes extra RNG.
        repeated = metrics._PlateSet.read(geometry(a, a, a))
        sizes_seen = []
        apply_transform = metrics._local_box_residual
        def observe(local, center_local, relative, half, *args, **kwargs):
            sizes_seen.append((len(local), len(center_local)))
            return apply_transform(local, center_local, relative, half, *args, **kwargs)
        with patch("rgformer.metrics._local_box_residual", side_effect=observe):
            iou = metrics._volume_integral(
                repeated, repeated, samples=23, seed=183,
                chunks=GeometryChunks(7, 1, 2))
        self.assertEqual(iou, 1.)
        self.assertEqual(sum(p * b for p, b in sizes_seen), 6 * 23)

    def test_material_candidate_bounds_preserve_exact_inclusive_membership(self):
        from rgformer import metrics
        # Directly compare screened membership against the complete original
        # transform, including source corners and boundary-adjacent points.
        # Do not infer membership from approximate geometric overlap.
        rng = np.random.Generator(np.random.PCG64(523))
        for scale, translation in ((1., 0.), (2.**-450, 0.), (2.**450, 0.),
                                   (2.**-20, 2.**20)):
            c = np.array([translation, -translation, translation])
            source_rotation = rotation(.31, -.27)
            source_half = scale * np.array([1., .5, 2.**-15])
            points = np.concatenate((
                (rng.random((513, 3)) * 2. - 1.) * source_half,
                np.array([[i, j, k] for i in (-1., 1.)
                          for j in (-1., 1.) for k in (-1., 1.)]) * source_half,
                np.zeros((1, 3))))
            # Exact shared frame, a D4 signed permutation, distinct frame,
            # near-touching boxes, coincident/contained and far targets.
            permuted = source_rotation[:, [1, 0, 2]].copy()
            permuted[:, 2] *= -1.
            shifts = [
                [0., 0., 0.], [0., 0., 0.], [.75, .1, 0.],
                [2., 0., 0.], [np.nextafter(2., np.inf), 0., 0.],
                [np.nextafter(2., 0.), 0., 0.], [10., 0., 0.],
                [0., -17., 9.]]
            centers = np.vstack((c, c + np.asarray(shifts) * scale))
            rotations = np.stack((source_rotation, source_rotation, permuted,
                                  rotation(-.7, .2), np.eye(3), np.eye(3),
                                  np.eye(3), rotation(.9, -.3), np.eye(3)))
            half = np.vstack((source_half, source_half * .4,
                              source_half[[1, 0, 2]],
                              np.tile(scale * np.array([1., .6, .2]), (6, 1))))
            # Check each target separately: a false rejection must not be
            # hidden by another target already covering that point.
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                q = metrics._local_coordinates(c, points, source_rotation,
                                               centers[1:], rotations[1:])
                hit = (np.abs(q) <= half[None, 1:, :]).all(axis=-1)
                for j in range(1, len(centers)):
                    with self.subTest(scale=scale, translation=translation, target=j):
                        member = metrics._MaterialMembership(
                            centers, rotations, half, 0, 3, None)
                        remaining = member.uncovered(points, j, j+1)
                        np.testing.assert_array_equal(remaining, points[~hit[:, j-1]])
                member = metrics._MaterialMembership(centers, rotations, half, 0, 3, None)
                np.testing.assert_array_equal(
                    member.uncovered(points, 1, len(centers)),
                    points[~hit.any(axis=1)])

        # Axis-aligned exact contact at a single source corner must survive.
        # The next representable displacement is tested against the literal
        # narrow phase (not assumed to be separated after float rounding).
        points = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 0., 0.]])
        centers = np.array([[0., 0., 0.], [2., 0., 0.],
                            [np.nextafter(2., np.inf), 0., 0.]])
        rotations = np.repeat(np.eye(3)[None], 3, axis=0)
        half = np.ones((3, 3))
        member = metrics._MaterialMembership(centers, rotations, half, 0, 2, None)
        np.testing.assert_array_equal(member.uncovered(points, 1, 2), points[1:])
        q = metrics._local_coordinates(centers[0], points, rotations[0],
                                       centers[2:], rotations[2:])
        np.testing.assert_array_equal(member.uncovered(points, 2, 3),
                                      points[~(np.abs(q) <= 1.).all(axis=-1).any(axis=1)])

    def test_material_cache_bounds_physical_blocks_and_reuses_empty_ranges(self):
        from rgformer import metrics
        # Many targets overlap the source box but not these sample points.
        # Two fully disjoint original slices and a non-full tail exercise
        # the default production cache, without reducing its budget.
        n = 9003  # Three-array banks occupy fewer bytes than the old five-array banks.
        centers = np.tile([.75, .75, .75], (n + 1, 1))
        centers[0] = centers[-1] = 0.
        centers[1:129] = 4.
        centers[257:385] = -4.
        rotations = np.repeat(np.eye(3)[None], n + 1, axis=0)
        half = np.full((n + 1, 3), .05)
        half[0] = 1.
        points = np.array([[0., 0., 0.], [-.6, 0., 0.], [0., -.4, 0.]])
        member = metrics._MaterialMembership(
            centers, rotations, half, 0, 128, None)
        observations = []
        prepare = metrics._material_block

        def observe(source_center, source_rotation, source_half,
                    center, rotation, sizes):
            first = (center.ctypes.data - centers.ctypes.data) // centers.strides[0]
            block = prepare(source_center, source_rotation, source_half,
                            center, rotation, sizes)
            observations.append(((first, first + len(center)), weakref.ref(block[0])))
            return block

        with patch("rgformer.metrics._material_block", new=observe):
            np.testing.assert_array_equal(
                member.uncovered(points, 1, len(centers)), points[1:])
            all_ranges = {key for key, _ in observations}
            self.assertEqual(set(member._empty_ranges), {(1, 129), (257, 385)})
            self.assertIn((((n - 1)//128)*128 + 1, n + 1), all_ranges)
            self.assertEqual(len(observations), (n + 127) // 128)
            self.assertGreater(len(member.blocks), 0)
            self.assertLess(len(member.blocks), len(all_ranges) - 2)
            self.assertEqual(member._cached_bytes, sum(
                a.nbytes for block in member.blocks.values() for a in block))
            self.assertLessEqual(member._cached_bytes, metrics._MATERIAL_CACHE_BYTES)
            self.assertLessEqual(len(member.blocks), metrics._MATERIAL_CACHE_BLOCKS)
            for key, ref in observations:
                self.assertEqual(ref() is not None, key in member.blocks)
            retained = set(member.blocks)
            observations.clear()
            # Real second point block: only unadmitted nonempty ranges
            # are transformed again, not the retained/empty ranges.
            np.testing.assert_array_equal(
                member.uncovered(points[::-1], 1, len(centers)), points[:0:-1])
            self.assertEqual({key for key, _ in observations},
                             all_ranges - retained - set(member._empty_ranges))
            self.assertEqual(set(member.blocks), retained)
            self.assertTrue(all(ref() is None for _, ref in observations))

    def test_material_empty_range_memo_is_bounded_lru(self):
        from rgformer import metrics
        centers = np.array([[0., 0., 0.], [4., 0., 0.], [5., 0., 0.],
                            [6., 0., 0.], [7., 0., 0.]])
        rotations = np.repeat(np.eye(3)[None], len(centers), axis=0)
        half = np.full((len(centers), 3), .05)
        half[0] = 1.
        points = np.array([[0., 0., 0.]])
        member = metrics._MaterialMembership(
            centers, rotations, half, 0, 1, None)
        calls = []
        prepare = metrics._material_block

        def observe(*args):
            calls.append(args[3].copy())
            return prepare(*args)

        with (patch.object(metrics, "_MATERIAL_EMPTY_CACHE_RANGES", 2),
              patch("rgformer.metrics._material_block", new=observe)):
            for first in (1, 2, 3):
                np.testing.assert_array_equal(
                    member.uncovered(points, first, first + 1), points)
            self.assertEqual(list(member._empty_ranges), [(2, 3), (3, 4)])
            self.assertLessEqual(len(member._empty_ranges), 2)
            # Touch the oldest retained range; the middle entry becomes LRU.
            np.testing.assert_array_equal(member.uncovered(points, 2, 3), points)
            self.assertEqual(list(member._empty_ranges), [(3, 4), (2, 3)])
            before = len(calls)
            # The evicted exact range is safely recomputed, then retained again.
            np.testing.assert_array_equal(member.uncovered(points, 1, 2), points)
            self.assertEqual(len(calls), before + 1)
            self.assertEqual(list(member._empty_ranges), [(2, 3), (1, 2)])

    def test_material_cache_exact_range_keys_and_lazy_errors(self):
        from rgformer import metrics
        centers = np.array([[0., 0., 0.], [4., 0., 0.], [0., 0., 0.],
                            [.75, .75, .75], [-4., 0., 0.]])
        rotations = np.repeat(np.eye(3)[None], len(centers), axis=0)
        half = np.full((len(centers), 3), .05)
        half[0] = 1.
        points = np.array([[0., 0., 0.], [-.6, 0., 0.]])
        with patch.object(metrics, "_MATERIAL_CACHE_BLOCKS", 1):
            member = metrics._MaterialMembership(
                centers, rotations, half, 0, 2, None)
            np.testing.assert_array_equal(member.uncovered(points, 1, 2), points)
            self.assertEqual(set(member._empty_ranges), {(1, 2)})
            # Same first index but different end: the actual covering
            # second target must not be skipped by the empty-range marker.
            np.testing.assert_array_equal(member.uncovered(points, 1, 3), points[1:])
            self.assertEqual(set(member.blocks), {(1, 3)})
            np.testing.assert_array_equal(member.uncovered(points, 3, 5), points)
            self.assertEqual(set(member.blocks), {(1, 3)})
            self.assertNotIn((3, 5), member._empty_ranges)
            # Cancellation must still be polled on cached empty ranges.
            member.cancelled = lambda: True
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                member.uncovered(points, 1, 2)

        # A numerically invalid later target is not reached when the first
        # target already covers every sample. A direct visit still fails.
        big = np.finfo(np.float64).max * .75
        centers = np.array([[big, 0., 0.], [big, 0., 0.], [-big, 0., 0.]])
        member = metrics._MaterialMembership(
            centers, rotations[:3], np.ones((3, 3)), 0, 1, None)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            self.assertEqual(len(member.uncovered(points, 1, 3)), 0)
            self.assertNotIn((2, 3), member._empty_ranges)
            self.assertNotIn((2, 3), member.blocks)
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                member.uncovered(points, 2, 3)
        self.assertNotIn((2, 3), member._empty_ranges)
        self.assertNotIn((2, 3), member.blocks)

    def test_material_cache_integral_preserves_order_rng_and_source_lifetime(self):
        from rgformer import metrics
        a = board((.1, -.2, .05), (2., 1.4, .5), rotation(.25, -.15))
        b = board((.9, .1, .1), (1.3, .9, .4), rotation(-.2, .35))
        c = board((.1, -.2, .05), (.7, .4, .2), a[2])
        d = board((2.4, .1, .3), (.8, 1., .6), rotation(.3, .1))
        pred, ref = [a, a, b, d], [c, b, d, d]
        cfg = rules(volume_iou=True, volume_samples_per_plate=59,
                    surface_grid_size=3, seed=183)
        member_refs = []
        modes = []
        real = metrics._MaterialMembership
        test = self

        class ObservedMembership(real):
            def __init__(self, *args, **kwargs):
                if member_refs:
                    test.assertIsNone(member_refs[-1]())
                super().__init__(*args, **kwargs)
                member_refs.append(weakref.ref(self))
                modes.append(self._reuse)

            def uncovered(self, *args, **kwargs):
                result = super().uncovered(*args, **kwargs)
                if not self._reuse:
                    test.assertFalse(self.blocks)
                    test.assertFalse(self._empty_ranges)
                    test.assertEqual(self._cached_bytes, 0)
                else:
                    test.assertLessEqual(len(self.blocks), 1)
                    test.assertLessEqual(self._cached_bytes, 216)
                return result

        # One-point-block path needs no retained cache. On the multi-block
        # path force frequent real re-preparation with one candidate row's
        # budget, while preserving both first-cover ranges and RNG draws.
        for p, r in ((pred, ref), (ref[::-1], pred[::-1])):
            expected = scalar_volume(p, r, cfg)
            self.assertGreater(expected, 0.)
            self.assertLess(expected, 1.)
            for chunks in (GeometryChunks(59, 1, 5), GeometryChunks(7, 1, 5)):
                baseline = evaluate_geometry(geometry(*p), geometry(*r), cfg,
                                             chunks=chunks)
                with (patch.object(metrics, "_MATERIAL_CACHE_BYTES", 216),
                      patch.object(metrics, "_MATERIAL_CACHE_BLOCKS", 1),
                      patch.object(metrics, "_MaterialMembership", new=ObservedMembership)):
                    actual = evaluate_geometry(geometry(*p), geometry(*r), cfg,
                                               chunks=chunks)
                self.assertEqual(actual, baseline)
                self.assertAlmostEqual(actual["volume_iou"], expected, places=14)
                self.assertTrue(all(ref() is None for ref in member_refs))
                self.assertEqual(modes[-(len(p)+len(r)):],
                                 [chunks.points < 59] * (len(p)+len(r)))

    def test_separated_material_groups_skip_point_plate_pairs(self):
        from rgformer import metrics
        # Each prediction matches a different, spatially separated solid.
        # Reversing the reference order exercises first-cover ordering
        # without changing the exact union/intersection in this case.
        boards = [board((5. * i, .1 * i, -.2 * i), (1.5, .9, .3),
                        rotation(.1 * i, -.17)) for i in range(12)]
        pred = metrics._PlateSet.read(geometry(*boards))
        ref = metrics._PlateSet.read(geometry(*boards[::-1]))
        pairs, setups = [], []
        apply_transform = metrics._local_box_residual
        local_transform = metrics._local_transform
        def observe(local, center_local, relative, half, *args, **kwargs):
            pairs.append(len(local) * len(center_local))
            return apply_transform(local, center_local, relative, half, *args, **kwargs)
        def setup(source_center, source_rotation, center, rotation, **kwargs):
            setups.append(len(center))
            return local_transform(source_center, source_rotation, center, rotation, **kwargs)
        with (patch("rgformer.metrics._local_box_residual", side_effect=observe),
              patch("rgformer.metrics._local_transform", side_effect=setup)):
            actual = metrics._volume_integral(
                pred, ref, samples=97, seed=183, chunks=GeometryChunks(11, 4, 7))
        self.assertEqual(actual, 1.)
        # Only the corresponding reference and earlier prediction can
        # contain samples. Both exact membership checks are still executed.
        self.assertEqual(sum(pairs), 2 * len(boards) * 97)
        # Reuse coefficients over nine point chunks rather than performing
        # the same target frame preparation nine times.
        self.assertLessEqual(sum(setups), 2 * len(boards) * (2 * len(boards)-1))

    def test_sub_ulp_thickness_is_not_erased_in_material_membership(self):
        # Ordinary midplane extents, but both half-thicknesses are smaller
        # than a world-coordinate rounding interval at z=1. The thin board
        # must not be treated as covering every point of the thicker one.
        h = 2.**-55
        p = [board(sizes=(2., 1., h))]
        r = [board(sizes=(2., 1., 2*h))]
        cfg = rules(surface_grid_size=3, volume_iou=True,
                    volume_samples_per_plate=257, seed=731)
        expected = scalar_volume(p, r, cfg)
        self.assertTrue(.4 < expected < .6)
        for chunks in (SMALL, GeometryChunks()):
            actual = evaluate_geometry(
                geometry(board((0., 0., 1.), p[0][1])),
                geometry(board((0., 0., 1.), r[0][1])), cfg, chunks=chunks)
            self.assertEqual(actual["F"], 1.)
            self.assertAlmostEqual(actual["volume_iou"], expected, places=14)

    def test_same_midplane_different_thickness_and_disjoint(self):
        p = geometry(board(sizes=(2., 2., .25)))
        r = geometry(board(sizes=(2., 2., .5)))
        cfg = rules(volume_iou=True, volume_samples_per_plate=20000,
                    surface_grid_size=2)
        got = evaluate_geometry(p, r, cfg)
        self.assertEqual(got["F"], 1.)
        # The finite ordered-volume estimate, not an analytic box IoU.
        self.assertAlmostEqual(got["volume_iou"], .5, delta=.015)
        self.assertEqual(evaluate_geometry(
            geometry(board((0, 0, 1))), r, cfg)["volume_iou"], 0.)
        with patch("rgformer.metrics._volume_integral", side_effect=AssertionError):
            self.assertNotIn("volume_iou", evaluate_geometry(p, r, rules(volume_iou=False)))




class TestIndependentGeometryCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = self.root / "rules.yaml"
        # Intentionally unusable unrelated configuration: JSON mode ignores
        # training structure and database path, reads only evaluation rules.
        self.cfg.write_text("data: {database: absent.sqlite3}\nmodel: ignored\n"
                            "evaluation: {volume_iou: true, volume_samples_per_plate: 17}\n",
                            encoding="utf-8")
        self.pred = GEOM / "predictions" / "identical.json"
        self.out = self.root / "out"

    def argv(self, pred=None, ref=REF):
        return ["--config", str(self.cfg), "--prediction", str(pred or self.pred),
                "--reference", str(ref), "--output", str(self.out)]

    def load(self):
        return json.loads((self.out/"metrics.json").read_text(encoding="utf-8"))

    def test_real_json_cli_and_no_overwrite(self):
        self.assertEqual(evaluate.main(self.argv()), 0)
        result = self.load()
        self.assertEqual(result["termination"], "eos")
        self.assertEqual(result["F"], 1.)
        self.assertEqual(result["volume_iou"], 1.)
        self.assertEqual(result["prediction_plate_count"], 1)
        self.assertEqual(result["eval_integral_seed"], derive_seed(42, "eval_integral"))
        self.assertEqual(result["evaluation_rules"]["volume_samples_per_plate"], 17)
        previous = (self.out/"metrics.json").read_bytes()
        with redirect_stderr(io.StringIO()):
            self.assertEqual(evaluate.main(self.argv()), 1)
        self.assertEqual(previous, (self.out/"metrics.json").read_bytes())

    def test_json_evaluation_uses_compact_documents_and_original_metadata(self):
        from rgformer import metrics
        from rgformer.export import write_plate_ply
        full_pred = read_geometry_json(self.pred, reference=False)
        full_ref = read_geometry_json(REF)
        expected = evaluate_geometry(full_pred.parameters, full_ref.parameters,
                                     load_json_evaluation_config(self.cfg),
                                     termination=full_pred.document["termination"])
        expected_ply = self.root / "expected.ply"
        write_plate_ply(expected_ply, full_ref.parameters)
        seen = []
        prediction_reader = metrics._read_evaluation_prediction

        def read_prediction(path):
            params, document, count = prediction_reader(path)
            self.assertNotIn("patches", document)
            self.assertEqual(count, len(full_pred.parameters["center"]))
            for key in full_pred.parameters:
                np.testing.assert_array_equal(params[key].view(np.uint64),
                                              full_pred.parameters[key].view(np.uint64))
            seen.append((path, False))
            return params, document, count

        def reader(path, **kwargs):
            result = read_geometry_json(path, **kwargs)
            self.assertNotIn("patches", result.document)
            seen.append((path, kwargs["reference"]))
            return result

        with (patch.object(metrics, "_read_evaluation_prediction", side_effect=read_prediction),
              patch.object(metrics, "read_geometry_json", side_effect=reader)):
            run_json_evaluation(config=self.cfg, prediction=self.pred, reference=REF,
                                output=self.out, export_reference=True)
        self.assertEqual(seen, [(self.pred, False), (REF, True)])
        result = self.load()
        self.assertEqual(result["generation"], full_pred.document.get("generation"))
        self.assertEqual(result["termination"], full_pred.document["termination"])
        self.assertEqual(result["prediction_plate_count"], len(full_pred.parameters["center"]))
        self.assertEqual(result["reference_plate_count"], len(full_ref.parameters["center"]))
        for key, value in expected.items():
            self.assertEqual(result[key], value)
        self.assertEqual((self.out/"reference.ply").read_bytes(), expected_ply.read_bytes())

    def test_failed_prediction_discards_only_validated_geometry_bank(self):
        from rgformer import data, metrics
        from rgformer.export import write_plate_ply

        doc = json.loads(self.pred.read_text(encoding="utf-8"))
        original_patch = doc.pop("patches")[0]
        doc.pop("termination")
        # More than two production blocks, distinctive signed zero and
        # FP64 values outside FP32, and a final row that is not block-aligned.
        count = 2 * data._GEOMETRY_JSON_PATCH_BLOCK + 3
        plates = [dict(original_patch, patch_id=i, step=i + 1,
                       center=[i / 137, -0.0, 1e100]) for i in range(count)]
        prediction = self.root / "partial.json"
        ref = read_geometry_json(REF)
        cfg = load_json_evaluation_config(self.cfg)
        real_allocate = data._geometry_arrays
        real_store = data._store_geometry_patch
        real_assemble = data._assemble_geometry_patch_bank
        expected_ply = self.root / "expected_ref.ply"
        write_plate_ply(expected_ply, ref.parameters)

        for termination, early in (("timeout", True), ("cancelled", False),
                                   ("runtime_error", True), ("custom_failure", False)):
            with self.subTest(termination=termination, early=early):
                if early:
                    contents = dict(doc, termination=termination, patches=plates)
                else:
                    contents = dict(doc, patches=plates, termination=termination)
                contents["tail"] = {"valid": [1, 2]}
                prediction.write_text(json.dumps(contents), encoding="utf-8")
                full = read_geometry_json(prediction, reference=False, retain_patches=False)
                expected = evaluate_geometry(full.parameters, ref.parameters, cfg,
                                             termination=termination)
                allocations = []
                stored = []

                def allocate(n, **kwargs):
                    arrays = real_allocate(n, **kwargs)
                    allocations.append((n, tuple(weakref.ref(v) for v in arrays.values())))
                    return arrays

                def store(params, row, item, i, reference, ids):
                    real_store(params, row, item, i, reference, ids)
                    stored.append(i)

                def no_assemble(*args, **kwargs):
                    self.fail("a failed prediction must not assemble a parameter bank")

                with (patch.object(data, "_geometry_arrays", new=allocate),
                      patch.object(data, "_store_geometry_patch", new=store),
                      patch.object(data, "_assemble_geometry_patch_bank", new=no_assemble)):
                    params, metadata, actual_count = data._read_evaluation_prediction(prediction)
                self.assertIsNone(params)
                self.assertEqual(actual_count, count)
                self.assertEqual(metadata, full.document)
                self.assertEqual(stored, list(range(count)))
                self.assertEqual([n for n, _ in allocations],
                                 [1] if early else [data._GEOMETRY_JSON_PATCH_BLOCK] * 3)
                self.assertTrue(all(r() is None for _, refs in allocations for r in refs))

                # The actual CLI evaluation must keep the true board count
                # and reference-derived diagnostics, not score fake geometry.
                self.out = self.root / (termination + "_out")
                real_read = metrics._PlateSet.read

                def only_reference(parameters, *, reference=False):
                    self.assertTrue(reference)
                    return real_read(parameters, reference=reference)

                with patch.object(metrics._PlateSet, "read", side_effect=only_reference):
                    run_json_evaluation(config=self.cfg, prediction=prediction, reference=REF,
                                        output=self.out, export_reference=True)
                result = self.load()
                self.assertEqual(result["prediction_plate_count"], count)
                self.assertEqual(result["termination"], termination)
                for key, value in expected.items():
                    self.assertEqual(result[key], value)
                self.assertEqual((self.out / "reference.ply").read_bytes(),
                                 expected_ply.read_bytes())

        # No bypass of the public mapping API or the EOS/plain geometry bank.
        with self.assertRaises(GeometryEvaluationError):
            evaluate_geometry(None, ref.parameters, cfg, termination="timeout")
        for termination in ("eos", None):
            contents = dict(doc, patches=plates[:3])
            if termination is not None:
                contents["termination"] = termination
            else:
                contents.pop("generation")
            prediction.write_text(json.dumps(contents), encoding="utf-8")
            params, metadata, actual_count = data._read_evaluation_prediction(prediction)
            full = read_geometry_json(prediction, reference=False, retain_patches=False)
            self.assertEqual(actual_count, 3)
            self.assertEqual(metadata, full.document)
            for key in params:
                np.testing.assert_array_equal(params[key].view(np.uint64),
                                              full.parameters[key].view(np.uint64))
        prediction.write_text(json.dumps(dict(doc, termination="timeout", patches=[])),
                              encoding="utf-8")
        params, _, actual_count = data._read_evaluation_prediction(prediction)
        self.assertIsNone(params)
        self.assertEqual(actual_count, 0)

    def test_failed_prediction_still_validates_all_records_and_reference(self):
        from rgformer import data
        doc = json.loads(self.pred.read_text(encoding="utf-8"))
        item = doc.pop("patches")[0]
        doc["termination"] = "timeout"
        first = dict(item, patch_id=7)
        second = dict(item, patch_id=8)
        bad = self.root / "bad_partial.json"
        valid = json.dumps(dict(doc, patches=[first, second]))
        malformed = [
            json.dumps(dict(doc, patches=[first, dict(second, patch_id=7)])),
            json.dumps(dict(doc, patches=[first, dict(second, thickness=0)])),
            json.dumps(dict(doc, patches=[first, dict(second, step=True)])),
            json.dumps(dict(doc, patches=[first, dict(second, center=[True, 0, 0])])),
            json.dumps(dict(doc, patches=[first, dict(second, rotation=[[1, 0, 0]])])),
            json.dumps(dict(doc, patches=[first, dict(second, center=[float("inf"), 0, 0])])),
            valid.replace('"patch_id": 8', '"patch_id": 8, "patch_id": 9'),
            valid[:-1] + ', "termination": "eos"}',
            valid[:-1] + ', "tail": [1,]}',
            valid + " trailing",
            json.dumps(dict(doc, schema_version=2, patches=[first, second])),
            json.dumps(dict(doc, termination="", patches=[first, second])),
        ]
        for text in malformed:
            with self.subTest(text=text[-110:]):
                bad.write_text(text, encoding="utf-8")
                with self.assertRaises(data.DataError):
                    data._read_evaluation_prediction(bad)
                with self.assertRaises(data.DataError):
                    run_json_evaluation(config=self.cfg, prediction=bad, reference=REF,
                                        output=self.out)
                self.assertFalse((self.out / "metrics.json").exists())

        # The old non-EOS scorer still checked reference diameter and
        # tolerance. Preserve the same numerical-error diagnostics.
        bad.write_text(valid, encoding="utf-8")
        bad_ref = self.root / "bad_ref.json"
        ref_item = {key: value for key, value in item.items() if key != "step"}
        bad_ref.write_text(json.dumps(dict(GEOMETRY_METADATA, patches=[
            dict(ref_item, center=[-1e308, 0, 0], patch_id=1),
            dict(ref_item, center=[1e308, 0, 0], patch_id=2),
        ])), encoding="utf-8")
        with self.assertRaises(GeometryEvaluationError):
            run_json_evaluation(config=self.cfg, prediction=bad, reference=bad_ref,
                                output=self.out)
        result = self.load()
        self.assertEqual(result["prediction_plate_count"], 2)
        self.assertEqual(result["termination"], "timeout")
        self.assertEqual(result["geometry_status"], "numerical_error")
        self.assertIsNone(result["reference_diameter"])
        self.assertIn("diameter", result["error_message"])

    def test_competing_json_evaluations_preserve_reference_provenance(self):
        from rgformer import metrics
        other = ROOT / "examples/database/references/sample_002.json"
        actual_write = metrics.write_plate_ply
        # Establish the independent expected PLY, not just its filename.
        expected = self.root / "expected"
        run_json_evaluation(config=self.cfg, prediction=self.pred, reference=REF,
                            output=expected, export_reference=True)
        self.out.mkdir()
        unrelated = self.out / "notes.txt"
        unrelated.write_bytes(b"keep")

        def write_with_competitor(path, params, **kwargs):
            # A has completed its real scoring but not published its reference.
            # B previously succeeded here, leaving A's PLY beside B's metrics.
            with self.assertRaises(FileExistsError):
                run_json_evaluation(config=self.cfg, prediction=self.pred,
                                    reference=other, output=self.out)
            self.assertFalse((self.out / "metrics.json").exists())
            actual_write(path, params, **kwargs)

        with patch.object(metrics, "write_plate_ply", side_effect=write_with_competitor):
            run_json_evaluation(config=self.cfg, prediction=self.pred, reference=REF,
                                output=self.out, export_reference=True)
        self.assertEqual(self.load()["reference"], str(REF.resolve()))
        self.assertEqual(self.load()["F"], 1.)
        self.assertEqual((self.out / "reference.ply").read_bytes(),
                         (expected / "reference.ply").read_bytes())
        self.assertEqual(unrelated.read_bytes(), b"keep")
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {"metrics.json", "reference.ply", "notes.txt"})

    def test_evaluation_reservation_failure_retry_and_existing_marker(self):
        self.out.mkdir()
        marker = self.out / ".rgformer-evaluation.lock"
        marker.write_bytes(b"other owner")
        with self.assertRaises(FileExistsError):
            run_json_evaluation(config=self.cfg, prediction=self.pred,
                                reference=REF, output=self.out)
        self.assertEqual(marker.read_bytes(), b"other owner")
        self.assertFalse((self.out / "metrics.json").exists())
        # Simulate the owner releasing its own marker.
        marker.unlink()
        # Ordinary errors and cancellation before publication release our marker.
        for error in (OSError("reference export failed"), KeyboardInterrupt()):
            with patch("rgformer.metrics.write_plate_ply", side_effect=error):
                with self.assertRaises(type(error)):
                    run_json_evaluation(config=self.cfg, prediction=self.pred,
                                        reference=REF, output=self.out, export_reference=True)
            self.assertEqual(list(self.out.iterdir()), [])
        # A valid rerun can use the same output after a pre-publication failure.
        run_json_evaluation(config=self.cfg, prediction=self.pred,
                            reference=REF, output=self.out, export_reference=True)
        self.assertEqual(self.load()["reference"], str(REF.resolve()))
        self.assertFalse(marker.exists())

    def test_reservation_rechecks_after_previous_owner_releases(self):
        from rgformer import export
        actual_open = export.os.open
        self.out.mkdir()
        marker = self.out / ".rgformer-evaluation.lock"
        result = self.out / "metrics.json"

        def open_after_previous_publication(path, flags, mode=0o777, **kwargs):
            if Path(path) == marker:
                # The previous invocation finished after our initial preflight.
                result.write_bytes(b"previous completed metrics")
            return actual_open(path, flags, mode, **kwargs)

        with patch.object(export.os, "open", side_effect=open_after_previous_publication):
            with self.assertRaises(FileExistsError):
                run_json_evaluation(config=self.root / "missing.yaml",
                                    prediction=self.pred, reference=REF, output=self.out)
        self.assertEqual(result.read_bytes(), b"previous completed metrics")
        self.assertFalse(marker.exists())

    def test_unenabled_reference_ply_reserved_before_reading(self):
        self.out.mkdir()
        (self.out/"reference.ply").write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            run_json_evaluation(config=self.root/"missing.yaml",
                                prediction=self.root/"absent.json",
                                reference=REF, output=self.out)
        self.assertFalse((self.out/"metrics.json").exists())
        self.assertEqual((self.out/"reference.ply").read_bytes(), b"existing")

    def test_plain_json_and_partial_termination(self):
        plain = self.root/"plain.json"
        doc = json.loads(self.pred.read_text(encoding="utf-8"))
        doc.pop("generation")
        doc.pop("termination")
        plain.write_text(json.dumps(doc), encoding="utf-8")
        self.assertEqual(evaluate.main(self.argv(plain)), 0)
        got = self.load()
        self.assertIsNone(got["termination"])
        self.assertIsNone(got["generation"])
        self.assertEqual(got["geometry_status"], "scored")
        self.out = self.root/"partial"
        self.assertEqual(evaluate.main(self.argv(GEOM/"predictions"/"timeout_partial.json")), 0)
        got = self.load()
        self.assertEqual(got["termination"], "timeout")
        self.assertEqual(got["prediction_plate_count"], 1)
        self.assertEqual(got["F"], 0.)
        self.assertIsNone(got["mean_normalized_distance"])
        self.assertIn('"mean_distance": null', (self.out/"metrics.json").read_text())

    def test_missing_termination_and_invalid_diameter_fail(self):
        malformed = self.root/"malformed.json"
        doc = json.loads(self.pred.read_text(encoding="utf-8"))
        doc.pop("termination")
        malformed.write_text(json.dumps(doc), encoding="utf-8")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(evaluate.main(self.argv(malformed)), 1)
        self.assertFalse((self.out/"metrics.json").exists())
        invalid = self.root/"bad_ref.json"
        ref = dict(GEOMETRY_METADATA, patches=[{
            "center": [x, 0., 0.], "rotation": np.eye(3).tolist(),
            "length": 1, "width": 1, "thickness": 1}
            for x in (-1e308, 1e308)])
        invalid.write_text(json.dumps(ref), encoding="utf-8")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(evaluate.main(self.argv(ref=invalid)), 1)
        result = self.load()
        self.assertEqual(result["termination"], "eos")
        self.assertEqual(result["geometry_status"], "numerical_error")
        self.assertIsNone(result["reference_diameter"])
        self.assertEqual(result["F"], 0.)
        self.assertIn("diameter", result["error_message"])

    def test_strict_json_writer_exclusive_creation(self):
        file = self.root/"result.json"
        with self.assertRaises(ValueError):
            write_json_result(file, {"value": float("nan")})
        self.assertFalse(file.exists())
        write_json_result(file, {"value": None})
        with self.assertRaises(FileExistsError):
            write_json_result(file, {"value": 2})
        self.assertEqual(json.loads(file.read_text()), {"value": None})
