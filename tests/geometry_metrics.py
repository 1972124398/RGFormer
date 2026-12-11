"""Direct geometric references and real independent evaluation I/O (EC-09)."""
from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate
from rgformer.config import load_json_evaluation_config
from rgformer.data import GEOMETRY_METADATA, derive_seed, read_geometry_json
from rgformer.geometry import Plate
from rgformer.metrics import (GeometryChunks, GeometryEvaluationError,
                              evaluate_geometry, parameters_from_plates,
                              run_json_evaluation)


ROOT = Path(__file__).resolve().parents[1]
GEOM = ROOT / "examples" / "geometry"
REF = ROOT / "examples" / "database" / "references" / "sample_001.json"
SMALL = GeometryChunks(points=3, plates=1, corners=2)


def local_coordinates(source_center, local, source_rotation, center, rotation):
    """Use the same prepared transform and application as production scoring."""
    from rgformer import metrics

    return metrics._apply_local_transform(
        local, *metrics._local_transform(source_center, source_rotation, center, rotation))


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
    # Most direct oracles in this module isolate surface mathematics.
    # Material cases opt in; real default-enabled CLI is exercised below.
    result["volume_iou"] = False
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


def canonical_solids(plates):
    """Independent literal full-key D4 order for the small material oracle."""
    by_key = {}
    for center, sizes, frame in plates:
        alternatives = []
        for a, b in ((0, 1), (1, 0)):
            for sa in (-1, 1):
                for sb in (-1, 1):
                    sn = sa * sb * (1 if a == 0 else -1)
                    R = np.column_stack((frame[:, a]*sa, frame[:, b]*sb,
                                         frame[:, 2]*sn))
                    size = (sizes[a], sizes[b], sizes[2])
                    key = (*center, *size[:2], *R.T.ravel(), size[2])
                    alternatives.append((key, board(center, size, R)))
        key, solid = min(alternatives, key=lambda entry: entry[0])
        by_key.setdefault(key, solid)
    return [by_key[key] for key in sorted(by_key)]


def scalar_volume(pred, ref, cfg):
    pred, ref = canonical_solids(pred), canonical_solids(ref)
    joint = pred+ref
    # Independent seed computation, one [K,3] draw per unique solid.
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
    def test_reference_scale_partial_bands_and_late_failure(self):
        from rgformer import metrics
        reference = geometry(board(sizes=(.6, .8, .1)))
        cfg = rules(surface_grid_size=2, surface_tolerance_ratio=1.e308)
        scale = metrics.ReferenceScale()
        with self.assertRaises(GeometryEvaluationError):
            evaluate_geometry(reference, reference, cfg, scale=scale)
        failed = metrics.failed_geometry_metrics(cfg, status="numerical_error", scale=scale)
        self.assertEqual(failed["reference_diameter"], 1.)
        self.assertEqual(failed["surface_tolerance"], 1.e308)
        self.assertEqual([b["tolerance"] for b in failed["surface_by_tolerance"]],
                         [5.e307, 1.e308, None])
        self.assertTrue(all(b["F"] == 0. for b in failed["surface_by_tolerance"]))
        self.assertIsNone(failed["reference_plate_coverage"])
        # No lower-bound fallback when the exact diameter cannot finish.
        scale = metrics.ReferenceScale()
        with patch.object(metrics, "_reference_diameter",
                          side_effect=GeometryEvaluationError("diameter incomplete")):
            with self.assertRaises(GeometryEvaluationError):
                evaluate_geometry(reference, reference, rules(), scale=scale)
        self.assertIsNone(scale.diameter)
        self.assertEqual(scale.tolerances, (None, None, None))




    def test_local_coverage_detects_disjoint_small_plate_omission(self):
        big = board((0., 0., 0.), (2., 2., .25))
        small = board((4., 0., 0.), (.1, .1, .25))
        cfg = rules(surface_grid_size=8, surface_tolerance_ratio=.001,
                    volume_iou=True, volume_samples_per_plate=64)
        ref = geometry(big, small)
        got = evaluate_geometry(geometry(big), ref, cfg, chunks=SMALL)
        self.assertAlmostEqual(got["C"], 4/4.01)
        self.assertEqual(got["reference_equal_coverage"], .5)
        self.assertEqual(got["reference_plate_coverage"],
                         [{"hits": 64, "coverage": 1.}, {"hits": 0, "coverage": 0.}])
        self.assertEqual(got["reference_size_groups"], {
            "small": {"count": 1, "mean_coverage": 0.},
            "large": {"count": 1, "mean_coverage": 1.}})
        full = evaluate_geometry(ref, ref, cfg)
        self.assertEqual(full["reference_equal_coverage"], 1.)

    def test_local_coverage_full_grid_for_zero_owned_sources_and_exact_inverse(self):
        from rgformer.metrics import _SurfaceDistance, REFERENCE_COVERAGE_PROTOCOL
        outer = board((-1., 0., 0.), (4., 4., .25))
        inner = board((0., 0., 0.), (1., 1., .125))
        # Same midplane, distinct raw thickness, exact right-handed D4.
        duplicate = board(inner[0], (1., 1., .5), np.diag([-1., 1., -1.]))
        cfg = rules(surface_grid_size=4, surface_tolerance_ratio=.001)
        ref = geometry(duplicate, outer, inner)
        calls = []
        original = _SurfaceDistance.nearest

        def counted(distance, local):
            calls.append(len(local))
            return original(distance, local)

        with patch.object(_SurfaceDistance, "nearest", counted):
            got = evaluate_geometry(geometry(inner), ref, cfg, chunks=SMALL)
        # Two canonical unique reference grids and one predicted grid. The
        # interior reference source has zero first-cover area but still gets
        # exactly one complete distance grid. No second query for its owners.
        self.assertEqual(sum(calls), 3*16)
        self.assertEqual(got["reference_coverage_protocol"], REFERENCE_COVERAGE_PROTOCOL)
        self.assertEqual(got["reference_plate_coverage"], [
            {"hits": 16, "coverage": 1.}, {"hits": 4, "coverage": .25},
            {"hits": 16, "coverage": 1.}])
        self.assertEqual(got["C"], .25)
        self.assertEqual(got["reference_equal_coverage"], .75)
        self.assertEqual(got["reference_size_groups"], {
            "small": {"count": 2, "mean_coverage": 1.},
            "large": {"count": 1, "mean_coverage": .25}})
        reversed_ref = evaluate_geometry(geometry(inner), geometry(inner, duplicate, outer),
                                         cfg, chunks=GeometryChunks())
        self.assertEqual(reversed_ref["reference_plate_coverage"],
                         [got["reference_plate_coverage"][i] for i in (2, 0, 1)])
        self.assertEqual(reversed_ref["reference_equal_coverage"], .75)

    def test_local_coverage_union_split_and_empty_failure(self):
        ref = geometry(board())
        left = board((-.5, 0., 0.), (1., 2., .25))
        right = board((.5, 0., 0.), (1., 2., .25))
        cfg = rules(surface_grid_size=5)
        got = evaluate_geometry(geometry(left, right), ref, cfg, chunks=SMALL)
        self.assertEqual(got["reference_plate_coverage"], [{"hits": 25, "coverage": 1.}])
        self.assertEqual(got["reference_equal_coverage"], 1.)
        self.assertEqual(got["reference_size_groups"]["large"],
                         {"count": 0, "mean_coverage": None})
        empty = evaluate_geometry(geometry(), ref, cfg, termination="eos")
        self.assertEqual(empty["reference_plate_coverage"], [{"hits": 0, "coverage": 0.}])
        self.assertEqual(empty["reference_size_groups"]["small"],
                         {"count": 1, "mean_coverage": 0.})
        failed = evaluate_geometry(geometry(left), ref, cfg, termination="timeout")
        self.assertEqual(failed["reference_equal_coverage"], 0.)
        self.assertIsNone(failed["reference_plate_coverage"])
        self.assertIsNone(failed["reference_size_groups"])
        json.dumps([got, empty, failed], allow_nan=False)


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
        q = local_coordinates(source_center, points, source_frame, centers, frames)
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
        center = np.array([.4, -.2, .7])
        points = np.array([[.2, -.3, 0.], [-.2, .1, 0.]])
        q = local_coordinates(center, points, frame,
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

    def test_coplanar_partial_overlap_uses_owned_area_for_all_integrals(self):
        # A: x in [-2,0], B: x in [-1,1], both width 2.
        # The canonical earlier A owns area 4; B owns area 2.
        # The B-owned samples have x=.25,.75, so distance integral=1.
        a = board((-1., 0., 0.), (2., 2., .25))
        b = board((0., 0., 0.), (2., 2., .75))
        cfg = rules(surface_grid_size=4, surface_tolerance_ratio=.01)
        for chunks in (GeometryChunks(), SMALL, GeometryChunks(7, 2, 3)):
            with self.subTest(chunks=chunks):
                got = evaluate_geometry(geometry(b, a), geometry(a), cfg, chunks=chunks)
                self.assertEqual(got["C"], 1.)
                self.assertAlmostEqual(got["Q"], 2./3.)
                self.assertAlmostEqual(got["F"], .8)
                self.assertAlmostEqual(got["mean_distance"], 1./12.)
                for band in got["surface_by_tolerance"]:
                    self.assertEqual(band["C"], 1.)
                    self.assertAlmostEqual(band["Q"], 2./3.)
                repeated = evaluate_geometry(
                    geometry(a, b, a), geometry(a, a), cfg, chunks=chunks)
                diagnostics = {"plate_match", "duplicate_extra_count",
                               "duplicate_rate", "duplicate_pairs",
                               "reference_plate_coverage", "reference_size_groups"}
                self.assertEqual({k:v for k,v in got.items() if k not in diagnostics},
                                 {k:v for k,v in repeated.items() if k not in diagnostics})
                self.assertEqual(repeated["duplicate_extra_count"], 1)
                self.assertEqual(repeated["plate_match"]["matched_count"], 2)
                # Ownership also applies when the overlapping set is reference.
                reverse = evaluate_geometry(geometry(a), geometry(b, a), cfg,
                                            chunks=chunks)
                self.assertAlmostEqual(reverse["C"], 2./3.)
                self.assertEqual(reverse["Q"], 1.)
                self.assertAlmostEqual(reverse["mean_distance"], 1./12.)

    def test_nested_correct_midplane_cannot_dilute_error_but_near_layer_can_count(self):
        good = board((0., 0., 0.), (2., 2., .25))
        nested = board((.25, 0., 0.), (1., 1., .75))
        wrong = board((8., 0., 0.), (2., 2., .25))
        cfg = rules(surface_grid_size=4, surface_tolerance_ratio=.01)
        baseline = evaluate_geometry(geometry(good, wrong), geometry(good), cfg)
        self.assertEqual(baseline["Q"], .5)
        covered = evaluate_geometry(geometry(nested, wrong, good),
                                    geometry(good), cfg)
        # First-cover removes redundant midplane area, not original rows
        # from the separate one-to-one plate decomposition diagnostics.
        self.assertEqual({k: v for k, v in covered.items() if k != "plate_match"},
                         {k: v for k, v in baseline.items() if k != "plate_match"})
        self.assertEqual(covered["plate_match"]["matched_count"], 1)
        self.assertEqual(covered["plate_match"]["unmatched_prediction_indices"], [0, 1])
        self.assertEqual(covered["plate_match"]["pairs"][0]["prediction_index"], 2)
        # A physically separate plane is distinct even well within all
        # three coverage tolerances and with overlapping material volumes.
        layer = board((0., 0., 2.**-40), (2., 2., .25))
        layered = evaluate_geometry(geometry(layer, wrong, good), geometry(good), cfg)
        for band in layered["surface_by_tolerance"]:
            self.assertAlmostEqual(band["Q"], 2./3.)
        self.assertEqual(layered["C"], 1.)

    def test_coplanarity_is_symmetric_relative_and_independent_of_coverage(self):
        from rgformer import metrics
        R = rotation(.45, -.81)
        # In-plane spin with exact shared normal, and a flipped normal.
        theta = .37
        spin = np.array([[math.cos(theta), -math.sin(theta), 0.],
                         [math.sin(theta), math.cos(theta), 0.], [0., 0., 1.]])
        S = R @ spin
        S[:, 2] = R[:, 2]
        flipped = S @ np.diag([1., -1., -1.])
        # A non-exact but roundoff-equivalent stored normal exercises the
        # cross and bidirectional tangent tests, not just exact equality.
        rounded = R.copy()
        rounded[:, 2] = np.nextafter(R[:, 2], np.inf)
        tilted = R @ rotation(0., 1.e-10)
        for frame, center, expected in (
            (S, R[:, 0] * .5, True),
            (flipped, R[:, 0] * .5, True),
            (rounded, R[:, 0] * .5, True),
            (tilted, np.zeros(3), False),
            (R, R[:, 2] * 1.e-12, False),
        ):
            with self.subTest(expected=expected, frame=frame):
                forward = metrics._coplanar_pairs(
                    np.zeros(3), R, center[None], frame[None])
                reverse = metrics._coplanar_pairs(
                    center, frame, np.zeros((1, 3)), R[None])
                self.assertEqual(bool(forward[0]), expected)
                self.assertEqual(bool(reverse[0]), expected)
        gap = np.nextafter(0., 1.)
        self.assertFalse(metrics._coplanar_pairs(
            np.zeros(3), np.eye(3), np.array([[0., 0., gap]]),
            np.eye(3)[None])[0])

    def test_exact_threshold_inclusive_thickness_irrelevant(self):
        ref = geometry(board(sizes=(3, 4, .125)))
        pred = geometry(board((0, 0, .125), (3, 4, .5)))
        cfg = rules(surface_grid_size=3, surface_tolerance_ratio=.025)
        got = evaluate_geometry(pred, ref, cfg)
        self.assertEqual(got["surface_tolerance"], .125)
        self.assertEqual((got["C"], got["Q"], got["F"]), (1., 1., 1.))
        self.assertEqual([b["tolerance"] for b in got["surface_by_tolerance"]],
                         [.0625, .125, .25])
        self.assertEqual([b["F"] for b in got["surface_by_tolerance"]], [0., 1., 1.])
        self.assertAlmostEqual(got["mean_distance"], .125)
        self.assertNotIn("volume_iou", got)
        cfg["surface_tolerance_ratio"] = math.nextafter(.025, 0.)
        got = evaluate_geometry(pred, ref, cfg)
        self.assertEqual(got["F"], 0.)

    def test_canonical_midplanes_remove_exact_duplicates_not_nearby_layers(self):
        # The extra correct midplane is a different right-handed D4 frame
        # with different thickness. Its presence must not dilute an error.
        R = rotation(.45, -.81)
        correct = board((.25, -.5, .75), (2., .8, .25), R)
        wrong = board((8., 0., 0.), (2., .8, .25), R)
        ref = geometry(correct)
        cfg = rules(surface_grid_size=7, volume_iou=False)
        expected = evaluate_geometry(geometry(correct, wrong), ref, cfg, chunks=SMALL)
        self.assertEqual(expected["Q"], .5)
        from rgformer.geometry import MIDPLANE_CORNER_SIGNS, D4_PERMUTATIONS
        signs = np.asarray(MIDPLANE_CORNER_SIGNS)
        for permutation in D4_PERMUTATIONS:
            a,b,c,_ = signs[list(permutation)]
            u,v = (b-a)//2, (c-b)//2
            i,j = int(np.flatnonzero(u)[0]), int(np.flatnonzero(v)[0])
            S = np.column_stack((R[:,:2]@u, R[:,:2]@v,
                                 R[:,2]*(int(u[0]*v[1]-u[1]*v[0]))))
            equivalent = board(correct[0], (correct[1][i],correct[1][j],.5), S)
            actual = evaluate_geometry(geometry(wrong,equivalent,correct),
                                       geometry(equivalent,correct), cfg, chunks=SMALL)
            # Union integrals are unchanged, but raw-row matching must
            # retain both of the additional decomposition records.
            raw_diagnostics = {"plate_match", "reference_plate_coverage", "reference_size_groups"}
            self.assertEqual({k:v for k,v in actual.items() if k not in raw_diagnostics},
                             {k:v for k,v in expected.items() if k not in raw_diagnostics})
            self.assertEqual(actual["reference_plate_coverage"],
                             expected["reference_plate_coverage"] * 2)
            self.assertEqual(actual["plate_match"]["matched_count"], 2)
            self.assertEqual(actual["plate_match"]["unmatched_prediction_count"], 1)
            self.assertEqual(actual["duplicate_extra_count"], 0)  # different thickness
        # A separate, genuinely nonzero normal spacing remains a distinct
        # surface even when all samples lie inside the coverage tolerance.
        from rgformer.metrics import _canonical_midplanes, _PlateSet
        near = board((0.,0.,2.**-40))
        bank = _canonical_midplanes(_PlateSet.read(geometry(board(),near,board())))
        self.assertEqual(len(bank),2)

    def test_plate_match_raw_d4_and_thickness_diagnostic(self):
        from rgformer.geometry import D4_AXIS_CHOICES
        from rgformer.metrics import PLATE_MATCH_PROTOCOL
        R = rotation(.27, -.41)
        ref = board((1e12, -1e12, .5), (2., .75, .125), R)
        cfg = rules(surface_grid_size=2)
        for axes, signs in D4_AXIS_CHOICES:
            p = board(ref[0], (ref[1][axes[0]], ref[1][axes[1]], .25),
                      R[:, list(axes)] * signs)
            got = evaluate_geometry(geometry(p), geometry(ref), cfg, chunks=SMALL)
            m = got["plate_match"]
            self.assertEqual(got["plate_match_protocol"], PLATE_MATCH_PROTOCOL)
            self.assertEqual(m["matched_count"], 1)
            self.assertEqual((m["precision"], m["recall"], m["f1"]), (1.,)*3)
            pair = m["pairs"][0]
            for key in ("center_error", "normalized_center_error", "mean_corner_error",
                        "max_axis_angle_deg", "length_error", "width_error"):
                self.assertEqual(pair[key], 0., key)
            self.assertEqual(pair["thickness_error"], .125)
            self.assertEqual(pair["relative_thickness_error"], 1.)
            self.assertEqual(pair["cost"], .5)

        # Same geometry and exact repeats still participate as separate rows.
        exact = evaluate_geometry(geometry(ref, ref, ref), geometry(ref, ref), cfg)
        m = exact["plate_match"]
        self.assertEqual(m["matched_count"], 2)
        self.assertEqual(m["unmatched_prediction_count"], 1)
        self.assertEqual(len(m["unmatched_prediction_indices"]), 1)
        self.assertEqual(m["precision"], 2/3)
        self.assertEqual(m["recall"], 1.)
        self.assertEqual(exact["F"], 1.)
        self.assertEqual(exact["duplicate_extra_count"], 2)
        self.assertEqual(exact["duplicate_rate"], 2/3)
        self.assertEqual(exact["duplicate_pairs"], [
            dict(prediction_index=1, representative_index=0),
            dict(prediction_index=2, representative_index=0)])

    def test_plate_match_global_cardinality_then_cost_and_original_indices(self):
        cfg = rules(surface_grid_size=2, surface_tolerance_ratio=.5)
        # A local best (p0,r0) would leave the other prediction unmatched.
        # Both cross edges are legal; p1,r1 is not.
        p0, p1 = board(), board((.19,0.,0.))
        r0, r1 = board(), board((-.19,0.,0.))
        for pred, ref, expected in (
                ([p0,p1], [r0,r1], {(0,1),(1,0)}),
                ([p1,p0], [r0,r1], {(0,0),(1,1)}),
                ([p0,p1,board((5.,0.,0.))], [r1,r0], {(0,0),(1,1)}),
                ([p0,p1], [r1,r0,board((5.,0.,0.))], {(0,0),(1,1)})):
            for chunks in (SMALL, GeometryChunks()):
                m = evaluate_geometry(geometry(*pred), geometry(*ref), cfg,
                                      chunks=chunks)["plate_match"]
                self.assertEqual(m["matched_count"], 2)
                self.assertEqual({(p["prediction_index"], p["reference_index"])
                                  for p in m["pairs"]}, expected)
                self.assertAlmostEqual(m["mean_center_error"], .19)
        # All edges legal: full thickness cost determines the optimal pairing.
        a, b = board(sizes=(2.,2.,.1)), board(sizes=(2.,2.,.5))
        m = evaluate_geometry(geometry(a,b), geometry(b,a), cfg)["plate_match"]
        self.assertEqual([(p["prediction_index"],p["reference_index"])
                          for p in m["pairs"]], [(0,1),(1,0)])
        self.assertEqual(m["mean_thickness_error"], 0.)

    def test_plate_match_gates_and_empty_failure_evidence(self):
        cfg = rules(surface_grid_size=2, surface_tolerance_ratio=.5)
        ref = board()
        for p, r in (
                (board(rotation=rotation(math.radians(6),0.)), ref),
                (board((0.,0.,.02), (2.,.1,.25)), board(sizes=(2.,.1,.25)))):
            m = evaluate_geometry(geometry(p),geometry(r),cfg)["plate_match"]
            self.assertEqual(m["matched_count"], 0)
            self.assertEqual(m["unmatched_reference_indices"], [0])
            self.assertIsNone(m["mean_corner_error"])
            self.assertIsNone(m["mean_thickness_error"])
        p = board((.01,.02,.03), (2.03,1.98,.3), rotation(.02,0.))
        report = evaluate_geometry(geometry(p), geometry(ref), cfg)["plate_match"]
        self.assertEqual(report["matched_count"], 1)
        pair = report["pairs"][0]
        self.assertAlmostEqual(pair["center_error"], math.sqrt(.0014))
        self.assertAlmostEqual(pair["max_axis_angle_deg"], math.degrees(.02))
        self.assertAlmostEqual(pair["length_error"], .03)
        self.assertAlmostEqual(pair["relative_width_error"], .01)
        # Literal moderate-scale corresponding corners, independent of
        # the scorer's relative half-axis subtraction.
        signs = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        corners = []
        for center, sizes, R in (p,ref):
            corners.append(np.asarray(center) + (signs*np.array(sizes[:2])*.5) @ R[:,:2].T)
        error = np.linalg.norm(corners[0]-corners[1],axis=-1)
        self.assertAlmostEqual(pair["mean_corner_error"], float(error.mean()))
        self.assertAlmostEqual(pair["max_corner_error"], float(error.max()))
        boundary = evaluate_geometry(geometry(board((.2,0.,0.))),geometry(ref),cfg)
        self.assertEqual(boundary["plate_match"]["matched_count"], 1)
        # A geometrically exact split can score perfectly while having no
        # one-to-one whole-board correspondence.
        split = evaluate_geometry(
            geometry(board((-.5,0.,0.),(1.,2.,.25)),
                     board((.5,0.,0.),(1.,2.,.25))), geometry(ref), cfg)
        self.assertEqual(split["F"], 1.)
        self.assertEqual(split["plate_match"]["matched_count"], 0)
        empty = evaluate_geometry(geometry(), geometry(ref), cfg, termination="eos")
        self.assertEqual(empty["plate_match"]["unmatched_reference_count"], 1)
        self.assertEqual(empty["plate_match"]["f1"], 0.)
        self.assertIsNone(empty["plate_match"]["mean_center_error"])
        failed = evaluate_geometry(geometry(ref), geometry(ref), cfg, termination="timeout")
        self.assertIsNone(failed["plate_match"])

    def test_duplicate_nontransitive_and_earliest_accepted_representative(self):
        from rgformer.metrics import _duplicate_diagnostics, _PlateSet
        a, b, c = (board((x, 0., 0.)) for x in (0., .008, .016))
        # B~A and B~C but A !~ C. Repeating rejected B must not turn it
        # into an accepted representative, nor merge C through B.
        pred = _PlateSet.read(geometry(c, b, a, b))
        expected = [dict(prediction_index=1, representative_index=2),
                    dict(prediction_index=3, representative_index=2)]
        for chunks in (SMALL, GeometryChunks(7, 2, 3), GeometryChunks()):
            got = _duplicate_diagnostics(pred, .1, chunks)
            self.assertEqual(got["duplicate_extra_count"], 2)
            self.assertEqual(got["duplicate_pairs"], expected)
            # Two accepted representatives match the current row: use
            # the earliest in full-key order, not original row order.
            p = _PlateSet.read(geometry(board((.001, 0., 0.)),
                                        board((0., .008, 0.)), board((0., -.008, 0.))))
            self.assertEqual(_duplicate_diagnostics(p, .1, chunks)["duplicate_pairs"],
                             [dict(prediction_index=0, representative_index=2)])
        # Reorder every D4-encoded row and preserve geometric counts.
        from rgformer.geometry import D4_AXIS_CHOICES
        variants = []
        for row, (axes, signs) in zip((b, c, a, b), D4_AXIS_CHOICES[1:5]):
            variants.append(board(row[0], (row[1][axes[0]], row[1][axes[1]], row[1][2]),
                                  row[2][:, list(axes)] * signs))
        self.assertEqual(_duplicate_diagnostics(
            _PlateSet.read(geometry(*variants)), .1, SMALL)["duplicate_extra_count"], 2)

    def test_duplicate_near_gates_and_two_normal_guard(self):
        from rgformer.metrics import _duplicate_diagnostics, _PlateSet
        def extra(a, b, epsilon=.3):
            return _duplicate_diagnostics(
                _PlateSet.read(geometry(a, b)), epsilon, SMALL)["duplicate_extra_count"]
        thin = board(sizes=(2., 2., 1e-5))
        self.assertEqual(extra(thin, board((.001, 0., 5e-8), thin[1])), 1)
        self.assertEqual(extra(thin, board((.001, 0., 2e-7), thin[1])), 0)
        self.assertEqual(extra(thin, board(sizes=thin[1], rotation=rotation(0., .001))), 0)
        self.assertEqual(extra(board(), board(sizes=(2., 2., .253))), 0)
        self.assertEqual(extra(board(), board((.011, 0., 0.)), epsilon=.1), 0)
        narrow = board(sizes=(2., .1, .25))
        self.assertEqual(extra(narrow, board((.0011, 0., 0.), narrow[1])), 0)
        # A pair can pass the first normal but fail the second: relative
        # x offset projects onto the tilted second normal.
        a = board(sizes=(2., 2., .5005))
        b = board((.004, 0., 0.), a[1], rotation(0., .005))
        self.assertEqual(extra(a, b), 0)
        self.assertEqual(extra(board(sizes=(2.,2.,.51)),
                               board(b[0], (2.,2.,.51), b[2])), 1)
        # Corner and thickness guards permit this small tilt, axis guard does not.
        a = board(sizes=(2., 2., 2.))
        self.assertEqual(extra(a, board(sizes=a[1], rotation=rotation(0., .019))), 0)
        # Legitimate split, adjacency, general overlap and crossing.
        for b in (board((1.,0.,0.)), board((.5,0.,0.)),
                  board(sizes=(1.,2.,.25)), board(rotation=rotation(0., math.pi/2))):
            self.assertEqual(extra(board(), b), 0)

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

    def test_area_volume_ratios_under_uniform_scale(self):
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
        for factor in (.125, 8.):
            def scaled(boards):
                return geometry(*[board(tuple(factor*x for x in c),
                                        tuple(factor*x for x in sizes), R)
                                  for c, sizes, R in boards])
            for chunks in (GeometryChunks(), SMALL):
                with self.subTest(factor=factor, chunks=chunks):
                    actual = evaluate_geometry(scaled(pred), scaled(ref), cfg,
                                               chunks=chunks)
                    self.assertEqual(actual["geometry_status"], "scored")
                    for k, v in expected.items():
                        if k in ("mean_distance", "reference_diameter", "surface_tolerance"):
                            v *= factor
                        self.assertTrue(math.isclose(actual[k], v, rel_tol=1e-10,
                                                     abs_tol=0.), (k, actual[k], v))

    def test_midpoint_area_weighted_partial_coverage_and_unequal_point_chunks(self):
        # Large reference covers x in [-2, 2]; prediction covers [-2, 0].
        # g=4 gives reference distances 0, 0, .5, 1.5 along each row.
        # An extra identical disconnected board has area 1; it is fully
        # covered in both directions. The large board has area 8.
        ref = geometry(board(sizes=(4., 2., .25)),
                       board((10., 0., 0.), (1., 1., .25)))
        pred = geometry(board((-1., 0., 0.), (2., 2., .25)),
                        board((10., 0., 0.), (1., 1., .25)))
        cfg = rules(surface_grid_size=4, surface_tolerance_ratio=.01)
        for chunks in (GeometryChunks(), SMALL, GeometryChunks(7, 2, 5)):
            with self.subTest(chunks=chunks):
                got = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                self.assertAlmostEqual(got["C"], 5. / 9.)
                self.assertEqual(got["Q"], 1.)
                self.assertAlmostEqual(got["F"], 5. / 7.)
                self.assertAlmostEqual(got["mean_distance"], 2. / 9.)
                self.assertAlmostEqual(got["mean_normalized_distance"],
                                       (2. / 9.) / got["reference_diameter"])

    def test_identical_rotated_thin_plates_preserve_source_local_coordinates(self):
        # Exact same stored frame: by the rotation contract, R^T R is I.
        # Evaluate both original FP64 rotations and rotations produced by
        # the actual FP32 network parameterization, promoted without repair.
        from rgformer.geometry import rotation_6d_to_matrix
        raw = torch.tensor([[.31, -.74, .55, .29, .61, .72]], dtype=torch.float32)
        R32 = rotation_6d_to_matrix(raw)[0].numpy().astype(np.float64)
        cfg = rules(surface_grid_size=7, surface_tolerance_ratio=.001,
                    volume_iou=True, volume_samples_per_plate=257, seed=731)
        # Signed axis exchange is a right-handed D4-equivalent frame:
        # u'=v, v'=u, n'=-n; extents are swapped, thickness is unchanged.
        for R, h in ((rotation(.45, -.81), .025), (R32, .01)):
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
        # PCG64 draws are in the canonical source frame, not the original
        # input frame. Independent D4 enumeration fixes the sample axes;
        # signed normal changes cannot affect the absolute thin interval.
        pc, rc = canonical_solids([p])[0], canonical_solids([r])[0]
        local = (rng.random((K, 3)) - .5) * np.array(rc[1])
        in_plane = rc[2][:, :2].T @ pc[2][:, :2]
        in_small = ((np.abs(local[:, :2] @ in_plane) <= .25).all(axis=1)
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
        angle = .1
        # An exactly shared y-axis does NOT make the other two axes equal.
        tilted = board((0., 0., 0.), (2., 2., .125), rotation(0., angle))
        flat = board((0., 0., 0.), (2., 2., .125))
        strict = rules(surface_grid_size=4, surface_tolerance_ratio=.001)
        got = evaluate_geometry(geometry(tilted), geometry(flat), strict, chunks=SMALL)
        self.assertEqual((got["C"], got["Q"], got["F"]), (0.,)*3)
        self.assertTrue(math.isclose(got["mean_distance"], .5 * math.sin(angle),
                                     rel_tol=1.e-10, abs_tol=0.))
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

    def test_normalized_distance_uses_reported_mean_and_reference_only(self):
        a = geometry(board(sizes=(2., 2., .25)))
        b = geometry(board(sizes=(4., 4., .25)))
        cfg = rules(surface_grid_size=4)
        ab = evaluate_geometry(a, b, cfg, chunks=SMALL)
        ba = evaluate_geometry(b, a, cfg, chunks=SMALL)
        self.assertGreater(ab["mean_distance"], 0.)
        self.assertEqual(ab["mean_distance"], ba["mean_distance"])
        self.assertEqual(ab["reference_diameter"], 2. * ba["reference_diameter"])
        for result in (ab, ba):
            self.assertEqual(result["mean_normalized_distance"],
                             result["mean_distance"] / result["reference_diameter"])

    def test_unrepresentable_surface_area_is_evaluation_failure(self):
        # Reference diameters are finite/positive; it is the direct FP64
        # area product (or total) that cannot be used for integration.
        ordinary = geometry(board())
        for invalid in (
                geometry(board(sizes=(2.**-600, 2.**-600, 1.))),
                geometry(board(sizes=(2.**600, 2.**600, 1.))),
                geometry(board(sizes=(1.e154, 1.e154, 1.)),
                         board(center=(1.e154, 0., 0.),
                               sizes=(1.e154, 1.e154, 1.)))):
            for pred, ref in ((ordinary, invalid), (invalid, ordinary)):
                with self.subTest(extent=invalid["extent"], reverse=ref is ordinary):
                    with self.assertRaises(GeometryEvaluationError):
                        evaluate_geometry(pred, ref, rules(surface_grid_size=1),
                                          chunks=SMALL)

    def test_positive_surface_measure_cannot_silently_become_zero(self):
        # All input sizes, the reference diameter and the actual gap are
        # representable. The absolute area-distance integral is not.
        # The old result incorrectly claimed exact zero distance.
        f = 1.e-120
        ref = geometry(board(sizes=(f, f, f)))
        pred = geometry(board((0., 0., f/4), (f, f, f)))
        for chunks in (SMALL, GeometryChunks()):
            with self.assertRaisesRegex(GeometryEvaluationError,
                                        "positive surface distance integral"):
                evaluate_geometry(pred, ref, rules(surface_grid_size=4),
                                  chunks=chunks)

        # The area is the smallest positive FP64 number. Four of the
        # sixteen grid points hit; their positive area weight rounds away.
        f = 2.**-537
        ref = geometry(board(sizes=(f, f, 1.)))
        pred = geometry(board((.75*f, 0., 0.), (f, f, 1.)))
        with self.assertRaisesRegex(GeometryEvaluationError,
                                    "positive covered surface area"):
            evaluate_geometry(pred, ref, rules(surface_grid_size=4), chunks=SMALL)

    def test_bidirectional_distance_avoids_unnecessary_sum_overflow(self):
        # Each direction has a representable absolute area-distance
        # integral, mean and normalized mean; only the raw sum overflows.
        ref = geometry(board(sizes=(.5, .5, .25)))
        pred = geometry(board((0., 0., 1.e308), (.5, .5, .25)))
        got = evaluate_geometry(pred, ref, rules(surface_grid_size=1), chunks=SMALL)
        self.assertEqual(got["mean_distance"], 1.e308)
        self.assertEqual(got["mean_normalized_distance"],
                         1.e308 / math.hypot(.5, .5))
        self.assertEqual((got["C"], got["Q"], got["F"]), (0., 0., 0.))

    def test_matched_subnormal_errors_are_not_erased_before_reduction(self):
        # Auxiliary surface-only scoring: raw matched rows have one
        # representable positive thickness error each. Dividing those
        # errors by four before summing formerly gave a false zero.
        h = float(np.nextafter(0., 1.))
        ref = geometry(*[board((3.*i, 0., 0.), (1., 1., 4*h)) for i in range(4)])
        pred = geometry(*[board((3.*i, 0., 0.), (1., 1., 5*h)) for i in range(4)])
        got = evaluate_geometry(pred, ref, rules(surface_grid_size=1), chunks=SMALL)
        match = got["plate_match"]
        self.assertEqual(match["matched_count"], 4)
        self.assertEqual([pair["thickness_error"] for pair in match["pairs"]], [h]*4)
        self.assertEqual(match["mean_thickness_error"], h)
        self.assertEqual(got["F"], 1.)

    def test_surface_dense_two_axis_blocks_and_partial_minima(self):
        from rgformer import metrics
        rng = np.random.default_rng(409)
        local = rng.uniform(-2., 2., (35, 3))
        c = rng.uniform(-3., 3., (19, 3))
        r = np.array([rotation(.1*i, -.03*i) for i in range(len(c))])
        h = rng.uniform(.2, 2., (len(c), 2))
        expected = np.minimum(.75, metrics._surface_distances(local, c, r, h).min(axis=1))
        calls = []
        kernel = metrics._surface_distances

        def observe(points, centers, *args):
            calls.append((len(points), len(centers)))
            return kernel(points, centers, *args)

        with (patch.object(metrics, "_SURFACE_DENSE_MAX_PAIRS", 37),
              patch.object(metrics, "_surface_distances", new=observe)):
            actual = metrics._surface_block_minimum(
                local, np.full(len(local), .75), c, r, h, None, plate_chunk=7)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(sum(a*b for a,b in calls), len(local)*len(c))
        self.assertLessEqual(max(a*b for a,b in calls), 37)
        self.assertLessEqual(max(b for _,b in calls), 7)

    def test_surface_interval_lower_and_rotated_exact_search(self):
        from rgformer import metrics
        rng = np.random.default_rng(58)
        frame = rotation(.37, -.64)
        center = np.array([2.**20, -2.**19, 2.**18])
        source = metrics._PlateSet.read(geometry(
            board(center, (20., 12., .25), frame)))
        targets = [
            board(center + frame @ rng.uniform([-14., -8., -.5], [14., 8., .5]),
                  (*rng.uniform(.3, 3., 2), .25),
                  frame if i % 3 == 0 else rotation(.04*i, -.3))
            for i in range(89)]
        uv = np.array([(u,v,0.) for u in np.linspace(-10.,10.,17)
                       for v in np.linspace(-6.,6.,13)])
        for order in (targets, targets[::-1]):
            target = metrics._PlateSet.read(geometry(*order))
            # Independent direct source-local matrix formula for ordinary
            # coordinates. Shared-frame identities use the actual EC-408
            # kernel as the exact (not approximate) all-target comparator.
            c, r = metrics._local_transform(center, frame,
                                            target.center, target.rotation)
            h = target.extent*.5
            direct = metrics._surface_distances(uv, c, r, h)
            lower = metrics._surface_interval_lower(
                uv[:,:2].min(axis=0), uv[:,:2].max(axis=0), c, r, h)
            self.assertTrue(np.all(lower <= direct.min(axis=0)))
            world_delta = (center-target.center)[None] + (uv @ frame.T)[:,None]
            q = np.einsum("pbi,bij->pbj", world_delta, target.rotation)
            q[:,:,:2] = np.maximum(np.abs(q[:,:,:2])-h[None],0.)
            oracle = np.linalg.norm(q,axis=-1).min(axis=1)
            for chunk in (7, 128):
                search = metrics._SurfaceDistance(source,0,target,chunk,None)
                actual = search.nearest(uv)
                np.testing.assert_array_equal(actual,direct.min(axis=1))
                np.testing.assert_allclose(actual,oracle,rtol=1.e-12,atol=1.e-13)
                tiled = np.concatenate([search.nearest(uv[i:i+23])
                                        for i in range(0,len(uv),23)])
                np.testing.assert_array_equal(tiled,actual)

    def test_surface_uncertain_ranges_reach_kernel_and_cancel(self):
        from rgformer import metrics
        # A zero seed must not mask a late, actual coordinate overflow
        # when a broad-phase interval cannot prove rejection.
        local = np.tile([8.e307,0.,0.],(64,1))
        c = np.zeros((40,3))
        c[-1,0] = 1.3e308
        r = np.broadcast_to(np.eye(3),(len(c),3,3)).copy()
        h = np.full((len(c),2),1.e308)
        nearest = np.zeros(len(local))
        with np.errstate(over="ignore",invalid="ignore",under="ignore"):
            with self.assertRaisesRegex(GeometryEvaluationError,"local coordinates"):
                metrics._surface_block_minimum(local,nearest,c,r,h,None,plate_chunk=8)
        np.testing.assert_array_equal(nearest,0.)

        # A valid mixed-zero query keeps actual nonzero distances and
        # propagates cooperative cancellation from inside the kernel.
        source = metrics._PlateSet.read(geometry(board()))
        target = metrics._PlateSet.read(geometry(
            board((-.5,0.,0.),(1.,2.,.25)),
            board((.5,0.,.125),(1.,2.,.25))))
        points = np.array([[-.75,0.,0.],[-.25,0.,0.],
                           [.25,0.,0.],[.75,0.,0.]])
        search = metrics._SurfaceDistance(source,0,target,1,None)
        np.testing.assert_array_equal(search.nearest(points),[0.,0.,.125,.125])
        calls = 0
        kernel = metrics._surface_distances

        def observe(*args):
            nonlocal calls
            calls += 1
            return kernel(*args)

        with patch.object(metrics,"_surface_distances",new=observe):
            with self.assertRaisesRegex(KeyboardInterrupt,"geometry evaluation cancelled"):
                evaluate_geometry(geometry(board()),
                    geometry(board((-.5,0.,0.),(1.,2.,.25)),
                             board((.5,0.,.125),(1.,2.,.25))),
                    rules(volume_iou=False,surface_grid_size=4),
                    chunks=GeometryChunks(points=4,plates=1,corners=3),
                    cancelled=lambda: calls>0)
        self.assertGreater(calls,0)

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

    def test_canonical_entity_sources_and_thin_local_measure(self):
        from rgformer import metrics
        # Two different thicknesses on exactly the same midplane remain
        # independent sources; D4 transforms and signed zero are exact keys.
        a = board((.125, 0., -.0), (1.7, .9, .13), rotation(.27, -.13))
        b = board(a[0], (1.7, .9, .31), a[2])
        c = board((.4, .15, .04), (1.3, .8, .22), rotation(-.18, .19))
        d = board((.6, -.05, .03), (.9, .8, .17), rotation(.13, .22))
        variants = []
        for ax, bx in ((0, 1), (1, 0)):
            for sa in (-1, 1):
                for sb in (-1, 1):
                    sn = sa * sb * (1 if ax == 0 else -1)
                    frame = np.column_stack((a[2][:, ax]*sa, a[2][:, bx]*sb,
                                             a[2][:, 2]*sn))
                    variants.append(board((.125, -0., 0.),
                        (a[1][ax], a[1][bx], a[1][2]), frame))
        raw = metrics._PlateSet.read(geometry(c, b, *variants, a))
        bank = metrics._canonical_entities(raw)
        expected = geometry(*canonical_solids([c,b,*variants,a]))
        self.assertEqual(len(bank), 3)
        for key, array in expected.items():
            np.testing.assert_array_equal(getattr(bank, key), array)
        self.assertEqual(len(metrics._canonical_midplanes(raw)), 2)
        self.assertEqual(len(raw), 11)
        self.assertEqual(set(bank.original_rows), {0,1,2})
        self.assertIsNone(raw.original_rows)
        cfg = rules(volume_iou=True, surface_grid_size=3,
                    volume_samples_per_plate=137, seed=711)
        baseline = evaluate_geometry(geometry(a,b,c), geometry(c,d), cfg)
        self.assertEqual(baseline["material_protocol"], metrics.MATERIAL_PROTOCOL)
        for variant in variants:
            actual = evaluate_geometry(geometry(c,variant,b,a,variant),
                                       geometry(d,c,d), cfg, chunks=SMALL)
            self.assertEqual(actual["volume_iou"], baseline["volume_iou"])
        self.assertAlmostEqual(baseline["volume_iou"],
                               scalar_volume([a,b,c], [c,d], cfg), places=14)

        # The local volume path retains an ultra-thin real solid even
        # beside a much larger common translation; no AABB rejection.
        h = 1.e-200
        thin = board((1.e12, -1.e12, 0.), (2., 1., h))
        thick = board(thin[0], (2., 1., 2*h))
        other_layer = board((1.e12, -1.e12, 3*h), (2., 1., h))
        cfg.update(volume_samples_per_plate=2048)
        identical = evaluate_geometry(geometry(thin), geometry(thin), cfg)
        self.assertEqual(identical["volume_iou"], 1.)
        self.assertAlmostEqual(evaluate_geometry(
            geometry(thin), geometry(thick), cfg)["volume_iou"], .5, delta=.025)
        self.assertEqual(evaluate_geometry(
            geometry(thin), geometry(other_layer), cfg)["volume_iou"], 0.)

    def test_material_volume_product_and_half_representation(self):
        from fractions import Fraction
        from rgformer import metrics
        # All final volumes are finite positive even where the intermediate
        # area product underflows or overflows. Use exact rational arithmetic
        # as the independent oracle, not another order of FP64 multiplication.
        sizes = [(1.e-160,1.e-160,1.e200), (1.e200,1.e200,1.e-300),
                 (2.,1.,1.e-300), (2.,1.,2.*np.nextafter(0.,1.))]
        bank = metrics._PlateSet.read(geometry(*(board(sizes=x) for x in sizes)))
        empty = metrics._PlateSet.read(geometry())
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for chunk in (1,3,8):
                half, weight = metrics._material_size_bank(bank,empty,chunk,None)
                np.testing.assert_array_equal(half*2., np.asarray(sizes))
                expected = np.array([float(math.prod(Fraction(float(x)) for x in row))
                                     for row in sizes])
                np.testing.assert_allclose(weight, expected, rtol=4.e-16, atol=0.)
            # Positive input dimension whose physical half is not
            # representable must not be silently replaced with a larger box.
            h = float(np.nextafter(0.,1.))
            for thickness in (h, 3*h):
                bad = metrics._PlateSet.read(geometry(board(sizes=(2.,1.,thickness))))
                with self.assertRaisesRegex(GeometryEvaluationError, "half dimensions"):
                    metrics._material_size_bank(bad,empty,1,None)

        # The complete source volume is representable, but the positive
        # intersection contribution rounds to zero. Do not publish false
        # zero overlap as a successful score.
        p = geometry(board(sizes=(1.,1.,2*h)))
        q = geometry(board((.9,0.,0.), sizes=(1.,1.,2*h)))
        with self.assertRaisesRegex(GeometryEvaluationError,
                                    "positive material contribution"):
            evaluate_geometry(p,q,rules(volume_iou=True,surface_grid_size=2,
                                       volume_samples_per_plate=2048))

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
            self.assertTrue(any(p < len(points) for p, _ in calls))
            self.assertTrue(all(b < n for _, b in calls))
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

        original_sizes = metrics.full_dimensions

        def bounded_sizes(extent, thickness):
            # The production path must assemble only the current source
            # row or a bounded material-size block, not a joint full bank.
            if extent.ndim == 2:
                self.assertLessEqual(len(extent), chunks.plates)
            return original_sizes(extent, thickness)

        # Joined-bank reference with the same unchanged single-bank membership.
        # Use literal full-volume weights and observe every query/sample.
        def joined(pred, ref, chunks):
            center = np.concatenate((pred.center, ref.center))
            frames = np.concatenate((pred.rotation, ref.rotation))
            sizes = np.concatenate((np.column_stack((pred.extent, pred.thickness)),
                                np.column_stack((ref.extent, ref.thickness))))
            half = sizes * .5
            volumes = [math.prod(row) for row in sizes]
            rng = np.random.Generator(np.random.PCG64(
                derive_seed(seed, "eval_integral")))
            union, intersection = [], []
            for i in range(len(center)):
                m = ObservedMembership(
                    center, frames, half, i, chunks.plates, None)
                u = v = 0
                for start in range(0, samples, chunks.points):
                    n = min(chunks.points, samples-start)
                    local = (rng.random((n, 3), dtype=np.float64)-.5)*sizes[i]
                    unique = m.uncovered(local, 0, i)
                    u += len(unique)
                    if i < len(pred) and len(unique):
                        v += len(unique)-len(m.uncovered(unique, len(pred), len(center)))
                union.append(volumes[i] * (u / samples))
                intersection.append(volumes[i] * (v / samples))
            return math.fsum(intersection) / math.fsum(union)

        for p, r in (([a, a, b], [c, b, d, e, d]),
                     ([d, c], [a, b, a, e])):
            for strided in (False, True):
                pred_doc, ref_doc = geometry(*p), geometry(*r)
                if strided:
                    # Mixed original layouts canonicalize to the same
                    # contiguous, separated geometry banks.
                    for key in ("center", "rotation", "extent"):
                        ref_doc[key] = np.asfortranarray(ref_doc[key])
                pred = metrics._PlateSet.read(pred_doc)
                ref = metrics._PlateSet.read(ref_doc, reference=True)
                for chunks in (GeometryChunks(), GeometryChunks(13, 4, 3),
                               GeometryChunks(67, 2, 3)):
                    with self.subTest(strided=strided, chunks=chunks):
                        trace.clear()
                        split_modes.clear()
                        oracle_pred = metrics._PlateSet.read(geometry(*canonical_solids(p)))
                        oracle_ref = metrics._PlateSet.read(geometry(*canonical_solids(r)))
                        expected = joined(oracle_pred, oracle_ref, chunks)
                        original_trace = trace[:]
                        trace.clear()
                        split_modes.clear()
                        with (patch.object(metrics, "_MaterialMembership",
                                           new=ObservedMembership),
                              patch.object(metrics, "full_dimensions",
                                           new=bounded_sizes)):
                            actual = metrics._volume_integral(
                                pred, ref, samples=samples, seed=seed,
                                chunks=chunks)
                        self.assertAlmostEqual(actual, expected, places=14)
                        self.assertEqual(split_modes, [True]*(len(oracle_pred)+len(oracle_ref)))
                        self.assertEqual(len(trace), len(original_trace))
                        for old, new in zip(original_trace, trace):
                            self.assertEqual(old[:3], new[:3])
                            np.testing.assert_array_equal(old[3], new[3])
                            np.testing.assert_array_equal(old[4], new[4])
                        scored = evaluate_geometry(pred_doc, ref_doc, cfg, chunks=chunks)
                        self.assertEqual(scored["volume_iou"], actual)
                        self.assertAlmostEqual(actual, scalar_volume(p, r, cfg), places=14)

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
                q = local_coordinates(c, points, source_rotation,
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
        q = local_coordinates(centers[0], points, rotations[0],
                                       centers[2:], rotations[2:])
        np.testing.assert_array_equal(member.uncovered(points, 2, 3),
                                      points[~(np.abs(q) <= 1.).all(axis=-1).any(axis=1)])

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

    def test_unequal_material_volumes_first_cover_and_optional_scoring(self):
        # Separated solids: one shared, one prediction-only, one reference-only.
        # Duplicates of the shared solid contribute nothing after first cover.
        shared = board((0., 0., 0.), (1.3, 2.1, .4), rotation(.3, -.2))
        pred_only = board((5., 0., 0.), (.7, 1.1, .3), rotation(-.2, .4))
        ref_only = board((-5., 0., 0.), (2.3, 1.9, .5), rotation(.1, .5))
        pred = geometry(shared, shared, pred_only)
        ref = geometry(ref_only, shared, shared)
        v = math.prod(shared[1])
        expected = v / math.fsum((v, math.prod(pred_only[1]), math.prod(ref_only[1])))
        cfg = rules(volume_iou=True, volume_samples_per_plate=37, surface_grid_size=3)
        for chunks in (GeometryChunks(), GeometryChunks(8, 2, 3), SMALL):
            with self.subTest(chunks=chunks):
                actual = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                self.assertAlmostEqual(actual["volume_iou"], expected, places=14)
                same = evaluate_geometry(pred, pred, cfg, chunks=chunks)
                self.assertEqual(same["volume_iou"], 1.)
                empty = evaluate_geometry(geometry(), ref, cfg, termination="eos",
                                          chunks=chunks)
                self.assertEqual(empty["geometry_status"], "empty_prediction")
                self.assertEqual(empty["volume_iou"], 0.)
                self.assertIsNone(empty["mean_distance"])
                with patch("rgformer.metrics._volume_integral",
                           side_effect=AssertionError("disabled material integral")):
                    disabled = evaluate_geometry(pred, ref, dict(cfg, volume_iou=False),
                                                 chunks=chunks)
                self.assertEqual(disabled, {k: val for k, val in actual.items()
                                            if k not in ("volume_iou", "material_protocol")})

    def test_unrepresentable_native_material_volume_is_evaluation_failure(self):
        # Surface areas/coordinates are valid; only full volume is outside
        # ordinary positive finite FP64. The disabled option must not use it.
        cfg = rules(volume_iou=True, surface_grid_size=2, volume_samples_per_plate=7)
        cases = (
            board(sizes=(2., 1., 1.e308)),
            board(sizes=(.5, .5, float(np.nextafter(0., 1.)))),
        )
        for solid in cases:
            with self.subTest(sizes=solid[1]):
                doc = geometry(solid)
                surface = evaluate_geometry(doc, doc, dict(cfg, volume_iou=False))
                self.assertEqual(surface["F"], 1.)
                self.assertNotIn("volume_iou", surface)
                with self.assertRaises(GeometryEvaluationError):
                    evaluate_geometry(doc, doc, cfg, chunks=SMALL)

    def test_nonfinite_native_material_union_is_evaluation_failure(self):
        # Both source volumes are positive and individually representable,
        # but the disjoint union overflows. No ratio-only scaled rescue.
        cfg = rules(volume_iou=True, surface_grid_size=2, volume_samples_per_plate=7)
        doc = geometry(board(sizes=(2., 1., 5.e307)),
                       board((4., 0., 0.), (2., 1., 5.e307)))
        self.assertEqual(evaluate_geometry(
            doc, doc, dict(cfg, volume_iou=False))["F"], 1.)
        with self.assertRaises(GeometryEvaluationError):
            evaluate_geometry(doc, doc, cfg, chunks=SMALL)

    def test_material_flat_tiles_matches_independent_rotated_union(self):
        from rgformer import metrics
        rng = np.random.default_rng(20261)
        frame = rotation(.37, -.28)
        points = rng.uniform([-5., -5., -.5], [5., 5., .5], (1031, 3))
        centers = rng.uniform([-4.5, -4.5, -.35], [4.5, 4.5, .35], (95, 3))
        frames = np.stack([rotation(a, b) for a,b in rng.uniform(-.5,.5,(95,2))])
        half = rng.uniform([.18,.18,.12],[.7,.7,.4], (95,3))
        world = points @ frame.T
        # Independent world-frame membership, including the 3D thickness.
        expected = np.zeros(len(points), dtype=bool)
        for c, R, h in zip(centers, frames, half):
            expected |= (np.abs((world-c) @ R) <= h).all(axis=1)
        self.assertTrue(expected.any() and (~expected).any())
        for order in (np.arange(len(centers)), rng.permutation(len(centers))):
            bank = metrics._material_block(
                np.zeros(3), frame, np.array([5.,5.,.5]),
                centers[order], frames[order], half[order])
            np.testing.assert_array_equal(
                metrics._material_block_hits(points, bank, None), expected)
        # Empty points and empty target ranges keep their proper shape.
        np.testing.assert_array_equal(
            metrics._material_block_hits(points[:0], bank, None), expected[:0])
        np.testing.assert_array_equal(
            metrics._material_block_hits(points, tuple(a[:0] for a in bank), None),
            np.zeros(len(points), dtype=bool))






class TestIndependentGeometryCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = self.root / "rules.yaml"
        # Intentionally unusable unrelated configuration: JSON mode ignores
        # training structure and database path, reads only evaluation rules.
        self.cfg.write_text("data: {database: absent.sqlite3}\nmodel: ignored\n"
                            "evaluation: {volume_samples_per_plate: 17}\n",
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
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["evaluation_mode"], "geometry")
        self.assertEqual(result["evaluation_protocol"], "geometry-pair-v1")
        self.assertEqual(result["protocol_relation"], "not_applicable")
        self.assertEqual(result["protocol_differences"], [])
        self.assertIsNone(result["ranking_protocol"])
        self.assertFalse(result["formal_best_eligible"])
        self.assertEqual(result["device"], "cpu")
        self.assertGreaterEqual(result["evaluation_seconds"], result["geometry_seconds"])
        self.assertIs(result["evaluation_rules"]["volume_iou"], True)
        from rgformer.metrics import MATERIAL_PROTOCOL
        self.assertEqual(result["material_protocol"], MATERIAL_PROTOCOL)
        self.assertEqual(result["prediction_plate_count"], 1)
        self.assertEqual(result["eval_integral_seed"], derive_seed(42, "eval_integral"))
        self.assertEqual(result["evaluation_rules"]["volume_samples_per_plate"], 17)
        previous = (self.out/"metrics.json").read_bytes()
        with redirect_stderr(io.StringIO()):
            self.assertEqual(evaluate.main(self.argv()), 1)
        self.assertEqual(previous, (self.out/"metrics.json").read_bytes())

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

    def test_independent_late_scoring_failure_retains_scale(self):
        from rgformer import metrics
        params = read_geometry_json(REF, retain_patches=False).parameters
        cfg = load_json_evaluation_config(self.cfg)
        expected = evaluate_geometry(params, params, cfg)
        with patch.object(metrics, "_volume_integral",
                          side_effect=MemoryError("injected scoring allocation")):
            with self.assertRaises(MemoryError):
                run_json_evaluation(config=self.cfg, prediction=self.pred,
                                    reference=REF, output=self.out)
        got = self.load()
        self.assertGreaterEqual(got["geometry_seconds"], 0.)
        self.assertEqual(got["termination"], "eos")
        self.assertEqual(got["status"], "aborted")
        self.assertEqual(got["geometry_status"], "resource_error")
        self.assertEqual(got["reference_diameter"], expected["reference_diameter"])
        self.assertEqual(got["surface_tolerance"], expected["surface_tolerance"])
        self.assertEqual(got["surface_by_tolerance"],
                         metrics.failed_geometry_metrics(
                             cfg, status="resource_error",
                             scale=metrics.ReferenceScale(
                                 expected["reference_diameter"],
                                 tuple(b["tolerance"] for b in expected["surface_by_tolerance"])))
                         ["surface_by_tolerance"])
        self.assertEqual(got["volume_iou"], 0.)
        self.assertIsNone(got["plate_match"])
        self.assertIsNone(got["mean_distance"])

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
        self.assertEqual(got["status"], "completed")
        self.assertEqual(got["geometry_status"], "generation_failed")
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

    def test_cooperative_json_cancel_retains_actual_reference_scale(self):
        import signal
        import sys
        from rgformer import metrics

        real_volume = metrics._volume_integral

        def interrupted_volume(*args, **kwargs):
            # The real signal handler only sets the cooperative flag. The
            # production integral checks it, after reference/midplane work.
            signal.raise_signal(signal.SIGINT)
            return real_volume(*args, **kwargs)

        previous = signal.getsignal(signal.SIGINT)
        with (patch.object(sys, "argv", ["evaluate.py", *self.argv()]),
              patch.object(metrics, "_volume_integral", side_effect=interrupted_volume)):
            self.assertEqual(evaluate._command_line(), 130)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)
        got = self.load()
        self.assertEqual(got["status"], "cancelled")
        self.assertEqual(got["termination"], "eos")
        self.assertTrue(got["evaluation_cancelled"])
        self.assertGreater(got["reference_diameter"], 0.)
        self.assertEqual(got["F"], 0.)
        self.assertIsNone(got["mean_distance"])
        self.assertFalse(got["formal_best_eligible"])
