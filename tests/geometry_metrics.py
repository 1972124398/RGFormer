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


def near_orthogonal_frames(delta):
    """Right-handed stored frames with a tiny, non-shared normal coupling."""
    a = math.sqrt(.5)
    source = np.array([[.5, -a, .5], [a, 0., -a], [.5, a, .5]])
    target = np.column_stack(([a, 0., a], [delta*a, -1., -delta*a],
                              [a, delta, -a]))
    return source, target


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



def _residual_frames():
    # Fixed binary64 values of rotations about the shared y axis.
    a, b = 0.9323273456060345, 0.361615431964962
    c, d = 0.6137457494888116, 0.7895037396899505
    return (np.array([[a, 0., b], [0., 1., 0.], [-b, 0., a]]),
            np.array([[c, 0., d], [0., 1., 0.], [-d, 0., c]]))


def _exact_stored_projection(center, point, source_frame, target_center, target_frame):
    """Independent rational oracle for the two stored y-axis rotations."""
    from fractions import Fraction
    f = lambda x: Fraction(float(x))
    delta = [f(center[w]) - f(target_center[w]) +
             sum(f(point[i]) * f(source_frame[w, i]) for i in range(3))
             for w in range(3)]
    return [sum(delta[w] * f(target_frame[w, j]) for w in range(3))
            for j in range(3)]


class TestSurfaceMetrics(unittest.TestCase):


    def test_tiny_three_axis_norm_rounds_once_in_surface_scoring(self):
        from decimal import Decimal, localcontext, ROUND_HALF_EVEN
        from itertools import product
        from rgformer import metrics

        unit = float(np.nextafter(0., 1.))
        # Integer-unit Decimal oracle, independent of nested hypot and the
        # production isqrt/midpoint implementation. Cover both rounding
        # directions, signs, and values near the lowest normal binade.
        triples = list(product(range(1, 9), repeat=3))
        rng = np.random.default_rng(126)
        triples.extend(map(tuple, rng.integers(1, 2**52, size=(128, 3)).tolist()))
        triples.extend([(2**52, 1, 1), (2**52-1, 2**51, 2**50)])
        rows = np.asarray(triples, dtype=np.float64) * unit
        rows[::2, 1] *= -1.
        with localcontext() as context:
            context.prec = 100
            expected = np.array([
                int(Decimal(sum(int(x)**2 for x in row)).sqrt()
                    .to_integral_value(rounding=ROUND_HALF_EVEN)) * unit
                for row in triples], dtype=np.float64)
        self.assertTrue(np.all(expected < 2. * np.finfo(np.float64).tiny))
        actual = metrics._norm3(rows)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(metrics._norm3(np.array([unit, -unit, unit])), 2*unit)
        self.assertEqual(metrics._norm3(np.array([2*unit]*3)), 3*unit)
        # Mixed input must leave ordinary distances and zero-axis paths
        # unchanged and support the empty block and scalar cases.
        mixed = np.array([[3., 4., 12.], [unit, unit, 0.],
                          [0., 0., 0.], [unit, unit, unit]])
        original = np.hypot(np.hypot(mixed[:, 0], mixed[:, 1]), mixed[:, 2])
        np.testing.assert_array_equal(metrics._norm3(mixed)[:3], original[:3])
        self.assertEqual(metrics._norm3(mixed)[3], 2*unit)
        self.assertEqual(metrics._norm3(np.empty((0, 3))).shape, (0,))

        # Midpoint of a normal-sized prediction lies beyond BOTH faces
        # of a normal-sized reference and its plane by exactly unit.
        # Earlier center/face compensation supplies the three residuals;
        # the old nested norm reports unit and incorrectly counts a hit.
        cfg = rules(surface_grid_size=1, surface_tolerance_ratio=unit,
                    volume_iou=False)
        for sign in (1., -1.):
            pred = geometry(board((sign*.5, sign*.5, sign*unit),
                                  (.25, .25, .25)))
            ref = geometry(board((-sign*unit, -sign*unit, 0.),
                                 (1., 1., .25)))
            for chunks in (SMALL, GeometryChunks(1024, 64, 64)):
                with self.subTest(sign=sign, chunks=chunks):
                    scored = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                    self.assertEqual(scored["surface_tolerance"], unit)
                    self.assertEqual(scored["Q"], 0.)
                    self.assertEqual(scored["C"], 0.)

    def test_tiny_reference_diameter_rounds_once_with_block_pruning(self):
        from rgformer import metrics

        unit = float(np.nextafter(0., 1.))
        # The maximum corner difference is exactly (2,2,2) quanta;
        # sqrt(12) is strictly between 3 and 3.5, so it rounds to 3.
        # Each half dimension is exactly representable, isolating the
        # shared norm defect from half-size and transform rounding.
        first = board((0., 0., 0.), (2*unit, 2*unit, 2*unit))
        second = board((0., 0., 2*unit), (2*unit, 2*unit, 2*unit))
        ref = geometry(first, second)
        cfg = rules(surface_grid_size=1, surface_tolerance_ratio=1.,
                    volume_iou=False)
        actual = evaluate_geometry(ref, ref, cfg, chunks=SMALL)
        self.assertEqual(actual["reference_diameter"], 3*unit)
        self.assertEqual(actual["surface_tolerance"], 3*unit)
        self.assertEqual(actual["F"], 1.)
        # More than 64 corners forces the actual bounded triangular
        # search; repeated plates do not change the true maximum.
        repeated = geometry(*([second, first]*10))
        plates = metrics._PlateSet.read(repeated, reference=True)
        for chunk in (2, 7, 32, 128):
            with self.subTest(chunk=chunk):
                self.assertEqual(metrics._reference_diameter(plates, chunk), 3*unit)

    def test_wide_exponent_compensation_preserves_subnormal_surface_gap(self):
        from fractions import Fraction
        from rgformer import metrics

        tiny = float(np.nextafter(0., 1.))
        # Verify mixed and unmixed products, bounded-span double rounding,
        # wide-span cancellation, and an ordinary noncandidate value.
        rows = [
            ([1., 1., tiny, tiny], [1., -1., .5, .5]),
            ([1., 1., tiny, tiny], [-1., 1., -.5, -.5]),
            ([tiny, tiny, 0., 0.], [.5, 2.**-55, 0., 0.]),
            ([tiny, tiny, 0., 0.], [-.5, -2.**-55, 0., 0.]),
            ([tiny, tiny, 0., 0.], [.5, -2.**-55, 0., 0.]),
            ([1., 1., 2.**-1000, 0.], [1., -1., 1., 0.]),
            ([1., 2., 3., 0.], [1., 1., 1., 0.]),
        ]
        left, right = (np.array([row[i] for row in rows]) for i in range(2))
        ordinary = np.einsum("bi,bi->b", left, right)
        expected = np.array([float(sum(Fraction(float(a))*Fraction(float(b))
                                       for a, b in zip(x, y)))
                             for x, y in rows])
        np.testing.assert_array_equal(metrics._restore_dot_tails(
            ordinary.copy(), left, right), expected)
        np.testing.assert_array_equal(expected, [tiny, -tiny, tiny, -tiny, 0.,
                                                 2.**-1000, 6.])
        # All operands are the actual stored parameters of proper frames.
        # The center subtraction carries +tiny as its low word. At x=1,
        # y=+tiny and y=-tiny the two midpoint normals are respectively
        # 1.5*tiny and .5*tiny, which round to 2*tiny and zero.
        a = math.sqrt(.5)
        frame = np.array([[0., -a, a], [a, .5, .5], [-a, .5, .5]]).T
        cfg = rules(surface_grid_size=2, surface_tolerance_ratio=tiny,
                    volume_iou=False)
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                center = np.array([0., 0., -sign*a])
                target = np.array([0., -sign*a, -sign*tiny])
                points = np.array([[sign, tiny, 0.], [sign, -tiny, 0.]])
                c, r, ct, rt = metrics._local_transform(
                    center, frame, target[None], np.eye(3)[None], with_tails=True)
                np.testing.assert_array_equal(ct[:, 2], [sign*tiny])
                exact = [_exact_stored_projection(center, p, frame, target,
                                                  np.eye(3)) for p in points]
                expected = [float(abs(q[2])) for q in exact]
                self.assertEqual(sorted(expected), [0., 2*tiny])
                half = np.array([[.5, .5]])
                distances = metrics._surface_distances(points, c, r, half, ct, rt)
                np.testing.assert_array_equal(distances[:, 0], expected)
                pred = geometry(board(center, (4., 4*tiny, 4*tiny), frame))
                ref = geometry(board(target, (1., 1., 2*tiny)))
                for chunks in (GeometryChunks(1, 1, 2), SMALL,
                               GeometryChunks(1024, 64, 64)):
                    actual = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                    self.assertEqual(actual["surface_tolerance"], tiny)
                    self.assertEqual(actual["Q"], .25)


    def test_relative_rotation_residual_reaches_surface_narrow_phase(self):
        from fractions import Fraction
        from rgformer import metrics
        source_frame, target_frame = _residual_frames()
        cfg = rules(surface_grid_size=2, surface_tolerance_ratio=2.**-68,
                    volume_iou=False)
        for power in (-300, 0, 300):
            unit = 2.**power
            for sign in (-1., 1.):
                with self.subTest(power=power, sign=sign):
                    center = -sign * .5 * unit * source_frame[:, 0]
                    points = np.array([[sign*.5, -.25, 0.], [sign*.5, .25, 0.],
                                       [-sign*.5, -.25, 0.], [-sign*.5, .25, 0.]]) * unit
                    zero = np.zeros(3)
                    c, r, ct, rt = metrics._local_transform(
                        center, source_frame, zero[None], target_frame[None],
                        with_tails=True)
                    dot = sum(Fraction(float(x))*Fraction(float(y))
                              for x, y in zip(source_frame[:, 0], target_frame[:, 2]))
                    self.assertEqual(Fraction(float(r[0, 0, 2])) +
                                     Fraction(float(rt[0, 0, 2])), dot)
                    self.assertNotEqual(rt[0, 0, 2], 0.)
                    np.testing.assert_array_equal(rt[0, 1, :], 0.)
                    np.testing.assert_array_equal(rt[0, :, 1], 0.)
                    expected = []
                    for point in points:
                        q = _exact_stored_projection(center, point, source_frame,
                                                     zero, target_frame)
                        self.assertLessEqual(abs(q[0]), Fraction(unit))
                        self.assertLessEqual(abs(q[1]), Fraction(unit))
                        expected.append(float(abs(q[2])))
                    self.assertEqual(expected[:2], [0., 0.])
                    half = np.array([[unit, unit]])
                    distances = metrics._surface_distances(points, c, r, half, ct, rt)
                    np.testing.assert_allclose(distances[:, 0], expected,
                                               rtol=4*np.finfo(np.float64).eps, atol=0.)
                    src = geometry(board(center, (2*unit, unit, .25*unit), source_frame))
                    target = geometry(board(zero, (2*unit, 2*unit, .25*unit), target_frame))
                    for chunks in (SMALL, GeometryChunks(1024, 64, 64)):
                        actual = evaluate_geometry(src, target, cfg, chunks=chunks)
                        self.assertEqual(actual["Q"], .5)
                    # The corrected contact must survive target-block selection.
                    targets = metrics._PlateSet.read(geometry(
                        board((10*unit, 0., 0.), (unit, unit, unit)),
                        board(zero, (2*unit, 2*unit, .25*unit), target_frame),
                        board((-10*unit, 0., 0.), (unit, unit, unit))))
                    source = metrics._PlateSet.read(src)
                    for chunk in (1, 2, 3):
                        search = metrics._SurfaceDistance(source, 0, targets, chunk, None)
                        np.testing.assert_array_equal(search.nearest(points), distances[:, 0])


    def test_center_projection_residual_reaches_surface_narrow_phase(self):
        from fractions import Fraction
        from rgformer import metrics

        # A rounded non-cancelling center difference lies exactly on
        # a face. Verify both signs and the inverse subtraction order,
        # true contact and interior, using the actual stored operands.
        for power in (-300, 0, 300):
            unit = 2.**power
            tiny = unit * 2.**-58
            for sign in (-1., 1.):
                source = np.array([sign*unit, 0., 0.])
                centers = np.array([[-sign*tiny, 0., 0.], [0., 0., 0.],
                                    [sign*tiny, 0., 0.]])
                frames = np.repeat(np.eye(3)[None], 3, axis=0)
                high, relative, tail, relative_tail = metrics._local_transform(
                    source, np.eye(3), centers, frames, with_tails=True)
                expected = np.array([float(abs(Fraction(float(source[0])) -
                    Fraction(float(c[0]))) - Fraction(unit)) for c in centers])
                np.testing.assert_array_equal(high[:, 0], np.full(3, sign*unit))
                np.testing.assert_array_equal(tail[:, 0], sign*expected)
                points = np.zeros((1, 3))
                half = np.full((3, 2), unit)
                residual = metrics._local_box_residual(
                    points, high, relative, half, tail)
                np.testing.assert_array_equal(residual[0, :, 0], expected)
                distances = metrics._surface_distances(
                    points, high, relative, half, tail)
                np.testing.assert_array_equal(distances[0], np.maximum(expected, 0.))
                # Both source-box and tile screens must remain lower
                # bounds when the correction decreases the distance.
                lower, certain = metrics._local_abs_lower(
                    high, relative, np.zeros(3), tail)
                self.assertTrue(certain.all())
                self.assertTrue(np.all(lower[:, 0]-unit <= distances[0]))
                tile = metrics._surface_tile_lower(points, high, relative, half, tail)
                self.assertTrue(np.all(tile <= distances[0]))

                pred = geometry(board(source, (tiny/2, unit, unit/4)))
                ref = geometry(board(centers[0], (2*unit, unit, unit/4)))
                cfg = rules(surface_grid_size=1, surface_tolerance_ratio=2.**-65,
                            volume_iou=False)
                actual = evaluate_geometry(pred, ref, cfg, chunks=SMALL)
                self.assertEqual((actual["C"], actual["Q"], actual["F"]), (0., 0., 0.))
                src = metrics._PlateSet.read(pred)
                dst = metrics._PlateSet.read(geometry(
                    board((4*unit, 0., 0.), (unit, unit, unit/4)),
                    board(centers[0], (2*unit, unit, unit/4)),
                    board((-4*unit, 0., 0.), (unit, unit, unit/4))))
                for block in (1, 2, 3):
                    search = metrics._SurfaceDistance(src, 0, dst, block, None)
                    np.testing.assert_array_equal(search.nearest(points), [tiny])

        # Even with an exact shared-axis permutation, the center dot's
        # product rounding (not just subtraction) can erase a normal gap.
        a = math.sqrt(.5)
        frame = np.array([[a, 0., a], [0., -1., 0.], [a, 0., -a]])
        source_frame = frame[:, [2, 1, 0]].copy()
        source_frame[:, 1] *= -1.
        source = np.array([1.+2.**-52, 0., 0.])
        high, relative, tail, relative_tail = metrics._local_transform(
            source, source_frame, np.zeros((1, 3)), frame[None], with_tails=True)
        point = np.array([[-high[0, 2], 0., 0.]])
        expected = float(Fraction(float(source[0])) * Fraction(a) -
                         Fraction(float(high[0, 2])))
        self.assertNotEqual(expected, 0.)
        self.assertEqual(tail[0, 2], expected)
        actual = metrics._surface_distances(
            point, high, relative, np.full((1, 2), 2.), tail)
        self.assertEqual(actual[0, 0], abs(expected))
        # Exercise the actual source-local midpoint grid, not a
        # replacement scoring routine or artificially injected distance.
        src = metrics._PlateSet.read(geometry(board(
            source, (4*high[0, 2], 1., .25), source_frame)))
        dst = metrics._PlateSet.read(geometry(board(
            (0., 0., 0.), (4., 4., .25), frame)))
        hit, _ = metrics._surface_direction(src, dst, g=2,
            epsilon=abs(expected)/2, chunks=SMALL)
        self.assertEqual(hit, 0.)

    def test_center_subtraction_tails_preserve_normal_gap(self):
        from fractions import Fraction
        from rgformer import metrics

        a = math.sqrt(.5)
        frame = np.array([[a, 0., a], [0., -1., 0.], [a, 0., -a]])

        def exact_projection(source, target, axis):
            return float(sum((Fraction(float(s))-Fraction(float(t))) * Fraction(float(r))
                             for s, t, r in zip(source, target, axis)))

        # The high difference alone is (1, 0, 1) and its normal
        # projection is exactly zero. The original center operands
        # instead imply a signed gap. Test both subtraction orders,
        # signs, different binary units, and the ordinary zero-tail row.
        for power in (-300, 0, 300):
            unit = 2.**power
            tiny = unit * 2.**-60
            source = np.array([unit, 0., unit])
            targets = np.array([[tiny, 0., 0.], [-tiny, 0., 0.],
                                [0., 0., 0.], [unit, 0., unit]])
            rotations = np.repeat(frame[None], len(targets), axis=0)
            expected = [exact_projection(source, target, frame[:, 2])
                        for target in targets]
            saved = targets.copy()
            got, relative = metrics._local_transform(source, frame, targets, rotations)
            np.testing.assert_array_equal(got[:, 2], expected)
            np.testing.assert_array_equal(relative, np.repeat(np.eye(3)[None], len(targets), axis=0))
            np.testing.assert_array_equal(targets, saved)
            ordinary = metrics._center_projection(source-targets, rotations)
            np.testing.assert_array_equal(got[:, :2], ordinary[:, :2])
            self.assertEqual(ordinary[0, 2], 0.)
            self.assertNotEqual(expected[0], 0.)
            for target, expected_gap in zip(targets, expected):
                reverse, _ = metrics._local_transform(target, frame, source[None], frame[None])
                self.assertEqual(reverse[0, 2], -expected_gap)

            size = (4.*unit, 4.*unit, 2.**-64*unit)
            pred = geometry(board(source, size, frame))
            ref = geometry(board(targets[0], size, frame))
            cfg = rules(surface_grid_size=1, surface_tolerance_ratio=2.**-65,
                        volume_iou=False)
            actual = evaluate_geometry(pred, ref, cfg, chunks=SMALL)
            self.assertEqual((actual["C"], actual["Q"], actual["F"]), (0., 0., 0.))
            self.assertEqual(actual["mean_distance"], abs(expected[0]))
            self.assertEqual(actual["mean_normalized_distance"],
                             abs(expected[0])/actual["reference_diameter"])

        # A very wide exponent spread retains the third low term;
        # exact common-center cancellation must still produce zero.
        source = np.array([1., 0., 1.])
        target = np.array([[2.**-1000, 0., 0.]])
        got, _ = metrics._local_transform(source, frame, target, frame[None])
        self.assertEqual(got[0, 2], exact_projection(source, target[0], frame[:, 2]))
        translated = np.array([2.**50, 0., 2.**50])
        got, _ = metrics._local_transform(translated+source, frame,
                                          translated[None], frame[None])
        self.assertEqual(got[0, 2], 0.)

        # Nonzero product low words and subtraction low words must be
        # summed together, not rounded in two independent projections.
        frame2 = np.array([[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]])
        source = np.array([1.1, 0., -.825])
        target = np.array([[2.**-60, 0., 0.]])
        got, _ = metrics._local_transform(source, frame2, target, frame2[None])
        self.assertEqual(got[0, 2], exact_projection(source, target[0], frame2[:, 2]))

    def test_local_projection_tails_preserve_normal_and_face_distances(self):
        from fractions import Fraction
        from rgformer import metrics

        def exact_dot(p, r):
            return sum(Fraction(float(x))*Fraction(float(y))
                       for x, y in zip(p, r))

        # A true stored rotation; its two rounded products coincide,
        # but the exact difference is not zero.
        S = np.array([[.8, 0., -.6], [0., 1., 0.], [.6, 0., .8]])
        for power in (-300, 0, 300):
            unit = 2.**power
            for sign in (-1., 1.):
                point = sign * unit * np.array([[1.1, 0., -.825]])
                expected = float(exact_dot(point[0], S[2]))
                self.assertNotEqual(expected, 0.)
                relative = S.T[None].copy()
                original = relative.copy()
                actual = metrics._local_box_residual(
                    point, np.zeros((1, 3)), relative, np.array([[8., 8.]])*unit)
                self.assertEqual(actual[0, 0, 2], expected)
                np.testing.assert_array_equal(relative, original)

                # Normal projection + center cancellation, including a
                # sign crossing at a very thin *material* face.
                point = sign * unit * np.array([[1.1, 0., 0.]])
                shift = np.array([[0., 0., -(point[0, 0]*.6)]])
                normal = exact_dot(point[0], S[2])+Fraction(float(shift[0, 2]))
                self.assertNotEqual(normal, 0)
                face = abs(float(normal)) / 4
                actual = metrics._local_box_residual(
                    point, shift, relative, np.array([[8.*unit, 8.*unit, face]]))
                self.assertEqual(actual[0, 0, 2],
                                 float(abs(normal)-Fraction(face)))

            # Real surface grids, normal separation at two of four
            # source samples. No threshold inflation or world round-trip.
            x = 1.1*unit
            pred = geometry(board((0., 0., -x*.6),
                                  (4*x, 2*unit, 2.**-65*unit), S))
            ref = geometry(board(sizes=(8*unit, 8*unit, 2.**-65*unit)))
            cfg = rules(surface_grid_size=2, surface_tolerance_ratio=2.**-64)
            for chunks in (SMALL, GeometryChunks()):
                got = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                self.assertEqual((got["C"], got["Q"], got["F"]), (0., 0., 0.))
                self.assertEqual(got["geometry_status"], "scored")
                delta, rot = metrics._local_transform(
                    pred["center"][0], S, ref["center"], ref["rotation"])
                sample = np.array([[x, -.5*unit, 0.], [x, .5*unit, 0.]])
                expected = abs(float(Fraction(x)*Fraction(.6)-Fraction(x*.6)))
                actual = metrics._surface_distances(
                    sample, delta, rot, ref["extent"]*.5)
                np.testing.assert_array_equal(actual[:, 0], [expected, expected])

            # In-plane rotation: both signed x faces of a very narrow
            # rectangle are rounded to contact by the ordinary projection.
            R = np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])
            pred = geometry(board(sizes=(4*x, 2.**-65*unit, 2.**-65*unit),
                                  rotation=R))
            ref = geometry(board(sizes=(2*(x*.8), 8*unit, 2.**-65*unit)))
            cfg = rules(surface_grid_size=2, surface_tolerance_ratio=2.**-63)
            local = np.array([[sx*x, sy*2.**-67*unit, 0.]
                              for sx in (-1., 1.) for sy in (-1., 1.)])
            expected = [float(abs(exact_dot(p, R[0]))-Fraction(x*.8)) for p in local]
            self.assertTrue(all(v > 0. for v in expected))
            for chunks in (SMALL, GeometryChunks()):
                got = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                self.assertEqual(got["Q"], 0.)
                actual = metrics._surface_distances(
                    local, np.zeros((1, 3)), R.T[None], ref["extent"]*.5)
                np.testing.assert_array_equal(actual[:, 0], expected)

        # Shared frames must retain their exact axis identity and ordinary
        # noncompeting distances; no new correction on those rows.
        local = np.array([[.25, -.5, .75], [0., 0., 0.]])
        center = np.array([[.25, .5, -.75]])
        half = np.ones((1, 3))
        expected = np.abs(local[:, None]+center)-half
        np.testing.assert_array_equal(metrics._local_box_residual(
            local, center, np.eye(3)[None], half), expected)

    def test_relative_rotation_cancellation_preserves_thin_axis_coupling(self):
        from fractions import Fraction
        from rgformer import metrics

        # Exact sums of the *stored* coefficients, not a fitted rotation
        # or a world-coordinate round trip.
        def dot(u, v):
            return float(sum(Fraction(float(x))*Fraction(float(y))
                             for x, y in zip(u, v)))

        for power in (-60, -450, -1000):
            for sign in (-1., 1.):
                S, T = near_orthogonal_frames(sign*2.**power)
                # A D4-equivalent target: swap planar axes, reverse normal.
                P = T[:, [1, 0, 2]].copy()
                P[:, 2] *= -1.
                targets = np.stack((T, P, S))
                before = targets.copy()
                actual = metrics._relative_frame(S, targets)
                for i, frame in enumerate((T, P)):
                    for source_axis in (0, 2):
                        expected = dot(S[:, source_axis], frame[:, 2])
                        self.assertNotEqual(expected, 0.)
                        self.assertEqual(actual[i, source_axis, 2], expected)
                    for target_axis in (0, 1):
                        self.assertEqual(actual[i, 1, target_axis],
                                         dot(S[:, 1], frame[:, target_axis]))
                    # Ordinary large couplings must remain unchanged.
                    ordinary = np.einsum("wi,wj->ij", S, frame)
                    large = np.abs(ordinary) > 1.e-12
                    np.testing.assert_array_equal(actual[i][large], ordinary[large])
                # Shared-axis override is stronger than stored dot tails.
                np.testing.assert_array_equal(actual[2], np.eye(3))
                np.testing.assert_array_equal(targets, before)

        # Individual products can round identically even when their
        # mathematical difference is nonzero. These are stored sin/cos
        # coefficients of two adjacent binary64 angles, sharing z exactly.
        c, s = .9810389403319842, .1938107261022916
        s2 = .19381072610229164
        S2 = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        T2 = np.array([[c, -s2, 0.], [s2, c, 0.], [0., 0., 1.]])
        expected = dot(S2[:, 0], T2[:, 1])
        self.assertNotEqual(expected, 0.)
        actual = metrics._relative_frame(S2, T2[None])[0]
        self.assertEqual(actual[0, 1], expected)
        np.testing.assert_array_equal(actual[2], [0., 0., 1.])
        np.testing.assert_array_equal(actual[:, 2], [0., 0., 1.])

        # Real midplane points: x samples ±1 would all be reported
        # within tolerance if the tiny normal coupling were erased.
        for power in (-300, 0, 300):
            unit = 2.**power
            S, T = near_orthogonal_frames(2.**-60)
            pred = geometry(board(sizes=(4*unit, 2.**-65*unit,
                                         2.**-65*unit), rotation=S))
            ref = geometry(board(sizes=(8*unit, 8*unit, 2.**-64*unit),
                                 rotation=T))
            cfg = rules(surface_grid_size=2, surface_tolerance_ratio=2.**-68)
            src, dst = map(metrics._PlateSet.read, (pred, ref))
            normal_x = dot(S[:, 0], T[:, 2])
            normal_y = dot(S[:, 1], T[:, 2])
            expected_mean = math.fsum(abs(x*unit*normal_x + y*unit*normal_y)
                                      for x in (-1., 1.)
                                      for y in (-2.**-67, 2.**-67))/4
            for chunks in (SMALL, GeometryChunks()):
                coverage, distance = metrics._surface_direction(
                    src, dst, g=2, epsilon=2.**-65*unit, chunks=chunks)
                self.assertEqual(coverage, 0.)
                self.assertAlmostEqual(math.ldexp(*distance)/expected_mean, 1.,
                                       places=14)
                got = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                self.assertEqual((got["C"], got["Q"], got["F"]), (0., 0., 0.))
                self.assertEqual(got["geometry_status"], "scored")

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

    def test_center_projection_cancellation_preserves_normal_gap(self):
        from fractions import Fraction
        from rgformer import metrics

        a = math.sqrt(.5)
        # Exact cancelling x/z contributions and a real y contribution.
        R = np.array([[a, .5, .5], [0., -a, a], [a, -.5, -.5]])
        R2 = np.array([[a, 0., a], [0., -1., 0.], [a, 0., -a]])
        # The second frame also exercises rounding inside a product,
        # rather than only cancellation in the sum of rounded products.
        for exponent in (-450, 0, 450):
            unit = math.ldexp(1., exponent)
            vectors = np.array([[unit, math.ldexp(unit, -60), unit],
                                [unit, -math.ldexp(unit, -60), unit],
                                [math.nextafter(unit, math.inf), 0., unit],
                                [unit, 0., unit]])
            frames = np.stack((R, R, R2, R2))
            for sign in (-1., 1.):
                values = vectors * sign
                exact = np.array([float(sum(
                    Fraction(x)*Fraction(y) for x, y in zip(d, frame[:, 2])))
                    for d, frame in zip(values, frames)])
                got = metrics._center_projection(values, frames)
                np.testing.assert_array_equal(got[:, 2], exact)
                # The ordinary large tangential component is unchanged.
                old = np.einsum("bi,bij->bj", values, frames)
                np.testing.assert_array_equal(got[:, 0], old[:, 0])

        # A small third product far below the common binary working
        # exponent must not vanish when the two leading products cancel.
        wide = np.array([[1., 2.**-1000, 1.]])
        self.assertEqual(metrics._center_projection(wide, R[None])[0, 2],
                         a*2.**-1000)
        # Actual shared-frame narrow phase and full two-way area scoring.
        gap = a*2.**-60
        ref = geometry(board(sizes=(4., 4., gap/2), rotation=R))
        pred = geometry(board((1., 2.**-60, 1.), (4., 4., gap/2), R))
        cfg = rules(surface_grid_size=1,
                    surface_tolerance_ratio=gap/(2*math.hypot(4., 4.)))
        source, target = map(metrics._PlateSet.read, (pred, ref))
        center, relative = metrics._local_transform(
            source.center[0], source.rotation[0], target.center, target.rotation)
        self.assertEqual(center[0, 2], gap)
        local = np.zeros((1, 3))
        distance = metrics._surface_distances(local, center, relative,
                                             target.extent*.5)
        self.assertEqual(distance[0, 0], gap)
        for chunks in (SMALL, GeometryChunks()):
            got = evaluate_geometry(pred, ref, cfg, chunks=chunks)
            self.assertEqual((got["C"], got["Q"], got["F"]), (0., 0., 0.))
            self.assertEqual(got["mean_distance"], gap)
            self.assertAlmostEqual(got["mean_normalized_distance"] /
                                   (gap/math.hypot(4., 4.)), 1.)

    def test_rounded_face_contact_preserves_positive_surface_distance(self):
        from fractions import Fraction
        from rgformer import metrics

        # The source is a real positive-area rectangle centred on a target
        # edge. Its samples lie on both sides of the edge, although their
        # absolute target coordinates all round to the same face.
        for power in (-450, 0, 450):
            unit = math.ldexp(1., power)
            tiny = math.ldexp(unit, -56)
            local = np.array([[-tiny/4, 0., 0.], [0., 0., 0.],
                              [tiny/4, 0., 0.]])
            # Signed faces and an exact signed axis permutation: correction
            # must follow the target axis, not the source coordinate sign.
            for sign in (-1., 1.):
                for swapped in (False, True):
                    R = np.eye(3)
                    if swapped:
                        R = R[:, [1, 0, 2]]
                        R[:, 2] *= -1.
                    center = np.array([sign*unit, 0., 0.])
                    source = metrics._PlateSet.read(geometry(board(
                        center, (tiny, tiny, tiny))))
                    target = metrics._PlateSet.read(geometry(
                        board(sizes=(2*unit, 2*unit, 2*unit), rotation=R),
                        board((4*unit, 0., 0.),
                              (unit, unit, unit), R)))
                    c, r = metrics._local_transform(
                        source.center[0], source.rotation[0],
                        target.center, target.rotation)
                    half = target.extent * .5
                    expected = np.array([
                        float(max(Fraction(0), abs(Fraction(sign*unit)
                              + Fraction(x)) - Fraction(unit)))
                        for x in local[:, 0]])
                    with self.subTest(power=power, sign=sign, swapped=swapped):
                        got = metrics._surface_distances(local, c[:1], r[:1], half[:1])
                        np.testing.assert_array_equal(got[:, 0], expected)
                        # The same corrected narrow phase is consumed by the
                        # original whole-board and point-tile bound searches.
                        for chunk in (1, 2):
                            search = metrics._SurfaceDistance(source, 0, target, chunk, None)
                            np.testing.assert_array_equal(search.nearest(local), expected)
                        bound = metrics._surface_tile_lower(local, c, r, half)
                        self.assertTrue(np.all(bound <=
                            metrics._surface_distances(local, c, r, half).min(axis=0)))

        tiny = 2.**-56
        points = np.array([[1., 0., 0.], [-1., 0., 0.],
                           [2., 0., 0.], [0., 0., 0.]])
        got = metrics._surface_distances(
            points, np.array([[tiny/4, 0., 0.]]),
            np.eye(3)[None], np.ones((1, 2)))
        np.testing.assert_array_equal(got[:, 0], [tiny/4, 0., 1., 0.])

        ref = geometry(board((1., 0., 0.), (tiny, tiny, tiny)))
        pred = geometry(board(sizes=(2., 2., 2.)))
        cfg = rules(surface_grid_size=2, surface_tolerance_ratio=.01,
                    volume_iou=False)
        # C must distinguish the two strictly outside midpoint samples;
        # the rounded contact was formerly counted as a zero distance.
        for chunks in (SMALL, GeometryChunks()):
            scored = evaluate_geometry(pred, ref, cfg, chunks=chunks)
            self.assertEqual(scored["C"], .5)
            self.assertEqual(scored["geometry_status"], "scored")
        source = metrics._PlateSet.read(ref)
        target = metrics._PlateSet.read(pred)
        coverage, distance_parts = metrics._surface_direction(
            source, target, g=2, epsilon=tiny*.01, chunks=SMALL)
        self.assertEqual(coverage, .5)
        self.assertEqual(math.ldexp(*distance_parts), tiny/8)

    def test_surface_dense_default_workspaces_preserve_reached_minimum(self):
        from rgformer import metrics
        rng = np.random.Generator(np.random.PCG64(343))
        n = 128
        points = rng.uniform(-.9, .9, (1024, 3))
        points[:, 2] = 0.
        centers = rng.uniform(-.2, .2, (n, 3))
        frames = np.array([rotation(.12+j*.003, -.2+j*.002) for j in range(n)])
        c, r, ct, rt = metrics._local_transform(
            np.zeros(3), rotation(.37, -.64), centers, frames, with_tails=True)
        h = np.ones((n, 2))
        self.assertTrue(np.any(rt != 0.))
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
            cc, rr, cct, rrt = c.copy(), r.copy(), ct.copy(), rt.copy()
            if mixed:
                cc[-1] = [np.finfo(np.float64).max, 0., 0.]
                rr[-1] = np.eye(3)
                cct[-1] = 0.
                rrt[-1] = 0.
            bank = cc, rr, h, cct, rrt
            lower = metrics._surface_tile_lower(points, *bank)
            self.assertEqual(bool(np.isneginf(lower).any()), mixed)
            self.assertTrue((lower <= upper.max()).all())
            expected = np.minimum(upper, original(points, *bank).min(axis=1))
            self.assertTrue((expected < upper).all())
            calls.clear()
            with patch.object(metrics, "_surface_distances", new=observe):
                actual = metrics._surface_block_minimum(
                    points, upper.copy(), cc, rr, h, None, cct, rrt)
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
        ct, rt = np.zeros_like(c), np.zeros_like(r)
        ct[1, 0] = 2.**-58
        rt[2, 0, 0] = -2.**-58
        points[0] = [.12, 0., 0.]
        original = metrics._surface_distances
        calls = []
        def observe(p, center, *args):
            calls.append((len(p), len(center)))
            return original(p, center, *args)
        budget = 97
        with (patch.object(metrics, "_SURFACE_DENSE_MAX_PAIRS", budget),
              patch.object(metrics, "_surface_distances", new=observe)):
            # Both the ordinary optional-tail interface and the five-word
            # path traverse the same pairs, including already zero minima.
            for ctail, rtail in ((None, None), (ct, rt)):
                calls.clear()
                current = np.full(len(points), .5)
                expected = np.minimum(current, original(
                    points, c, r, h, ctail, rtail).min(axis=1))
                actual = metrics._surface_block_minimum(
                    points, current, c, r, h, None, ctail, rtail)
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
                    points, current, c, r, h, lambda: len(calls) >= 2, ct, rt)
            self.assertEqual(len(calls), 2)
            np.testing.assert_array_equal(current, .5)

            # A far reached target can fail even after an earlier exact
            # zero. Do not publish an incomplete dense minimum.
            c[-1] = [1.275e308, 1.275e308, 0.]
            calls.clear()
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                with self.assertRaisesRegex(GeometryEvaluationError, "finite rectangle distance"):
                    metrics._surface_block_minimum(
                        points, current, c, r, h, None, ct, rt)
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
                        points, current, c, r, h, None, ct, rt)
            self.assertGreater(len(calls), 1)
            np.testing.assert_array_equal(current, .5)
            self.assertLessEqual(max(a*b for a,b in calls), budget)

    def test_surface_dense_slabs_preserve_single_seed_and_compensated_contacts(self):
        from rgformer import metrics
        points = np.zeros((35, 3))
        points[:, 0] = np.resize([1., -1., 0.], len(points))
        c = np.array([[0., 0., 0.], [0., 0., 2.**-57]])
        r = np.repeat(np.eye(3)[None], 2, axis=0)
        h = np.ones((2, 2))
        ct = np.zeros_like(c)
        ct[0, 0] = 2.**-58
        rt = np.zeros_like(r)
        rt[0, 0, 0] = 2.**-59
        bank = c, r, h, ct, rt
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
                points, np.full(len(points), np.inf), c, r, h, None, ct, rt)
            np.testing.assert_array_equal(actual.view(np.uint64),
                                          expected.view(np.uint64))
            self.assertLessEqual(max(a*b for a,b in calls), 13)
            self.assertEqual(sum(a*b for a,b in calls), len(points)*2)

            # Real single-target _SurfaceDistance seed (no other blocks).
            source = metrics._PlateSet.read(geometry(board()))
            target = metrics._PlateSet.read(geometry(
                board((.1, -.2, .3), (2., 2., .25), rotation(.2, -.3))))
            search = metrics._SurfaceDistance(source, 0, target, 128, None)
            c0,r0,h0,ct0,rt0 = search._get_block(0)
            expected_seed = original(points, c0,r0,h0,ct0,rt0)[:, 0]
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
                            c0, r0, h0, bound, ct, rt = b
                            distances = metrics._surface_distances(uv, c0, r0, h0, ct, rt)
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
        for c, r, h, _, ct, rt in search.blocks:
            np.minimum(exact, original(local, c, r, h, ct, rt).min(axis=1),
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
        c, r, h, _, ct, rt = search.blocks[0]
        expected = original(points, c, r, h, ct, rt).min(axis=1)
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

        def old_source(c, r, h, source_half, ct, rt):
            lower, certain = metrics._local_abs_lower(c,r,source_half,ct,rt)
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
        c,r,h,_,ct,rt = search.blocks[0]
        dense = original(points,c,r,h,ct,rt).min(axis=1)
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
        c,r,h,_,ct,rt = search.blocks[0]
        dense = original(points,c,r,h,ct,rt).min(axis=1)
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

    def test_surface_dense_query_interval_keeps_compensated_and_uncertain_rows(self):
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
        c,r,ct,rt = metrics._local_transform(
            np.zeros(3),frame,centers,rotations,with_tails=True)
        h = np.ones((len(c),2))
        self.assertTrue(np.any(rt != 0.))
        upper = np.full(len(local),.25)
        original = metrics._surface_distances
        expected = np.minimum(upper,original(local,c,r,h,ct,rt).min(axis=1))
        pairs = []
        def observe(p,c,r,h,*args):
            pairs.append(len(p)*len(h))
            return original(p,c,r,h,*args)
        with patch.object(metrics,"_surface_distances",new=observe):
            actual = metrics._surface_block_minimum(
                local,upper.copy(),c,r,h,None,ct,rt)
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
                c,r,ct,rt = metrics._local_transform(
                    np.zeros(3),frame,centers,frames,with_tails=True)
                h = np.full((len(c),2),.03*scale)
                old,lower = metrics._surface_source_lower(c,r,h,source_half,ct,rt)
                actual = metrics._surface_distances(local,c,r,h,ct,rt)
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
            c,r,ct,rt = metrics._local_transform(
                np.zeros(3),R,centers,frames,with_tails=True)
            h = np.full((len(centers),2),.03*scale)
            lower = metrics._surface_tile_lower(local,c,r,h,ct,rt)
            self.assertIsNotNone(lower)
            actual = metrics._surface_distances(local,c,r,h,ct,rt)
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
            center_local, relative, ct, rt = metrics._local_transform(
                src.center[0],src.rotation[0],target.center,target.rotation,
                with_tails=True)
            half = target.extent * .5
            uv = rng.uniform(-.2,.2,(32,3)) * scale
            uv[:,2] = 0.
            uv[0,:2] = -0.
            lower = metrics._surface_tile_lower(uv,center_local,relative,half,ct,rt)
            with self.subTest(exponent=exponent):
                self.assertIsNotNone(lower)
                actual = metrics._surface_distances(uv,center_local,relative,half,ct,rt)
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
        c0, r0, ct, rt = metrics._local_transform(src.center[0],src.rotation[0],
                                          target.center,target.rotation,with_tails=True)
        self.assertTrue(np.any(rt != 0.))
        h0 = target.extent*.5
        local = rng.uniform(-1.,1.,(256,3))*np.array([1.,.25,0.])
        local[0] = 0.
        upper = np.full(len(local),2.)
        exhaustive = np.minimum(upper,metrics._surface_distances(
            local,c0,r0,h0,ct,rt).min(axis=1))
        with patch.object(metrics,"_surface_tile_lower",
                          wraps=metrics._surface_tile_lower) as screen:
            actual = metrics._surface_block_minimum(
                local,upper.copy(),c0,r0,h0,None,ct,rt)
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
            for c,r,h,_,tail,rtail in search.blocks:
                np.minimum(exhaustive,original(points,c,r,h,tail,rtail).min(axis=1),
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
        c, r, ct, rt = metrics._local_transform(
            source.center[0], R, target.center, target.rotation, with_tails=True)
        h = target.extent * .5
        self.assertTrue(np.any(rt != 0.))
        self.assertTrue(np.any(ct != 0.))
        bank = c, r, h, ct, rt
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
                    points, upper.copy(), *bank[:3], None, *bank[3:])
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
        ct = np.zeros_like(c)
        rt = np.zeros_like(r)
        bank = c, r, h, ct, rt
        upper = np.full(len(points), .25)
        with (patch.object(metrics.np, "argsort", wraps=np.argsort) as sort,
              patch.object(metrics, "_surface_tile_lower",
                           wraps=metrics._surface_tile_lower) as screen,
              patch.object(metrics, "_surface_distances",
                           wraps=metrics._surface_distances) as narrow):
            actual = metrics._surface_block_minimum(
                points, upper.copy(), *bank[:3], None, *bank[3:])
        np.testing.assert_array_equal(actual, upper)
        self.assertEqual(screen.call_count, 1)
        self.assertEqual(sort.call_count, 0)
        self.assertEqual(narrow.call_count, 0)

        # Preserve equality at the actual outward bound, not just strictly
        # closer candidates. The two compensation words travel together
        # through a partial bank on an odd partition.
        c[0:3] = [-1., 0., 0.]
        h[0:3] = .25
        ct[0, 0] = 2.**-58
        rt[1, 0, 0] = 2.**-58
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
            np.testing.assert_array_equal(child[3], ct[:3])
            np.testing.assert_array_equal(child[4], rt[:3])
        np.testing.assert_array_equal(np.sort(np.concatenate([ids for ids, _ in leaves])),
                                      np.arange(len(points)))
        expected = np.minimum(upper, metrics._surface_distances(points, *bank).min(axis=1))
        np.testing.assert_array_equal(metrics._surface_block_minimum(
            points, upper.copy(), *bank[:3], None, *bank[3:]), expected)

        # One uncertain row must survive every parent/leaf screen.
        # The independently certified distant rows need not follow it.
        c[:] = [0., 0., 2.]
        c[-1] = [np.finfo(np.float64).max, 0., 2.]
        ct.fill(0.)
        rt.fill(0.)
        upper.fill(.25)
        lower = metrics._surface_tile_lower(points, *bank)
        self.assertTrue(np.all(lower[:-1] > upper[0]))
        self.assertEqual(lower[-1], -np.inf)
        with (np.errstate(over="raise", invalid="raise", under="ignore"),
              patch.object(metrics, "_surface_distances",
                           wraps=metrics._surface_distances) as narrow):
            actual = metrics._surface_block_minimum(
                points, upper.copy(), *bank[:3], None, *bank[3:])
        np.testing.assert_array_equal(actual, upper)
        self.assertEqual(sum(len(call.args[0]) * len(call.args[1])
                             for call in narrow.call_args_list), len(points))

        # A real overflowing local coordinate in a reached row must fail.
        c[-1, 0] = 1.3e308
        wide = np.column_stack((np.linspace(-8.e307, 8.e307, len(points)),
                                np.zeros((len(points), 2))))
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            with self.assertRaises((FloatingPointError, GeometryEvaluationError)):
                metrics._surface_block_minimum(wide, upper.copy(), *bank[:3],
                                               None, *bank[3:])

        # Cancellation immediately after an all-reject parent screen must
        # propagate even though no sort or narrow phase would follow.
        c[:] = [0., 0., 2.]
        with patch.object(metrics, "_surface_tile_lower",
                          wraps=metrics._surface_tile_lower) as screen:
            with self.assertRaisesRegex(KeyboardInterrupt, "geometry evaluation cancelled"):
                metrics._surface_block_minimum(
                    points, upper.copy(), *bank[:3], lambda: screen.call_count > 0,
                    *bank[3:])

    def test_surface_mixed_certificates_preserve_full_uncertain_leaf(self):
        from rgformer import metrics

        # Use real local transforms, including rotation compensation,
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
        c, r, ct, rt = metrics._local_transform(
            np.zeros(3), frame, centers, rotations, with_tails=True)
        h = np.full((len(c), 2), .04)
        self.assertTrue(np.any(rt))
        # Keep a real near rectangle and two uncertain rows in distinct
        # positions. The near rectangle can improve nonzero minima.
        c[17] = [0., 0., .01]
        c[3] = [np.finfo(np.float64).max, 0., 0.]
        c[102] = [-np.finfo(np.float64).max, 0., 0.]
        # A large local rectangle keeps the competitive row in every leaf;
        # the other small rectangles still admit the spatial tree.
        h[17] = 2.
        ct[17] = [2.**-58, 0., 0.]
        bank = c, r, h, ct, rt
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
                # misalign the five arrays while compacting the bank.
                for a, b in zip(candidate, bank):
                    np.testing.assert_array_equal(a, b[[3, 17, 102]])
                seen.extend(p.copy())
                return original(p, *candidate)
            with patch.object(metrics, "_surface_distances", new=observe):
                actual = metrics._surface_block_minimum(
                    points, upper.copy(), *bank[:3], None, *bank[3:])
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        np.testing.assert_array_equal(
            np.array(sorted(map(tuple, seen))), np.array(sorted(map(tuple, points))))

        # An uncertain row whose exact coordinate norm really overflows
        # must still raise, even when a point already has a zero minimum.
        c[3] = [1.275e308, 1.275e308, 0.]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            with self.assertRaisesRegex(GeometryEvaluationError, "finite rectangle distance"):
                metrics._surface_block_minimum(
                    points, np.zeros(len(points)), *bank[:3], None, *bank[3:])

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
        c, r, h, _, ct, rt = search.blocks[0]
        bank = c, r, h, ct, rt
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

    def test_surface_certified_upper_bands_reduce_leaf_pairs_and_keep_tails(self):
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
        c, r, ct, rt = metrics._local_transform(
            source.center[0], frame, target.center, target.rotation, with_tails=True)
        h = target.extent * .5
        bank = c, r, h, ct, rt
        self.assertTrue(np.any(ct))
        self.assertTrue(np.any(rt))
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
                    points, upper.copy(), *bank[:3], None, *bank[3:])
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
        bank = c, r, h, None, None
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
        c, r, h, _, ct, rt = search.blocks[0]
        bank = c, r, h, ct, rt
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
        c, r, h, _, ct, rt = search.blocks[0]
        bank = c, r, h, ct, rt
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

    def test_surface_upper_refinement_preserves_compensation_and_cancel(self):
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
        c, r, ct, rt = metrics._local_transform(
            source.center[0], frame, target.center, target.rotation, with_tails=True)
        bank = c, r, target.extent*.5, ct, rt
        self.assertTrue(np.any(ct))
        self.assertTrue(np.any(rt))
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
        bank = c, r, h, None, None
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
        c, r, h, _, ct, rt = search.blocks[0]
        kernel = metrics._surface_distances
        expected = kernel(points, c, r, h, ct, rt).min(axis=1)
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
        c, r, h, _, ct, rt = search.blocks[0]
        self.assertTrue(np.any(ct))
        self.assertTrue(np.any(rt))
        expected = kernel(points, c, r, h, ct, rt).min(axis=1)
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
                for c, R, h, _, ct, rt in eager.blocks:
                    direct = metrics._surface_distances(points, c, R, h, ct, rt)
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
    def _unpruned_reference_diameter(params):
        """EC-34 relative-corner formula, exhaustively evaluated for small sets."""
        signs = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        uv = params["extent"][:, None, :] * .5 * signs[None]
        offsets = np.einsum("nki,nji->nkj", uv,
                            params["rotation"][:, :, :2]).reshape(-1, 3)
        centers = np.repeat(params["center"], 4, axis=0)
        delta = (offsets[:, None] - offsets[None]) + (centers[:, None] - centers[None])
        return float(np.hypot(np.hypot(delta[..., 0], delta[..., 1]),
                              delta[..., 2]).max())

    def test_reference_diameter_pruning_preserves_exhaustive_corner_maximum(self):
        from rgformer import metrics
        rng = np.random.default_rng(3501)
        plates = [board(tuple(rng.normal(size=3)), tuple(rng.uniform(.05, 2., size=3)),
                        rotation(*rng.uniform(-2., 2., size=2))) for _ in range(35)]
        # Include a D4-equivalent swapped frame and exact duplicates.
        c, size, R = plates[7]
        equivalent = R[:, [1, 0, 2]].copy()
        equivalent[:, 2] *= -1
        plates.extend([board(c, (size[1], size[0], size[2]), equivalent), plates[7]])
        base = geometry(*plates)
        # Separate center/offset arithmetic also at large common translations
        # with sub-ULP dimensions, and at extreme but finite binary scales.
        cases = [base]
        for exponent in (-1070, -450, 450, 970):
            params = {k: v.copy() for k, v in base.items()}
            for k in ("center", "extent", "thickness"):
                params[k] = np.ldexp(params[k], exponent)
            # Very small positive dimensions must remain positive.
            params["extent"] = np.maximum(params["extent"], np.nextafter(0., 1.))
            params["thickness"] = np.maximum(params["thickness"], np.nextafter(0., 1.))
            cases.append(params)
        common = {k: v.copy() for k, v in base.items()}
        common["center"][:] = [2.**500, -2.**499, 2.**498]
        cases.append(common)
        perm = rng.permutation(len(plates))
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for i, case in enumerate(cases):
                want = self._unpruned_reference_diameter(case)
                self.assertGreater(want, 0.)
                for ordered in (case, {k: v[perm] for k, v in case.items()}):
                    ref = metrics._PlateSet.read(ordered, reference=True)
                    for chunk in (1, 7, 16, 64, 512):
                        with self.subTest(case=i, chunk=chunk):
                            self.assertEqual(metrics._reference_diameter(ref, chunk), want)
        # The production public entry must retain the exact same diameter
        # and tolerance, even when a generation failed and is not scored.
        expected = self._unpruned_reference_diameter(base)
        cfg = rules(surface_grid_size=2)
        result = evaluate_geometry(geometry(), base, cfg, termination="timeout",
                                   chunks=GeometryChunks(corners=16))
        self.assertEqual(result["reference_diameter"], expected)
        self.assertEqual(result["surface_tolerance"],
                         expected * cfg["surface_tolerance_ratio"])
        self.assertEqual(result["geometry_status"], "generation_failed")

    def test_reference_diameter_uncertain_bounds_use_exact_narrow_phase(self):
        from rgformer import metrics
        # A bounding box may combine mutually exclusive axis extrema.
        # Actual axis-cluster separations fit, but the box diagonal does not.
        fmax = np.finfo(np.float64).max
        high = fmax * .7
        size = (2.**970, 2.**969, 2.**968)
        plates = [board((0., 0., 0.), size)]
        for axis in range(3):
            center = np.zeros(3)
            center[axis] = high
            plates.extend(board(center, size, rotation(.2*i, .1*i))
                          for i in range(8))
        params = geometry(*plates)
        ref = metrics._PlateSet.read(params, reference=True)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            expected = self._unpruned_reference_diameter(params)
            self.assertTrue(math.isfinite(expected))
            original_upper = metrics._corner_block_upper
            uncertain = [0]

            def tracked_upper(left, right):
                upper = original_upper(left, right)
                uncertain[0] += np.count_nonzero(np.isinf(upper))
                return upper

            with patch.object(metrics, "_corner_block_upper", tracked_upper):
                self.assertEqual(metrics._reference_diameter(ref, 13), expected)
            self.assertGreater(uncertain[0], 0)
            # If the exact arithmetic really overflows, it is still an error,
            # not an approximate finite diameter accepted by pruning.
            invalid = {k: v.copy() for k, v in params.items()}
            invalid["center"][-1] = [-high, 0., 0.]
            bad = metrics._PlateSet.read(invalid, reference=True)
            with self.assertRaises(GeometryEvaluationError):
                metrics._reference_diameter(bad, 13)
            # Direct interval comparison on near-cancelling center/offset
            # pairs: separate extrema must bound the original rounded sum.
            left_c = np.array([[2.**500, 0., 0.], [2.**500, 2.**-450, 0.]])
            left_o = np.array([[-2.**499, 2.**-450, 0.], [-2.**499, 0., 0.]])
            right_c = np.array([[2.**499, 0., 0.], [2.**499, -2.**-450, 0.]])
            right_o = np.array([[0., 0., 2.**-450], [0., 0., -2.**-450]])
            bound = metrics._corner_block_upper(
                metrics._corner_block_bounds(left_c, left_o),
                metrics._corner_block_bounds(right_c, right_o))
            exact = metrics._corner_block_diameter(left_c, left_o, right_c, right_o)
            self.assertGreater(exact, 0.)
            self.assertGreaterEqual(float(bound), exact)

    def test_reference_diameter_prunes_shuffled_clusters_and_cancels(self):
        from rgformer import metrics
        rng = np.random.default_rng(3502)
        plates = [board((float(i)*2., .04*math.sin(i), .03*math.cos(i)),
                        (1.2, .8, .2), rotation(.1*i, .02*i))
                  for i in rng.permutation(128)]
        params = geometry(*plates)
        ref = metrics._PlateSet.read(params, reference=True)
        expected = self._unpruned_reference_diameter(params)
        original = metrics._corner_block_diameter
        for chunk in (16, 128):
            calls = []

            def measured(lc, lo, rc, ro):
                self.assertLessEqual(len(lc), chunk)
                self.assertLessEqual(len(rc), chunk)
                calls.append(len(lc)*len(rc))
                return original(lc, lo, rc, ro)

            with patch.object(metrics, "_corner_block_diameter", measured):
                self.assertEqual(metrics._reference_diameter(ref, chunk), expected)
            count = 4 * len(plates)
            old_pairs = (count*count + count*chunk)//2  # divisible here
            self.assertLess(sum(calls), old_pairs//4)
            self.assertGreater(sum(calls), 0)
        # Cancel after an actual narrow phase completes, rather than by a
        # brittle count of how many times the callback happens to be polled.
        stop = [False]

        def cancel_after_distance(*args):
            value = original(*args)
            stop[0] = True
            return value

        with patch.object(metrics, "_corner_block_diameter", cancel_after_distance):
            with self.assertRaises(KeyboardInterrupt):
                evaluate_geometry(geometry(), params, rules(),
                                  chunks=GeometryChunks(corners=16),
                                  cancelled=lambda: stop[0])

    def test_reference_diameter_hierarchy_prunes_broad_phase(self):
        from rgformer import metrics
        rng = np.random.default_rng(320)
        plates = [board((float(i)*2., .04*math.sin(i), .03*math.cos(i)),
                        (1.2, .8, .2), rotation(.1*i, .02*i))
                  for i in rng.permutation(161)]
        params = geometry(*plates)
        expected = self._unpruned_reference_diameter(params)
        original_upper = metrics._corner_block_upper
        original_exact = metrics._corner_block_diameter
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            # Ragged final blocks and multiple parent levels. The public
            # failed-prediction path still needs the true reference scale.
            for chunk in (2, 7):
                stats = [0, 0]

                def count_upper(left, right):
                    values = original_upper(left, right)
                    stats[0] += values.size
                    self.assertLessEqual(values.size, metrics._CORNER_BOUND_FANOUT)
                    return values

                def count_exact(lc, lo, rc, ro):
                    self.assertLessEqual(len(lc), chunk)
                    self.assertLessEqual(len(rc), chunk)
                    stats[1] += len(lc) * len(rc)
                    return original_exact(lc, lo, rc, ro)

                with self.subTest(chunk=chunk), \
                        patch.object(metrics, "_corner_block_upper", count_upper), \
                        patch.object(metrics, "_corner_block_diameter", count_exact):
                    result = evaluate_geometry(
                        geometry(), params, rules(), termination="timeout",
                        chunks=GeometryChunks(corners=chunk))
                    self.assertEqual(result["geometry_status"], "generation_failed")
                    self.assertEqual(result["reference_diameter"], expected)
                    self.assertEqual(result["surface_tolerance"],
                                     expected * rules()["surface_tolerance_ratio"])
                    blocks = math.ceil(4 * len(plates) / chunk)
                    flat_pairs = blocks * (blocks + 1) // 2
                    self.assertLess(stats[0], flat_pairs // 4)
                    self.assertGreater(stats[1], 0)

    def test_reference_diameter_hierarchy_uncertain_ranges_and_cancel(self):
        from rgformer import metrics
        fmax = np.finfo(np.float64).max
        high = fmax * .7
        size = (2.**970, 2.**969, 2.**968)
        plates = [board((0., 0., 0.), size)]
        # Mutually exclusive extreme coordinates: some enclosing boxes
        # overflow, while every actual pairwise distance remains finite.
        for axis in range(3):
            center = np.zeros(3)
            center[axis] = high
            plates.extend(board(center, size, rotation(.2*i, .1*i))
                          for i in range(19))
        params = geometry(*plates)
        original_upper = metrics._corner_block_upper
        uncertain = [0]

        def track_upper(left, right):
            values = original_upper(left, right)
            uncertain[0] += np.count_nonzero(np.isinf(values))
            return values

        with np.errstate(over="raise", invalid="raise", under="ignore"):
            expected = self._unpruned_reference_diameter(params)
            self.assertTrue(math.isfinite(expected))
            ref = metrics._PlateSet.read(params, reference=True)
            with patch.object(metrics, "_corner_block_upper", track_upper):
                self.assertEqual(metrics._reference_diameter(ref, 2), expected)
            self.assertGreater(uncertain[0], 0)

            # True overflow in a descendant, not in the opposite-end
            # seed. The x-extreme boards alone have a finite distance.
            plates = ([board((-fmax*.49, 0., 0.), size)] * 18 +
                      [board((-fmax*.46, -fmax*.44, 0.), size)] * 18 +
                      [board((fmax*.46, fmax*.44, 0.), size)] * 18 +
                      [board((fmax*.49, 0., 0.), size)] * 18)
            bad = metrics._PlateSet.read(geometry(*plates), reference=True)
            original_exact = metrics._corner_block_diameter
            completed = []

            def track_exact(*args):
                value = original_exact(*args)
                completed.append(value)
                return value

            with patch.object(metrics, "_corner_block_diameter", track_exact):
                with self.assertRaisesRegex(GeometryEvaluationError, "diameter"):
                    metrics._reference_diameter(bad, 2)
            self.assertGreater(len(completed), 0)
            self.assertTrue(math.isfinite(completed[0]))

            # A cancellation raised during broad-phase evaluation must
            # not be lost even if no subsequent exact pair is needed.
            stop = [False]

            def cancel_after_upper(left, right):
                values = original_upper(left, right)
                stop[0] = True
                return values

            with patch.object(metrics, "_corner_block_upper", cancel_after_upper):
                with self.assertRaises(KeyboardInterrupt):
                    metrics._reference_diameter(ref, 2, cancelled=lambda: stop[0])

    def test_reference_diameter_streamed_order_and_corner_identity(self):
        from rgformer import metrics
        rng = np.random.default_rng(321)
        # Non-symmetric rotations, ragged slabs/tiles, repeated centers and
        # actual tied sort keys (including signed zero). Preserve corner
        # identity even when different signs of one board sort far apart.
        plates = [
            board(rng.normal(size=3), tuple(rng.uniform(.01, 2., size=3)),
                  rotation(rng.normal(), rng.normal()))
            for _ in range(73)]
        plates += [board((0., -0., 0.), (2., 1., .1)),
                   board((-0., 0., -0.), (2., 1., .1))]
        for shift in (np.zeros(3), np.array([2.**55, -2.**56, 2.**54])):
            params = geometry(*plates)
            params["center"] += shift
            ref = metrics._PlateSet.read(params, reference=True)
            # Independent reproduction of the pre-streamed corner formula.
            signs = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
            uv = ref.extent[:, None, :] * 0.5 * signs[None, :, :]
            offsets = np.einsum("nki,nji->nkj", uv,
                                ref.rotation[:, :, :2]).reshape(-1, 3)
            centers = np.repeat(ref.center, 4, axis=0)
            order = metrics._corner_search_order(centers, offsets)
            expected = metrics._reference_diameter(ref, 13)
            with self.subTest(shift=shift), \
                    patch.object(metrics, "_CORNER_STREAM_PLATES", 7):
                streamed = metrics._reference_corner_order(ref, None)
                np.testing.assert_array_equal(streamed, order)
                for first in range(0, len(order), 13):
                    ids = streamed[first:first+13]
                    c, o = metrics._reference_corner_block(ref, ids)
                    np.testing.assert_array_equal(
                        c.view(np.uint64), centers[ids].view(np.uint64))
                    np.testing.assert_array_equal(
                        o.view(np.uint64), offsets[ids].view(np.uint64))
                # Normal EOS/failed paths share the same true reference
                # diameter, inclusive tolerance, and failure classification.
                result = evaluate_geometry(
                    geometry(), params, rules(), termination="timeout",
                    chunks=GeometryChunks(corners=13))
                self.assertEqual(result["reference_diameter"], expected)
                self.assertEqual(result["surface_tolerance"],
                                 expected * rules()["surface_tolerance_ratio"])
                self.assertEqual(result["geometry_status"], "generation_failed")
                # The uncertain-key fallback keeps original corner order.
                with patch.object(metrics, "_reference_corner_order",
                                  return_value=None):
                    self.assertEqual(metrics._reference_diameter(ref, 13), expected)

    def test_reference_diameter_streamed_large_workspace_and_release(self):
        import gc
        from rgformer import metrics
        rng = np.random.default_rng(3211)
        count = metrics._CORNER_STREAM_PLATES + 3
        centers = np.zeros((count, 3), dtype=np.float64)
        centers[:, 0] = rng.permutation(count) * 2.
        centers[:, 1] = np.sin(centers[:, 0]) * .1
        params = {
            "center": centers,
            "rotation": np.broadcast_to(rotation(.7, -.2),
                                         (count, 3, 3)).copy(),
            "extent": np.broadcast_to([1.2, .7], (count, 2)).copy(),
            "thickness": np.full((count, 1), .2),
        }
        ref = metrics._PlateSet.read(params, reference=True)
        chunk = 127  # deliberately ragged final tile
        with patch.object(metrics, "_CORNER_STREAM_PLATES", count):
            expected = metrics._reference_diameter(ref, chunk)
        original_order = metrics._reference_corner_order
        original_block = metrics._reference_corner_block
        original_offsets = metrics._reference_corner_offsets
        refs = []
        offset_rows = []
        block_rows = []

        def tracked_order(*args):
            order = original_order(*args)
            refs.append(weakref.ref(order))
            return order

        def tracked_offsets(extent, rotation):
            offset_rows.append(len(extent))
            return original_offsets(extent, rotation)

        def tracked_block(ref, ids):
            c, o = original_block(ref, ids)
            block_rows.append(len(ids))
            refs.extend((weakref.ref(c), weakref.ref(o)))
            return c, o

        was_enabled = gc.isenabled()
        gc.disable()
        try:
            with patch.object(metrics, "_reference_corner_order", tracked_order), \
                    patch.object(metrics, "_reference_corner_offsets", tracked_offsets), \
                    patch.object(metrics, "_reference_corner_block", tracked_block):
                self.assertEqual(metrics._reference_diameter(ref, chunk), expected)
            # Returning normally releases the permutation and all materialized
            # corner blocks without depending on a later cyclic-GC pass.
            self.assertTrue(refs)
            self.assertTrue(all(r() is None for r in refs))
        finally:
            if was_enabled:
                gc.enable()
        self.assertGreater(len(block_rows), 1)
        self.assertLessEqual(max(block_rows), chunk)
        self.assertLessEqual(max(offset_rows),
                             max(chunk, metrics._CORNER_STREAM_PLATES))
        self.assertLess(max(offset_rows), count)

    def test_reference_diameter_streamed_late_validation_and_cancel(self):
        from rgformer import metrics
        params = geometry(*[board((float(i), 0., 0.)) for i in range(31)])
        ref = metrics._PlateSet.read(params, reference=True)
        original_offsets = metrics._reference_corner_offsets
        stop = [False]

        def cancel_after_slab(*args):
            value = original_offsets(*args)
            stop[0] = True
            return value

        with patch.object(metrics, "_CORNER_STREAM_PLATES", 5):
            with patch.object(metrics, "_reference_corner_offsets", cancel_after_slab):
                with self.assertRaises(KeyboardInterrupt):
                    metrics._reference_diameter(ref, 3, cancelled=lambda: stop[0])

            # All offsets, including the last ragged slab, must be validated
            # before a seed or any bound can produce a diameter. An invalid
            # stored rotation is not repaired or silently dropped by streaming.
            invalid = {key: val.copy() for key, val in params.items()}
            invalid["extent"][-1] = np.finfo(np.float64).max
            invalid["rotation"][-1, :, :2] = 2.
            bad = metrics._PlateSet.read(invalid, reference=True)
            with np.errstate(over="ignore", invalid="ignore"), \
                    patch.object(metrics, "_corner_block_diameter",
                                 side_effect=AssertionError("premature exact pair")):
                with self.assertRaisesRegex(GeometryEvaluationError, "corner offsets"):
                    metrics._reference_diameter(bad, 3)

            # Finite extreme values can yield uncertain parent bounds; an
            # actual unrepresentable distance still raises, not a finite seed.
            fmax = np.finfo(np.float64).max
            invalid = {key: val.copy() for key, val in params.items()}
            invalid["center"][0, 0] = -fmax * .8
            invalid["center"][-1, 0] = fmax * .8
            bad = metrics._PlateSet.read(invalid, reference=True)
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                with self.assertRaisesRegex(GeometryEvaluationError, "diameter"):
                    metrics._reference_diameter(bad, 3)

    def test_reference_diameter_default_exact_workspace(self):
        from rgformer import metrics
        # Both the small triangular path and the hierarchical seed/visit
        # path must use bounded exact tiles. Keep the actual default chunk.
        chunk = GeometryChunks().corners
        self.assertEqual(chunk, 512)
        kernel = metrics._corner_block_diameter
        for n in (131, 384):
            params = geometry(*[
                board((float(i)*2., math.sin(i)*.3, math.cos(i)*.2),
                      (1.2, .7, .1), rotation(.13*i, -.07*i))
                for i in range(n)])
            ref = metrics._PlateSet.read(params, reference=True)
            calls = []
            def observe(lc, lo, rc, ro):
                calls.append(len(lc)*len(rc))
                return kernel(lc, lo, rc, ro)
            with patch.object(metrics, "_corner_block_diameter", observe):
                with patch.object(metrics, "_CORNER_DENSE_MAX_PAIRS", chunk*chunk):
                    expected = metrics._reference_diameter(ref, chunk)
                old = calls[:]
                calls.clear()
                actual = metrics._reference_diameter(ref, chunk)
            with self.subTest(n=n):
                self.assertEqual(actual, expected)
                self.assertEqual(max(old), chunk*chunk)
                self.assertEqual(sum(calls), sum(old))
                self.assertLessEqual(max(calls), metrics._CORNER_DENSE_MAX_PAIRS)
                self.assertGreater(len(calls), len(old))

    def test_reference_diameter_exact_tiles_keep_relative_words_and_tails(self):
        from rgformer import metrics
        rng = np.random.default_rng(344)
        kernel = metrics._corner_block_diameter
        for nl, nr in ((37, 83), (1, 83), (83, 1), (7, 11)):
            for scale in (0, -1070):
                c1, c2 = [np.broadcast_to([2.**500, -2.**499, 2.**498],
                                         (n, 3)).copy() for n in (nl, nr)]
                o1, o2 = [np.ldexp(rng.integers(-8, 9, size=(n, 3)).astype(
                    np.float64), scale) for n in (nl, nr)]
                expected = kernel(c1, o1, c2, o2)
                seen = []
                def observe(lc, lo, rc, ro):
                    self.assertTrue(np.shares_memory(lc, c1))
                    self.assertTrue(np.shares_memory(lo, o1))
                    self.assertTrue(np.shares_memory(rc, c2))
                    self.assertTrue(np.shares_memory(ro, o2))
                    seen.append(len(lc)*len(rc))
                    return kernel(lc, lo, rc, ro)
                with self.subTest(nl=nl, nr=nr, scale=scale), \
                        patch.object(metrics, "_CORNER_DENSE_MAX_PAIRS", 31), \
                        patch.object(metrics, "_corner_block_diameter", observe):
                    actual = metrics._corner_dense_maximum(c1, o1, c2, o2, None)
                    self.assertEqual(actual, expected)
                    self.assertEqual(sum(seen), nl*nr)
                    self.assertLessEqual(max(seen), 31)

    def test_reference_diameter_exact_tiles_keep_late_range_errors_and_cancel(self):
        from rgformer import metrics
        kernel = metrics._corner_block_diameter
        fmax = np.finfo(np.float64).max
        for mode in ("center", "offset", "norm"):
            lc, lo = np.zeros((7, 3)), np.zeros((7, 3))
            rc, ro = np.zeros((11, 3)), np.zeros((11, 3))
            # A nonzero finite maximum in the first tile cannot suppress
            # a true arithmetic failure in a late two-axis tail.
            lo[0, 0] = 1.
            if mode == "center":
                lc[-1, 0], rc[-1, 0] = .8*fmax, -.8*fmax
            elif mode == "offset":
                lo[-1, 0], ro[-1, 0] = .8*fmax, -.8*fmax
            else:
                lc[-1, :2], rc[-1, :2] = .4*fmax, -.4*fmax
            for err in ("raise", "ignore"):
                seen = []
                def observe(*args):
                    value = kernel(*args)
                    seen.append(value)
                    return value
                with self.subTest(mode=mode, err=err), \
                        np.errstate(over=err, invalid=err, under="ignore"), \
                        patch.object(metrics, "_CORNER_DENSE_MAX_PAIRS", 6), \
                        patch.object(metrics, "_corner_block_diameter", observe):
                    with self.assertRaises(GeometryEvaluationError):
                        metrics._corner_dense_maximum(lc, lo, rc, ro, None)
                    self.assertGreater(seen[0], 0.)
                    self.assertGreater(len(seen), 1)
        calls = []
        def cancel_after_first(*args):
            value = kernel(*args)
            calls.append(value)
            return value
        with patch.object(metrics, "_CORNER_DENSE_MAX_PAIRS", 6), \
                patch.object(metrics, "_corner_block_diameter", cancel_after_first):
            with self.assertRaises(KeyboardInterrupt):
                metrics._corner_dense_maximum(np.zeros((7, 3)), np.zeros((7, 3)),
                                              np.zeros((11, 3)), np.zeros((11, 3)),
                                              lambda: bool(calls))
        self.assertEqual(len(calls), 1)

    def test_reference_diameter_exact_tiles_streamed_and_shared_evaluation(self):
        from rgformer import metrics
        # Exercise the real streamed order/cache implementation with
        # intentionally small internal admission/workspace policies.
        params = geometry(*[
            board((i*.3, math.sin(i), math.cos(i)),
                  (1.2, .7, .2), rotation(.2*i, -.1*i)) for i in range(137)])
        ref = metrics._PlateSet.read(params, reference=True)
        chunk = 64
        expected = metrics._reference_diameter(ref, chunk)
        calls, blocks = [], []
        kernel, get_block = metrics._corner_block_diameter, metrics._reference_corner_block
        def observe(lc, lo, rc, ro):
            calls.append(len(lc)*len(rc))
            return kernel(lc, lo, rc, ro)
        def observe_block(*args):
            blocks.append(len(args[1]))
            return get_block(*args)
        with patch.object(metrics, "_CORNER_STREAM_PLATES", 7), \
                patch.object(metrics, "_CORNER_DENSE_MAX_PAIRS", 127), \
                patch.object(metrics, "_corner_block_diameter", observe), \
                patch.object(metrics, "_reference_corner_block", observe_block):
            self.assertEqual(metrics._reference_diameter(ref, chunk), expected)
        self.assertGreater(len(blocks), 1)
        self.assertLessEqual(max(blocks), chunk)
        self.assertLessEqual(max(calls), 127)
        self.assertGreater(len(calls), len(blocks))

        a = board((.1, -.2, .05), (2., 1.4, .5), rotation(.25, -.15))
        b = board((.9, .1, .1), (1.3, .9, .4), rotation(-.2, .35))
        c = board((2.4, .1, .3), (.8, 1., .6), rotation(.3, .1))
        pred, ref = geometry(a, b), geometry(a, c, c)
        cfg = rules(volume_iou=False, surface_grid_size=5)
        for termination in ("eos", "timeout"):
            expected = evaluate_geometry(pred, ref, cfg, termination=termination)
            with patch.object(metrics, "_CORNER_DENSE_MAX_PAIRS", 17), \
                    patch.object(metrics, "_corner_block_diameter", observe):
                calls.clear()
                actual = evaluate_geometry(pred, ref, cfg, termination=termination)
            self.assertEqual(actual, expected)
            self.assertGreater(len(calls), 1)
            self.assertLessEqual(max(calls), 17)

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
        self.assertTrue(np.any(block[4] != 0.))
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
        ct, rt = np.zeros_like(c), np.zeros_like(r)
        ct[1, 0] = 2.**-58
        rt[2, 0, 0] = -2.**-58
        points[0] = [.12, 0., 0.]
        block = c, r, h, ct, rt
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
        ct, rt = np.zeros_like(c), np.zeros_like(r)
        rt[4:, 0, 0] = 2.**-58
        ct[4:, 0] = 2.**-58
        block = c, r, h, ct, rt
        original = metrics._local_box_residual
        # A small test-only budget exercises multiple original-order point
        # slabs, including a non-full final slab, without a huge fixture.
        budget = 512
        for shift in (2.**-58, -2.**-59, -2.**-58):
            ct[-1, 0] = shift
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            self.assertEqual(bool(expected[points[:, 0] > 0].all()),
                             shift <= -2.**-59)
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
        ct.fill(0.)
        rt.fill(0.)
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

    def test_material_suffix_rescreen_keeps_contact_and_compensation(self):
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
        ct, rt = np.zeros_like(c), np.zeros_like(r)
        # Last row lies on the positive face after ordinary rounding.
        # The low words must decide whether this is contact or exterior.
        c[-1, 0] = -.25
        ct[-1, 0] = 2.**-58
        rt[-1, 0, 0] = 2.**-58
        block = c, r, h, ct, rt
        original = metrics._local_box_residual
        for shift in (2.**-58, -2.**-59, -2.**-58):
            ct[-1, 0] = shift
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            self.assertEqual(bool(expected[1]), shift <= -2.**-59)
            calls = []
            def observe(p, center, relative, half, center_tail, relative_tail):
                calls.append((len(p), len(center), center_tail.copy(), relative_tail.copy()))
                return original(p, center, relative, half, center_tail, relative_tail)
            with patch.object(metrics, "_local_box_residual", new=observe):
                actual = metrics._material_block_hits(points, block, None)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual([(p, b) for p, b, _, _ in calls],
                             [(len(points), 4), (len(points[1::2]), 1)])
            np.testing.assert_array_equal(calls[-1][2], ct[-1:])
            np.testing.assert_array_equal(calls[-1][3], rt[-1:])

        # The original prefix cancellation check remains and the new
        # suffix screen checks again before any suffix narrow phase.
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
        block = c, r, h, np.zeros_like(c), np.zeros_like(r)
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

    def test_material_certified_prefix_keeps_tails_ranges_and_cancel(self):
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
        ct, rt = np.zeros_like(c), np.zeros_like(r)
        ct[1, 0] = 2.**-58
        ct[3, 0] = 2.**-58
        rt[1, 0, 0] = 2.**-58
        rt[3, 0, 0] = 2.**-58
        # Tail-bearing suffix supplies the actual face contact for some
        # points, but must not turn just-outside prefix faces into hits.
        c[4] = [-.25, 0., 0.]
        h[4] = [.25, .75, .75]
        ct[4, 0] = -2.**-58
        rt[4, 0, 0] = -2.**-58
        block = c, r, h, ct, rt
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
        ct.fill(0.)
        rt.fill(0.)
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
        block = c,r,h,np.zeros_like(c),np.zeros_like(r)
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
        c, r, ct, rt = metrics._local_transform(
            np.zeros(3), source_rotation, centers, frames, with_tails=True)
        self.assertTrue(np.any(ct != 0.))
        self.assertTrue(np.any(rt != 0.))
        h = np.full((n, 3), 1.)
        h[17] = 2.
        original = metrics._local_box_residual
        for use_tree in (False, True):
            if use_tree:
                h[:] = .015
                h[17] = 2.
            block = c, r, h, ct, rt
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
        block = c, r, h, np.zeros_like(c), np.zeros_like(r)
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
        ct, rt = np.zeros_like(c), np.zeros_like(r)
        block = c, r, h, ct, rt
        points = np.zeros((1024, 3))
        points[:, 0] = 1.
        points[-1, 0] = .5
        original = metrics._local_box_residual
        # A rounded face is not a full-cover certificate; a positive
        # low word makes it outside, a negative low word inside.
        for tail in (2.**-58, -2.**-58, 0.):
            ct[0, 0] = tail
            rt[0, 0, 0] = tail
            keep, covered, _ = metrics._material_tile_candidates(points, *block)
            self.assertTrue(keep[0])
            self.assertFalse(covered)
            expected = (original(points, *block) <= 0.).all(axis=-1).any(axis=1)
            self.assertEqual(bool(expected[0]), tail <= 0.)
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

    def test_material_dense_query_interval_preserves_tails_and_range_errors(self):
        from rgformer import metrics
        rng = np.random.default_rng(329)
        n = 64
        points = rng.uniform(-.4, .4, (1024, 3))
        frame = rotation(.37, -.64)
        centers = np.vstack((rng.uniform(-.2, .2, (8, 3)),
                             rng.uniform(4., 5., (n-8, 3))))
        rotations = np.array([rotation(.37+.01*j, -.64+.002*j)
                              for j in range(n)])
        c, r, ct, rt = metrics._local_transform(
            np.zeros(3), frame, centers, rotations, with_tails=True)
        h = np.full((n, 3), .25)
        self.assertTrue(np.any(rt != 0.))
        original = metrics._local_box_residual
        expected = (original(points, c, r, h, ct, rt) <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(expected.any())
        self.assertTrue((~expected).any())
        shapes = []
        def observe(p, c, *args):
            shapes.append((len(p), len(c)))
            return original(p, c, *args)
        with patch.object(metrics, "_local_box_residual", new=observe):
            hit = metrics._material_block_hits(points, (c,r,h,ct,rt), None)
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
        ct, rt = np.zeros_like(c), np.zeros_like(r)
        points = np.column_stack((np.linspace(0., 8.e307, 1024),
                                  np.zeros(1024), np.zeros(1024)))
        block = c,r,h,ct,rt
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
        broad = (block[0], block[1], np.full_like(block[2], 20.), *block[3:])
        shapes.clear()
        with patch.object(metrics, "_local_box_residual", new=observe):
            got = metrics._material_block_hits(points, broad, None)
        np.testing.assert_array_equal(got, np.ones(len(points), dtype=bool))
        self.assertEqual(shapes, [])

    def test_material_point_tiles_keep_tails_contact_and_uncertain_ranges(self):
        from rgformer import metrics
        # A point at a rounded face can be inside, in contact, or outside
        # because of the stored coefficient/translation low words.
        tiny = 2.**-58
        points = np.array([[1., 0., 0.], [1., tiny, -tiny], [1., 0., 0.]])
        center = np.zeros((5, 3))
        relative = np.repeat(np.eye(3)[None], 5, axis=0)
        half = np.ones((5, 3))
        ct = np.zeros_like(center)
        rt = np.zeros_like(relative)
        ct[0, 0] = -tiny
        ct[1, 0] = tiny
        rt[2, 0, 0] = -tiny
        rt[3, 0, 0] = tiny
        center[4, 1] = 4.
        keep, _, _ = metrics._material_tile_candidates(points, center, relative, half, ct, rt)
        self.assertTrue(keep[:4].all())
        self.assertFalse(keep[4])
        residual = metrics._local_box_residual(points, center, relative, half, ct, rt)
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
        # a compensated just-outside target, and a real inside point.
        # Parent compaction must keep both words aligned with each row.
        c, r, h, ct, rt = (a.copy() for a in block)
        c[0:3] = [-1., 0., 0.]
        h[0:3] = .25
        ct[0, 0] = 2.**-58
        rt[1, 0, 0] = 2.**-58
        ct[2, 0] = -2.**-58
        points[:3] = [[1.25, 0., 0.], [1., 0., 0.], [1.25, 0., 0.]]
        mixed = (c, r, h, ct, rt)
        expected = (metrics._local_box_residual(points, *mixed) <= 0.).all(axis=-1).any(axis=1)
        self.assertTrue(expected[:3].all())
        self.assertTrue((~expected).any())
        np.testing.assert_array_equal(metrics._material_block_hits(points, mixed, None),
                                      expected)
        # Remove the inside/contact target: the two positive tails must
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
        ct.fill(0.)
        rt.fill(0.)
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


    def test_wide_exponent_compensation_preserves_material_first_cover(self):
        from fractions import Fraction
        from rgformer import metrics

        tiny = float(np.nextafter(0., 1.))
        a = math.sqrt(.5)
        frame = np.array([[0., -a, a], [a, .5, .5], [-a, .5, .5]]).T
        cfg = rules(surface_grid_size=1, volume_iou=True,
                    volume_samples_per_plate=1, seed=46)
        rng = np.random.Generator(np.random.PCG64(
            derive_seed(cfg["seed"], "eval_integral")))
        first, second = rng.random((2, 3)) - .5
        sizes = np.array([1./first[0], round(1./first[1])*tiny,
                          round(1./first[2])*tiny])
        target_sizes = np.array([1., 1., 2*tiny])
        point = first*sizes
        np.testing.assert_array_equal(point, [1., tiny, tiny])
        center = np.array([0., 0., -a])
        target = np.array([0., -a, -tiny])
        q = _exact_stored_projection(center, point, frame, target, np.eye(3))
        self.assertEqual(q[2], 2*Fraction(tiny))
        self.assertTrue(all(abs(q[i]) <= Fraction(float(target_sizes[i]))/2
                            for i in (0, 1)))
        # The prediction sample is genuinely outside the reference by one
        # min-subnormal. The two individually unrepresentable products
        # must combine BEFORE rounding or first-cover membership is wrong.
        other = _exact_stored_projection(target, second*target_sizes, np.eye(3),
                                         center, frame)
        self.assertTrue(any(abs(x) > Fraction(float(s))/2 for x, s in zip(other, sizes)))
        c, r, ct, rt = metrics._local_transform(
            center, frame, target[None], np.eye(3)[None], with_tails=True)
        residual = metrics._local_box_residual(point[None], c, r,
                                              (target_sizes*.5)[None], ct, rt)
        self.assertEqual(residual[0, 0, 2], tiny)
        pred = geometry(board(center, sizes, frame))
        ref = geometry(board(target, target_sizes))
        for chunks in (GeometryChunks(1, 1, 2), SMALL,
                       GeometryChunks(1024, 64, 64)):
            actual = evaluate_geometry(pred, ref, cfg, chunks=chunks)
            self.assertEqual(actual["volume_iou"], 0.)
            self.assertEqual(evaluate_geometry(pred, pred, cfg,
                                               chunks=chunks)["volume_iou"], 1.)


    def test_relative_rotation_residual_reaches_material_first_cover(self):
        from fractions import Fraction
        source_frame, target_frame = _residual_frames()
        cfg = rules(surface_grid_size=2, surface_tolerance_ratio=2.**-68,
                    volume_iou=True, volume_samples_per_plate=1, seed=42)
        rng = np.random.Generator(np.random.PCG64(
            derive_seed(cfg["seed"], "eval_integral")))
        first = rng.random((1, 3))[0] - .5
        second = rng.random((1, 3))[0] - .5
        source_size = np.array([.5/abs(first[0]), 1., 2.**-70])
        target_size = np.array([2., 2., 2.**-64])
        for power in (-300, 0, 300):
            unit = 2.**power
            with self.subTest(power=power):
                sizes, target_sizes = source_size*unit, target_size*unit
                point = first*sizes
                self.assertEqual(point[0], .5*unit)
                center = -point[0]*source_frame[:, 0]
                zero = np.zeros(3)
                inside = _exact_stored_projection(center, point, source_frame,
                                                   zero, target_frame)
                outside = _exact_stored_projection(zero, second*target_sizes,
                                                    target_frame, center, source_frame)
                self.assertTrue(all(abs(x) <= Fraction(float(s))/2
                                    for x, s in zip(inside, target_sizes)))
                self.assertTrue(any(abs(x) > Fraction(float(s))/2
                                    for x, s in zip(outside, sizes)))
                # One real prediction draw is in both boxes; the reference
                # draw is outside the prediction, so it adds union only.
                pred_volume = math.prod(Fraction(float(s)) for s in sizes)
                ref_volume = math.prod(Fraction(float(s)) for s in target_sizes)
                expected = float(pred_volume/(pred_volume+ref_volume))
                pred = geometry(board(center, sizes, source_frame))
                ref = geometry(board(zero, target_sizes, target_frame))
                for chunks in (SMALL, GeometryChunks(1024, 64, 64)):
                    actual = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                    self.assertAlmostEqual(actual["volume_iou"]/expected, 1., places=14)
                self.assertEqual(evaluate_geometry(pred, pred, cfg,
                                                   chunks=SMALL)["volume_iou"], 1.)


    def test_center_projection_residual_reaches_material_first_cover(self):
        from fractions import Fraction

        # Narrow board just outside a wide board's face. All actual
        # source samples have positive gap, but their rounded center
        # difference equals the wide board half extent in EC-121.
        for sign in (-1., 1.):
            tiny = 2.**-58
            pred_board = board((sign, 0., 0.), (tiny/2, 1., .25))
            ref_board = board((-sign*tiny, 0., 0.), (2., 1., .25))
            cfg = rules(surface_grid_size=1, surface_tolerance_ratio=2.**-65,
                        volume_iou=True, volume_samples_per_plate=513)
            # Independent PCG64 draws, exact membership of the stored
            # local samples and centers; no rounded world coordinates.
            rng = np.random.Generator(np.random.PCG64(
                derive_seed(cfg["seed"], "eval_integral")))
            count = cfg["volume_samples_per_plate"]
            for source, target in ((pred_board, ref_board), (ref_board, pred_board)):
                samples = (rng.random((count, 3))-.5) * np.array(source[1])
                for sample in samples:
                    x = Fraction(float(source[0][0])) + Fraction(float(sample[0]))
                    dx = x-Fraction(float(target[0][0]))
                    self.assertGreater(abs(dx), Fraction(float(target[1][0]))/2)
            for chunks in (GeometryChunks(7, 1, 2), GeometryChunks(1024, 64, 64)):
                actual = evaluate_geometry(geometry(pred_board), geometry(ref_board),
                                           cfg, chunks=chunks)
                self.assertEqual(actual["volume_iou"], 0.)
                self.assertEqual(actual["Q"], 0.)
            # Exact coincident boards must still yield complete
            # material coverage in the original ordered integral.
            same = evaluate_geometry(geometry(pred_board), geometry(pred_board),
                                     cfg, chunks=SMALL)
            self.assertEqual(same["volume_iou"], 1.)

    def test_center_subtraction_tails_preserve_disjoint_material(self):
        from fractions import Fraction
        from rgformer import metrics

        a = math.sqrt(.5)
        frame = np.array([[a, 0., a], [0., -1., 0.], [a, 0., -a]])
        for power in (-300, 0, 300):
            unit = 2.**power
            size = (4.*unit, 4.*unit, 2.**-64*unit)
            half = Fraction(float(size[2])) / 2
            centers = np.array([[unit, 0., unit], [2.**-60*unit, 0., 0.]])
            # Independent proof for every PCG64 sample, not a rounded
            # absolute-world reconstruction: the signed normal gap is
            # greater than both boxes' combined half-thickness.
            gap = sum((Fraction(float(x))-Fraction(float(y))) * Fraction(float(r))
                      for x, y, r in zip(centers[0], centers[1], frame[:, 2]))
            self.assertGreater(abs(gap), 2*half)
            pred = geometry(board(centers[0], size, frame))
            ref = geometry(board(centers[1], size, frame))
            cfg = rules(surface_grid_size=1, surface_tolerance_ratio=2.**-65,
                        volume_iou=True, volume_samples_per_plate=513, seed=3)
            for chunks in (GeometryChunks(points=37, plates=1, corners=4),
                           GeometryChunks(points=1024, plates=8, corners=32)):
                for first, second in ((pred, ref), (ref, pred)):
                    actual = evaluate_geometry(first, second, cfg, chunks=chunks)
                    self.assertEqual(actual["volume_iou"], 0.)
                    self.assertEqual(actual["mean_distance"], abs(float(gap)))
                # Exact shared-axis identity and true overlap remain.
                self.assertEqual(evaluate_geometry(ref, ref, cfg, chunks=chunks)["volume_iou"], 1.)

    def test_local_projection_tails_preserve_material_first_cover(self):
        from fractions import Fraction
        import hashlib
        from rgformer import metrics

        # Construct a real PCG64 material sample whose rounded normal
        # projection equals the negative center shift. The actual stored
        # products have a gap many times greater than the thin target.
        S = np.array([[.8, 0., -.6], [0., 1., 0.], [.6, 0., .8]])
        cfg = rules(volume_iou=True, volume_samples_per_plate=1,
                    surface_grid_size=2, surface_tolerance_ratio=2.**-62)
        digest = hashlib.sha256(f'{cfg["seed"]}:eval_integral'.encode()).digest()
        seed = int.from_bytes(digest[:8], "little") & ((1 << 63)-1)
        for power in (-300, 0, 300):
            unit = 2.**power
            sizes = np.array([4.4, 2., 2.**-65])*unit
            other_sizes = np.array([8., 8., 2.**-65])*unit
            rng = np.random.Generator(np.random.PCG64(seed))
            point = (rng.random((1, 3))-.5)*sizes
            other = (rng.random((1, 3))-.5)*other_sizes
            shift = -(point[0, 0]*.6)
            gap = sum(Fraction(float(x))*Fraction(float(y))
                      for x, y in zip(point[0], S[2]))+Fraction(float(shift))
            self.assertGreater(abs(gap), Fraction(float(other_sizes[2]*.5)))

            # Independent exact rational membership on the two real
            # samples in source order, without calling the narrow phase.
            def member(p, delta, rel, dims):
                for axis in range(3):
                    q = sum(Fraction(float(x))*Fraction(float(y))
                            for x, y in zip(p, rel[:, axis]))+delta[axis]
                    if abs(q) > Fraction(float(dims[axis]*.5)):
                        return False
                return True

            fshift = Fraction(float(shift))
            self.assertFalse(member(point[0], [0, 0, fshift], S.T, other_sizes))
            reverse_shift = [-fshift*Fraction(float(v)) for v in S[2]]
            self.assertFalse(member(other[0], reverse_shift, S, sizes))
            pred = geometry(board((0., 0., shift), sizes, S))
            ref = geometry(board(sizes=other_sizes))
            for chunks in (SMALL, GeometryChunks()):
                got = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                self.assertEqual(got["geometry_status"], "scored")
                self.assertEqual(got["volume_iou"], 0.)
                delta, rot = metrics._local_transform(
                    pred["center"][0], S, ref["center"], ref["rotation"])
                residual = metrics._local_box_residual(
                    point, delta, rot, np.concatenate((ref["extent"], ref["thickness"]), axis=1)*.5)
                self.assertEqual(residual[0, 0, 2],
                                 float(abs(gap)-Fraction(float(other_sizes[2]*.5))))

    def test_relative_rotation_cancellation_preserves_material_first_cover(self):
        from fractions import Fraction
        import hashlib
        from rgformer import metrics

        S, T = near_orthogonal_frames(2.**-60)
        sizes = ((4., 2.**-65, 2.**-65), (8., 8., 2.**-64))
        pred, ref = (geometry(board(sizes=size, rotation=frame))
                     for size, frame in zip(sizes, (S, T)))
        cfg = rules(volume_iou=True, volume_samples_per_plate=513,
                    surface_grid_size=2, surface_tolerance_ratio=2.**-68)

        def membership(points, source, target, target_sizes):
            # Independent exact rational transform of the stored frames
            # and actual binary64 PCG64 source-local samples.
            coeff = [[sum(Fraction(float(source[k, i])) *
                          Fraction(float(target[k, j])) for k in range(3))
                      for i in range(3)] for j in range(3)]
            half = [Fraction(v)/2 for v in target_sizes]
            return np.array([all(abs(sum(Fraction(float(p[i]))*col[i]
                                         for i in range(3))) <= limit
                                 for col, limit in zip(coeff, half))
                             for p in points], dtype=bool)

        digest = hashlib.sha256(f'{cfg["seed"]}:eval_integral'.encode()).digest()
        seed = int.from_bytes(digest[:8], "little") & ((1 << 63)-1)
        rng = np.random.Generator(np.random.PCG64(seed))
        K = cfg["volume_samples_per_plate"]
        points = [(rng.random((K, 3))-.5)*np.asarray(size) for size in sizes]
        included = membership(points[0], S, T, sizes[1])
        reverse = membership(points[1], T, S, sizes[0])
        hits = int(included.sum())
        self.assertTrue(0 < hits < K)
        self.assertFalse(reverse.any())
        volume = [math.prod(size) for size in sizes]
        expected = (hits/K)*volume[0]/(volume[0]+volume[1])

        centers = np.concatenate((pred["center"], ref["center"]))
        rotations = np.stack((S, T))
        half = np.array(sizes)*.5
        for chunks in (GeometryChunks(points=37, plates=1, corners=2),
                       GeometryChunks()):
            member = metrics._MaterialMembership(
                centers, rotations, half, 0, chunks.plates, None)
            np.testing.assert_array_equal(member.uncovered(points[0], 1, 2),
                                          points[0][~included])
            got = evaluate_geometry(pred, ref, cfg, chunks=chunks)
            self.assertEqual(got["geometry_status"], "scored")
            self.assertAlmostEqual(got["volume_iou"]/expected, 1., places=14)

    def test_center_projection_cancellation_preserves_disjoint_thin_material(self):
        from rgformer import metrics

        a = math.sqrt(.5)
        R = np.array([[a, .5, .5], [0., -a, a], [a, -.5, -.5]])
        gap = a*2.**-60
        h = gap/2
        cfg = rules(surface_grid_size=1, volume_iou=True,
                    volume_samples_per_plate=513)
        # Real boxes overlap tangentially, but their normal intervals
        # are strictly separated. No random draw can be in both.
        for sign in (-1., 1.):
            # Signed axis permutation preserves the physical box and
            # reverses the normal sign of the target coordinate system.
            target_frame = R[:, [1, 0, 2]].copy()
            target_frame[:, 2] *= -1.
            ref = geometry(board(sizes=(4., 4., h), rotation=target_frame))
            pred = geometry(board((sign, sign*2.**-60, sign), (4., 4., h), R))
            src, dst = map(metrics._PlateSet.read, (pred, ref))
            member = metrics._MaterialMembership(
                np.concatenate((src.center, dst.center)),
                np.concatenate((src.rotation, dst.rotation)),
                np.concatenate((src.sizes, dst.sizes))*.5,
                0, 1, None)
            points = np.array([[0., 0., 0.], [0., 0., h/2],
                               [0., 0., -h/2]])
            np.testing.assert_array_equal(member.uncovered(points, 1, 2), points)
            for chunks in (GeometryChunks(points=37, plates=1, corners=2),
                           GeometryChunks()):
                got = evaluate_geometry(pred, ref, cfg, chunks=chunks)
                self.assertEqual(got["geometry_status"], "scored")
                self.assertEqual(got["volume_iou"], 0.)
                self.assertEqual(got["mean_distance"], gap)

    def test_rounded_face_contact_preserves_material_first_cover(self):
        from rgformer import metrics

        tiny = 2.**-56
        # Every target face, both signs, and exact face points: only the
        # positive outward residual excludes a point. Interior and exact
        # boundary samples retain the inclusive membership contract.
        for axis in range(3):
            for sign in (-1., 1.):
                centers = np.zeros((2, 3))
                centers[0, axis] = sign
                rotations = np.repeat(np.eye(3)[None], 2, axis=0)
                half = np.array([[tiny/2]*3, [1.]*3])
                points = np.zeros((3, 3))
                points[:, axis] = [-tiny/4, 0., tiny/4]
                member = metrics._MaterialMembership(
                    centers, rotations, half, 0, 1, None)
                np.testing.assert_array_equal(
                    member.uncovered(points, 1, 2),
                    points[points[:, axis]*sign > 0.])
        # A complete material evaluation of two valid boxes, with the
        # independently reproduced PCG64 draws and exact axis membership.
        # The small prediction contributes its full volume to the union;
        # only its inward half contributes to the sampled intersection.
        samples = 513
        cfg = rules(volume_iou=True, volume_samples_per_plate=samples,
                    surface_grid_size=2)
        pred = geometry(board((1., 0., 0.), (tiny, tiny, tiny)))
        ref = geometry(board(sizes=(2., 2., 2.)))
        import hashlib
        digest = hashlib.sha256(f'{cfg["seed"]}:eval_integral'.encode()).digest()
        seed = int.from_bytes(digest[:8], "little") & ((1 << 63)-1)
        rng = np.random.Generator(np.random.PCG64(seed))
        points = (rng.random((samples, 3))-.5)*tiny
        hits = int(np.count_nonzero(points[:, 0] <= 0.))
        self.assertTrue(0 < hits < samples)
        big = (rng.random((samples, 3))-.5)*2.
        # None of the large-board draws lies in the small first box.
        self.assertFalse(np.any((np.abs(big - [1., 0., 0.]) <= tiny/2).all(axis=1)))
        expected = (hits/samples)*tiny**3/(8.+tiny**3)
        for chunks in (GeometryChunks(points=37, plates=1, corners=2),
                       GeometryChunks(points=1024, plates=8, corners=16)):
            got = evaluate_geometry(pred, ref, cfg, chunks=chunks)
            self.assertAlmostEqual(got["volume_iou"]/expected, 1., places=14)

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
        n = 6659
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
            self.assertIn((6657, 6660), all_ranges)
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


    def test_material_tile_certificate_rejects_nonfinite_center_tail(self):
        from rgformer import metrics
        points = np.array([
            [-.1, -.1, -.1], [.1, .1, .1],
            [-.05, .05, 0.], [.05, -.05, 0.],
        ], dtype=np.float64)
        center = np.zeros((16, 3), dtype=np.float64)
        relative = np.repeat(np.eye(3)[None], 16, axis=0)
        half = np.ones((16, 3), dtype=np.float64)
        relative_tail = np.zeros_like(relative)

        valid_tail = np.zeros_like(center)
        keep, covered, certain = metrics._material_tile_candidates(
            points, center, relative, half, valid_tail, relative_tail)
        self.assertTrue(keep.all())
        self.assertTrue(covered)
        self.assertTrue(certain)

        invalid_tail = valid_tail.copy()
        invalid_tail[7, 1] = np.nan
        keep, covered, certain = metrics._material_tile_candidates(
            points, center, relative, half, invalid_tail, relative_tail)
        self.assertTrue(keep.all())
        self.assertFalse(covered)
        self.assertFalse(certain)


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
