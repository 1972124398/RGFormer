"""Exclusive result publication and normalized-coordinate geometry export (DESIGN §10.2)."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import islice
import json
import logging
import os
from pathlib import Path
import uuid

import numpy as np

from ._fp64_words import exact_dyadic_dot
from .geometry import MIDPLANE_CORNER_SIGNS, Plate

_LOGGER = logging.getLogger(__name__)


def prepare_result_directory(output: str | Path, filenames: Iterable[str]) -> Path:
    """Preflight all reserved names, even optional files not being produced.

    Existing unrelated files are left alone. A dangling symlink also counts as
    a conflict. Actual writers publish without replacement as a second guard.
    """
    output = Path(output).resolve()
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(str(output))
    for name in filenames:
        path = output / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"result already exists: {path}")
    output.mkdir(parents=True, exist_ok=True)
    return output


@contextmanager
def _staged_exclusive(path: str | Path, writer: Callable, *, mode: str,
                      encoding: str | None = None, newline: str | None = None):
    """Prepare one private, closed, fsynced result; yield its publisher.

    A caller can retain the prepared file across a long computation without
    retaining the writer or the data captured by it. Only an explicit call
    to the publisher makes the final name visible. Leaving the context
    without publishing discards the private file, also on cancellation.

    The temporary file lives beside the destination so publication stays on
    one filesystem. Windows ``os.rename`` refuses an existing destination;
    POSIX uses an atomic hard-link creation, which has the same no-clobber
    property. The final name is therefore visible only after the writer,
    flush and file fsync have all succeeded. This is a per-file guarantee,
    not a transaction across a multi-file inference result.
    """
    path = Path(path)
    temporary = None
    descriptor = None
    stream = None
    try:
        if mode not in ("w", "wb"):
            raise ValueError("result writer mode must be text or binary write")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        for _ in range(100):
            candidate = path.with_name(f".rgformer-result-{uuid.uuid4().hex}.tmp")
            try:
                descriptor = os.open(candidate, flags, 0o666)
            except FileExistsError:
                continue
            temporary = candidate
            break
        else:
            raise FileExistsError(f"could not reserve a temporary result beside {path}")
        if mode == "w":
            stream = os.fdopen(descriptor, mode, encoding=encoding or "utf-8",
                                newline=newline or "\n")
        else:
            stream = os.fdopen(descriptor, mode)
        descriptor = None  # the file object now owns the descriptor
        with stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        stream = None
        # In particular, the XYZ writer closes over the original full scan.
        # The suspended context must not keep that allocation alive.
        del writer

        def publish():
            nonlocal temporary
            if temporary is None:
                raise RuntimeError("result is no longer staged")
            if os.name == "nt":
                # Windows rename refuses a name that appeared after preflight.
                os.rename(temporary, path)
                temporary = None
            else:
                # POSIX rename would overwrite. Link exclusively instead.
                os.link(temporary, path)
                try:
                    temporary.unlink()
                except OSError as cleanup_error:
                    # The final hard link is already committed and complete.
                    # Do not relabel success; surface the orphaned temp path.
                    orphan = temporary
                    temporary = None
                    _LOGGER.warning(
                        "published result but could not remove temporary file %s: %r",
                        orphan, cleanup_error,
                    )
                else:
                    temporary = None

        yield publish
        # Do not publish implicitly on a clean, but abandoned, context exit.
        if temporary is not None:
            temporary.unlink(missing_ok=True)
            temporary = None
    except BaseException as exc:
        if stream is not None:
            try:
                stream.close()
            except OSError as close_error:
                exc.add_note(f"result temporary close failed: {close_error!r}")
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError as close_error:
                exc.add_note(f"result temporary descriptor close failed: {close_error!r}")
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                exc.add_note(f"result temporary cleanup failed: {cleanup_error!r}")
            finally:
                temporary = None
        raise


def _write_exclusive(path: str | Path, writer: Callable, *, mode: str,
                     encoding: str | None = None, newline: str | None = None) -> None:
    """Publish a fully written single result without replacing any file."""
    with _staged_exclusive(path, writer, mode=mode, encoding=encoding,
                           newline=newline) as publish:
        publish()


def _write_exclusive_group(outputs, writer: Callable) -> None:
    """Write related files from one bounded pass, publishing each atomically.

    All private files are fully written and fsynced before the first final
    name is published. Publication remains per-file, not a multi-file
    transaction: if a later destination conflicts, earlier complete files
    remain and every unpublished temporary is removed.
    """
    outputs = tuple(outputs)
    entries = []
    try:
        paths = [Path(spec[0]) for spec in outputs]
        if len(set(path.resolve() for path in paths)) != len(paths):
            raise ValueError("exclusive result group contains duplicate destinations")
        for path, mode, encoding, newline in outputs:
            path = Path(path)
            if mode not in ("w", "wb"):
                raise ValueError("result writer mode must be text or binary write")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            for _ in range(100):
                candidate = path.with_name(f".rgformer-result-{uuid.uuid4().hex}.tmp")
                try:
                    descriptor = os.open(candidate, flags, 0o666)
                except FileExistsError:
                    continue
                break
            else:
                raise FileExistsError(f"could not reserve a temporary result beside {path}")
            try:
                if mode == "w":
                    stream = os.fdopen(descriptor, mode, encoding=encoding or "utf-8",
                                       newline=newline or "\n")
                else:
                    stream = os.fdopen(descriptor, mode)
            except BaseException:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            entries.append([path, candidate, stream])

        writer(tuple(entry[2] for entry in entries))
        for _, _, stream in entries:
            stream.flush()
            os.fsync(stream.fileno())
        for entry in entries:
            entry[2].close()
            entry[2] = None

        for entry in entries:
            path, temporary, _ = entry
            if os.name == "nt":
                os.rename(temporary, path)
                entry[1] = None
            else:
                os.link(temporary, path)
                try:
                    temporary.unlink()
                except OSError as cleanup_error:
                    _LOGGER.warning(
                        "published result but could not remove temporary file %s: %r",
                        temporary, cleanup_error,
                    )
                entry[1] = None
    except BaseException as exc:
        for _, temporary, stream in entries:
            if stream is not None:
                try:
                    stream.close()
                except OSError as close_error:
                    exc.add_note(f"result temporary close failed: {close_error!r}")
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    exc.add_note(f"result temporary cleanup failed: {cleanup_error!r}")
        raise


def write_json_result(path: str | Path, document: dict) -> None:
    """Stream strict JSON into an atomic, exclusive result publication.

    No NaN/Infinity tokens; callers use None for undefined metrics. Encoding
    is streamed to the private same-directory temporary file, so a large
    prediction does not also require one complete serialized string in RAM.
    A serialization failure removes that temporary file and never publishes
    a partial final name. Existing results are never overwritten, including
    a concurrent creation after preflight. This is a new independent result,
    not an update to a previously owned file.
    """
    def serialize(stream):
        json.dump(document, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")

    _write_exclusive(path, serialize, mode="w", encoding="utf-8", newline="\n")

# All names owned by each independent result entry point, including disabled
# optional exports. Evaluation of a database has no per-object export names.
INFERENCE_FILENAMES = ("model.ply", "patches.json", "run.json",
                       "input_xyz.ply", "midplanes.ply")
# Both independent evaluation modes publish metrics.json. Treat reference.ply
# as part of that same namespace even for checkpoint scoring, so a prior
# incomplete JSON export cannot be mistaken for the new score's reference.
JSON_EVALUATION_FILENAMES = ("metrics.json", "reference.ply")
_EVALUATION_RESERVATION = ".rgformer-evaluation.lock"
_INFERENCE_RESERVATION = ".rgformer-inference.lock"


@contextmanager
def _reserve_result_directory(output: str | Path, filenames: tuple[str, ...],
                              marker_name: str, operation: str):
    """Hold an exclusive result namespace from preflight through publication.

    Separate inference and evaluation namespaces may share a directory.
    Individual files still have their own atomic no-replace publication.
    Never steal a marker: a killed owner may have left it behind.
    """
    output = prepare_result_directory(output, filenames)
    marker = output / marker_name
    # A failed exclusive open must never enter the cleanup path.
    try:
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    except FileExistsError as exc:
        raise FileExistsError(
            f"{operation} directory already reserved (active run or stale marker): {marker}"
        ) from exc
    try:
        os.close(fd)
        # Another invocation may have published and released its marker
        # between our first preflight and exclusive creation.
        prepare_result_directory(output, filenames)
        yield output
    except BaseException as exc:
        try:
            marker.unlink()
        except OSError as cleanup_error:
            exc.add_note(f"{operation} reservation cleanup failed: {cleanup_error!r}")
        raise
    else:
        try:
            marker.unlink()
        except OSError as cleanup_error:
            # Already-published results must not be relabeled as failed
            # just because the reservation could not be removed.
            _LOGGER.warning(
                "%s completed but could not remove reservation %s: %r",
                operation, marker, cleanup_error,
            )


def reserve_evaluation_directory(output: str | Path):
    """Reserve the namespace shared by both independent evaluation modes."""
    return _reserve_result_directory(output, JSON_EVALUATION_FILENAMES,
                                     _EVALUATION_RESERVATION, "evaluation")


def reserve_inference_directory(output: str | Path):
    """Reserve every inference filename before loading weights or input."""
    return _reserve_result_directory(output, INFERENCE_FILENAMES,
                                     _INFERENCE_RESERVATION, "inference")


_TERMINATIONS = frozenset(("eos", "timeout", "cancelled", "numerical_error",
                          "resource_error", "runtime_error"))

_FIELDS = ("center", "rotation", "extent", "thickness")
_SHAPES = ((3,), (3, 3), (2,), (1,))
# Same cyclic corner order as geometry.midplane_corners. The lower four
# vertices of a solid are followed by the upper four. All face normals
# point outward for right-handed R; the midplane faces point along +n.
_SIGNS = np.asarray(MIDPLANE_CORNER_SIGNS, dtype=np.float64)
_SOLID_SIGNS = np.concatenate((
    np.column_stack((_SIGNS, -np.ones(4))),
    np.column_stack((_SIGNS, np.ones(4))),
), axis=0)
_MID_FACES = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
_SOLID_FACES = np.array([
    [0, 2, 1], [0, 3, 2],  # -n
    [4, 5, 6], [4, 6, 7],  # +n
    [0, 1, 5], [0, 5, 4],  # -v
    [1, 2, 6], [1, 6, 5],  # +u
    [2, 3, 7], [2, 7, 6],  # +v
    [3, 0, 4], [3, 4, 7],  # -u
], dtype=np.int64)
_PALETTE = np.array([
    [74, 144, 196], [233, 157, 72], [91, 173, 125], [174, 126, 204],
    [220, 106, 116], [68, 175, 181], [185, 169, 82], [122, 142, 196],
    [199, 122, 79], [125, 174, 91], [177, 121, 162], [109, 163, 211],
], dtype=np.uint8)
# Packed PLY records, explicitly little-endian, with no native alignment.
_VERTEX = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8")])
_COLORED_VERTEX = np.dtype(_VERTEX.descr +
                           [("red", "u1"), ("green", "u1"), ("blue", "u1")])
_FACE = np.dtype([("count", "u1"), ("vertex_indices", "<i4", (3,))])
_CHUNK = 4096
# Keep JSON encoding batches much smaller than the numeric PLY chunks.
# This is an export buffering size, never a prediction or generation limit.
_PREDICTION_JSON_CHUNK = 128


def _parameters(parameters: Mapping) -> tuple[np.ndarray, ...]:
    """Check the existing four-field geometry contract; no fitting or repair."""
    arrays = []
    for key, tail in zip(_FIELDS, _SHAPES):
        value = np.asarray(parameters[key])
        if value.dtype.kind not in "fiu" or value.ndim != len(tail) + 1 or value.shape[1:] != tail:
            raise ValueError(f"{key}: invalid export parameter array")
        if arrays and len(value) != len(arrays[0]):
            raise ValueError("inconsistent export plate counts")
        value = value.astype(np.float64, copy=False)
        if not np.isfinite(value).all():
            raise ValueError(f"{key}: non-finite export geometry")
        arrays.append(value)
    if np.any(arrays[2] <= 0) or np.any(arrays[3] <= 0):
        raise ValueError("export dimensions must be positive")
    return tuple(arrays)


def _parameter_source(
        parameters: Mapping | Sequence[Plate]
) -> tuple[int, tuple[np.ndarray, ...] | None, Sequence[Plate] | None]:
    """Select an already-materialized array bank or bounded Plate source.

    Evaluation deliberately keeps its full float64 parameter bank because
    the scorer needs random access to all plates. Independent inference only
    serializes the accepted CPU FP32 snapshots, so it can retain those small
    snapshots and promote one export chunk at a time instead.
    """
    if isinstance(parameters, Mapping):
        arrays = _parameters(parameters)
        return len(arrays[0]), arrays, None
    if isinstance(parameters, Sequence) and not isinstance(
            parameters, (str, bytes, bytearray)):
        return len(parameters), None, parameters
    raise TypeError("export parameters must be a field mapping or a sequence of Plate snapshots")


def _plate_snapshot_values(plate: Plate) -> tuple[np.ndarray, ...]:
    """Read one accepted CPU FP32 snapshot without promotion."""
    if not isinstance(plate, Plate):
        raise TypeError("plate snapshot sequence must contain Plate values")
    plate.validate_shapes()
    if plate.center.device.type != "cpu" or len(plate.center) != 1:
        raise ValueError("expected one accepted CPU plate per ADD")
    return tuple(getattr(plate, key).detach().numpy()[0] for key in _FIELDS)


def _plate_parameter_arrays(plates: Sequence[Plate]) -> tuple[np.ndarray, ...]:
    """Promote one bounded group of accepted CPU snapshots to float64."""
    count = len(plates)
    arrays = tuple(np.empty((count, *tail), dtype=np.float64) for tail in _SHAPES)
    for index, plate in enumerate(plates):
        for value, target in zip(_plate_snapshot_values(plate), arrays):
            # Assignment promotes the stored FP32 value exactly to float64;
            # no reparameterization or rotation repair is performed.
            target[index] = value
    return _parameters(dict(zip(_FIELDS, arrays)))


def _prediction_metadata(termination: str) -> dict:
    from .data import GEOMETRY_METADATA

    if termination not in _TERMINATIONS:
        raise ValueError(f"invalid generation termination: {termination!r}")
    return dict(GEOMETRY_METADATA, generation="autoregressive",
                termination=termination)


def _prediction_patches(arrays: tuple[np.ndarray, ...]) -> Iterator[dict]:
    """Construct exactly one schema-1 patch at a time, in ADD order."""
    for i, (c, r, e, h) in enumerate(zip(*arrays)):
        yield dict(patch_id=i, step=i + 1, center=c.tolist(), rotation=r.tolist(),
                   length=float(e[0]), width=float(e[1]), thickness=float(h[0]))


def prediction_document(parameters: Mapping, termination: str) -> dict:
    """Materialized schema-1 prediction for callers needing a Python document.

    Deployment uses write_prediction_json instead, sharing these field
    constructors and validation without retaining a Python list of patches.
    """
    metadata = _prediction_metadata(termination)
    arrays = _parameters(parameters)
    return dict(metadata, patches=list(_prediction_patches(arrays)))


def write_prediction_json(path: str | Path, parameters: Mapping | Sequence[Plate],
                          termination: str) -> None:
    """Publish a schema-1 prediction with bounded patch encoding batches.

    A field mapping follows the legacy validated array path. A Sequence of
    accepted CPU Plate snapshots is promoted in bounded batches, avoiding an
    inference-only full float64 bank. Invalid later batches still fail the
    private atomic write and never publish a partial final file. Preserve the
    legacy indent=2 layout, UTF-8, field order, numeric representations and
    final newline.
    """
    metadata = _prediction_metadata(termination)
    count, arrays, plates = _parameter_source(parameters)

    def records():
        if arrays is not None:
            yield from _prediction_patches(arrays)
            return
        for start in range(0, count, _PREDICTION_JSON_CHUNK):
            end = min(start + _PREDICTION_JSON_CHUNK, count)
            batch_arrays = _plate_parameter_arrays(plates[start:end])
            for item in _prediction_patches(batch_arrays):
                item["patch_id"] += start
                item["step"] += start
                yield item

    def write(stream):
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, indent=2)
        # Metadata is a nonempty fixed-schema object, so indent=2 ends with
        # a newline and closing brace. Open its last member (the patch array)
        # instead of encoding an entire document or relying on lazy list
        # subclasses / private JSONEncoder internals.
        stream.write(encoder.encode(metadata)[:-2])
        stream.write(',\n  "patches": [')
        patches = records()
        first = True
        # Encoding a small list amortizes encoder construction and avoids
        # creating a fresh recursive encoder for every single patch.
        while batch := list(islice(patches, _PREDICTION_JSON_CHUNK)):
            stream.write("\n" if first else ",\n")
            # A nonempty indent=2 JSON array has outer "[\\n" / "\\n]".
            # Remove only that framing and shift its contents two spaces
            # to match their nesting in the prediction object. The encoder
            # handles all numbers/escaping, including any string newlines.
            body = encoder.encode(batch)[2:-2]
            stream.write("  " + body.replace("\n", "\n  "))
            first = False
            del batch, body
        stream.write("]\n}\n" if first else "\n  ]\n}\n")

    _write_exclusive(path, write, mode="w", encoding="utf-8", newline="\n")


def _header(vertex_count: int, face_count: int, color: bool) -> bytes:
    lines = ["ply", "format binary_little_endian 1.0",
             "comment RGFormer normalized_input",
             f"element vertex {vertex_count}",
             "property double x", "property double y", "property double z"]
    if color:
        lines += ["property uchar red", "property uchar green", "property uchar blue"]
    lines += [f"element face {face_count}",
              "property list uchar int vertex_indices", "end_header"]
    return ("\n".join(lines) + "\n").encode("ascii")


def _write_vertices(stream, points: np.ndarray, colors: np.ndarray | None = None):
    points = points.reshape(-1, 3)
    if not np.isfinite(points).all():
        raise FloatingPointError("non-finite PLY vertex coordinates")
    result = np.empty(len(points), dtype=_VERTEX if colors is None else _COLORED_VERTEX)
    for i, name in enumerate(("x", "y", "z")):
        result[name] = points[:, i]
    if colors is not None:
        for i, name in enumerate(("red", "green", "blue")):
            result[name] = colors[:, i]
    stream.write(result.tobytes())


def _restore_vertex_coordinates(vertices, center, rotation, sizes, signs):
    """Recover selected world coordinates using the entire corner expression.

    A rounded planar dot or midplane vertex is not an exact operand for the
    final solid vertex. When the complete sum is small relative to its terms,
    the lost planar/center residual can dominate the normal displacement.
    Reevaluate those components from the original stored full dimensions,
    rotation coefficients and center, with an exact binary factor of 1/2.
    Keep the ordinary vectorized result outside the cancellation/range band.

    All candidate arrays and scalar reductions belong to the current export
    chunk. This is arithmetic recovery, not geometric snapping or a change
    of the PLY coordinate system, vertex order or size convention.
    """
    axes = rotation[:, :, :sizes.shape[1]]
    tiny = np.finfo(np.float64).tiny
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        # Use full dimensions for a conservative cancellation scale. Do
        # not halve an extreme dimension before deciding if it is active.
        scale = np.maximum(np.abs(center),
                           (np.abs(axes) * sizes[:, None, :]).max(axis=-1))
        active = (center != 0.) | (axes != 0.).any(axis=-1)
        absolute = np.abs(vertices)
        candidates = (~np.isfinite(vertices) |
                      (active[:, None, :] &
                       ((absolute <= scale[:, None, :] * (16. * np.finfo(np.float64).eps)) |
                        (absolute <= tiny))))
    plates, corners, components = np.nonzero(candidates)
    for i, j, k in zip(plates, corners, components):
        try:
            value = exact_dyadic_dot(
                sizes[i], axes[i, k] * signs[j], (center[i, k],),
                product_shift=-1)
        except OverflowError as exc:
            raise FloatingPointError("non-finite PLY vertex coordinates") from exc
        if not np.isfinite(value):
            raise FloatingPointError("non-finite PLY vertex coordinates")
        vertices[i, j, k] = value
    return vertices


def _vertices(center, rotation, extent, thickness, midplanes):
    # Ordinary export coordinates remain float64 (reference is original
    # float64, prediction FP32 promoted exactly). Defer a non-finite
    # intermediate to the same complete-expression range recovery; a
    # genuinely unrepresentable vertex still raises, never clips.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        local = (extent[:, None, :] * .5) * _SIGNS
        mid = local @ rotation[:, :, :2].swapaxes(-1, -2) + center[:, None, :]
        if midplanes:
            vertices = mid
            sizes, signs = extent, _SIGNS
        else:
            offset = (thickness * .5) * rotation[:, :, 2]
            vertices = np.concatenate(
                (mid - offset[:, None, :], mid + offset[:, None, :]), axis=1)
            sizes = np.concatenate((extent, thickness), axis=1)
            signs = _SOLID_SIGNS
    return _restore_vertex_coordinates(vertices, center, rotation, sizes, signs)


def write_plate_ply(path: str | Path, parameters: Mapping | Sequence[Plate], *,
                    midplanes: bool = False, color_by_patch: bool = False) -> None:
    """One independent mesh per plate, no welding, clipping or Boolean union.

    Binary little-endian PLY with double coordinates, optional vertex RGB,
    and triangle faces with signed 32-bit indices. Chunked vertex/face writes
    bound temporary storage; the completed file is published exclusively, so
    a geometry or I/O failure cannot leave a partial final-name PLY. Empty
    meshes contain both zero-count elements.
    """
    n, arrays, plates = _parameter_source(parameters)
    per_plate = 4 if midplanes else 8
    template = _MID_FACES if midplanes else _SOLID_FACES
    # This is only a serialization representation limit, never a generation
    # cap. The largest signed PLY vertex index must remain representable.
    if n * per_plate > np.iinfo(np.int32).max + 1:
        raise OverflowError("PLY vertex index exceeds signed int32 representation")

    def write(stream):
        stream.write(_header(n * per_plate, n * len(template), color_by_patch))
        for start in range(0, n, _CHUNK):
            end = min(start + _CHUNK, n)
            chunk = (tuple(a[start:end] for a in arrays) if arrays is not None
                     else _plate_parameter_arrays(plates[start:end]))
            vertices = _vertices(*chunk, midplanes)
            colors = None
            if color_by_patch:
                colors = np.repeat(_PALETTE[np.arange(start, end) % len(_PALETTE)],
                                   per_plate, axis=0)
            _write_vertices(stream, vertices, colors)
        for start in range(0, n, _CHUNK):
            end = min(start + _CHUNK, n)
            indices = template[None, :, :] + per_plate * np.arange(start, end)[:, None, None]
            faces = np.empty((end - start) * len(template), dtype=_FACE)
            faces["count"] = 3
            faces["vertex_indices"] = indices.reshape(-1, 3)
            stream.write(faces.tobytes())

    _write_exclusive(path, write, mode="wb")


def write_inference_geometry_exports(
        patches_path: str | Path, model_path: str | Path,
        plates: Sequence[Plate], termination: str, *,
        midplanes_path: str | Path | None = None,
        color_by_patch: bool = False) -> None:
    """Stream one inference snapshot sequence to JSON and its requested PLYs.

    The same bounded float64 parameter chunk feeds the JSON records, solid
    mesh and optional midplane mesh. This avoids both a full-sequence
    parameter bank and repeated conversion passes when inference exports more
    than one geometry view. Every final file is still individually published
    without replacement after its private content is complete.
    """
    if not isinstance(plates, Sequence) or isinstance(plates, (str, bytes, bytearray)):
        raise TypeError("inference export requires a sequence of Plate snapshots")
    metadata = _prediction_metadata(termination)
    count = len(plates)
    per_plate = 8
    if count * per_plate > np.iinfo(np.int32).max + 1:
        raise OverflowError("PLY vertex index exceeds signed int32 representation")
    outputs = [
        (patches_path, "w", "utf-8", "\n"),
        (model_path, "wb", None, None),
    ]
    if midplanes_path is not None:
        outputs.append((midplanes_path, "wb", None, None))

    def write(streams):
        json_stream, solid_stream = streams[:2]
        mid_stream = streams[2] if midplanes_path is not None else None
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, indent=2)
        json_stream.write(encoder.encode(metadata)[:-2])
        json_stream.write(',\n  "patches": [')
        solid_stream.write(_header(count * 8, count * len(_SOLID_FACES), color_by_patch))
        if mid_stream is not None:
            mid_stream.write(_header(count * 4, count * len(_MID_FACES), color_by_patch))

        first = True
        for start in range(0, count, _CHUNK):
            end = min(start + _CHUNK, count)
            arrays = _plate_parameter_arrays(plates[start:end])

            # JSON uses smaller encoding batches, but reuses this same
            # bounded numeric chunk instead of promoting the snapshots again.
            records = _prediction_patches(arrays)
            while batch := list(islice(records, _PREDICTION_JSON_CHUNK)):
                for item in batch:
                    item["patch_id"] += start
                    item["step"] += start
                json_stream.write("\n" if first else ",\n")
                body = encoder.encode(batch)[2:-2]
                json_stream.write("  " + body.replace("\n", "\n  "))
                first = False
                del batch, body

            palette = (_PALETTE[np.arange(start, end) % len(_PALETTE)]
                       if color_by_patch else None)
            solid_colors = (np.repeat(palette, 8, axis=0)
                            if palette is not None else None)
            solid_vertices = _vertices(*arrays, False)
            _write_vertices(solid_stream, solid_vertices, solid_colors)
            mid_colors = None
            mid_vertices = None
            if mid_stream is not None:
                mid_colors = (np.repeat(palette, 4, axis=0)
                              if palette is not None else None)
                mid_vertices = _vertices(*arrays, True)
                _write_vertices(mid_stream, mid_vertices, mid_colors)
            # Do not retain the previous numeric/vertex chunk while the next
            # chunk is being assembled.
            del arrays, palette, solid_colors, solid_vertices, mid_colors, mid_vertices

        json_stream.write("]\n}\n" if first else "\n  ]\n}\n")
        for start in range(0, count, _CHUNK):
            end = min(start + _CHUNK, count)
            solid_indices = (_SOLID_FACES[None, :, :]
                             + 8 * np.arange(start, end)[:, None, None])
            solid_faces = np.empty((end - start) * len(_SOLID_FACES), dtype=_FACE)
            solid_faces["count"] = 3
            solid_faces["vertex_indices"] = solid_indices.reshape(-1, 3)
            solid_stream.write(solid_faces.tobytes())
            if mid_stream is not None:
                mid_indices = (_MID_FACES[None, :, :]
                               + 4 * np.arange(start, end)[:, None, None])
                mid_faces = np.empty((end - start) * len(_MID_FACES), dtype=_FACE)
                mid_faces["count"] = 3
                mid_faces["vertex_indices"] = mid_indices.reshape(-1, 3)
                mid_stream.write(mid_faces.tobytes())

    _write_exclusive_group(outputs, write)


def _stage_xyz_ply(path: str | Path, xyz):
    """Stage all original parsed XYZ, in input order (including duplicates).

    Entering this context writes and fsyncs the complete PLY in private.
    After entry neither the context nor its publisher owns the scan. The
    caller can release the original input before running model generation.
    Publishing later retains the normal exclusive final-name contract.
    """
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in "fiu":
        raise ValueError("expected finite original XYZ [M,3]")

    def write(stream):
        stream.write(_header(len(xyz), 0, False))
        for start in range(0, len(xyz), _CHUNK):
            block = xyz[start:start + _CHUNK]
            # Validate the original values in bounded chunks. A bad late
            # row still aborts before publication; no scan-sized bool bank.
            if not np.isfinite(block).all():
                raise ValueError("expected finite original XYZ [M,3]")
            _write_vertices(stream, block)

    return _staged_exclusive(path, write, mode="wb")


def write_xyz_ply(path: str | Path, xyz) -> None:
    """Write all original parsed XYZ with atomic, exclusive publication."""
    with _stage_xyz_ply(path, xyz) as publish:
        publish()
