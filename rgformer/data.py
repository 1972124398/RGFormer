"""Read-only snapshot access, complete XYZ reading and loaders.

The dataset never enumerates the snapshot. Geometry quality and normalization
are the data provider's responsibility (see docs/data-spec.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from contextlib import contextmanager
from copy import copy
from functools import partial
from itertools import chain
import hashlib
import json
import math
import os
import stat
from pathlib import Path, PureWindowsPath
import random
import re
import sqlite3
from typing import BinaryIO, Iterator
from traceback import clear_frames

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info

from .runtime_errors import classify_execution_error, restore_actions
from .numeric_contract import MAX_SEED, round_positive_fp32
from .geometry import (GEOMETRY_METADATA, PLATE_FIELDS, PLATE_FIELD_SHAPES,
                       PLATE_SIZE_FIELDS)


class DataError(ValueError):
    """A data-interface, read, or required numeric conversion failure."""


class SnapshotIdentityError(DataError):
    """The fixed snapshot or selected sample identity cannot be established.

    Unlike a bad scan/reference path, this is an overall evaluation failure.
    """


def valid_sample_id(value) -> bool:
    """A nonempty SQLite text identity, with no embedded NUL."""
    return type(value) is str and bool(value) and "\x00" not in value


def _integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (
        maximum is not None and value > maximum
    ):
        raise DataError(f"{name}: invalid integer {value!r}")
    return value


def derive_seed(seed: int, tag: str) -> int:
    """DESIGN §8.2, independent of Python's process-local hash."""
    _integer(seed, "seed", maximum=MAX_SEED)
    if not isinstance(tag, str) or not tag:
        raise ValueError("seed tag must be a nonempty string")
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & MAX_SEED


def seed_model_rng(seed: int) -> None:
    _integer(seed, "seed", maximum=MAX_SEED)
    random.seed(seed)
    np.random.seed(seed % (1 << 32))
    torch.manual_seed(seed)


def capture_model_rng(device: torch.device | str) -> dict:
    """Independent, CPU, weights_only-compatible main-process RNG snapshot.

    DataLoader workers and draw generators are deliberately not included.
    The dataset has no stochastic transforms; its queued work is disposable.
    """
    device = torch.device(device)
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), int(position), int(has_gauss),
                  float(cached_gaussian)),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": ([state.clone() for state in torch.cuda.get_rng_state_all()]
                       if device.type == "cuda" or torch.cuda.is_initialized() else None),
    }


def restore_model_rng(state: dict, device: torch.device | str, *,
                      failure: BaseException | None = None) -> None:
    """Restore all independent RNGs; incompatible CUDA state is not reseeded.

    Native generators own their state format. Exact continuation requires
    compatible RNG implementations and, for CUDA, the same device mapping.
    """
    device = torch.device(device)

    def restore_numpy():
        algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
        np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32),
                             position, has_gauss, cached_gaussian))

    def restore_cuda():
        cuda = state["torch_cuda"]
        if cuda is None:
            if device.type == "cuda":
                raise ValueError("missing CUDA model RNG state")
            return
        if len(cuda) != torch.cuda.device_count():
            raise ValueError("CUDA model RNG state does not match visible device count")
        # set_rng_state_all can queue lazy callbacks on an uninitialized
        # CUDA runtime. A CPU-model resume may still own saved CUDA RNGs
        # (e.g. CUDA was initialized by its original process). Install them
        # now so errors surface here and the next snapshot retains the bank.
        if not torch.cuda.is_initialized():
            torch.cuda.init()
        torch.cuda.set_rng_state_all(cuda)

    actions = (
        ("CUDA RNG restoration", restore_cuda),
        ("CPU Torch RNG restoration", lambda: torch.set_rng_state(state["torch_cpu"])),
        ("NumPy RNG restoration", restore_numpy),
        ("Python RNG restoration", lambda: random.setstate(state["python"])),
    )
    restore_actions(actions, failure)


# Strict TXT grammar: ASCII separators, decimal/scientific tokens, LF/CRLF.
# NumPy performs the numeric conversion; this only checks the file format.
_DECIMAL = rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_XYZ_LINE = re.compile(rb"[ \t]*" + _DECIMAL + rb"[ \t]+" + _DECIMAL
                       + rb"[ \t]+" + _DECIMAL + rb"[ \t]*(?:\r?\n)?")
_XYZ_FINITE_BLOCK_ROWS = 65536


def _xyz_lines(stream: BinaryIO, path: str | Path) -> Iterator[bytes]:
    """Validate physical rows lazily, with the same error context for all readers."""
    number = 0
    try:
        for number, raw in enumerate(stream, 1):
            if _XYZ_LINE.fullmatch(raw) is None:
                raise DataError(
                    f"{path}:{number}: expected exactly three ASCII decimal fields")
            yield raw
    except OSError as exc:
        # Both the path reader and the cache's already-open stream use this
        # iterator. Preserve the I/O cause and identify the unread record.
        raise DataError(f"{path}:{number + 1}: cannot read XYZ: {exc}") from exc


def read_xyz(path: str | Path) -> torch.Tensor:
    """Read all normalized XYZ as contiguous CPU FP32 [N,3], N >= 1.

    Every physical data row is retained in file order, including duplicates.
    No sampling, padding, coordinate transformation or device transfer belongs
    to this interface. Open/close the file here; cached callers use the same
    numeric parser on their own binary stream.
    """
    path = Path(path)
    try:
        with path.open("rb") as stream:
            return _read_xyz_stream(stream, path)
    except OSError as exc:
        raise DataError(f"{path}: {exc}") from exc


def _read_xyz_stream(stream: BinaryIO, path: str | Path) -> torch.Tensor:
    """Read the complete remaining binary stream without taking file ownership.

    Stream checked lines into NumPy's native numeric reader in FP32. It builds
    the array without retaining the complete text or a Python bank of points.
    The finite check uses bounded temporary masks, independent of point count.
    Capacity limits and geometry processing are outside this parser.
    """
    rows = _xyz_lines(stream, path)
    first = next(rows, None)
    if first is None:
        raise DataError(f"{path}: empty XYZ")
    try:
        values = np.loadtxt(chain((first,), rows), dtype=np.float32, ndmin=2,
                            comments=None, encoding="ascii")
    except DataError:
        raise
    except (ValueError, OverflowError) as exc:
        raise DataError(f"{path}: invalid XYZ number: {exc}") from exc

    for start in range(0, len(values), _XYZ_FINITE_BLOCK_ROWS):
        finite = np.isfinite(values[start:start + _XYZ_FINITE_BLOCK_ROWS])
        if not finite.all():
            row = start + int(np.flatnonzero(~finite.all(axis=1))[0]) + 1
            raise DataError(f"{path}:{row}: number outside finite FP32 range")
    # The returned Tensor is CPU-backed and shares the numeric array's
    # storage. Explicitly guarantee row-major layout at the interface;
    # ascontiguousarray is a no-op for the native contiguous FP32 result.
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))



def _unique_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise DataError(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _reject_constant(value):
    raise DataError(f"nonstandard JSON number: {value}")


def _parse_json_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise DataError("JSON number outside finite float64 range")
    return result


def _number(value, name, positive=False):
    if type(value) not in (int, float):
        raise DataError(f"{name}: expected real number")
    try:
        out = float(value)
    except (OverflowError, ValueError) as exc:
        raise DataError(f"{name}: number outside float64 range") from exc
    if not math.isfinite(out) or (positive and out <= 0):
        raise DataError(f"{name}: invalid finite{' positive' if positive else ''} number")
    return out


def _vector(value, n, name):
    if type(value) is not list or len(value) != n:
        raise DataError(f"{name}: expected array of length {n}")
    return [_number(x, name) for x in value]


@dataclass(frozen=True)
class GeometryRecord:
    """Original float64 parameters and ordinary JSON metadata.

    The reader retains the complete document by default; numeric consumers
    can request a document with only the top-level fields other than patches.
    """
    parameters: dict[str, np.ndarray]
    document: dict

    def training_tensors(self) -> dict[str, torch.Tensor]:
        if len(self.parameters["center"]) == 0:
            raise DataError("training reference must be nonempty")
        return _training_tensors_from_arrays(_fp32_geometry_arrays(self.parameters))


def _fp32_geometry_arrays(parameters):
    """Exactly the reference float64 -> training float32 conversion."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return {k: np.array(v, dtype=np.float32, order="C", copy=True)
                for k, v in parameters.items()}


_FP32_GEOMETRY_NONFINITE = "reference has non-finite FP32 conversion"
_FP32_GEOMETRY_NONPOSITIVE = "reference size becomes nonpositive in FP32"


def _fp32_geometry_error(arrays):
    """Check stored FP32 values; nonfinite has priority over nonpositive."""
    if not all(np.isfinite(v).all() for v in arrays.values()):
        return _FP32_GEOMETRY_NONFINITE
    if not (np.all(arrays["extent"] > 0) and np.all(arrays["thickness"] > 0)):
        return _FP32_GEOMETRY_NONPOSITIVE
    return None


def _training_tensors_from_arrays(arrays):
    """Validate an owned FP32 bank and share its storage with CPU tensors."""
    if len(arrays["center"]) == 0:
        raise DataError("training reference must be nonempty")
    error = _fp32_geometry_error(arrays)
    if error is not None:
        raise DataError(error)
    return {k: torch.from_numpy(v) for k, v in arrays.items()}


def _append_training_geometry_block(blocks, staging, error, *, thickness_only=False):
    """Convert a block, retaining requested values only while training can succeed.

    The small-snapshot producer validates the very same training conversion
    but retains only original FP64 thicknesses for its offline statistic.

    A failed conversion cannot be repaired by later plates. Still decode
    and validate the entire original FP64 document before reporting it.
    Nonfinite conversion anywhere takes priority over nonpositive size.
    Once nonfinite is known, further FP32 conversion is unnecessary.
    """
    if error == _FP32_GEOMETRY_NONFINITE:
        return error
    converted = _fp32_geometry_arrays(staging)
    block_error = _fp32_geometry_error(converted)
    if block_error == _FP32_GEOMETRY_NONFINITE or error is None:
        error = block_error
    if error is None:
        blocks.append({"thickness": staging["thickness"].copy()}
                      if thickness_only else converted)
    else:
        blocks.clear()
    return error


# The compact production reader keeps one JSON value at a time, not a
# complete patches list. These are work sizes, never input/plate limits.
_GEOMETRY_JSON_READ_CHARS = 65536
_GEOMETRY_JSON_PATCH_BLOCK = 512
_JSON_SPACE = " \t\r\n"
_JSON_WHITESPACE = re.compile(r"[ \t\r\n]*")


class _GeometryJSONStream:
    """Stream the outer object and its patches array using stdlib decoding.

    Only container framing is handled here. The JSON decoder still owns
    every value's grammar, escapes, integer/float conversion, and nested
    duplicate-key checks. TextIO handles UTF-8 across read boundaries.
    """
    def __init__(self, stream):
        self.stream = stream
        self.buffer = ""
        self.pos = 0
        self.decoder = json.JSONDecoder(
            object_pairs_hook=_unique_keys, parse_constant=_reject_constant,
            parse_float=_parse_json_float)

    def _refill(self):
        self.buffer = self.stream.read(_GEOMETRY_JSON_READ_CHARS)
        self.pos = 0
        return bool(self.buffer)

    def peek(self):
        """First non-JSON-whitespace character, or '' at EOF."""
        while True:
            self.pos = _JSON_WHITESPACE.match(self.buffer, self.pos).end()
            if self.pos < len(self.buffer):
                return self.buffer[self.pos]
            if not self._refill():
                return ""

    def expect(self, token):
        if self.peek() != token:
            raise DataError(f"expected JSON delimiter {token!r}")
        self.pos += 1

    def value(self):
        # Native decoding is the fast path for self-delimiting values
        # wholly contained in this chunk (normally an entire patch).
        # A scalar or an unsuccessful decode needs its complete frame:
        # e.g. a partial number or string is not a standalone JSON value.
        if self.peek() in ("{", "[", '"'):
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
            except ValueError:
                pass
            else:
                self.pos = end
                return value
        return self._framed_value()

    def _framed_value(self):
        """Collect one complete value; the standard decoder checks grammar.

        Only quotes, escapes, and container boundaries are tracked here.
        No numeric token is classified or converted by the framing code.
        Pieces are joined once, even for a value spanning many chunks.
        """
        pieces = []
        stack = []
        quoted = escaped = False
        while True:
            start = self.pos
            while self.pos < len(self.buffer):
                ch = self.buffer[self.pos]
                if quoted:
                    self.pos += 1
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        quoted = False
                        if not stack:
                            return self.decoder.decode(
                                "".join(pieces) + self.buffer[start:self.pos])
                elif not stack and (ch in _JSON_SPACE or ch in ",:]}"):
                    return self.decoder.decode(
                        "".join(pieces) + self.buffer[start:self.pos])
                else:
                    self.pos += 1
                    if ch == '"':
                        quoted = True
                    elif ch in "{[":
                        stack.append("}" if ch == "{" else "]")
                    elif ch in "}]":
                        if not stack or ch != stack.pop():
                            raise DataError("mismatched JSON container")
                        if not stack:
                            return self.decoder.decode(
                                "".join(pieces) + self.buffer[start:self.pos])
            pieces.append(self.buffer[start:self.pos])
            if not self._refill():
                return self.decoder.decode("".join(pieces))


def _geometry_arrays(n, *, dtype=np.float64):
    return {key: np.empty((n, *tail), dtype=dtype)
            for key, tail in PLATE_FIELD_SHAPES}


def _validate_geometry_metadata(doc, reference):
    for key, value in GEOMETRY_METADATA.items():
        if type(doc.get(key)) is not type(value) or doc.get(key) != value:
            raise DataError(f"invalid/missing {key}")
    if reference and any(k in doc for k in ("generation", "termination", "step")):
        raise DataError("reference cannot contain generation/termination/step")
    if not reference:
        if doc.get("generation") == "autoregressive" and "termination" not in doc:
            raise DataError("autoregressive prediction requires termination")
        for key in ("generation", "termination"):
            if key in doc and (type(doc[key]) is not str or not doc[key]):
                raise DataError(f"invalid {key}")


class _GeometryPatchIds:
    """Exact uniqueness: one contiguous run and a set for other IDs.

    Ordinary sequential exports require only two endpoints. Unordered or
    sparse IDs remain ordinary Python integers, with no ID/plate limit.
    """
    __slots__ = ("_low", "_high", "_sparse")

    def __init__(self):
        self._low = self._high = None
        self._sparse = None

    def add(self, value):
        if self._low is None:
            self._low = self._high = value
            return True

        low, high, sparse = self._low, self._high, self._sparse
        if low <= value <= high or (sparse is not None and value in sparse):
            return False
        if value == low - 1:
            low = value
            while sparse is not None and low - 1 in sparse:
                low -= 1
                sparse.remove(low)
        elif value == high + 1:
            high = value
            while sparse is not None and high + 1 in sparse:
                high += 1
                sparse.remove(high)
        else:
            if sparse is None:
                self._sparse = {value}
            else:
                sparse.add(value)
            return True
        self._low, self._high = low, high
        self._sparse = sparse or None
        return True


def _store_geometry_patch(params, row, patch, i, reference, ids):
    """Validate one schema-1 plate and store its original numeric values."""
    if type(patch) is not dict:
        raise DataError(f"patches[{i}]: expected object")
    if reference and any(k in patch for k in ("generation", "termination", "step")):
        raise DataError("reference cannot contain generation/termination/step")
    if "patch_id" in patch:
        pid = patch["patch_id"]
        if type(pid) is not int or not ids.add(pid):
            raise DataError(f"patches[{i}]: invalid/duplicate patch_id")
    if "step" in patch and type(patch["step"]) is not int:
        raise DataError(f"patches[{i}]: step must be integer")
    params["center"][row] = _vector(patch.get("center"), 3, f"patches[{i}].center")
    r = patch.get("rotation")
    if type(r) is not list or len(r) != 3:
        raise DataError(f"patches[{i}].rotation: expected 3x3 array")
    params["rotation"][row] = [_vector(v, 3, f"patches[{i}].rotation") for v in r]
    params["extent"][row] = [_number(patch.get(k), f"patches[{i}].{k}", True)
                             for k in PLATE_SIZE_FIELDS[:2]]
    key = PLATE_SIZE_FIELDS[2]
    params["thickness"][row, 0] = _number(
        patch.get(key), f"patches[{i}].{key}", True)


def _read_geometry_patch_blocks(reader, reference, *, training=False,
                                retain_parameters=True, patches=None,
                                thickness_only=False):
    """Decode validated numeric blocks with the same strict FP64 parsing.

    Evaluation accumulates original FP64 blocks. Training needs only FP32
    targets: reuse one FP64 staging block and convert each filled portion
    exactly as GeometryRecord.training_tensors does. Keep FP32 blocks, not
    a complete FP64 reference. The outer reader validates the remaining
    document before assembling the final contiguous bank. Check FP32
    validity per converted block, release unusable targets immediately,
    and defer reporting conversion failure until the entire original
    JSON has been validated. The small-snapshot producer follows this
    same conversion but keeps only the original FP64 thickness field.
    A known non-EOS independent prediction
    needs validation and its actual plate count, but no scoring bank:
    reuse one FP64 scratch row instead of retaining any parameter blocks.
    """
    if reader.peek() != "[":
        raise DataError("invalid patches array")
    reader.expect("[")
    blocks = []
    staging = None
    conversion_error = None
    ids = _GeometryPatchIds()
    n = 0
    limit = _GEOMETRY_JSON_PATCH_BLOCK if retain_parameters else 1
    if reader.peek() != "]":
        while True:
            # A schema-1 patch must be an object. Do not materialize an
            # arbitrary array or scalar as a substitute for a plate.
            if reader.peek() != "{":
                raise DataError(f"patches[{n}]: expected object")
            patch = reader.value()
            row = n % limit
            if row == 0 and (staging is None or
                             (retain_parameters and not training)):
                staging = _geometry_arrays(limit)
                if retain_parameters and not training:
                    blocks.append(staging)
            _store_geometry_patch(staging, row, patch, n, reference, ids)
            if patches is not None:
                patches.append(patch)
            del patch
            n += 1
            if training and row + 1 == limit:
                conversion_error = _append_training_geometry_block(
                    blocks, staging, conversion_error,
                    thickness_only=thickness_only)
            if reader.peek() == "]":
                break
            reader.expect(",")
    reader.expect("]")
    if reference and n == 0:
        raise DataError("invalid patches array")
    # IDs are only needed during validation, not for the numeric bank.
    del ids
    if training and n % limit:
        # Never convert uninitialized rows of the last staging block.
        conversion_error = _append_training_geometry_block(
            blocks, {key: value[:n % limit] for key, value in staging.items()},
            conversion_error, thickness_only=thickness_only)
    del staging
    return blocks, n, conversion_error


def _assemble_geometry_patch_bank(blocks, n, *, training=False):
    """Consume private blocks into exact-size, independent contiguous fields.

    Allocate and finish one field before allocating the next. Releasing
    each source field after its copy prevents two complete numeric banks
    from coexisting during assembly. Only the used rows of an evaluation
    tail block are copied; training blocks already have exact lengths.
    """
    if not blocks:
        return _geometry_arrays(0, dtype=np.float32 if training else np.float64)
    if len(blocks) == 1 and len(next(iter(blocks[0].values()))) == n:
        return blocks.pop()

    params = {}
    # Snapshot the key order before consuming the first block's fields.
    for key in tuple(blocks[0]):
        target = np.empty((n, *blocks[0][key].shape[1:]),
                          dtype=blocks[0][key].dtype)
        lo = 0
        for block in blocks:
            source = block.pop(key)
            count = min(len(source), n - lo)
            target[lo:lo + count] = source[:count]
            lo += count
            del source
        params[key] = target
    return params


def _read_geometry_stream(stream, reference, *, training=False,
                          retain_patches=False, discard_failed_prediction=False,
                          thickness_only=False):
    """One strict decoder and schema path for all geometry consumers."""
    if discard_failed_prediction and (reference or training or retain_patches):
        raise ValueError("only independent predictions may omit parameters")
    if training and retain_patches:
        raise ValueError("training does not retain the source document")
    if thickness_only and not (reference and training):
        raise ValueError("thickness-only statistics require a training reference")

    reader = _GeometryJSONStream(stream)
    reader.expect("{")
    doc = {}
    keys = set()
    patch_blocks = None
    omit_parameters = False
    if reader.peek() != "}":
        while True:
            key = reader.value()
            if type(key) is not str:
                raise DataError("expected JSON object key")
            if key in keys:
                raise DataError(f"duplicate JSON key: {key!r}")
            keys.add(key)
            reader.expect(":")
            if key == "patches":
                # Preserve document insertion order when explicitly requested.
                patches = doc.setdefault(key, []) if retain_patches else None
                patch_blocks = _read_geometry_patch_blocks(
                    reader, reference, training=training,
                    retain_parameters=not omit_parameters, patches=patches,
                    thickness_only=thickness_only)
            else:
                doc[key] = reader.value()
                if (discard_failed_prediction and key == "termination"
                        and type(doc[key]) is str and doc[key]
                        and doc[key] != "eos"):
                    # Validate all records and keep the real count even if
                    # failure geometry cannot be used for scoring.
                    omit_parameters = True
                    if patch_blocks is not None:
                        patch_blocks[0].clear()
            if reader.peek() == "}":
                break
            reader.expect(",")
    reader.expect("}")
    if reader.peek():
        raise DataError("extra data after JSON object")
    _validate_geometry_metadata(doc, reference)
    if patch_blocks is None:
        raise DataError("invalid patches array")

    blocks, n, conversion_error = patch_blocks
    if conversion_error is not None:
        raise DataError(conversion_error)
    parameters = (None if omit_parameters else
                  _assemble_geometry_patch_bank(blocks, n, training=training))
    return parameters, doc, n


def _read_geometry_document(path, reference, *, stream=None, **options):
    """Share file ownership/error context, including already-open cache files."""
    path = Path(path)
    try:
        if stream is not None:
            return _read_geometry_stream(stream, reference, **options)
        with path.open("r", encoding="utf-8") as opened:
            return _read_geometry_stream(opened, reference, **options)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise DataError(f"{path}: {exc}") from exc


def read_geometry_json(path: str | Path, *, reference: bool = True,
                       retain_patches: bool = True) -> GeometryRecord:
    """Read strict schema-1 geometry in original CPU float64 precision.

    A reference is nonempty; a prediction may be empty or have a failure
    termination. No rotation correction or geometric quality filter.
    The original patches document is retained only when requested.
    """
    if type(retain_patches) is not bool:
        raise TypeError("retain_patches must be bool")
    parameters, document, _ = _read_geometry_document(
        path, reference, retain_patches=retain_patches)
    return GeometryRecord(parameters, document)


def _read_evaluation_prediction(path: str | Path):
    """Validated FP64 prediction (or None), metadata and actual plate count.

    Only independent evaluation can omit fully validated, explicitly
    non-EOS prediction parameters. Public reads still return partial geometry.
    """
    return _read_geometry_document(path, False, discard_failed_prediction=True)


def _read_training_geometry(path: str | Path, *, stream=None) -> dict[str, torch.Tensor]:
    """Read strict nonempty references into independent CPU FP32 targets.

    Reuse the same schema and original float64 number decoding as evaluation.
    Convert bounded blocks instead of building a full float64 target bank.
    An already-open dataset/cache file is consumed once and not reopened.
    """
    arrays, _, _ = _read_geometry_document(path, True, stream=stream, training=True)
    return {key: torch.from_numpy(value) for key, value in arrays.items()}


def read_training_reference_thicknesses(path: str | Path) -> np.ndarray:
    """Validate a complete training reference and return original FP64 h [N].

    Used only to prepare the offline small-snapshot statistic. Each plate
    still passes the full schema and FP32 target conversion checks; no
    full center/rotation/extent bank or training Tensor is retained.
    """
    arrays, _, _ = _read_geometry_document(
        path, True, training=True, thickness_only=True)
    return arrays["thickness"].reshape(-1)


@dataclass(frozen=True)
class SnapshotMetadata:
    schema_version: int
    database_id: str
    sample_count: int
    thickness_median_normalized: float

    def thickness_scale(self) -> float:
        """Training-only h0: the actual FP32 median, without size clipping."""
        try:
            return round_positive_fp32(self.thickness_median_normalized,
                                       "database metadata h0 (thickness median)")
        except ValueError as exc:
            raise DataError(str(exc)) from exc


@dataclass(frozen=True)
class SampleRecord:
    sample_index: int
    sample_id: str
    scan: Path
    model: Path


def _readonly_database_uri(path: Path) -> str:
    uri = path.as_uri()
    # Windows UNC Path.as_uri() produces file://server/share/...; SQLite
    # normally rejects a non-local URI authority. Encode the server as
    # part of the absolute UNC pathname instead (empty URI authority).
    # Keep pathlib's escaping of spaces, Unicode, #, %, and ? intact.
    if (isinstance(path, PureWindowsPath)
            and uri.startswith("file://") and not uri.startswith("file:///")
            and not uri.startswith(("file://%3F/", "file://./"))):
        uri = "file:////" + uri[len("file://"):]
    return uri + "?mode=ro"


def _connect_readonly(path: Path) -> sqlite3.Connection:
    try:
        return sqlite3.connect(_readonly_database_uri(path), uri=True)
    except (OSError, sqlite3.Error) as exc:
        raise DataError(f"{path}: cannot open read-only database: {exc}; "
                        "check the configured database path and the snapshot file's existence and permissions") from exc


def _read_snapshot_metadata(connection: sqlite3.Connection) -> SnapshotMetadata:
    """Read only the single metadata row of an already open connection."""
    rows = connection.execute(
        "SELECT schema_version, database_id, sample_count, "
        "thickness_median_normalized FROM metadata"
    ).fetchmany(2)
    if len(rows) != 1:
        raise DataError("metadata must contain exactly one row")
    version, ident, count, median = rows[0]
    if type(version) is not int or version != 1:
        raise DataError("metadata schema_version must be integer 1")
    if not isinstance(ident, str) or not ident:
        raise DataError("metadata database_id must be nonempty text")
    _integer(count, "metadata.sample_count", 1, (1 << 63) - 1)
    return SnapshotMetadata(version, ident, count,
                            _number(median, "metadata thickness median", True))


class SnapshotIndex:
    """Immutable run metadata and one read-only connection per reading process.

    The first connection supplies metadata and can serve primary-key reads.
    Fresh readers, spawned workers and reopened stages keep the captured
    metadata; they verify it once on their own connection before reading rows.
    No row enumeration or filesystem traversal is needed.
    """
    def __init__(self, database: str | Path):
        self.path = Path(database).resolve()
        self._connection = None
        self._pid = None
        self.metadata = self._open_connection()

    def __len__(self):
        return self.metadata.sample_count

    def _open_connection(self, expected: SnapshotMetadata | None = None):
        connection = None
        try:
            connection = _connect_readonly(self.path)
            actual = _read_snapshot_metadata(connection)
            if expected is not None and actual != expected:
                raise SnapshotIdentityError(
                    f"{self.path}: snapshot metadata changed on connection open: "
                    f"expected {expected!r}, found {actual!r}")
        except BaseException as exc:
            if connection is not None:
                try:
                    connection.close()
                except BaseException as cleanup_error:
                    exc.add_note(f"unbound snapshot connection cleanup also failed: {cleanup_error!r}")
            if isinstance(exc, SnapshotIdentityError):
                raise
            if isinstance(exc, (sqlite3.Error, DataError)):
                error = (DataError(f"{self.path}: {exc}") if expected is None
                         else SnapshotIdentityError(
                             f"{self.path}: cannot establish snapshot identity on connection open: {exc}"))
                for note in getattr(exc, "__notes__", ()):
                    error.add_note(note)
                raise error from exc
            raise
        # Publish only a successfully validated connection.
        self._connection = connection
        self._pid = os.getpid()
        return actual

    def _get_connection(self):
        if self._connection is not None and self._pid != os.getpid():
            self.close()
        if self._connection is None:
            self._open_connection(self.metadata)
        return self._connection

    def new_reader(self) -> SnapshotIndex:
        """A separate, initially disconnected reader of this exact snapshot.

        To read another training or validation snapshot, construct a new
        SnapshotIndex with its own database path and metadata instead.

        The same connection-free state used for spawn is sufficient for a
        fixed evaluation in this process. Do not reopen/parse metadata just
        to construct another reader; verify its actual handle on first use.
        """
        return copy(self)

    def _lookup_row(self, index: int, *, identity_only: bool,
                    expected_sample_id: str | None = None):
        _integer(index, "sample_index", 0, len(self) - 1)
        query = ("SELECT sample_id FROM samples WHERE sample_index = ?"
                 if identity_only else
                 "SELECT sample_id, scan, model FROM samples WHERE sample_index = ?")
        try:
            row = self._get_connection().execute(query, (index,)).fetchone()
        except sqlite3.Error as exc:
            # We could not establish the selected row's actual identity.
            # Do not convert an index/SQL failure into an ordinary bad file.
            raise SnapshotIdentityError(
                f"{self.path}: cannot query identity at sample_index={index}: {exc}") from exc
        if row is None or not valid_sample_id(row[0]):
            raise SnapshotIdentityError(f"{self.path}: missing/invalid identity at sample_index={index}")
        ident = row[0]
        if expected_sample_id is not None and ident != expected_sample_id:
            raise SnapshotIdentityError(
                f"fixed evaluation identity changed at sample_index={index}: "
                f"expected {expected_sample_id!r}, found {ident!r}")
        return row

    def lookup_id(self, index: int) -> str:
        """Establish a fixed evaluation slot without interpreting file paths."""
        return self._lookup_row(index, identity_only=True)[0]

    def lookup(self, index: int, *, expected_sample_id: str | None = None) -> SampleRecord:
        ident, scan, model = self._lookup_row(
            index, identity_only=False, expected_sample_id=expected_sample_id)
        if not all(isinstance(x, str) and x and "\x00" not in x for x in (scan, model)):
            raise DataError(
                f"{self.path}: sample_index={index}, sample_id={ident!r}: invalid sample paths")
        return SampleRecord(index, ident, self.path.parent / scan, self.path.parent / model)

    def close(self):
        conn = getattr(self, "_connection", None)
        self._connection = None
        self._pid = None
        if conn is not None:
            conn.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_connection"] = None
        state["_pid"] = None
        return state

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        # Closing a read-only index must not hide a primary evaluation error
        # or cancellation, and a close failure after success is still fatal.
        try:
            self.close()
        except BaseException as cleanup_error:
            if exc is None:
                raise
            exc.add_note(f"snapshot index cleanup also failed: {cleanup_error!r}")

    def __del__(self):
        # Interpreter teardown can already have removed sqlite3 internals.
        try:
            self.close()
        except (AttributeError, sqlite3.Error):
            pass


# Total persistent tensor payload budgets for the active readers of ONE
# training loader, not limits on legal observations or total process memory.
# Divide among actual workers (or the main reader when workers=0), so a
# larger worker count cannot multiply the aggregate cache budget.
_TRAIN_SCAN_CACHE_BYTES = 64 * 1024 * 1024
_TRAIN_SCAN_CACHE_ENTRIES = 256
_TRAIN_SCAN_CACHE_MIN_FILE_BYTES = 8 * 1024
# Reference parsing is expensive relative to its small FP32 payload.
# Keep a separate budget so a large scan cannot evict reference geometry.
_TRAIN_REFERENCE_CACHE_BYTES = 8 * 1024 * 1024
_TRAIN_REFERENCE_CACHE_ENTRIES = 256
_TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES = 2 * 1024


def _reader_cache_limits(byte_limit: int, entry_limit: int) -> tuple[int, int]:
    """Equal, non-coordinated shares of a loader-wide cache allowance."""
    worker = get_worker_info()
    readers = worker.num_workers if worker is not None else 1
    return byte_limit // readers, entry_limit // readers


def _file_signature(info):
    # A best-effort freshness check, not a mutable-dataset protocol or a
    # cryptographic identity. DATA_SPEC §5.5 requires immutable files.
    return (info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


class _TrainingTensorCache:
    """Private, process-local LRU of independent CPU tensor payloads."""
    def __init__(self):
        self.pid = os.getpid()
        self.entries = OrderedDict()
        self.bytes = 0

    def __reduce__(self):
        # A spawned worker gets an empty cache, never a copy or shared
        # storage of the parent's tensors. Fork ownership is checked in load.
        return type(self), ()

    def clear(self):
        self.entries.clear()
        self.bytes = 0
        self.pid = os.getpid()

    def discard(self, key):
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.bytes -= entry[2]

    def get(self, key, signature):
        entry = self.entries.get(key)
        if entry is None:
            return None
        if entry[0] != signature:
            self.discard(key)
            return None
        self.entries.move_to_end(key)
        # DataLoader can move/serialize returned tensors into shared
        # storage; callers can also mutate samples. Never expose cache
        # storage, even with a single-process loader.
        return tuple(value.clone() for value in entry[1])

    def _trim(self, byte_limit, entry_limit):
        while self.entries and (self.bytes > byte_limit
                                or len(self.entries) > entry_limit):
            _, removed = self.entries.popitem(last=False)
            self.bytes -= removed[2]

    def put(self, key, signature, tensors, *, byte_limit, entry_limit):
        # Check the complete payload before making any cached copy. A large
        # observation is still returned unchanged to the caller; it does
        # not displace useful entries if it cannot fit even by itself.
        size = sum(value.numel() * value.element_size() for value in tensors)
        self.discard(key)
        if size > byte_limit or entry_limit < 1:
            return
        self._trim(byte_limit - size, entry_limit - 1)
        # Compact, independent storage: a cached view must not retain a
        # larger backing allocation or be exposed to DataLoader IPC.
        cached = tuple(value.clone(memory_format=torch.contiguous_format)
                       for value in tensors)
        self.entries[key] = (signature, cached, size)
        self.bytes += size

    def load(self, path, read, *, min_file_bytes, byte_limit, entry_limit,
             encoding=None):
        """Read one opened file and return independent CPU tensor payloads.

        ``read`` consumes the stream and returns complete static CPU
        coordinates or reference tensors. The passed budgets belong to the
        active readers of the loader; each process receives an equal share.
        File length is only an admission-cost hint, never an input limit.
        The actual tensor byte count determines whether a parsed object fits.
        Snapshot files are immutable by contract; the two ordinary fstats
        detect obvious changes without pathname scans or content hashing.
        """
        if self.pid != os.getpid():
            self.clear()
        byte_limit, entry_limit = _reader_cache_limits(byte_limit, entry_limit)
        # Establish the reader's actual bounds BEFORE looking up a hit.
        # Normally the share is fixed for its entire loader lifetime.
        self._trim(byte_limit, entry_limit)
        signature = None
        enabled = byte_limit > 0 and entry_limit > 0
        try:
            mode = "rb" if encoding is None else "r"
            with path.open(mode, encoding=encoding) as stream:
                if enabled:
                    info = os.fstat(stream.fileno())
                    if stat.S_ISREG(info.st_mode) and info.st_size >= min_file_bytes:
                        signature = _file_signature(info)
                        hit = self.get(path, signature)
                        if hit is not None:
                            return hit
                if signature is None:
                    self.discard(path)
                tensors = read(stream)
                if (signature is not None
                        and _file_signature(os.fstat(stream.fileno())) != signature):
                    signature = None
            if signature is not None:
                self.put(path, signature, tensors, byte_limit=byte_limit,
                         entry_limit=entry_limit)
            return tensors
        except (OSError, DataError) as exc:
            self.discard(path)
            if isinstance(exc, OSError):
                raise DataError(f"{path}: {exc}") from exc
            raise


class _SampleDataset(Dataset):
    """Object-local, complete CPU observations from one snapshot."""
    def __init__(self, index: SnapshotIndex):
        self.index = index

    def __len__(self):
        return len(self.index)

    def _read_scan(self, record: SampleRecord) -> torch.Tensor:
        return read_xyz(record.scan)

    def close(self):
        self.index.close()


class PlateDataset(_SampleDataset):
    """Complete XYZ with a separate unordered FP32 training reference bank."""
    def __init__(self, index: SnapshotIndex):
        super().__init__(index)
        self._scan_cache = _TrainingTensorCache()
        self._reference_cache = _TrainingTensorCache()

    def _training_scan(self, record: SampleRecord) -> torch.Tensor:
        path = record.scan
        # A shared file has the same complete observation, regardless of
        # sample identity or the model's current compression capacity.
        (xyz,) = self._scan_cache.load(
            path, lambda stream: (_read_xyz_stream(stream, path),),
            min_file_bytes=_TRAIN_SCAN_CACHE_MIN_FILE_BYTES,
            byte_limit=_TRAIN_SCAN_CACHE_BYTES,
            entry_limit=_TRAIN_SCAN_CACHE_ENTRIES)
        return xyz

    def _training_reference(self, record: SampleRecord):
        path = record.model

        def read(stream):
            targets = _read_training_geometry(path, stream=stream)
            return tuple(targets[field] for field in PLATE_FIELDS)

        tensors = self._reference_cache.load(
            path, read, encoding="utf-8",
            min_file_bytes=_TRAIN_REFERENCE_CACHE_MIN_FILE_BYTES,
            byte_limit=_TRAIN_REFERENCE_CACHE_BYTES,
            entry_limit=_TRAIN_REFERENCE_CACHE_ENTRIES)
        return dict(zip(PLATE_FIELDS, tensors, strict=True))

    def _load(self, record: SampleRecord):
        try:
            xyz = self._training_scan(record)
            targets = self._training_reference(record)
            return {"xyz": xyz, "sample_index": record.sample_index,
                    "sample_id": record.sample_id, "target_plates": targets}
        except (DataError, OSError) as exc:
            raise DataError(f"sample_index={record.sample_index}, sample_id={record.sample_id!r}: {exc}") from exc
        except Exception as exc:
            # A resource or unexpected input failure still aborts training.
            # Preserve its type (and worker traceback), but identify the draw.
            exc.add_note(f"sample_index={record.sample_index}, sample_id={record.sample_id!r}")
            raise

    def __getitem__(self, index):
        return self._load(self.index.lookup(index))

    def close(self):
        self._scan_cache.clear()
        self._reference_cache.clear()
        super().close()


EVALUATION_SOURCE_KINDS = ("training_internal", "independent_validation", "external")


def validate_fixed_source(index: SnapshotIndex, source: dict, *,
                          count: int | None = None) -> None:
    """Bind an established fixed identity set to its actual snapshot.

    ``count`` is the requested evaluation budget when available. A dataset
    without the evaluation rules still checks the established slot count
    and snapshot identity. No database queries or geometry reads occur here;
    the selected identities are verified by the real primary-key reads.
    """
    if type(source) is not dict:
        raise DataError("fixed evaluation source must be a mapping")
    if "source_kind" in source and (type(source["source_kind"]) is not str
                                    or source["source_kind"] not in EVALUATION_SOURCE_KINDS):
        raise DataError("invalid fixed evaluation source_kind")
    total = len(index)
    k = source.get("actual_count")
    if (source.get("database_id") != index.metadata.database_id
            or type(source.get("sample_count")) is not int
            or source["sample_count"] != total
            or type(k) is not int or not 1 <= k <= total
            or (count is not None and k != min(count, total))):
        raise SnapshotIdentityError(
            f"{index.path}: evaluation source does not match the fixed database/count")
    indices, ids = source.get("sample_indices"), source.get("sample_ids")
    if (type(indices) is not list or type(ids) is not list
            or len(indices) != k or len(ids) != k
            or any(type(i) is not int or not 0 <= i < total for i in indices)
            or indices != sorted(set(indices))
            or any(not valid_sample_id(i) for i in ids)
            or len(set(ids)) != k):
        raise DataError("invalid fixed evaluation identity set")


def fixed_evaluation_source(index: SnapshotIndex, count: int, seed: int,
                            saved: dict | None = None, *,
                            source_kind: str | None = None) -> dict:
    """Select (or verify and reuse) the ordered fixed evaluation identity set.

    An explicitly supplied different database in independent evaluation gets
    its own fixed selection. A same-database saved source must match exactly;
    invalid saved identities are never replaced with new draws. A declared
    source kind is part of formal comparison identity. Same-snapshot reuse
    preserves the saved kind; historical unlabelled sources stay unlabelled
    unless a caller explicitly supplies a kind.
    """
    _integer(count, "evaluation.sample_count", 1)
    meta = index.metadata
    k = min(count, len(index))
    if saved is not None and type(saved) is not dict:
        raise DataError("saved evaluation source must be a mapping")
    if source_kind is not None and (type(source_kind) is not str
                                    or source_kind not in EVALUATION_SOURCE_KINDS):
        raise DataError("invalid fixed evaluation source_kind")
    same = saved is not None and saved.get("database_id") == meta.database_id
    if same:
        validate_fixed_source(index, saved, count=count)
        saved_kind = saved.get("source_kind")
        if saved_kind is not None:
            if source_kind is not None and source_kind != saved_kind:
                raise SnapshotIdentityError("cannot change the saved fixed evaluation source_kind")
            source_kind = saved_kind
        indices, ids = saved["sample_indices"], saved["sample_ids"]
    else:
        indices = sorted(random.Random(derive_seed(seed, "eval_draw")).sample(range(len(index)), k))
    # Only the selected identities are part of establishment. A malformed
    # path or unreadable file is a failure of that existing evaluation slot,
    # not a reason to reject the entire fixed set or redraw it.
    found = [index.lookup_id(i) for i in indices]
    if len(set(found)) != k:
        raise DataError("duplicate sample_id in fixed evaluation source")
    if same and found != ids:
        raise SnapshotIdentityError(f"{index.path}: saved evaluation sample_id mismatch")
    source = {"database_id": meta.database_id, "sample_count": len(index), "actual_count": k,
              "sample_indices": list(indices), "sample_ids": found}
    if source_kind is not None:
        source["source_kind"] = source_kind
    return source


class EvaluationDataset(_SampleDataset):
    """Position-indexed fixed evaluation set; recoverable reads occupy a slot."""
    def __init__(self, index: SnapshotIndex, source: dict):
        # Bind the fixed identities before any rows are read, even when this
        # dataset is used directly rather than through the formal evaluator.
        validate_fixed_source(index, source)
        super().__init__(index)
        self.indices = tuple(source["sample_indices"])
        self.ids = tuple(source["sample_ids"])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        i, ident = self.indices[position], self.ids[position]
        reference_count = None
        ref = None
        try:
            # Verify identity before validating paths or reading geometry.
            # A changed snapshot is not a failed read of the selected sample.
            record = self.index.lookup(i, expected_sample_id=ident)
            # The evaluator needs the original FP64 reference only. Do not
            # allocate FP32 training targets or reject FP64-valid reference
            # values solely because they cannot be converted to training FP32.
            ref = read_geometry_json(record.model, retain_patches=False)
            reference_count = len(ref.parameters["center"])
            xyz = self._read_scan(record)
            return {"sample_index": i, "sample_id": ident, "xyz": xyz,
                    "reference_plates": ref.parameters,
                    "reference_count": reference_count}
        except SnapshotIdentityError:
            raise
        except (DataError, OSError, MemoryError, RuntimeError, FloatingPointError) as exc:
            if isinstance(exc, (DataError, OSError)):
                status = "input_error"
            else:
                status, _ = classify_execution_error(exc, torch.device("cpu"))
                # Known per-object allocation/numeric failures can be
                # recorded; an unexpected loader/sampling bug must abort.
                if status not in ("resource_error", "numerical_error"):
                    raise
            result = {"sample_index": i, "sample_id": ident,
                      "reference_count": reference_count, "termination": status,
                      "error_type": type(exc).__name__, "error": str(exc)}
            if ref is not None:
                # The scan failure does not invalidate the independently
                # read reference. Transfer only the existing FP64 parameters.
                result["reference_plates"] = ref.parameters
            return result


TRAIN_DRAW_PROTOCOL = "sqlite-uniform-replacement-torch-cpu-v1"


def _draw_indices(generator, sample_count, batch_size):
    # The call shape is part of the stream: skipping/replaying individual
    # scalar draws need not be equivalent to drawing whole native batches.
    return torch.randint(0, sample_count, (batch_size,),
                         generator=generator, device="cpu").tolist()


class TrainingDrawCursor:
    """The next *consumed* batch's RNG, independent of speculative prefetch.

    Advance only on delivery of a complete, ordered micro-batch to the
    training consumer. Persist the CPU generator state, not its initial seed
    alone or the sampler's potentially advanced generator. No index history
    is retained. The caller separately owns update/gradient commit semantics.
    """
    def __init__(self, sample_count, batch_size, seed, stage_index):
        self.sample_count = _integer(sample_count, "sample_count", 1, (1 << 63) - 1)
        self.batch_size = _integer(batch_size, "batch_size", 1)
        self.seed = _integer(seed, "seed", maximum=MAX_SEED)
        self.stage_index = _integer(stage_index, "stage_index")
        self.draw_seed = derive_seed(seed, f"train_draw/stage/{stage_index}")
        self._generator = torch.Generator(device="cpu").manual_seed(self.draw_seed)
        self._consumed_batches = 0

    @property
    def consumed_batches(self):
        return self._consumed_batches

    def position(self):
        """Plain metadata suitable for logs; no tensor or prefetched position."""
        return {
            "protocol": TRAIN_DRAW_PROTOCOL, "sample_count": self.sample_count,
            "batch_size": self.batch_size, "seed": self.seed,
            "stage_index": self.stage_index, "draw_seed": self.draw_seed,
            "consumed_batches": self._consumed_batches,
            "consumed_draws": self._consumed_batches * self.batch_size,
        }

    def state_dict(self):
        return {**self.position(), "generator_state": self._generator.get_state().clone()}

    @classmethod
    def from_state(cls, state):
        """Rebuild a consumed cursor in O(1) batches, with no database replay."""
        cursor = cls(state["sample_count"], state["batch_size"],
                     state["seed"], state["stage_index"])
        cursor._consumed_batches = _integer(state["consumed_batches"], "consumed_batches")
        if any(state.get(key) != value for key, value in cursor.position().items()):
            raise DataError("incompatible training draw state")
        rng = state["generator_state"]
        if not isinstance(rng, torch.Tensor) or rng.device.type != "cpu" or rng.dtype != torch.uint8 or rng.ndim != 1:
            raise DataError("training draw generator_state must be a CPU byte vector")
        cursor._generator.set_state(rng)
        return cursor

    def consume(self, indices):
        """Commit exactly one delivered batch, including repeated indices."""
        # The extra CPU randint is cheap compared with actual reading/model
        # work and avoids retaining RNG snapshots for all prefetched batches.
        previous = self._generator.get_state()
        try:
            expected = _draw_indices(self._generator, self.sample_count, self.batch_size)
            if indices != expected:
                raise DataError("delivered training indices differ from the consumed draw stream")
        except BaseException:
            self._generator.set_state(previous)
            raise
        self._consumed_batches += 1


class RandomBatchSampler(Sampler):
    """Finite remaining stage budget, using only a speculative RNG copy."""
    def __init__(self, sample_count, batch_size, accum_steps, updates, seed, stage_index,
                 *, draw_cursor=None):
        total = _integer(updates, "updates", 1) * _integer(accum_steps, "accum_steps", 1)
        if draw_cursor is None:
            draw_cursor = TrainingDrawCursor(sample_count, batch_size, seed, stage_index)
        if (draw_cursor.sample_count, draw_cursor.batch_size, draw_cursor.seed,
                draw_cursor.stage_index) != (sample_count, batch_size, seed, stage_index):
            raise DataError("training draw cursor does not match stage sampling settings")
        if draw_cursor.consumed_batches > total:
            raise DataError("consumed training batches exceed the stage budget")
        self.sample_count = draw_cursor.sample_count
        self.batch_size = draw_cursor.batch_size
        self.batches = total - draw_cursor.consumed_batches
        # Freeze the start position when constructing this finite loader.
        # Re-iteration is not an implicit epoch or a continuation.
        self._start_state = draw_cursor.state_dict()["generator_state"]

    def __len__(self):
        return self.batches

    def __iter__(self):
        generator = torch.Generator(device="cpu").set_state(self._start_state)
        for _ in range(self.batches):
            yield _draw_indices(generator, self.sample_count, self.batch_size)


def collate_fn(samples):
    """Keep the delivered object list in draw order, without padding or copies.

    Coordinates and reference banks retain their own lengths and storage.
    An index within an observation always belongs to that object, never to
    a concatenated batch. The consumer owns this list and may consume it.
    """
    return samples


def transfer_sample_tensor(tensor: torch.Tensor, device, *,
                           pin_memory: bool = False, non_blocking: bool = False,
                           dtype: torch.dtype | None = None) -> torch.Tensor:
    """Transfer only a tensor required by the currently executing sample.

    Raw batches stay in ordinary CPU storage. If requested, stage the actual
    CUDA-bound tensor in pinned host memory immediately before its transfer,
    rather than recursively pinning prefetched observations and references.
    CPU execution never requests CUDA host allocation. The native PyTorch
    copy/allocator owns asynchronous staging lifetimes; do not mutate or
    manually reuse its source storage, and do not hide allocation failures.
    """
    device = torch.device(device)
    if (pin_memory and device.type == "cuda" and tensor.device.type == "cpu"
            and not tensor.is_pinned()):
        tensor = tensor.pin_memory()
    return tensor.to(device=device, dtype=dtype, non_blocking=non_blocking)


def worker_init(worker_id, *, threads):
    """Module-level and picklable for Windows spawn."""
    torch.set_num_threads(threads)


def _loader_options(loader: dict, seed: int) -> dict:
    workers = loader["num_workers"]
    # The loader transports complete, variable-length CPU objects. Pinning
    # here would duplicate all raw coordinates in queued micro-batches,
    # even though the current consumer only transfers the actual reference
    # and the Stem stages bounded point-description/index blocks.
    # loader.pin_memory is honored at the per-sample transfer boundary.
    result = dict(num_workers=workers, pin_memory=False,
                  collate_fn=collate_fn,
                  generator=torch.Generator(device="cpu").manual_seed(seed),
                  in_order=True)
    if workers:
        # Select spawn locally, also on development hosts: workers must not
        # inherit the already initialized model/CUDA runtime or open handles.
        # This does not change Python's process-wide start method.
        result.update(multiprocessing_context="spawn",
                      persistent_workers=loader["persistent_workers"],
                      prefetch_factor=loader["prefetch_factor"],
                      worker_init_fn=partial(worker_init, threads=loader["worker_threads"]))
    return result


def make_train_loader(dataset: PlateDataset, config: dict, updates: int, stage_index: int,
                      *, draw_cursor: TrainingDrawCursor | None = None):
    t = config["train"]
    sampler = RandomBatchSampler(len(dataset), t["batch_size"], t["accum_steps"],
                                 updates, t["seed"], stage_index, draw_cursor=draw_cursor)
    if config["loader"]["num_workers"]:
        # Production stages start empty. Also release a previously warmed
        # direct-reader cache before handing this dataset to worker readers.
        dataset.close()
    return DataLoader(dataset, batch_sampler=sampler,
                      **_loader_options(config["loader"], derive_seed(t["seed"], f"train_loader/stage/{stage_index}")))


def make_eval_loader(dataset: EvaluationDataset, loader: dict, seed: int):
    # Fixed-identity validation may have opened the parent reader. Workers
    # reopen the captured snapshot independently, never a live connection.
    if loader["num_workers"]:
        dataset.close()
    return DataLoader(dataset, batch_size=1, shuffle=False,
                      **_loader_options(loader, derive_seed(seed, "eval_loader")))


def _stop_loader_workers(iterator):
    """Release the native iterator and confirm its children have exited."""
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if shutdown is None:
        return
    workers = tuple(iterator._workers)

    def wait_for_exit():
        # Native shutdown can terminate a child and return before the OS
        # reports its exit. Do not start the other pool in that interval.
        for worker in workers:
            worker.join(timeout=5.0)
        alive = [worker.pid for worker in workers if worker.is_alive()]
        if alive:
            raise RuntimeError(f"DataLoader workers did not exit: {alive}")

    # No public close exists for PyTorch's multiprocessing iterator. Keep
    # the version-dependent native teardown localized; even if it raises,
    # try to reap its children and preserve the primary failure.
    restore_actions((("DataLoader worker shutdown", shutdown),
                     ("DataLoader worker exit", wait_for_exit)))


@contextmanager
def loader_batches(loader):
    """Own one finite native iterator and its prefetched CPU payloads.

    The caller owns the dataset/reader. The exposed consumer becomes closed
    at exit even if a callback or exception retains it.
    """
    iterator = batches = None
    failure = None

    def consume():
        yield from iterator

    try:
        iterator = iter(loader)
        batches = consume()
        yield batches
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            restore_actions((
                ("DataLoader consumer close", lambda: batches.close() if batches is not None else None),
                ("DataLoader iterator cleanup", lambda: _stop_loader_workers(iterator)
                 if iterator is not None else None),
            ), failure)
        finally:
            # A persistent loader owns a reference to its iterator; this
            # context, not an eventual garbage collection, ends that lifetime.
            if isinstance(loader, DataLoader) and loader._iterator is iterator:
                loader._iterator = None
            iterator = batches = loader = None
            if failure is not None:
                # A failed native next() can retain queued payloads through
                # unwound frames. Keep traceback locations, not their locals.
                clear_frames(failure.__traceback__)
