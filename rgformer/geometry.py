"""Shared plate geometry (DESIGN §1.1, §4.1–4.3, §5.2, §7, §10.2).

The six-component rotation uses a local FP64 orthogonalization before
returning the FP32 column-axis matrix.

Learning uses differentiable FP32 geometry; original reference arrays and
promoted predictions use the same corner construction in native CPU FP64.
No geometry is clipped to a scan bounding box.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from math import prod
from typing import Literal, get_args

import numpy as np
import torch
from torch.nn import functional as F

from ._precision import fp32
from .numeric_contract import MIN_POSITIVE_FP32

EPS = 1e-6


def spatial_norm(delta: torch.Tensor, *, keepdim: bool = False) -> torch.Tensor:
    """Euclidean norm on the last axis in FP32, with zero gradient at zero.

    Keep the coordinate graph live. Learned spatial edges and radial
    supervision use stable_spatial_norm below; this is the ordinary native norm.
    No epsilon or clipping belongs in the distance itself; callers guard
    their own denominators and mask invalid edges before using the norm.
    """
    with fp32(delta):
        return torch.linalg.vector_norm(delta.float(), dim=-1, keepdim=keepdim)


# Scale the relative vector, not the absolute coordinates. Powers of two
# preserve the Euclidean formula and leave ordinary FP32 arithmetic intact.
_TINY_DISTANCE = 2.0 ** -60
_TINY_DISTANCE_SCALE = 2.0 ** 100
_LARGE_DISTANCE = 2.0 ** 60
_LARGE_DISTANCE_SCALE = 2.0 ** -80


def _scaled_edge_length(delta):
    magnitude = delta.abs().amax(dim=-1, keepdim=True)
    scale = torch.ones_like(magnitude).masked_fill(
        magnitude < _TINY_DISTANCE, _TINY_DISTANCE_SCALE)
    scale = scale.masked_fill(magnitude >= _LARGE_DISTANCE, _LARGE_DISTANCE_SCALE)
    return scale, spatial_norm(delta * scale)


class _StableEdgeNorm(torch.autograd.Function):
    """Actual unit-direction VJP, with the zero subgradient at coincidence.

    Do not backpropagate through length / scale and then delta * scale:
    those intermediate adjoints can underflow or overflow even when the
    final coordinate adjoint is representable.
    """
    @staticmethod
    def forward(ctx, delta):
        with fp32(delta):
            scale, length = _scaled_edge_length(delta)
            ctx.save_for_backward(delta, scale, length)
            return length / scale.squeeze(-1)

    @staticmethod
    def backward(ctx, grad_length):
        delta, scale, length = ctx.saved_tensors
        with fp32(delta):
            scaled = delta * scale
            # Preserve dependence for a differentiable VJP as before.
            if torch.is_grad_enabled():
                length = spatial_norm(scaled)
            zero = length == 0
            direction = scaled / length.masked_fill(zero, 1)[..., None]
            return (grad_length[..., None] * direction).masked_fill(zero[..., None], 0)


def stable_spatial_norm(delta: torch.Tensor, *, keepdim: bool = False) -> torch.Tensor:
    """FP32 Euclidean norm for spatial edges and supervised corner vectors.

    Only extreme relative vectors are scaled before squaring. A positive
    distance is not floored, a true zero is not assigned a direction, and
    a nonfinite/unrepresentable distance is not replaced with a finite one.
    """
    with fp32(delta):
        delta = delta.float()
        if torch.is_grad_enabled() and delta.requires_grad:
            length = _StableEdgeNorm.apply(delta)
        else:
            scale, scaled_length = _scaled_edge_length(delta)
            length = scaled_length / scale.squeeze(-1)
        return length.unsqueeze(-1) if keepdim else length


# One contract for learned plates, original reference arrays and exports.
# c is the midplane center, R stores right-handed local column axes u/v/n,
# extent holds full L/W, and thickness holds full h. None are canonicalized.
# Field order is also the parameterized prediction payload order.
PLATE_FIELD_SHAPES = (("center", (3,)), ("rotation", (3, 3)),
                      ("extent", (2,)), ("thickness", (1,)))
PLATE_FIELDS = tuple(name for name, _ in PLATE_FIELD_SHAPES)
PLATE_SIZE_FIELDS = ("length", "width", "thickness")
PLATE_RAW_WIDTH = 12  # center3, rotation6, extent2, thickness1
PLATE_PARAMETER_WIDTHS = tuple(prod(shape) for _, shape in PLATE_FIELD_SHAPES)
_GENERATION_STEP_WIDTH = 1 + PLATE_RAW_WIDTH + sum(PLATE_PARAMETER_WIDTHS)
GEOMETRY_METADATA = {
    "schema_version": 1,
    "frame": "normalized_input",
    "primitive_type": "thick_rectangle",
    "target_semantics": "thin_plate_simplification",
    "reference_plane": "midplane",
    "rotation_convention": "local_to_world_matrix_columns_u_v_n",
    "size_convention": "full_dimensions",
}
# The project's own writer and generator share the exact outcome vocabulary.
# Independent geometry input may still carry an external non-EOS status.
GenerationTermination = Literal["eos", "timeout", "cancelled", "numerical_error",
                                "resource_error", "runtime_error"]
GENERATION_TERMINATIONS = frozenset(get_args(GenerationTermination))

MIDPLANE_CORNER_SIGNS = ((-1, -1), (1, -1), (1, 1), (-1, 1))
# The eight perimeter symmetries, not arbitrary permutations of four points.
# An axis exchange also exchanges L/W; the normal follows right-handedness.
D4_PERMUTATIONS = tuple(
    tuple((start + direction * k) % 4 for k in range(4))
    for direction in (1, -1) for start in range(4)
)


def _d4_axis_choices():
    """Derive signed column permutations from the shared cyclic D4 contract."""
    corners = np.asarray(MIDPLANE_CORNER_SIGNS, dtype=np.int8)
    choices = []
    for permutation in D4_PERMUTATIONS:
        a, b, c, _ = corners[list(permutation)]
        u, v = (b - a) // 2, (c - b) // 2
        i, j = int(np.flatnonzero(u)[0]), int(np.flatnonzero(v)[0])
        su, sv = int(u[i]), int(v[j])
        sn = su * sv * (1 if i == 0 else -1)
        choices.append(((i, j, 2), (su, sv, sn)))
    return tuple(choices)


D4_AXIS_CHOICES = _d4_axis_choices()


def d4_frame(extent: np.ndarray, rotation: np.ndarray, option: int):
    """Exact D4 signed frame/extent permutation for CPU scoring.

    Axes and L/W always move together; the normal follows right-handedness.
    Center and thickness are invariant and remain in their original bank.
    No arithmetic normalization or canonicalization is performed here.
    """
    axes, signs = D4_AXIS_CHOICES[option]
    return extent[..., list(axes[:2])], rotation[..., list(axes)] * signs


@dataclass(frozen=True)
class Plate:
    """Live FP32 geometry: [N,3], [N,3,3], [N,2], [N,1].

    Construction and tensor transforms do not scan or synchronize values.
    Validate metadata at a consumer boundary; an unused EOS candidate need
    not be inspected. N=0 is a legal structure, independent of whether a
    particular consumer requires a nonempty set.
    """
    center: torch.Tensor
    rotation: torch.Tensor
    extent: torch.Tensor
    thickness: torch.Tensor

    @classmethod
    def from_mapping(cls, value: Mapping[str, torch.Tensor]) -> Plate:
        return cls(*(value[k] for k in PLATE_FIELDS))

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self.center, self.rotation, self.extent, self.thickness

    def as_dict(self) -> dict[str, torch.Tensor]:
        return dict(zip(PLATE_FIELDS, self.tensors()))

    def to(self, device, *, non_blocking=False) -> Plate:
        return Plate(*(x.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
                       for x in self.tensors()))

    def validate_shapes(self, *, count: int | None = None,
                        device: torch.device | None = None) -> None:
        """Metadata only: no casts, value checks, or device synchronization."""
        fields = self.tensors()
        if not all(isinstance(v, torch.Tensor) for v in fields):
            raise ValueError("plate parameters must be tensors")
        if self.center.ndim != 2 or self.center.shape[-1] != 3:
            raise ValueError("plate center must have shape [N,3]")
        n = self.center.shape[0]
        if any(value.shape != (n, *tail)
               for value, (_, tail) in zip(fields, PLATE_FIELD_SHAPES)):
            raise ValueError("invalid plate tensor shapes")
        if count is not None and n != count:
            raise ValueError(f"expected {count} plate(s), got {n}")
        expected_device = self.center.device if device is None else device
        if any(v.device != expected_device or v.dtype != torch.float32 for v in fields):
            raise ValueError("plate parameters must be FP32 on the expected device")



def validate_plate_parameter_values(arrays: tuple[np.ndarray, ...], *,
                                    context: str = "geometry") -> tuple[np.ndarray, ...]:
    """Check actual stored numeric fields, without geometric fitting or repair.

    The caller has established the common field shapes and floating dtype.
    A zero-size bank is valid here; nonempty reference is a consumer rule.
    """
    for key, value in zip(PLATE_FIELDS, arrays):
        if not np.isfinite(value).all():
            raise ValueError(f"{key}: non-finite {context}")
    if np.any(arrays[2] <= 0) or np.any(arrays[3] <= 0):
        raise ValueError(f"{context} dimensions must be positive")
    return arrays


def read_plate_parameter_arrays(parameters: Mapping, *,
                                context: str = "geometry") -> tuple[np.ndarray, ...]:
    """Shared evaluation/export boundary for CPU parameter banks.

    Preserve original FP64 arrays without copying. Real integer and floating
    arrays are converted to FP64 exactly as before; check the converted
    representation, never round references through FP32 or change axes.
    """
    if not isinstance(parameters, Mapping):
        raise ValueError("expected plate parameter mapping")
    arrays = []
    for key, tail in PLATE_FIELD_SHAPES:
        if key not in parameters:
            raise ValueError(f"missing plate field {key}")
        value = np.asarray(parameters[key])
        if value.dtype.kind not in "fiu":
            raise ValueError(f"{key}: expected real numeric array")
        if value.ndim != len(tail) + 1 or value.shape[1:] != tail:
            raise ValueError(f"{key}: invalid shape {value.shape}")
        if arrays and len(value) != len(arrays[0]):
            raise ValueError("inconsistent plate counts")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            arrays.append(value.astype(np.float64, copy=False))
    return validate_plate_parameter_values(tuple(arrays), context=context)


def snapshot_parameter_arrays(plates: Sequence[Plate], *,
                              check_cancelled=None) -> tuple[np.ndarray, ...]:
    """Promote each accepted CPU FP32 ADD to independent FP64 field storage.

    Scoring owns a full bank; export calls this with bounded chunks. Both
    retain the original ADD order, signed zeros and all stored parameters,
    including noncontiguous tensors, with no reparameterization. The caller
    decides where numeric validation belongs. Optional scoring cancellation
    is checked before allocation and before each later row.
    """
    count = len(plates)
    if count and check_cancelled is not None:
        check_cancelled()
    arrays = tuple(np.empty((count, *tail), dtype=np.float64)
                   for _, tail in PLATE_FIELD_SHAPES)
    for index in range(count):
        if index and check_cancelled is not None:
            check_cancelled()
        plate = plates[index]
        if not isinstance(plate, Plate):
            raise TypeError("plate snapshot sequence must contain Plate values")
        plate.validate_shapes()
        if plate.center.device.type != "cpu" or len(plate.center) != 1:
            raise ValueError("expected one accepted CPU plate per ADD")
        for source, target in zip(plate.tensors(), arrays):
            target[index] = source.detach().numpy()[0]
    return arrays


def _rotation_unitize(x: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """Unitize an FP64 direction, using the existing FP32 epsilon boundary.

    Finite FP32 raw vectors have a safely representable FP64 squared norm.
    Round only the magnitude used in the branch decision to FP32, not the
    direction or denominator. Replace both operands before division.
    """
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    small = norm.float() < EPS
    numerator = torch.where(small, fallback, x)
    denominator = torch.where(small, torch.ones_like(norm), norm)
    return numerator / denominator


def rotation_6d_to_matrix(raw: torch.Tensor) -> torch.Tensor:
    """FP32 column-axis SO(3) output with a small FP64 orthogonalization core.

    The six stored FP32 inputs define the directions. Rounding their unit
    vectors to FP32 before taking a near-parallel cross can destroy the
    transverse component or even choose the wrong fallback branch.
    Keep native autograd in the local FP64 calculation and round the final
    matrix once. Nonfinite input is not repaired; ADD validation owns the
    failure decision (unused terminal geometry is still irrelevant).
    """
    if raw.ndim < 1 or raw.shape[-1] != 6:
        raise ValueError("rotation raw must end in six components")
    with fp32(raw):
        a, b = raw.float().double().split(3, dim=-1)
        x_axis = torch.zeros_like(a)
        x_axis[..., 0] = 1
        u = _rotation_unitize(a, x_axis)

        # Ties resolve in x/y/z order. A finite unit u cannot be parallel
        # to its least-aligned coordinate axis.
        axis = F.one_hot(u.abs().argmin(dim=-1), num_classes=3).to(u.dtype)
        bhat = _rotation_unitize(b, axis)
        q = torch.linalg.cross(u, bhat, dim=-1)
        qnorm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        parallel = qnorm.float() < EPS
        q = torch.where(parallel, torch.linalg.cross(u, axis, dim=-1), q)

        # For finite inputs, either the cross passed the angular threshold
        # or it uses the least-aligned axis. The following norms are nonzero.
        n0 = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        v0 = torch.linalg.cross(n0, u, dim=-1)
        v = v0 / torch.linalg.vector_norm(v0, dim=-1, keepdim=True)
        n = torch.linalg.cross(u, v, dim=-1)
        return torch.stack((u, v, n), dim=-1).float()


def positive_size(raw: torch.Tensor) -> torch.Tensor:
    """Native FP32 Softplus for L/W/h, protected only against rounding to zero.

    The smallest positive FP32 value is a representation boundary, not a
    physical thickness or length constraint. Ordinary positive Softplus
    values and their gradients are unchanged; true underflow saturates.
    Raw nonfinite values remain the caller's responsibility.
    """
    with fp32(raw):
        return F.softplus(raw.float()).clamp_min(MIN_POSITIVE_FP32)


def size_initial_bias(size: torch.Tensor) -> torch.Tensor:
    """Stable inverse Softplus of the actual positive FP32 initial size.

    Initialization is tiny and infrequent. Compute the inverse in FP64 to
    avoid losing positive subnormals in expm1 or log, then round the bias
    once to FP32. This is not a change to the learned forward precision.
    """
    with fp32(size):
        stored = size.float()
        if not bool(torch.isfinite(stored).all() & (stored > 0).all()):
            raise ValueError("initial sizes must remain finite and positive in FP32")
        x = stored.double()
        return (x + torch.log(-torch.expm1(-x))).float()


def parameterize_plate(raw: torch.Tensor) -> Plate:
    """Raw order: center3, rotation a/b6, extent2, thickness1.

    Keep raw in the caller for the finite guard; terminal geometry is unused.
    """
    if raw.ndim != 2 or raw.shape[-1] != PLATE_RAW_WIDTH:
        raise ValueError("geometry_raw must be [B,12]")
    raw = raw.float()
    rotation = rotation_6d_to_matrix(raw[:, 3:9])
    sizes = positive_size(raw[:, 9:12])
    extent, thickness = sizes.split((2, 1), dim=-1)
    return Plate(raw[:, :3], rotation, extent, thickness)


def stack_plates(plates: Sequence[Plate]) -> Plate:
    """Concatenate validated ADD results without detaching."""
    if not plates:
        raise ValueError("stack_plates requires at least one plate")
    return Plate(*(torch.cat(fields, dim=0)
                   for fields in zip(*(p.tensors() for p in plates))))


def take_plates(plates: Plate, indices: torch.Tensor) -> Plate:
    return Plate(*(value[indices] for value in plates.tensors()))


def local_to_world(plate: Plate, points: torch.Tensor) -> torch.Tensor:
    """Local points [...,K,3] to world; R stores column axes."""
    with fp32(points):
        # Three-dimensional coordinates are geometry, not learned feature
        # projections. Elementwise dot products avoid TF32/BF16 internal
        # matmul modes while retaining ordinary FP32 autograd/broadcasting.
        axes = plate.rotation.float().unsqueeze(-3)
        return (points.float().unsqueeze(-2) * axes).sum(-1) + plate.center.float().unsqueeze(-2)


def world_to_local(plate: Plate, points: torch.Tensor) -> torch.Tensor:
    with fp32(points):
        delta = points.float() - plate.center.float().unsqueeze(-2)
        axes = plate.rotation.float().unsqueeze(-3)
        return (delta.unsqueeze(-1) * axes).sum(-2)


def full_dimensions(extent: np.ndarray, thickness: np.ndarray) -> np.ndarray:
    """Join CPU parameter arrays as [..., L/W/h], without changing units."""
    return np.concatenate((extent, thickness), axis=-1)


def half_dimensions(dimensions):
    """Physical half sizes in the input array/tensor's native precision."""
    return dimensions * 0.5


def midplane_corner_offsets(extent, rotation):
    """Shared native-precision cyclic corner offsets, without translation.

    Inputs are a matched Tensor pair (FP32 for learning) or ndarray pair
    (FP64 for evaluation/export). No conversion, orthogonalization or
    clipping is performed here. The leading plate dimensions may be empty.
    Elementwise products avoid feature matmul precision settings and retain
    the original two-term geometry reduction and its native autograd.
    """
    half = half_dimensions(extent)
    signs = (half.new_tensor(MIDPLANE_CORNER_SIGNS)
             if isinstance(half, torch.Tensor)
             else np.asarray(MIDPLANE_CORNER_SIGNS, dtype=half.dtype))
    local = half[..., None, :] * signs
    axes = rotation[..., :, :2]
    return (local[..., None, :] * axes[..., None, :, :]).sum(-1)


def _solid_corner_offsets(midplane, rotation, thickness):
    """Extend cyclic midplane offsets along the actual stored normal."""
    offset = (half_dimensions(thickness) * rotation[..., :, 2])[..., None, :]
    faces = (midplane - offset, midplane + offset)
    return (torch.cat(faces, dim=-2) if isinstance(midplane, torch.Tensor)
            else np.concatenate(faces, axis=-2))


def plate_corners(center, rotation, extent, thickness=None, *, relative=False):
    """Shared four/eight corner construction for the two numeric backends.

    Omitting thickness gives the midplane. Otherwise the four corners on
    -n precede the same four on +n. Relative coordinates preserve the
    small local geometry when a consumer must subtract centers separately.
    World corners add the center once, in the existing native precision.
    """
    corners = midplane_corner_offsets(extent, rotation)
    if thickness is not None:
        corners = _solid_corner_offsets(corners, rotation, thickness)
    return corners if relative else corners + center[..., None, :]


def plate_corner_views(center, rotation, extent, thickness):
    """Both world views from one set of relative midplane offsets.

    The midpoint of rounded solid vertices is not used to reconstruct the
    midplane. Each view translates its own relative offsets exactly once.
    This is used for combined solid/midplane export, not training history.
    """
    midplane = midplane_corner_offsets(extent, rotation)
    solid = _solid_corner_offsets(midplane, rotation, thickness)
    origin = center[..., None, :]
    return solid + origin, midplane + origin


def midplane_corners(plate: Plate, *, relative: bool = False) -> torch.Tensor:
    """FP32 [N,4,3], cyclic (-,-),(+,-),(+,+),(-,+)."""
    with fp32(plate.center):
        return plate_corners(plate.center.float(), plate.rotation.float(),
                             plate.extent.float(), relative=relative)


def solid_corners(plate: Plate) -> torch.Tensor:
    """FP32 [N,8,3]: cyclic four corners on -n, then +n, at h/2."""
    with fp32(plate.center):
        return plate_corners(*(v.float() for v in plate.tensors()))


def history_geometry(
    center: torch.Tensor, rotation: torch.Tensor,
    extent: torch.Tensor, thickness: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Live fixed12, four relative corners, and the same actual normal, §4.1.

    Explicit fields are the checkpoint inputs; there is no reconstructed
    Plate, canonicalized rotation, or second normal extraction for the
    relation prefix. Only the two history extent features are sorted.
    """
    with fp32(center):
        center, rotation, extent, thickness = (
            v.float() for v in (center, rotation, extent, thickness))
        normal = rotation[..., :, 2]
        nx, ny, nz = normal.unbind(dim=-1)
        normal_outer = torch.stack((nx*nx, ny*ny, nz*nz, nx*ny, nx*nz, ny*nz), dim=-1)
        fixed = torch.cat((center, extent.sort(dim=-1, descending=True).values,
                           thickness, normal_outer), dim=-1)
        return fixed, midplane_corner_offsets(extent, rotation), normal


def prediction_geometry_fields(raw: torch.Tensor, plate: Plate, *,
                               count: int | None = None,
                               device: torch.device | None = None) -> tuple[torch.Tensor, ...]:
    """One metadata contract for an ADD's raw12 and four parameter tensors.

    Return the original tensors, in transport order, without inspecting
    values or changing dtype, layout, device or autograd connectivity.
    """
    if not isinstance(plate, Plate):
        raise ValueError("expected a Plate for ADD geometry")
    plate.validate_shapes(count=count, device=device)
    if (not isinstance(raw, torch.Tensor)
            or raw.shape != (plate.center.shape[0], PLATE_RAW_WIDTH)
            or raw.dtype != torch.float32 or raw.device != plate.center.device):
        raise ValueError("ADD raw geometry must be FP32 [N,12] on the plate device")
    return (raw, *plate.tensors())


def validate_eos_logit(logit: torch.Tensor, device: torch.device) -> None:
    """A single-sample logit: [1] (or a scalar), FP32 on the sample device."""
    if (not isinstance(logit, torch.Tensor) or logit.ndim > 1
            or logit.numel() != 1 or logit.dtype != torch.float32
            or logit.device != device):
        raise ValueError("expected one FP32 EOS logit per step on the sample device")


@torch.no_grad()
def pack_prediction_geometry(raw: torch.Tensor, plate: Plate, *,
                             count: int | None = None,
                             device: torch.device | None = None) -> torch.Tensor:
    """Detached FP32 transport buffer, with fresh storage even on CPU."""
    fields = prediction_geometry_fields(raw, plate, count=count, device=device)
    return torch.cat([x.reshape(-1) for x in fields])


def prediction_payload_is_valid(payload: torch.Tensor, *, count: int = 1) -> bool:
    """One host decision: finite raw/parameters and strictly positive sizes.

    The final 3*N values of the packed fields are the full dimensions.
    This also rejects a device-produced zero (e.g. subnormal flushing).
    """
    sizes = payload[-len(PLATE_SIZE_FIELDS) * count:] if count else payload[:0]
    return bool((torch.isfinite(payload).all() & (sizes > 0).all()).item())


def geometry_is_valid(raw: torch.Tensor, plate: Plate) -> bool:
    """Check raw and parameterized geometry with one host decision."""
    payload = pack_prediction_geometry(raw, plate)
    return prediction_payload_is_valid(payload, count=plate.center.shape[0])


# Bounded scratch, not a plate-count limit. Each full block has at most
# 256 * (raw12 + parameterized15 + logit1) FP32 values.
_PREDICTION_CHECK_STEPS = 256


@torch.no_grad()
def _prediction_block_validity(raw: Sequence[torch.Tensor], plates: Sequence[Plate],
                               eos_logits: Sequence[torch.Tensor], *,
                               device: torch.device) -> torch.Tensor:
    """Check a bounded ADD block and an optional final EOS; no host decision."""
    n = len(plates)
    if len(raw) != n or len(eos_logits) not in (n, n + 1) or not eos_logits:
        raise ValueError("expected ADD predictions and their logits, optionally a terminal logit")
    values = []
    for t, logit in enumerate(eos_logits):
        validate_eos_logit(logit, device)
        values.append(logit.detach().reshape(-1))
        if t < n:
            fields = prediction_geometry_fields(raw[t], plates[t], count=1, device=device)
            values.extend(x.detach().reshape(-1) for x in fields)
    packed = torch.cat(values)
    # Each ADD is logit1 + raw12 + parameters15; sizes are the last three.
    sizes = packed[:n * _GENERATION_STEP_WIDTH].reshape(
        n, _GENERATION_STEP_WIDTH)[:, -len(PLATE_SIZE_FIELDS):]
    return torch.isfinite(packed).all() & (sizes > 0).all()


def _require_prediction_checks(checks: Sequence[torch.Tensor]) -> None:
    # Only detached scalar predicates survive the individual blocks.
    # Decide once, before matching or any backward, not on every ADD.
    if not bool(torch.stack(checks).all().item()):
        raise FloatingPointError("non-finite ADD geometry or EOS logit, or nonpositive ADD size")


@torch.no_grad()
def require_valid_predictions(raw: Sequence[torch.Tensor], plates: Sequence[Plate],
                               eos_logits: Sequence[torch.Tensor], *,
                               device: torch.device | None = None) -> None:
    """Validate a supplied complete sequence using the shared bounded guard.

    One synchronized host decision; terminal geometry is never inspected.
    The training rollout uses the same blocks as it produces predictions,
    so only the active block needs a separate list of raw head outputs.
    """
    n = len(plates)
    if len(raw) != n or len(eos_logits) != n + 1:
        raise ValueError("expected N ADD predictions and N+1 EOS logits")
    if not isinstance(eos_logits[0], torch.Tensor):
        raise ValueError("expected one FP32 EOS logit per step on the sample device")
    device = eos_logits[0].device if device is None else device
    checks = []
    for start in range(0, n + 1, _PREDICTION_CHECK_STEPS):
        stop = start + _PREDICTION_CHECK_STEPS
        checks.append(_prediction_block_validity(
            raw[start:stop], plates[start:stop], eos_logits[start:stop], device=device))
    _require_prediction_checks(checks)
