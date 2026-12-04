"""Differentiable FP32 plate geometry (DESIGN §1.1, §4.1–4.3, §5.2).

The reference reader preserves its original float64 arrays separately for
CPU evaluation. No geometry is clipped to a scan bounding box.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import torch
from torch.nn import functional as F

from ._precision import fp32
from .numeric_contract import require_fp32_scalar

EPS = 1e-6


def spatial_norm(delta: torch.Tensor, *, keepdim: bool = False) -> torch.Tensor:
    """Euclidean norm on the last axis in FP32, with zero gradient at zero.

    Keep the coordinate graph live for continuous references and history.
    No epsilon or clipping belongs in the distance itself; callers guard
    their own denominators and mask invalid edges before using the norm.
    """
    with fp32(delta):
        return torch.linalg.vector_norm(delta.float(), dim=-1, keepdim=keepdim)


def _spatial_squared_norm(delta: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distance in FP32, without a sqrt or custom AD."""
    with fp32(delta):
        return delta.float().square().sum(dim=-1)


MIDPLANE_CORNER_SIGNS = ((-1, -1), (1, -1), (1, 1), (-1, 1))
D4_PERMUTATIONS = tuple(
    tuple((start + direction * k) % 4 for k in range(4))
    for direction in (1, -1) for start in range(4)
)


# Canonical field order is also the raw/parameterized prediction payload order.
_PLATE_FIELDS = ("center", "rotation", "extent", "thickness")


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
        return cls(*(value[k] for k in _PLATE_FIELDS))

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self.center, self.rotation, self.extent, self.thickness

    def as_dict(self) -> dict[str, torch.Tensor]:
        return dict(zip(_PLATE_FIELDS, self.tensors()))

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
        if (self.rotation.shape != (n, 3, 3) or self.extent.shape != (n, 2)
                or self.thickness.shape != (n, 1)):
            raise ValueError("invalid plate tensor shapes")
        if count is not None and n != count:
            raise ValueError(f"expected {count} plate(s), got {n}")
        expected_device = self.center.device if device is None else device
        if any(v.device != expected_device or v.dtype != torch.float32 for v in fields):
            raise ValueError("plate parameters must be FP32 on the expected device")


def _safe_unitize(x: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """DESIGN §4.3: scale first and replace small vectors before dividing.

    The positive scale is numerical only; treating it as constant preserves
    the ordinary normalization derivative without differentiating a max-axis
    selection. The supplied fallback is a unit coordinate axis.
    """
    d = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(EPS)
    y = x / d
    small = torch.linalg.vector_norm(y, dim=-1, keepdim=True) < EPS / d
    safe = torch.where(small, fallback, y)
    return safe / torch.linalg.vector_norm(safe, dim=-1, keepdim=True)


def rotation_6d_to_matrix(raw: torch.Tensor) -> torch.Tensor:
    """FP32 right-handed rotation with columns u, v, n (DESIGN §4.3)."""
    if raw.ndim < 1 or raw.shape[-1] != 6:
        raise ValueError("rotation raw must end in six components")
    with fp32(raw):
        a, b = raw.float().split(3, dim=-1)
        x_axis = torch.zeros_like(a)
        x_axis[..., 0] = 1
        u = _safe_unitize(a, x_axis)

        # argmin resolves ties in x/y/z order. A finite unit u cannot be
        # parallel to its least-aligned coordinate axis.
        axis = F.one_hot(u.abs().argmin(dim=-1), num_classes=3).to(u.dtype)
        bhat = _safe_unitize(b, axis)
        q = _rotation_cross(u, bhat)
        parallel = torch.linalg.vector_norm(q, dim=-1, keepdim=True) < EPS
        bhat = torch.where(parallel, axis, bhat)
        q = _rotation_cross(u, bhat)

        n0 = _safe_unitize(q, axis)
        v = _safe_unitize(_rotation_cross(n0, u), axis)
        n = _rotation_cross(u, v)
        return torch.stack((u, v, n), dim=-1)


def positive_size(raw: torch.Tensor, size_floor: float) -> torch.Tensor:
    """DESIGN §4.3: one FP32 Softplus and a positive floor, no upper cap.

    The scalar guard also supports standalone geometry calls; parameterization
    passes all three size channels together, not one validation per head.
    """
    floor = require_fp32_scalar(size_floor, "size_floor", positive=True)
    with fp32(raw):
        return F.softplus(raw.float()) + floor


def size_initial_bias(size: torch.Tensor, size_floor: float) -> torch.Tensor:
    """Stable inverse Softplus with the specified floor-relative bias."""
    floor = require_fp32_scalar(size_floor, "size_floor", positive=True)
    with fp32(size):
        size = size.float()
        if not bool(torch.isfinite(size).all() & (size > 0).all()):
            raise ValueError("initial sizes must be finite and positive")
        x = (size - floor).clamp_min(floor)
        return x + torch.log(-torch.expm1(-x))


def parameterize_plate(raw: torch.Tensor, size_floor: float) -> Plate:
    """Raw order: center3, rotation a/b6, extent2, thickness1.

    Keep raw in the caller for the finite guard; terminal geometry is unused.
    """
    if raw.ndim != 2 or raw.shape[-1] != 12:
        raise ValueError("geometry_raw must be [B,12]")
    # The helpers own their FP32 arithmetic scopes. Casting and slicing do
    # not need an additional autocast context. One Softplus covers L/W/h.
    raw = raw.float()
    rotation = rotation_6d_to_matrix(raw[:, 3:9])
    sizes = positive_size(raw[:, 9:12], size_floor)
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
        return torch.matmul(points.float(), plate.rotation.float().transpose(-1, -2)) + plate.center.float().unsqueeze(-2)


def world_to_local(plate: Plate, points: torch.Tensor) -> torch.Tensor:
    with fp32(points):
        return torch.matmul(points.float() - plate.center.float().unsqueeze(-2), plate.rotation.float())


def spatial_dot3(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return the FP32 three-vector dot product with native autograd."""
    if left.shape[-1] != 3 or right.shape[-1] != 3:
        raise ValueError("spatial_dot3 requires three-component vectors")
    with fp32(left):
        return (left.float() * right.float()).sum(dim=-1)


def _rotation_cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Native FP32 3D cross product used by rotation parameterization."""
    with fp32(a):
        return torch.linalg.cross(a.float(), b.float(), dim=-1)


def _relative_midplane_corners(plate: Plate) -> torch.Tensor:
    """FP32 signed half-extents projected onto the two column axes."""
    half = plate.extent.float() * 0.5
    signs = half.new_tensor(MIDPLANE_CORNER_SIGNS)
    local = half.unsqueeze(-2) * signs  # [N,4,2]
    axes = plate.rotation.float()[..., :, :2]
    # Elementwise products keep geometry in ordinary FP32, independent of
    # feature autocast or CUDA matmul precision. Sum the two axis terms.
    return (local.unsqueeze(-2) * axes.unsqueeze(-3)).sum(dim=-1)


def midplane_corners(plate: Plate, *, relative: bool = False) -> torch.Tensor:
    """[N,4,3], cyclic (-,-),(+,-),(+,+),(-,+)."""
    with fp32(plate.center):
        corners = _relative_midplane_corners(plate)
        return corners if relative else corners + plate.center.float().unsqueeze(-2)


def solid_corners(plate: Plate) -> torch.Tensor:
    """[N,8,3]: cyclic four corners on -normal side, then +normal side.

    Thickness is the full physical size; each face is h/2 from the middle.
    """
    with fp32(plate.center):
        middle = _relative_midplane_corners(plate)
        offset = (plate.thickness.float() * 0.5
                  * plate.rotation.float()[..., :, 2]).unsqueeze(-2)
        corners = torch.cat((middle - offset, middle + offset), dim=-2)
        return corners + plate.center.float().unsqueeze(-2)


def history_geometry(plate: Plate) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed invariant 12 features and the four relative corners, §4.1."""
    with fp32(plate.center):
        n = plate.rotation.float()[..., :, 2]
        nx, ny, nz = n.unbind(dim=-1)
        normal_outer = torch.stack((nx*nx, ny*ny, nz*nz, nx*ny, nx*nz, ny*nz), dim=-1)
        fixed = torch.cat((plate.center.float(),
                           plate.extent.float().sort(dim=-1, descending=True).values,
                           plate.thickness.float(), normal_outer), dim=-1)
        return fixed, _relative_midplane_corners(plate)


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
            or raw.shape != (plate.center.shape[0], 12)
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


def prediction_payload_is_finite(payload: torch.Tensor) -> bool:
    """One host decision for an already packed prediction."""
    return bool(torch.isfinite(payload).all().item())


def geometry_is_finite(raw: torch.Tensor, plate: Plate) -> bool:
    """Check raw and parameterized geometry with one host decision."""
    return prediction_payload_is_finite(pack_prediction_geometry(raw, plate))


# Bounded scratch, not a plate-count limit. Each full block has at most
# 256 * (raw12 + parameterized15 + logit1) FP32 values.
_PREDICTION_CHECK_STEPS = 256


@torch.no_grad()
def require_finite_predictions(raw: Sequence[torch.Tensor], plates: Sequence[Plate],
                               eos_logits: Sequence[torch.Tensor], *,
                               device: torch.device | None = None) -> None:
    """All N ADD geometries and N+1 logits, one synchronized host decision.

    Validate metadata before packing, so cat cannot hide invalid dtypes or
    shapes. Only detached values enter the bounded scratch buffers; the
    original live tensors remain available for matching and supervision.
    No terminal geometry is supplied; zero ADDs and one EOS are also valid.
    """
    n = len(plates)
    if len(raw) != n or len(eos_logits) != n + 1:
        raise ValueError("expected N ADD predictions and N+1 EOS logits")
    if not isinstance(eos_logits[0], torch.Tensor):
        raise ValueError("expected one FP32 EOS logit per step on the sample device")
    device = eos_logits[0].device if device is None else device
    checks = []
    for start in range(0, n + 1, _PREDICTION_CHECK_STEPS):
        values = []
        for t in range(start, min(start + _PREDICTION_CHECK_STEPS, n + 1)):
            logit = eos_logits[t]
            validate_eos_logit(logit, device)
            values.append(logit.detach().reshape(-1))
            if t < n:
                fields = prediction_geometry_fields(raw[t], plates[t], count=1, device=device)
                values.extend(x.detach().reshape(-1) for x in fields)
        checks.append(torch.isfinite(torch.cat(values)).all())
    if not bool(torch.stack(checks).all().item()):
        raise FloatingPointError("non-finite ADD geometry or EOS logit")
