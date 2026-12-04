"""Ordinary reverse-mode activation checkpoint policy (DESIGN §8.3)."""
from __future__ import annotations

import torch


def checkpoint_allowed(requested: bool) -> bool:
    """A training execution request with gradients enabled.

    RGFormer resolves the training-mode and user-option gate at the sequence
    boundary. Submodules receive that request explicitly, including frozen
    eval-mode children of a training model. Do not inspect parameter flags:
    a frozen module can still have differentiable inputs. The actual callers
    use native non-reentrant checkpoint with RNG preservation. Forward AD
    with checkpointing is not a supported execution mode.
    """
    return requested and torch.is_grad_enabled()
