"""Execution policy for reverse-mode activation checkpointing.

PyTorch 2.10's non-reentrant checkpoint saves its input tensors through a
custom Function without a JVP. Even if all positional arguments are primal,
a dual captured by a module or a nested cache can change the saved-tensor
sequence and make a later reverse recomputation invalid. Use the ordinary
live graph throughout a forward-AD level, not a failed/replayed checkpoint
or a detached primal. The caller's requested runtime flags are unchanged.
"""
from __future__ import annotations

import torch
from torch.autograd import forward_ad


def checkpoint_allowed(requested: bool) -> bool:
    """Whether to enter a reverse-mode rematerialization frame now.

    Torch 2.10.0 (the project's pinned version) has no public active-level
    query. Isolate its Python level indicator here. Checking actual explicit
    tensor arguments is insufficient for parameter-only and nested-cache
    directions. If the indicator is unavailable or changes type in a
    future Torch version, conservatively retain the live graph instead of
    assuming that recomputation is safe.

    No tensor probing, RNG draws, tensor detachment, runtime mutation or
    device synchronization. Empty forward-AD levels also use the live graph.
    Outside such a level the original reverse-mode policy is unchanged.
    """
    if not requested or not torch.is_grad_enabled():
        return False
    level = getattr(forward_ad, "_current_level", None)
    return type(level) is int and level == -1
