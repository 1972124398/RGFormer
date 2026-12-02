"""Chunked spatial attention, DESIGN §3.3/3.5 and §9.2.

Q/K/V may have different source widths. Project the entire key/value bank
once, then each query chunk attends to ALL keys. The projected API also
supports reuse of fixed memory K/V by the incremental decoder.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .components import MLP, fp32, zero_invalid
from .geometry import spatial_norm


class SpatialAttention(nn.Module):
    def __init__(self, query_dim: int, key_dim: int, heads: int, cfg: dict):
        super().__init__()
        self.heads = heads
        head_dim = cfg["head_dim"]
        if head_dim is None:
            if query_dim % heads:
                raise ValueError("automatic head_dim requires query channels divisible by heads")
            head_dim = query_dim // heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.q = nn.Linear(query_dim, inner, bias=cfg["qkv_bias"])
        self.k = nn.Linear(key_dim, inner, bias=cfg["qkv_bias"])
        self.v = nn.Linear(key_dim, inner, bias=cfg["qkv_bias"])
        self.out = nn.Linear(inner, query_dim)
        self.bias = MLP(4, cfg["bias_hidden_dims"], heads) if cfg["spatial_bias"] else None
        self.dropout = cfg["dropout"]
        self.projection_dropout = nn.Dropout(cfg["projection_dropout"])

    def _heads(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def project_kv(self, key_features, key_mask):
        x = zero_invalid(key_features, key_mask)
        # Zero projections at invalid keys as well (Linear can have bias).
        return (self._heads(zero_invalid(self.k(x), key_mask)),
                self._heads(zero_invalid(self.v(x), key_mask)))

    def _attend_chunk(self, q, k, v, qpos, kpos, active, key_mask, safe_keys):
        """One query block reads ALL keys; retain the original bias and SDPA."""
        if self.bias is None:
            attn_mask = safe_keys[:, None, None, :]
        else:
            with fp32(qpos):
                # Only real query/key pairs have geometry. Zero invalid
                # edges before norm and the learned bias, rather than
                # masking a potentially non-finite bias after the MLP.
                # In particular the dummy key is not a real spatial
                # position. This also protects its backward path.
                pair_valid = (active[:, :, None] &
                              key_mask[:, None, :])
                delta = (qpos[:, :, None, :] - kpos[:, None, :, :]
                         ).masked_fill(~pair_valid[..., None], 0)
                dist = spatial_norm(delta, keepdim=True)
                # Also mask ignored affine rows before hidden
                # activations: zero geometry alone does not remove
                # learned biases or their potentially overflowing MLP.
                spatial = self.bias(torch.cat((delta, dist), dim=-1),
                                    valid=pair_valid).permute(0, 3, 1, 2)
                attn_mask = spatial.to(q.dtype).masked_fill(
                    ~safe_keys[:, None, None, :], -torch.inf)
        result = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        # Ignored queries must also be absent from the output Linear's
        # weight gradient, not just zeroed after its bias/dropout.
        result = result.transpose(1, 2).reshape(
            q.shape[0], q.shape[-2], self.heads*self.head_dim)
        return zero_invalid(result, active)

    def attend_projected(self, query_features, query_xyz, query_mask,
                         key_xyz, key_mask, kv, *, query_chunk: int,
                         checkpoint_chunks: bool = False):
        """Read pre-projected K/V; no learned cache mutation or detach.

        The optional training-only chunk policy keeps Q/K/V and the
        sanitized positions live outside the rematerialization frames.
        Each frame reads all keys and reconstructs only its query block.
        A single query block retains the ordinary direct path so callers
        can use their existing whole-attention checkpoint instead.
        """
        if query_chunk < 1:
            raise ValueError("attention query_chunk must be positive")
        k, v = kv
        if query_features.shape[1] == 0 or k.shape[-2] == 0:
            raise ValueError("attention requires positive allocated token capacities")
        has_key = key_mask.any(dim=-1)
        active = query_mask & has_key[:, None]
        # An ignored query (padding OR an empty memory) must not enter
        # the dot product with an overflowing projection. Mask before
        # Linear for its weight gradient and after it for its bias.
        q = self._heads(zero_invalid(
            self.q(zero_invalid(query_features, active)), active))
        # A fully empty sample uses one dummy, zero K/V slot. Never pass
        # an all-masked row to SDPA. Other samples retain their real keys.
        first = torch.arange(key_mask.shape[1], device=key_mask.device) == 0
        safe_keys = key_mask | (~has_key[:, None] & first[None])
        qpos = kpos = None
        if self.bias is not None:
            with fp32(query_xyz):
                qpos = zero_invalid(query_xyz.float(), active)
                kpos = zero_invalid(key_xyz.float(), key_mask)
        outputs = []
        replay = (checkpoint_chunks and torch.is_grad_enabled()
                  and q.shape[-2] > query_chunk)
        for start in range(0, q.shape[-2], query_chunk):
            end = min(start + query_chunk, q.shape[-2])
            args = (q[:, :, start:end], k, v,
                    qpos[:, start:end] if qpos is not None else None, kpos,
                    active[:, start:end], key_mask, safe_keys)
            # All blocks use the same live K/V projections. The positional
            # bias and SDPA saved states are reconstructed only for the
            # block requested by backward, not for all query blocks.
            if replay:
                outputs.append(checkpoint(self._attend_chunk, *args,
                                          use_reentrant=False, preserve_rng_state=True))
            else:
                outputs.append(self._attend_chunk(*args))
        y = self.projection_dropout(self.out(torch.cat(outputs, dim=1)))
        return zero_invalid(y, active)

    def forward(self, query_features, query_xyz, query_mask,
                key_features, key_xyz, key_mask, *, query_chunk: int,
                checkpoint_chunks: bool = False):
        kv = self.project_kv(key_features, key_mask)
        return self.attend_projected(query_features, query_xyz, query_mask,
                                     key_xyz, key_mask, kv, query_chunk=query_chunk,
                                     checkpoint_chunks=checkpoint_chunks)
