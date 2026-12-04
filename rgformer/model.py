"""Single RGFormer network and shared incremental interface (DESIGN §3–4).

The outer training/generation code owns action selection, sequence length,
sample autocast and runtime protection. This network never reads a database
or reference and does not automatically accept its own candidate.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from ._activation_checkpoint import checkpoint_allowed
from ._defaults import DEFAULT_CONFIG
from .attention import prepare_attention_features, prepare_attention_keys
from .config import resolve_model_config, MODULE_GROUPS
from .data import derive_seed
from .decoder import Decoder, PredictionHeads, DecodeState
from .encoder import Stem, Encoder, encode_observation_levels
from .geometry import Plate
from .memory import Memory, MemoryBanks, ObservationMemory
from .measurement import phase
from .structure import StructureEncoder


def _encode_observation(stem, encoder, memory, points, point_mask, *,
                        sampling_seed, grid_resolution, compute, use_checkpoint=False):
    levels = encode_observation_levels(
        stem, encoder, points, point_mask, sampling_seed=sampling_seed,
        grid_resolution=grid_resolution, compute=compute,
        use_checkpoint=use_checkpoint)
    return memory(levels, sampling_seed=sampling_seed,
                  grid_resolution=grid_resolution, compute=compute,
                  use_checkpoint=use_checkpoint)


def encode_memories(stem, encoder, memory, structure_encoder, points, point_mask, *,
                    sampling_seed, grid_resolution, compute,
                    checkpoint_encoder=False, checkpoint_structure=False):
    """Standalone encoding of two banks, without a Decoder consumer."""
    observation = _encode_observation(
        stem, encoder, memory, points, point_mask, sampling_seed=sampling_seed,
        grid_resolution=grid_resolution, compute=compute,
        use_checkpoint=checkpoint_encoder)
    structure = structure_encoder(observation, compute=compute,
                                  use_checkpoint=checkpoint_structure)
    return MemoryBanks(observation, structure)


def _shared_observation_inputs(observation, structure_encoder, decoder):
    """One live preparation for both consumers of the exact same bank.

    A zero-layer Structure Encoder never reads the bank through attention.
    Keep the standalone preparation policy when either consumer is absent.
    Prepare the union of their coordinate needs; a bias-disabled consumer
    receives only the shared mask metadata, not an unused position tensor.
    """
    if not structure_encoder.layers or not decoder.layers:
        return None, None, None
    structure_bias = structure_encoder._spatial_bias
    decoder_bias = decoder.spatial_bias
    keys = prepare_attention_keys(
        observation.xyz, observation.mask, spatial_bias=structure_bias or decoder_bias)
    structure_keys = keys if structure_bias or keys.positions is None else keys._replace(positions=None)
    decoder_keys = keys if decoder_bias or keys.positions is None else keys._replace(positions=None)
    features = prepare_attention_features(observation.features, observation.mask)
    return structure_keys, decoder_keys, features


class RGFormer(nn.Module):
    """Fixed architecture with six disjoint parameter-owning submodules."""
    def __init__(self, model: dict, geometry: dict):
        super().__init__()
        model, geometry = resolve_model_config(model, geometry)
        self.stem = Stem(model)
        self.encoder = Encoder(model)
        self.memory = ObservationMemory(model)
        self.structure_encoder = StructureEncoder(model)
        self.decoder = Decoder(model)
        self.prediction_heads = PredictionHeads(model["decoder"]["dim"],
                                                 model["prediction_heads"], geometry)
        # Runtime configuration is not part of the parameter/buffer state.
        # Training and deployment set it from effective/base config respectively.
        self.set_runtime(
            sampling_seed=derive_seed(DEFAULT_CONFIG["train"]["seed"], "space_sampling"),
            grid_resolution=DEFAULT_CONFIG["data"]["sampling"]["grid_resolution"],
            compute=DEFAULT_CONFIG["compute"],
            checkpoint={"encoder": False, "structure": False, "decoder": False})

    def set_runtime(self, *, sampling_seed: int, grid_resolution: int,
                    compute: dict, checkpoint: dict):
        """Set execution-only settings at sequence/update boundaries.

        Global FP32 matmul precision and per-sample autocast belong to the
        outer runner, not this module; no global RNG or mode changes here.
        """
        if type(sampling_seed) is not int or not 0 <= sampling_seed < 2**63:
            raise ValueError("sampling_seed must be an integer in [0,2**63)")
        if type(grid_resolution) is not int or grid_resolution < 1:
            raise ValueError("grid_resolution must be a positive integer")
        if set(compute) != set(DEFAULT_CONFIG["compute"]):
            raise ValueError("compute must contain the resolved runtime fields")
        for key in ("knn_query_chunk", "geometry_message_chunk", "attention_query_chunk"):
            if type(compute[key]) is not int or compute[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if compute["knn_distance_mode"] not in ("direct", "mm", "auto"):
            raise ValueError("invalid knn_distance_mode")
        if compute["matmul_precision"] not in ("highest", "high", "medium"):
            raise ValueError("invalid matmul_precision")
        if (set(checkpoint) != {"encoder", "structure", "decoder"}
                or any(type(v) is not bool for v in checkpoint.values())):
            raise ValueError("checkpoint must contain encoder/structure/decoder booleans")
        self._runtime = {"sampling_seed": sampling_seed, "grid_resolution": grid_resolution,
                         "compute": deepcopy(compute), "checkpoint": deepcopy(checkpoint)}

    def runtime_settings(self):
        """Independent snapshot suitable for restoring stage execution settings."""
        return deepcopy(self._runtime)

    def parameter_modules(self):
        """Fixed ordered module groups for AdamW and freezing control."""
        return tuple((name, getattr(self, name)) for name in MODULE_GROUPS)

    def initialize_for_training(self, h0: float):
        """Explicit fresh-run head initialization, never called by loading."""
        self.prediction_heads.initialize_for_training(h0)

    def _checkpoint_enabled(self, name):
        # Root training mode owns the execution request. Stage-frozen
        # children run in eval mode, but still need upstream gradients.
        return checkpoint_allowed(self.training and self._runtime["checkpoint"][name])

    def encode(self, points: torch.Tensor, point_mask: torch.Tensor) -> Memory:
        """Encode once and project each layer's two fixed K/V pairs once."""
        if (points.ndim != 3 or points.shape[-1] != 3
                or points.shape[0] == 0 or points.shape[1] == 0
                or points.dtype != torch.float32 or point_mask.shape != points.shape[:2]
                or point_mask.dtype != torch.bool or point_mask.device != points.device):
            raise ValueError("expected FP32 [B,M,3] points and boolean [B,M] mask on one device")
        r = self._runtime
        observation = _encode_observation(
            self.stem, self.encoder, self.memory, points, point_mask,
            sampling_seed=r["sampling_seed"], grid_resolution=r["grid_resolution"],
            compute=r["compute"], use_checkpoint=self._checkpoint_enabled("encoder"))
        # The two attention consumers see exactly this immutable bank.
        # Keep its preparation local to this encode, live across both
        # modules and explicit in their checkpoint frames.
        structure_keys, decoder_keys, observation_input = _shared_observation_inputs(
            observation, self.structure_encoder, self.decoder)
        structure = self.structure_encoder(
            observation, compute=r["compute"],
            use_checkpoint=self._checkpoint_enabled("structure"),
            observation_keys=structure_keys, observation_input=observation_input)
        del structure_keys
        with phase("encode.fixed_memory_kv"):
            return self.decoder.prepare_memory(
                MemoryBanks(observation, structure),
                use_checkpoint=self._checkpoint_enabled("decoder"),
                observation_keys=decoder_keys, observation_features=observation_input)

    def init_decode_state(self, memory: Memory) -> DecodeState:
        return self.decoder.init_decode_state(memory)

    def decode_step(self, memory: Memory, state: DecodeState, prev_plate: Plate | None = None):
        use_checkpoint = self._checkpoint_enabled("decoder")
        features, new_state = self.decoder(
            memory, state, prev_plate, query_chunk=self._runtime["compute"]["attention_query_chunk"],
            use_checkpoint=use_checkpoint)
        return self.prediction_heads(features, use_checkpoint=use_checkpoint), new_state


def run_inference(
    *,
    checkpoint: Path,
    input_path: Path,
    output: Path,
    weights: str | None = None,
    eos_threshold: float | None = None,
    timeout_seconds: float | None = None,
    device: str | torch.device = "cuda:0",
    cancelled=None,
):
    """Independent deployment using the shared checkpoint and generator."""
    from .inference import run_inference as deploy

    return deploy(checkpoint=checkpoint, input_path=input_path, output=output,
                  weights=weights, eos_threshold=eos_threshold,
                  timeout_seconds=timeout_seconds, device=device, cancelled=cancelled)
