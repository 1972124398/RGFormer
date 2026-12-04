"""Single RGFormer network and shared incremental interface (DESIGN §3–4).

The outer training/generation code owns action selection, sequence length,
sample autocast and runtime protection. This network never reads a database
or reference and does not automatically accept its own candidate.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ._activation_checkpoint import checkpoint_allowed
from ._defaults import DEFAULT_CONFIG
from .attention import prepare_attention_features, prepare_attention_keys
from .config import resolve_model_config, validate_model_runtime, MODULE_GROUPS
from .data import derive_seed
from .decoder import Decoder, PredictionHeads, DecodeState, DecodeOutput
from .encoder import Stem, Encoder, encode_observation_levels
from .geometry import Plate
from .memory import Memory, MemoryBanks, ObservationMemory
from .measurement import phase
from .structure import StructureEncoder


def _shared_observation_inputs(observation, structure_encoder, decoder):
    """Prepare the same live bank once for both attention consumers.

    Standalone and zero-layer paths leave preparation to the actual reader.
    Bias-disabled readers share the mask metadata without retaining positions.
    """
    if decoder is None or not structure_encoder.layers or not decoder.layers:
        return None, None, None
    structure_bias = structure_encoder._spatial_bias
    decoder_bias = decoder.spatial_bias
    keys = prepare_attention_keys(
        observation.xyz, observation.mask, spatial_bias=structure_bias or decoder_bias)
    if structure_bias == decoder_bias:
        structure_keys = decoder_keys = keys
    else:
        mask_only = keys._replace(positions=None)
        structure_keys, decoder_keys = ((keys, mask_only) if structure_bias
                                       else (mask_only, keys))
    return structure_keys, decoder_keys, prepare_attention_features(
        observation.features, observation.mask)


def encode_memories(stem, encoder, memory, structure_encoder, points, point_mask, *,
                    sampling_seed, grid_resolution, compute,
                    checkpoint_encoder=False, checkpoint_structure=False,
                    decoder: Decoder | None = None, checkpoint_decoder=False
                    ) -> MemoryBanks | Memory:
    """The single observation/structure encoding path.

    Standalone callers receive the two unprojected banks. With a Decoder,
    finish the same encoding by projecting its independent fixed K/V once
    per layer. Prepared inputs are sample-local and remain live across the
    two consumers, including non-reentrant checkpoint replay.
    """
    if (points.ndim != 3 or points.shape[-1] != 3
            or points.shape[0] == 0 or points.shape[1] == 0
            or points.dtype != torch.float32 or point_mask.shape != points.shape[:2]
            or point_mask.dtype != torch.bool or point_mask.device != points.device):
        raise ValueError("expected FP32 [B,M,3] points and boolean [B,M] mask on one device")

    levels = encode_observation_levels(
        stem, encoder, points, point_mask, sampling_seed=sampling_seed,
        grid_resolution=grid_resolution, compute=compute,
        use_checkpoint=checkpoint_encoder)
    observation = memory(levels, sampling_seed=sampling_seed,
                         grid_resolution=grid_resolution, compute=compute,
                         use_checkpoint=checkpoint_encoder)
    del levels  # only the observation bank is needed after fusion
    structure_keys, decoder_keys, observation_input = _shared_observation_inputs(
        observation, structure_encoder, decoder)
    structure = structure_encoder(
        observation, compute=compute, use_checkpoint=checkpoint_structure,
        observation_keys=structure_keys, observation_input=observation_input)
    del structure_keys
    banks = MemoryBanks(observation, structure)
    if decoder is None:
        return banks
    with phase("encode.fixed_memory_kv"):
        return decoder.prepare_memory(
            banks, use_checkpoint=checkpoint_decoder,
            observation_keys=decoder_keys, observation_features=observation_input)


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
        validate_model_runtime(sampling_seed, grid_resolution, compute, checkpoint)
        # All values in these two resolved mappings are immutable scalars.
        # Own just the mapping shells, not recursive copies of each value.
        self._runtime = {"sampling_seed": sampling_seed, "grid_resolution": grid_resolution,
                         "compute": dict(compute), "checkpoint": dict(checkpoint)}

    def runtime_settings(self):
        """Independent snapshot suitable for restoring stage execution settings."""
        runtime = self._runtime
        return {**runtime, "compute": dict(runtime["compute"]),
                "checkpoint": dict(runtime["checkpoint"])}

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
        runtime = self._runtime
        # Root mode controls all three requests; a frozen eval-mode child
        # must still be able to replay a live upstream input.
        return encode_memories(
            self.stem, self.encoder, self.memory, self.structure_encoder,
            points, point_mask,
            sampling_seed=runtime["sampling_seed"],
            grid_resolution=runtime["grid_resolution"], compute=runtime["compute"],
            checkpoint_encoder=self._checkpoint_enabled("encoder"),
            checkpoint_structure=self._checkpoint_enabled("structure"),
            decoder=self.decoder, checkpoint_decoder=self._checkpoint_enabled("decoder"))

    def init_decode_state(self, memory: Memory) -> DecodeState:
        return self.decoder.init_decode_state(memory)

    def decode_step(self, memory: Memory, state: DecodeState,
                    prev_plate: Plate | None = None) -> tuple[DecodeOutput, DecodeState]:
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
