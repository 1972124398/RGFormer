"""Single RGFormer network and shared incremental interface (DESIGN §3–4).

The outer training/generation code owns action selection, sequence length,
sample autocast and runtime protection. This network never reads a database
or reference and does not automatically accept its own candidate.
"""
from __future__ import annotations

import torch
from torch import nn

from ._activation_checkpoint import checkpoint_allowed
from ._defaults import DEFAULT_CONFIG
from .attention import prepare_attention_features, prepare_attention_keys
from .config import resolve_model_config, validate_model_runtime, MODULE_GROUPS
from .decoder import Decoder, PredictionHeads, DecodeState, DecodeOutput
from .encoder import Stem, Encoder, encode_observation_levels
from .geometry import Plate
from .memory import Memory, MemoryBanks, ObservationMemory
from .measurement import geometry_encoding
from .structure import StructureEncoder


def _shared_observation_inputs(observation, structure_encoder, decoder):
    """Prepare the same live bank once for both attention consumers.

    A zero-layer Structure still reads the global observation mean.
    Share its masked feature input with Decoder, without constructing
    unused Structure attention keys. Standalone encoding owns its input.
    Bias-disabled readers share the mask metadata without retaining positions.
    """
    if decoder is None or not decoder.layers:
        return None, None, None
    features = prepare_attention_features(observation.features, observation.mask)
    if not structure_encoder.layers:
        return None, None, features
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
    return structure_keys, decoder_keys, features


def encode_memories(stem, encoder, memory, structure_encoder, xyz, *,
                    compute,
                    checkpoint_encoder=False, checkpoint_structure=False,
                    decoder: Decoder | None = None, checkpoint_decoder=False
                    ) -> MemoryBanks | Memory:
    """The single observation/structure encoding path.

    Standalone callers receive the two unprojected banks. With a Decoder,
    finish the same encoding by projecting its independent fixed K/V once
    per layer. Prepared inputs are sample-local and remain live across the
    two consumers, including non-reentrant checkpoint replay.
    """
    # One diagnostic identity follows the actual observation all the way
    # to both unprojected banks. Decoder projection is a separate consumer,
    # and all per-residual replays happen outside this recording scope.
    with geometry_encoding(scope="dual_memory"):
        levels = encode_observation_levels(
            stem, encoder, xyz, compute=compute,
            use_checkpoint=checkpoint_encoder)
        observation = memory(levels, compute=compute,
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
    return decoder.prepare_memory(
        banks, use_checkpoint=checkpoint_decoder,
        observation_keys=decoder_keys, observation_features=observation_input)


class RGFormer(nn.Module):
    """Fixed architecture with six disjoint parameter-owning submodules."""
    def __init__(self, model: dict):
        super().__init__()
        model = resolve_model_config(model)
        self.stem = Stem(model)
        self.encoder = Encoder(model)
        self.memory = ObservationMemory(model)
        self.structure_encoder = StructureEncoder(model)
        self.decoder = Decoder(model)
        self.prediction_heads = PredictionHeads(model["decoder"]["dim"],
                                                 model["prediction_heads"])
        # Runtime configuration is not part of the parameter/buffer state.
        # Training and deployment set it from effective/base config respectively.
        self.set_runtime(
            compute=DEFAULT_CONFIG["compute"],
            checkpoint={"encoder": False, "structure": False, "decoder": False})

    def set_runtime(self, *, compute: dict, checkpoint: dict):
        """Set numerical and execution settings at stage/deployment boundaries.

        Complete raw observation and all Token center choices are independent
        of training seeds and fixed sampling settings. Numerical compute options
        can affect results; only resource settings that preserve the chosen
        mathematics are interchangeable. This mapping is not a state_dict.

        Global FP32 matmul precision and per-sample autocast belong to the
        outer runner, not this module; no global RNG or mode changes here.
        """
        validate_model_runtime(compute, checkpoint)
        # All values in these two resolved mappings are immutable scalars.
        # Own just the mapping shells, not recursive copies of each value.
        self._runtime = {"compute": dict(compute), "checkpoint": dict(checkpoint)}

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

    def encode(self, xyz: torch.Tensor) -> Memory:
        """Encode one complete CPU FP32 [N,3] object, then project fixed K/V once.

        N is the actual record count. Only the compressed token banks
        contain capacity padding; no raw point mask belongs to this API.
        """
        runtime = self._runtime
        # Root mode controls all three requests; a frozen eval-mode child
        # must still be able to replay a live upstream input.
        return encode_memories(
            self.stem, self.encoder, self.memory, self.structure_encoder,
            xyz,
            compute=runtime["compute"],
            checkpoint_encoder=self._checkpoint_enabled("encoder"),
            checkpoint_structure=self._checkpoint_enabled("structure"),
            decoder=self.decoder, checkpoint_decoder=self._checkpoint_enabled("decoder"))

    def init_decode_state(self, memory: Memory) -> DecodeState:
        return self.decoder.init_decode_state(memory)

    def decode_step(self, memory: Memory, state: DecodeState,
                    prev_plate: Plate | None = None) -> tuple[DecodeOutput, DecodeState]:
        """Consume BOS or the latest committed own ADD, then propose one action.

        The caller owns acceptance. A candidate is not history until the
        next call receives it as prev_plate; this method never reads targets
        or modifies an earlier Plate or the logical prefix of a DecodeState.
        No-gradient eval states may share append-only capacity; states and
        their encoded Memory belong to one sequence and one weight snapshot.
        """
        use_checkpoint = self._checkpoint_enabled("decoder")
        features, new_state = self.decoder(
            memory, state, prev_plate, query_chunk=self._runtime["compute"]["attention_query_chunk"],
            use_checkpoint=use_checkpoint)
        return self.prediction_heads(features, use_checkpoint=use_checkpoint), new_state
