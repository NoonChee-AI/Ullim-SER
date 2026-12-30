# Copyright 2026 inDJ
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Ullim: Korean speech emotion recognition on top of a frozen Whisper encoder with a LoRA adapter."""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from torch import nn
from transformers import PreTrainedModel, WhisperConfig
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.whisper.modeling_whisper import WhisperEncoder

from .configuration_ullim import UllimConfig, checked_neutral_bias, require_verified_transformers

require_verified_transformers()

NEUTRAL_INDEX = 0


def build_encoder(config: UllimConfig) -> WhisperEncoder:
    """Create the Whisper encoder with LoRA layers on its attention projections. Its weights are loaded afterwards."""
    whisper_config = WhisperConfig(
        num_mel_bins=config.num_mel_bins,
        d_model=config.hidden_size,
        encoder_layers=config.num_encoder_states - 1,
        encoder_attention_heads=config.encoder_attention_heads,
        encoder_ffn_dim=config.encoder_ffn_dim,
        max_source_positions=config.max_source_positions,
    )
    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.lora_target_modules),
        bias="none",
        inference_mode=True,
    )
    return inject_adapter_in_model(lora_config, WhisperEncoder(whisper_config))


class UllimForAudioClassification(PreTrainedModel):
    r"""
    Classifies the emotion of a Korean utterance as neutral, happy, sad or angry.

    The frozen Whisper encoder, its LoRA adapter and the classifier are all stored in the model file. The encoder
    weights come from `config.base_model_name_or_path` and are not downloaded again.

    The returned logits are already divided by `config.calibration_temperature` and include `config.neutral_bias` on
    the neutral class, so `logits.softmax(-1)` gives the final probabilities.

    The encoder weights are kept in bfloat16 on CUDA devices and in float32 elsewhere, which is the precision the
    model was trained and evaluated with. Converting the model to another dtype is not supported. The model file
    stores the encoder weights in bfloat16, which holds their values exactly.
    """

    config_class = UllimConfig
    base_model_prefix = "ullim"
    main_input_name = "input_features"

    def __init__(self, config: UllimConfig):
        super().__init__(config)
        self.layer_weights = nn.Parameter(torch.zeros(config.num_encoder_states))
        self.projector = nn.Linear(config.hidden_size, config.classifier_proj_size)
        self.classifier = nn.Linear(config.classifier_proj_size, config.num_labels)
        # The encoder comes after the classifier so that `model.dtype`, which reads the first parameter, stays float32.
        self.encoder = build_encoder(config)
        self.encoder.requires_grad_(False)
        self.post_init()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        loaded = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        # Loading replaces the parameters with new ones, which would leave the frozen encoder trainable.
        model.encoder.requires_grad_(False)
        return loaded

    def save_pretrained(self, *args, **kwargs):
        # The adapter was trained on encoder weights rounded to bfloat16, so bfloat16 stores them without loss
        # in half the space of float32.
        self._set_encoder_precision(torch.bfloat16)
        try:
            return super().save_pretrained(*args, **kwargs)
        finally:
            self._match_precision_to_device()

    def _set_encoder_precision(self, precision: torch.dtype) -> None:
        """Convert the frozen encoder weights to `precision`. LoRA weights stay float32."""
        # One frozen weight tells the state of all of them, which avoids scanning every parameter on each call.
        if self.encoder.conv1.weight.dtype != precision:
            for name, parameter in self.encoder.named_parameters():
                if "lora_" not in name:
                    parameter.data = parameter.data.to(precision)

    def _match_precision_to_device(self) -> torch.dtype:
        """Keep the frozen encoder weights in bfloat16 on CUDA and in float32 elsewhere."""
        device = self.projector.weight.device
        precision = torch.bfloat16 if device.type == "cuda" else torch.float32
        self._set_encoder_precision(precision)
        return precision

    @staticmethod
    def _target_device(arguments: tuple, keyword_arguments: dict) -> torch.device | None:
        for candidate in (keyword_arguments.get("device"), *arguments):
            if isinstance(candidate, int):
                return torch.device("cuda", candidate)
            if isinstance(candidate, (str, torch.device)):
                return torch.device(candidate)
        return None

    def to(self, *args, **kwargs):
        target = self._target_device(args, kwargs)
        if target is not None and target.type == "cuda":
            # Converting before the move keeps the GPU from holding a float32 copy of the encoder.
            self._set_encoder_precision(torch.bfloat16)
        return super().to(*args, **kwargs)

    def cuda(self, device=None):
        self._set_encoder_precision(torch.bfloat16)
        return super().cuda(device)

    def _encode(self, input_features: torch.Tensor, attention_mask: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Run the encoder on features of the actual length and return every hidden state with its frame mask."""
        encoder = self.encoder
        # The Whisper convolutions take the mel bins on the second axis.
        hidden = F.gelu(encoder.conv1(input_features.transpose(1, 2)))
        hidden = F.gelu(encoder.conv2(hidden)).permute(0, 2, 1)
        frame_count = hidden.shape[1]
        if frame_count > encoder.embed_positions.weight.shape[0]:
            raise ValueError("The input is longer than the 30 seconds the Whisper encoder supports.")
        hidden = hidden + encoder.embed_positions.weight[:frame_count].to(hidden.dtype)
        frame_mask = attention_mask[:, ::2][:, :frame_count]
        layer_mask = frame_mask[:, None, None, :]
        states = [hidden]
        for layer in encoder.layers:
            output = layer(hidden, layer_mask)
            hidden = output[0] if isinstance(output, tuple) else output
            states.append(hidden)
        states[-1] = encoder.layer_norm(hidden)
        return states, frame_mask

    def _classify(self, states: list[torch.Tensor], frame_mask: torch.Tensor) -> torch.Tensor:
        """Mix the normalized hidden states with learned weights, then average the valid frames."""
        weights = torch.softmax(self.layer_weights.float(), dim=0)
        mixed = None
        for weight, state in zip(weights, states):
            part = weight * F.layer_norm(state.float(), (state.shape[-1],))
            mixed = part if mixed is None else mixed + part
        projected = F.relu(self.projector(mixed))
        valid = frame_mask.unsqueeze(-1).to(projected.dtype)
        pooled = (projected * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        return self.classifier(pooled)

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        neutral_bias: float | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> SequenceClassifierOutput | tuple[torch.Tensor]:
        r"""
        Args:
            input_features (`torch.Tensor` of shape `(batch, frames, feature_size)`):
                Log-mel features from [`UllimFeatureExtractor`], with time on the second axis.
            attention_mask (`torch.Tensor` of shape `(batch, frames)`, *optional*):
                1 for frames that belong to the utterance and 0 for padding. All frames are used when it is omitted.
            neutral_bias (`float`, *optional*):
                Overrides `config.neutral_bias` for this call.
        """
        if input_features.ndim != 3 or input_features.shape[-1] != self.config.num_mel_bins:
            raise ValueError(
                f"input_features must have the shape (batch, frames, {self.config.num_mel_bins}), "
                f"but got {tuple(input_features.shape)}. Prepare the input with UllimFeatureExtractor: "
                "features from WhisperFeatureExtractor have the mel bins on the second axis."
            )
        if self.projector.weight.dtype != torch.float32:
            raise ValueError(
                f"The model was converted to {self.projector.weight.dtype}, which is not supported. Load it without "
                "the `dtype` argument and do not call `half()`: the encoder already runs in bfloat16 on CUDA devices."
            )
        precision = self._match_precision_to_device()
        device = self.projector.weight.device
        if attention_mask is None:
            attention_mask = torch.ones(input_features.shape[0], input_features.shape[1], dtype=torch.bool)
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
        with autocast:
            states, frame_mask = self._encode(input_features.to(device, precision), attention_mask.to(device).bool())
            raw_logits = self._classify(states, frame_mask)
        logits = raw_logits.float() / self.config.calibration_temperature
        bias = checked_neutral_bias(self.config.neutral_bias if neutral_bias is None else neutral_bias)
        if bias:
            offset = torch.zeros(logits.shape[-1], dtype=logits.dtype, device=logits.device)
            offset[NEUTRAL_INDEX] = bias
            logits = logits + offset
        if return_dict is None:
            return_dict = getattr(self.config, "return_dict", True)
        if not return_dict:
            return (logits,)
        return SequenceClassifierOutput(logits=logits)


__all__ = ["UllimForAudioClassification"]
