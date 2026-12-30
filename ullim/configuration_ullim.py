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
"""Configuration of the Ullim Korean speech emotion recognition model."""
from __future__ import annotations

import math

import transformers
from packaging import version
from transformers import PretrainedConfig

EMOTION_LABELS = ("neutral", "happy", "sad", "angry")
LORA_TARGET_MODULES = ("k_proj", "out_proj", "q_proj", "v_proj")
NEUTRAL_BIAS_RANGE = (0.0, 3.0)
VERIFIED_TRANSFORMERS_VERSION = "5.18.0"


def require_verified_transformers() -> None:
    """Raise when transformers is older than the version the model was verified with.

    The model calls Whisper encoder layers and the Whisper feature extractor directly, and their behavior on
    padded inputs differs between releases, so an older release could return wrong predictions without an error.
    """
    if version.parse(transformers.__version__) < version.parse(VERIFIED_TRANSFORMERS_VERSION):
        raise ImportError(
            f"Ullim was verified with transformers>={VERIFIED_TRANSFORMERS_VERSION}, "
            f"but version {transformers.__version__} is installed. Please upgrade transformers."
        )


def checked_neutral_bias(value: float) -> float:
    """Return `value` as a float, or raise if it is outside the supported range."""
    bias = float(value)
    lowest, highest = NEUTRAL_BIAS_RANGE
    if not (math.isfinite(bias) and lowest <= bias <= highest):
        raise ValueError(f"neutral_bias must be between {lowest} and {highest}, got {value!r}.")
    return bias


class UllimConfig(PretrainedConfig):
    r"""
    Configuration of [`UllimForAudioClassification`].

    The model is a frozen Whisper encoder with a LoRA adapter and a small classifier that mixes the hidden states
    of every encoder layer. The encoder weights, the adapter and the classifier are all stored in the model file,
    so nothing is downloaded from the base checkpoint.

    Args:
        base_model_name_or_path (`str`, defaults to `"openai/whisper-large-v3"`):
            Whisper checkpoint the frozen encoder weights were copied from.
        base_model_revision (`str`):
            Commit of the base checkpoint the encoder weights were copied from.
        num_encoder_states (`int`, defaults to 33):
            Number of hidden states the classifier mixes: the embedding output plus one per encoder layer.
        hidden_size (`int`, defaults to 1280):
            Size of each encoder hidden state.
        encoder_attention_heads (`int`, defaults to 20):
            Number of attention heads in each encoder layer.
        encoder_ffn_dim (`int`, defaults to 5120):
            Size of the feed-forward layer in each encoder layer.
        num_mel_bins (`int`, defaults to 128):
            Number of mel bins in the input features.
        max_source_positions (`int`, defaults to 1500):
            Longest input the encoder accepts, counted in frames after its convolutions (1500 frames are 30 seconds).
        lora_rank (`int`, defaults to 16):
            Rank of the LoRA adapter.
        lora_alpha (`int`, defaults to 32):
            Scaling factor of the LoRA adapter.
        lora_dropout (`float`, defaults to 0.05):
            Dropout the LoRA adapter was trained with. It has no effect at inference.
        lora_target_modules (`list[str]`, defaults to the four attention projections):
            Names of the encoder layers that carry the LoRA adapter.
        classifier_proj_size (`int`, defaults to 256):
            Size of the projection applied to every frame before pooling.
        calibration_temperature (`float`, defaults to 1.1051):
            Value the logits are divided by so that the softmax probabilities are calibrated. It was fitted on the
            validation set and does not change the predicted label.
        neutral_bias (`float`, defaults to 2.0):
            Value added to the neutral logit. With a bias of `b`, an emotion is predicted only when its probability
            is more than `exp(b)` times the neutral probability. Use 0 to get the unadjusted model output, and
            raise the value when most of the speech you expect carries no emotion. Must be between 0 and 3.
    """

    model_type = "ullim"

    def __init__(
        self,
        base_model_name_or_path: str = "openai/whisper-large-v3",
        base_model_revision: str = "06f233fe06e710322aca913c1bc4249a0d71fce1",
        num_encoder_states: int = 33,
        hidden_size: int = 1280,
        encoder_attention_heads: int = 20,
        encoder_ffn_dim: int = 5120,
        num_mel_bins: int = 128,
        max_source_positions: int = 1500,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: list[str] | tuple[str, ...] = LORA_TARGET_MODULES,
        classifier_proj_size: int = 256,
        calibration_temperature: float = 1.1051,
        neutral_bias: float = 2.0,
        **kwargs,
    ):
        if "id2label" not in kwargs:
            kwargs["id2label"] = dict(enumerate(EMOTION_LABELS))
            kwargs["label2id"] = {label: index for index, label in enumerate(EMOTION_LABELS)}
        super().__init__(**kwargs)
        self.base_model_name_or_path = base_model_name_or_path
        self.base_model_revision = base_model_revision
        self.num_encoder_states = num_encoder_states
        self.hidden_size = hidden_size
        self.encoder_attention_heads = encoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.num_mel_bins = num_mel_bins
        self.max_source_positions = max_source_positions
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = float(lora_dropout)
        self.lora_target_modules = sorted(lora_target_modules)
        self.classifier_proj_size = classifier_proj_size
        # Not named `temperature`: transformers reads that name as a text generation setting and refuses to save it.
        self.calibration_temperature = float(calibration_temperature)
        self.neutral_bias = checked_neutral_bias(neutral_bias)


__all__ = ["UllimConfig"]
