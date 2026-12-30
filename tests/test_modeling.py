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
"""Unit tests for the model. They build a small model instead of downloading the model weights."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from transformers import pipeline

from ullim.configuration_ullim import UllimConfig
from ullim.feature_extraction_ullim import UllimFeatureExtractor
from ullim.modeling_ullim import UllimForAudioClassification

SAMPLE_RATE = 16000
LABELS = ("neutral", "happy", "sad", "angry")


def small_model(num_mel_bins: int = 8, max_source_positions: int = 50) -> UllimForAudioClassification:
    """Build a two-layer model whose encoder values are rounded to bfloat16, as in the released weight file."""
    torch.manual_seed(0)
    config = UllimConfig(num_encoder_states=3, hidden_size=32, encoder_attention_heads=4, encoder_ffn_dim=64,
                         num_mel_bins=num_mel_bins, max_source_positions=max_source_positions, classifier_proj_size=16)
    model = UllimForAudioClassification(config).eval()
    model._set_encoder_precision(torch.bfloat16)
    model._match_precision_to_device()
    return model


def test_model_holds_encoder_adapter_and_classifier():
    names = set(small_model().state_dict())

    assert {"layer_weights", "projector.weight", "classifier.weight", "encoder.conv1.weight"} <= names
    assert "encoder.layers.1.self_attn.q_proj.base_layer.weight" in names       # original weight under the adapter
    assert "encoder.layers.1.self_attn.q_proj.lora_A.default.weight" in names
    assert "encoder.layers.1.fc1.weight" in names                               # a layer without the adapter
    assert not any("lora_" in name for name in names if ".fc" in name)


def test_saved_model_restores_the_same_output(tmp_path):
    model = small_model()
    features = torch.randn(2, 40, 8)
    with torch.no_grad():
        expected = model(features, neutral_bias=0.0).logits

    model.save_pretrained(str(tmp_path))

    saved = load_file(os.path.join(str(tmp_path), "model.safetensors"))
    assert set(saved) == set(model.state_dict())                                # the encoder is in the same file
    assert saved["encoder.conv1.weight"].dtype == torch.bfloat16
    assert saved["encoder.layers.0.self_attn.q_proj.lora_A.default.weight"].dtype == torch.float32
    assert saved["projector.weight"].dtype == torch.float32
    with open(os.path.join(str(tmp_path), "config.json"), encoding="utf-8") as config_file:
        assert json.load(config_file)["dtype"] == "float32"
    assert model.encoder.conv1.weight.dtype == torch.float32                    # back to the CPU precision after saving

    restored = UllimForAudioClassification.from_pretrained(str(tmp_path)).eval()
    assert restored.dtype == torch.float32
    assert not restored.training and not any(parameter.requires_grad for parameter in restored.encoder.parameters())
    with torch.no_grad():
        assert torch.equal(restored(features, neutral_bias=0.0).logits, expected)


def test_pipeline_batches_utterances_of_different_lengths():
    """The pipeline featurizes one utterance at a time and pads the batch along the second axis."""
    classifier = pipeline("audio-classification", model=small_model(num_mel_bins=128, max_source_positions=150),
                          feature_extractor=UllimFeatureExtractor(), device="cpu")

    def scores(batch_size: int) -> list[list[float]]:
        utterances = [
            {"array": (0.05 * np.random.default_rng(seed).standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32),
             "sampling_rate": SAMPLE_RATE}
            for seed, seconds in enumerate((1.0, 2.5, 0.3))
        ]
        results = classifier(utterances, top_k=None, batch_size=batch_size)
        return [[{item["label"]: item["score"] for item in result}[label] for label in LABELS] for result in results]

    assert np.allclose(scores(3), scores(1), atol=1e-6)


def test_features_in_whisper_layout_raise():
    with pytest.raises(ValueError, match="UllimFeatureExtractor"):
        small_model()(torch.randn(2, 8, 40))                                    # mel bins on the second axis, as in Whisper


def test_neutral_bias_is_added_to_the_neutral_logit():
    model = small_model()
    features = torch.randn(2, 40, 8)
    with torch.no_grad():
        unadjusted = model(features, neutral_bias=0.0).logits
        from_argument = model(features, neutral_bias=1.5).logits
        from_config = model(features).logits

    neutral_only = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert torch.allclose(from_argument - unadjusted, 1.5 * neutral_only, atol=1e-6)
    assert torch.allclose(from_config - unadjusted, model.config.neutral_bias * neutral_only, atol=1e-6)


def test_logits_are_divided_by_the_calibration_temperature():
    model = small_model()
    features = torch.randn(2, 40, 8)
    with torch.no_grad():
        calibrated = model(features, neutral_bias=0.0).logits
        model.config.calibration_temperature = 1.0
        uncalibrated = model(features, neutral_bias=0.0).logits

    assert uncalibrated.abs().max() > 1e-3                                      # far above the tolerance below
    assert torch.allclose(calibrated * UllimConfig().calibration_temperature, uncalibrated, atol=1e-6)


def test_encoder_states_match_the_whisper_encoder():
    """The model calls the encoder layers itself to accept short inputs. At the full length Whisper must agree."""
    model = small_model()
    frames = 2 * model.config.max_source_positions                              # the only length Whisper accepts
    features = torch.randn(2, frames, 8)
    with torch.no_grad():
        states, frame_mask = model._encode(features, torch.ones(2, frames, dtype=torch.bool))
        expected = model.encoder(features.transpose(1, 2), output_hidden_states=True).hidden_states

    assert len(states) == len(expected) == model.config.num_encoder_states
    for state, reference in zip(states, expected):
        assert torch.allclose(state, reference, atol=1e-6)
    assert frame_mask.shape == (2, model.config.max_source_positions) and frame_mask.all()


def test_model_converted_to_another_dtype_raises():
    with pytest.raises(ValueError, match="dtype"):
        small_model().half()(torch.randn(1, 40, 8))
