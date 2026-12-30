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
"""Unit tests for the feature extractor and the configuration. They run without the model weights."""
from __future__ import annotations

import numpy as np
import pytest

from ullim.configuration_ullim import UllimConfig, checked_neutral_bias
from ullim.feature_extraction_ullim import UllimFeatureExtractor

SAMPLE_RATE = 16000


@pytest.fixture(scope="module")
def extractor() -> UllimFeatureExtractor:
    return UllimFeatureExtractor()


def speech_like(seconds: float, amplitude: float, seed: int = 0) -> np.ndarray:
    generator = np.random.default_rng(seed)
    return (amplitude * generator.standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32)


def test_level_normalization_reaches_target_within_gain_limit(extractor):
    moderate = extractor.normalize_level(speech_like(2.0, 0.05))
    assert abs(extractor.speech_level(moderate) - extractor.target_level_dbfs) < 0.01
    very_quiet = speech_like(2.0, 1e-5)
    gain_db = extractor.speech_level(extractor.normalize_level(very_quiet)) - extractor.speech_level(very_quiet)
    assert abs(gain_db - extractor.max_gain_db) < 0.01                    # the gain stops at the limit
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    assert np.array_equal(extractor.normalize_level(silence), silence)


def test_waveform_is_cut_to_ten_seconds_and_padded_to_half_a_second(extractor):
    assert len(extractor.prepare_waveform(speech_like(12.0, 0.05))) == 10 * SAMPLE_RATE
    assert len(extractor.prepare_waveform(speech_like(3.0, 0.05))) == 3 * SAMPLE_RATE
    assert len(extractor.prepare_waveform(speech_like(0.2, 0.05))) == SAMPLE_RATE // 2


def test_features_follow_utterance_length_not_thirty_seconds(extractor):
    features = extractor(speech_like(2.0, 0.05), sampling_rate=SAMPLE_RATE, return_tensors="np")
    assert features["input_features"].shape == (1, 200, 128)              # 2 s = 200 mel frames (3,000 if padded to 30 s)
    assert features["attention_mask"].shape == (1, 200) and features["attention_mask"].all()


def test_batch_is_padded_to_longest_with_mask(extractor):
    waves = [speech_like(1.0, 0.05), speech_like(2.5, 0.05, seed=1)]
    features = extractor(waves, sampling_rate=SAMPLE_RATE, return_tensors="np")
    assert features["input_features"].shape == (2, 250, 128)              # time comes before the mel bins
    assert features["attention_mask"].sum(axis=1).tolist() == [100, 250]
    as_array = extractor(np.stack([waves[1], waves[1]]), sampling_rate=SAMPLE_RATE, return_tensors="np")
    assert as_array["input_features"].shape == (2, 250, 128)              # a 2-D array is a batch of utterances


def test_other_sampling_rate_and_bad_shapes_raise(extractor):
    wave = speech_like(1.0, 0.05)
    with pytest.raises(ValueError):
        extractor(wave, sampling_rate=8000)
    with pytest.raises(ValueError):
        extractor([np.stack([wave, wave], axis=1)], sampling_rate=SAMPLE_RATE)   # two channels
    with pytest.raises(ValueError):
        extractor(np.zeros(0, dtype=np.float32), sampling_rate=SAMPLE_RATE)


def test_integer_audio_raises(extractor):
    """Integer samples are outside [-1, 1], so the level normalization would miss its target without an error."""
    wave = speech_like(1.0, 0.05)
    as_int16 = np.round(wave * 32767).astype(np.int16)
    with pytest.raises(ValueError, match="floating-point"):
        extractor(as_int16, sampling_rate=SAMPLE_RATE)
    with pytest.raises(ValueError, match="floating-point"):
        extractor([as_int16, as_int16], sampling_rate=SAMPLE_RATE)
    as_float64 = extractor(wave.astype(np.float64), sampling_rate=SAMPLE_RATE, return_tensors="np")
    as_float32 = extractor(wave, sampling_rate=SAMPLE_RATE, return_tensors="np")
    assert np.array_equal(as_float64["input_features"], as_float32["input_features"])


def test_saved_settings_round_trip(extractor, tmp_path):
    extractor.save_pretrained(str(tmp_path))
    restored = UllimFeatureExtractor.from_pretrained(str(tmp_path))
    for name in ("target_level_dbfs", "max_gain_db", "peak_limit", "speech_range_db", "max_duration_seconds",
                 "min_duration_seconds", "feature_size", "sampling_rate"):
        assert getattr(restored, name) == getattr(extractor, name)
    wave = speech_like(1.5, 0.05)
    assert np.array_equal(restored(wave, sampling_rate=SAMPLE_RATE, return_tensors="np")["input_features"],
                          extractor(wave, sampling_rate=SAMPLE_RATE, return_tensors="np")["input_features"])


def test_config_defaults_and_neutral_bias_range():
    config = UllimConfig()
    assert config.neutral_bias == 2.0 and config.num_labels == 4
    assert [config.id2label[index] for index in range(4)] == ["neutral", "happy", "sad", "angry"]
    assert UllimConfig(neutral_bias=0).neutral_bias == 0.0
    for bad in (-0.1, 3.5, float("nan")):
        with pytest.raises(ValueError):
            checked_neutral_bias(bad)


def test_config_describes_encoder_and_adapter():
    config = UllimConfig()
    assert (config.num_encoder_states, config.hidden_size, config.encoder_attention_heads) == (33, 1280, 20)
    assert (config.encoder_ffn_dim, config.num_mel_bins, config.max_source_positions) == (5120, 128, 1500)
    assert (config.lora_rank, config.lora_alpha, config.lora_dropout) == (16, 32, 0.05)
    assert config.lora_target_modules == ["k_proj", "out_proj", "q_proj", "v_proj"]
