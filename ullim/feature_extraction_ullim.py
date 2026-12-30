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
"""Feature extractor of the Ullim Korean speech emotion recognition model."""
from __future__ import annotations

import math

import numpy as np
from transformers import BatchFeature, WhisperFeatureExtractor

from .configuration_ullim import require_verified_transformers

require_verified_transformers()

# The Whisper encoder halves the frame rate, so the padded length must give an even number of mel frames.
SAMPLES_PER_ENCODER_FRAME = 320


class UllimFeatureExtractor(WhisperFeatureExtractor):
    r"""
    Turns 16 kHz mono speech into the log-mel features expected by [`UllimForAudioClassification`].

    It differs from [`WhisperFeatureExtractor`] in four ways:

    - The speech level of every utterance is normalized to `target_level_dbfs`, so the prediction does not depend
      on the recording volume. This step is always applied.
    - Only the first `max_duration_seconds` of an utterance are used.
    - Features are padded to the longest utterance of the batch instead of 30 seconds, and an attention mask is
      always returned.
    - Features have the shape `(batch, frames, feature_size)`. Time comes before the mel bins so that the audio
      classification pipeline can batch utterances of different lengths.

    Args:
        target_level_dbfs (`float`, defaults to -25.3):
            Speech level every utterance is scaled to, in dBFS.
        max_gain_db (`float`, defaults to 20.0):
            Largest gain or attenuation the level normalization may apply.
        peak_limit (`float`, defaults to 0.99):
            The gain is reduced when it would push the largest sample above this value.
        speech_range_db (`float`, defaults to 35.0):
            Frames quieter than the loudest frame by more than this value are treated as silence when the speech
            level is measured.
        max_duration_seconds (`float`, defaults to 10.0):
            Longer utterances are cut to this duration.
        min_duration_seconds (`float`, defaults to 0.5):
            Shorter utterances are padded with zeros to this duration.
    """

    model_input_names = ["input_features", "attention_mask"]

    def __init__(
        self,
        feature_size: int = 128,
        sampling_rate: int = 16000,
        hop_length: int = 160,
        chunk_length: int = 30,
        n_fft: int = 400,
        padding_value: float = 0.0,
        target_level_dbfs: float = -25.3,
        max_gain_db: float = 20.0,
        peak_limit: float = 0.99,
        speech_range_db: float = 35.0,
        max_duration_seconds: float = 10.0,
        min_duration_seconds: float = 0.5,
        **kwargs,
    ):
        kwargs.pop("return_attention_mask", None)
        super().__init__(
            feature_size=feature_size,
            sampling_rate=sampling_rate,
            hop_length=hop_length,
            chunk_length=chunk_length,
            n_fft=n_fft,
            padding_value=padding_value,
            return_attention_mask=True,
            **kwargs,
        )
        self.target_level_dbfs = target_level_dbfs
        self.max_gain_db = max_gain_db
        self.peak_limit = peak_limit
        self.speech_range_db = speech_range_db
        self.max_duration_seconds = max_duration_seconds
        self.min_duration_seconds = min_duration_seconds

    def speech_level(self, waveform: np.ndarray) -> float:
        """Speech level in dBFS: mean energy of the 40 ms frames within `speech_range_db` of the loudest frame."""
        frame_length = int(0.040 * self.sampling_rate)
        frame_step = int(0.010 * self.sampling_rate)
        samples = np.asarray(waveform, dtype=np.float64).reshape(-1)
        if len(samples) < frame_length:
            samples = np.pad(samples, (0, frame_length - len(samples)))
        frame_count = 1 + (len(samples) - frame_length) // frame_step
        cumulative_energy = np.concatenate([[0.0], np.cumsum(samples**2)])
        starts = frame_step * np.arange(frame_count)
        frame_energy = (cumulative_energy[starts + frame_length] - cumulative_energy[starts]) / frame_length
        frame_level = 10 * np.log10(np.maximum(frame_energy, 1e-12))
        return float(np.mean(frame_level[frame_level > frame_level.max() - self.speech_range_db]))

    def normalize_level(self, waveform: np.ndarray) -> np.ndarray:
        """Scale `waveform` so that its speech level becomes `target_level_dbfs`. Silence is returned unchanged."""
        samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
        if peak <= 0.0:
            return samples
        gain_db = float(np.clip(self.target_level_dbfs - self.speech_level(samples), -self.max_gain_db, self.max_gain_db))
        gain_db = min(gain_db, 20 * np.log10(self.peak_limit / peak))
        return (samples * np.float32(10 ** (gain_db / 20))).astype(np.float32)

    def prepare_waveform(self, waveform: np.ndarray) -> np.ndarray:
        """Normalize the level, keep the first `max_duration_seconds`, and pad very short utterances."""
        samples = np.asarray(waveform)
        if samples.dtype.kind in "iu":
            # Integer samples are far outside [-1, 1], and the peak limit would then keep the level off its target.
            raise ValueError(
                f"Only floating-point audio with values in [-1, 1] is supported, but an utterance has dtype "
                f"{samples.dtype}. Convert integer samples first, for example by dividing 16-bit samples by 32768."
            )
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError(
                f"Only mono-channel audio is supported, but an utterance has shape {samples.shape}. "
                "Average the channels before calling the feature extractor."
            )
        if samples.size == 0:
            raise ValueError("An utterance is empty.")
        samples = self.normalize_level(samples)
        samples = samples[: int(self.max_duration_seconds * self.sampling_rate)]
        shortest = int(self.min_duration_seconds * self.sampling_rate)
        if len(samples) < shortest:
            samples = np.pad(samples, (0, shortest - len(samples)))
        return samples

    def __call__(
        self,
        raw_speech: np.ndarray | list[float] | list[np.ndarray] | list[list[float]],
        sampling_rate: int | None = None,
        return_tensors: str | None = None,
        **kwargs,
    ) -> BatchFeature:
        """
        Featurize one utterance or a batch of utterances.

        Args:
            raw_speech (`np.ndarray`, `list[float]`, `list[np.ndarray]`, `list[list[float]]`):
                One utterance (a 1-D array or a list of floats) or a batch of utterances (a list of them, or a 2-D
                array with one utterance per row). The audio must be 16 kHz mono floating-point samples with values
                in [-1, 1]. Integer samples raise an error.
            sampling_rate (`int`, *optional*):
                Sampling rate of `raw_speech`. Pass it so that audio with another rate raises an error instead of
                silently producing wrong predictions. This class does not resample.
            return_tensors (`str`, *optional*):
                `"pt"` to return PyTorch tensors, `"np"` to return NumPy arrays.

        Returns:
            [`BatchFeature`] with `input_features` of shape `(batch, frames, feature_size)` and `attention_mask` of
            shape `(batch, frames)`, where `frames` follows the longest utterance of the batch.
        """
        is_batch = (isinstance(raw_speech, np.ndarray) and raw_speech.ndim > 1) or (
            isinstance(raw_speech, (list, tuple))
            and len(raw_speech) > 0
            and isinstance(raw_speech[0], (np.ndarray, list, tuple))
        )
        utterances = list(raw_speech) if is_batch else [raw_speech]
        prepared = [self.prepare_waveform(utterance) for utterance in utterances]
        longest = max(len(samples) for samples in prepared)
        padded_length = int(math.ceil(longest / SAMPLES_PER_ENCODER_FRAME) * SAMPLES_PER_ENCODER_FRAME)
        features = super().__call__(
            prepared,
            sampling_rate=sampling_rate,
            padding="max_length",
            max_length=padded_length,
            truncation=True,
            return_attention_mask=True,
        )
        # The pipeline pads a batch along the second axis, so time has to come before the mel bins.
        mel_first = np.asarray(features["input_features"], dtype=np.float32)
        features["input_features"] = np.ascontiguousarray(mel_first.swapaxes(1, 2))
        return features if return_tensors is None else features.convert_to_tensors(return_tensors)


__all__ = ["UllimFeatureExtractor"]
