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
"""Classify the emotion of a Korean speech recording with NoonChee AI Ullim.

    python classify_audio.py NoonChee-AI/Ullim-korean-speech-emotion-4class <audio file>
    python classify_audio.py NoonChee-AI/Ullim-korean-speech-emotion-4class <audio file> --direct --neutral-bias 0

Both ways need ffmpeg on the PATH to read the audio file.
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, pipeline
from transformers.pipelines.audio_utils import ffmpeg_read

SAMPLING_RATE = 16000


def classify_with_pipeline(model_id: str, audio_path: str, neutral_bias: float | None, device: str) -> dict[str, float]:
    """The shortest way: the pipeline reads the file, resamples it to 16 kHz and mixes it down to mono."""
    classifier = pipeline("audio-classification", model=model_id, trust_remote_code=True, device=device)
    if neutral_bias is not None:
        classifier.model.config.neutral_bias = neutral_bias
    return {item["label"]: item["score"] for item in classifier(audio_path, top_k=None)}


def classify_directly(model_id: str, audio_path: str, neutral_bias: float | None, device: str) -> dict[str, float]:
    """Calling the model yourself: the feature extractor only accepts 16 kHz mono waveforms."""
    extractor = AutoFeatureExtractor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForAudioClassification.from_pretrained(model_id, trust_remote_code=True).to(device).eval()
    with open(audio_path, "rb") as audio_file:
        waveform = ffmpeg_read(audio_file.read(), sampling_rate=SAMPLING_RATE)
    features = extractor(waveform, sampling_rate=SAMPLING_RATE, return_tensors="pt")
    with torch.no_grad():
        logits = model(**features, neutral_bias=neutral_bias).logits
    probabilities = logits.float().softmax(dim=-1)[0].tolist()
    return {model.config.id2label[index]: probability for index, probability in enumerate(probabilities)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_id", help="Hugging Face model id or a local folder with the model files")
    parser.add_argument("audio_path", help="speech recording in any format ffmpeg can read")
    parser.add_argument("--direct", action="store_true", help="call the feature extractor and the model instead of the pipeline")
    parser.add_argument("--neutral-bias", type=float, default=None,
                        help="0 to 3; higher values report an emotion only when it is clearer (default: the value in config.json)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    classify = classify_directly if arguments.direct else classify_with_pipeline
    scores = classify(arguments.model_id, arguments.audio_path, arguments.neutral_bias, arguments.device)
    for label, score in sorted(scores.items(), key=lambda pair: pair[1], reverse=True):
        print(f"{label:8s} {score:.3f}")


if __name__ == "__main__":
    main()
