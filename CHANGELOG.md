# Changelog

Changes to the model and the code, newest first. Each version is published as a tagged release of this repository.

## 1.0.0 (unreleased)

First public release.

- **Model**: four-class Korean speech emotion recognition (neutral, happy, sad, angry). The Whisper-large-v3 encoder is frozen, with LoRA and a classifier trained on four AI Hub datasets.
- **Weights**: one file (1.3 GB) that holds the Whisper-large-v3 encoder, the LoRA adapter and the classifier. Nothing is downloaded from the base checkpoint.
- **Code**: configuration, feature extractor and model for the Hugging Face `transformers` library, loaded with `trust_remote_code=True`.
- **Preprocessing**: 16 kHz mono input, first 10 seconds, level normalization always applied.
- **Setting**: `neutral_bias` with a default of 2.0 and a range of 0 to 3.
- **Also included**: a usage example and unit tests.
