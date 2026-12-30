# NoonChee AI Ullim: Korean Speech Emotion Recognition (4-class)

<p align="center">
  <br><br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/indj-logo-dark.png">
    <img src="assets/indj-logo.png" alt="inDJ" width="230">
  </picture>
</p>

<p align="center">
  English | <a href="README.ko.md">한국어</a> | <a href="https://huggingface.co/NoonChee-AI/Ullim-korean-speech-emotion-4class">Hugging Face</a>
</p>

Ullim classifies the emotion of a speaker in Korean speech as **neutral, happy, sad or angry**. In a comparison with five public speech emotion models, it has the **highest F1 on all seven datasets**, including three it was never trained on. It combines the **[Whisper-large-v3](https://huggingface.co/openai/whisper-large-v3)** encoder with LoRA and a classifier, and was trained on **four public Korean emotional speech datasets** (about 410,000 utterances). Developed by inDJ, it is released under the **Apache 2.0** license.

This repository contains Ullim's inference code, a usage example and unit tests. The model weights are published on Hugging Face at [NoonChee-AI/Ullim-korean-speech-emotion-4class](https://huggingface.co/NoonChee-AI/Ullim-korean-speech-emotion-4class), where the model card describes the data and training.

## Highlights

- **Highest F1 on all seven datasets**: in a comparison with five public speech emotion models.
- **Works on unseen data**: an average F1 of 70.6 on three datasets it was not trained on, 20.3 points above the second-best model (50.3).
- **Robust to input level and background noise**: raising the input gain from -12 dB to +12 dB changes recall for the angry class by only 0.3 percentage points, and background noise mixed in at 10 dB SNR lowers F1 by only 0.7 points.
- **Fast inference**: 44 ms on a GPU and 274 ms on a CPU for a 2-second utterance.
- **Adjustable decision threshold**: `neutral_bias` lets you tune the threshold to the share of neutral speech you expect.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ullim-performance-dark.png">
    <img src="assets/ullim-performance.png" alt="4-class macro-F1 by dataset: Ullim compared with the best of five public models" width="680">
  </picture>
</p>

## Usage

```bash
pip install "torch>=2.14.0" "transformers>=5.18.0" "peft>=0.21.2" "safetensors>=0.8.0"
```

- Reading audio files requires `ffmpeg` on your PATH.
- Loading the model runs the code in [`ullim/`](ullim), so `trust_remote_code=True` is required.
- The weight file (1.3 GB) is downloaded on first use.

```python
from transformers import pipeline

classifier = pipeline(
    "audio-classification",
    model="NoonChee-AI/Ullim-korean-speech-emotion-4class",
    trust_remote_code=True,
)
classifier("speech.wav", top_k=None)
# [{'label': 'angry', 'score': 0.81},
#  {'label': 'neutral', 'score': 0.15}, ...]
```

- Audio files in **any format that ffmpeg can read** are accepted, at any sampling rate. `pipeline` converts the audio to 16 kHz mono.
- **Only the first 10 seconds of an utterance are used.** Split long recordings into utterances.
- **The feature extractor normalizes the input level**, so no level adjustment is needed beforehand.

### Multiple files and GPU

```python
classifier = pipeline(
    "audio-classification",
    model="NoonChee-AI/Ullim-korean-speech-emotion-4class",
    trust_remote_code=True,
    device="cuda",
)
classifier(["first.wav", "second.wav"], top_k=None, batch_size=8)
```

- `device="cuda"` runs the model on a GPU.
- Pass a list of files to classify them in batches of `batch_size`. The files can differ in length.

### Calling the feature extractor and the model directly

A waveform array passed in directly must be 16 kHz mono. Pass `sampling_rate` as well so that any other rate raises an error.

```python
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from transformers.pipelines.audio_utils import ffmpeg_read

model_id = "NoonChee-AI/Ullim-korean-speech-emotion-4class"
extractor = AutoFeatureExtractor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForAudioClassification.from_pretrained(model_id, trust_remote_code=True).eval()

with open("speech.wav", "rb") as audio_file:
    waveform = ffmpeg_read(audio_file.read(), sampling_rate=16000)
features = extractor(waveform, sampling_rate=16000, return_tensors="pt")
with torch.no_grad():
    logits = model(**features).logits
probabilities = logits.float().softmax(dim=-1)[0].tolist()
print({model.config.id2label[index]: probability for index, probability in enumerate(probabilities)})
```

### The `neutral_bias` setting

Ullim was trained on the same amount of speech for each class. It therefore **classifies a large share of speech as emotional in real use**, where most speech carries no emotion. `neutral_bias` adjusts this: an emotion is reported only when its probability exceeds `exp(neutral_bias)` times the probability of neutral. **The default is 2.0** and the value can be set between 0 and 3.

Each value assumes the following share of neutral speech. Choose the value whose assumed share is closest to the share you expect in your environment.

| `neutral_bias` | Assumed share of neutral speech |
|---:|---:|
| 0 | 25% |
| 1.0 | 48% |
| **2.0 (default)** | 71% |
| 3.0 | 87% |

```python
classifier.model.config.neutral_bias = 0.0             # pipeline
logits = model(**features, neutral_bias=0.0).logits    # direct call
```

- Raising the value from 0 to 2.0 lowers the share of neutral test-set utterances classified as emotional **from 16.1% to 4.5%**. The share of emotional utterances classified as emotional also falls, **from 94.2% to 83.6%**. The drop is larger on short utterances (wake word: from 78.9% to 40.1%).
- The scores in this document were **measured with `neutral_bias` set to 0**. Set the value to 0 to reproduce them.

### Command-line example

```bash
python examples/classify_audio.py NoonChee-AI/Ullim-korean-speech-emotion-4class speech.wav
python examples/classify_audio.py NoonChee-AI/Ullim-korean-speech-emotion-4class speech.wav --direct --neutral-bias 0
```

## Performance

We compared Ullim with five public speech emotion models on the same seven datasets. The metric is 4-class macro-F1 (%). The best score on each dataset is in bold and the second best is underlined.

| Model | Style<br>reading | Acted<br>dialogue | Literary<br>reading | Emotional<br>reading | Everyday<br>speech | Single<br>actor | Wake<br>word | Average |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ullim** | **91.1**\* | **62.1**\* | **87.1**\* | **86.2**\* | **54.5** | **97.7** | **59.6** | **76.9** |
| emotion2vec | 62.3 | 33.0 | <ins>70.5</ins> | 53.8 | 30.2 | <ins>74.2</ins> | 46.4 | <ins>52.9</ins> |
| SenseVoice | 51.0 | 14.1 | 61.1 | 49.1 | 21.4 | 31.2 | <ins>56.6</ins> | 40.7 |
| XLSR (Furence) | <ins>65.5</ins> | 18.3 | 67.2 | <ins>81.3</ins>\* | 32.5 | 66.6 | 29.0 | 51.5 |
| SenseVoice (RoboSEasy) | 44.5 | <ins>39.6</ins> | 40.7 | 41.0 | <ins>41.4</ins> | 47.0 | 34.8 | 41.3 |
| XLSR (jungjongho) | 47.2 | 21.7 | 43.3 | 45.9 | 28.0 | 43.7 | 30.9 | 37.2 |

- \* marks a dataset that the model was trained on. Ullim's \* scores were measured on utterances in which neither the speaker nor the sentence appears in the training data.
- Average is the mean F1 over the seven datasets.
- Emotional reading: both Ullim and XLSR (Furence) were trained on this dataset, so this column is scored on 268 utterances that neither model used in training.
- Ullim was run with the code in this repository and `neutral_bias` set to 0. The other models were run with their published weights and preprocessing unchanged, and every model received the same audio files.

<details>
<summary>Compared models</summary>

| Model | Developer | Base model | Language |
|---|---|---|---|
| **Ullim** | inDJ | Whisper-large-v3 | Korean |
| [emotion2vec](https://huggingface.co/emotion2vec/emotion2vec_plus_large) | Shanghai Jiao Tong University, Alibaba | emotion2vec+ large | Multilingual |
| [SenseVoice](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) | Alibaba | SenseVoice-Small | Multilingual |
| [XLSR (Furence)](https://huggingface.co/furence-ai/korean-ser-wav2vec2-xlsr-4class) | Furence | wav2vec2 XLSR | Korean |
| [SenseVoice (RoboSEasy)](https://huggingface.co/roboseasylabs/SenseVoice-Small-ko) | RoboSEasy | SenseVoice-Small | Korean |
| [XLSR (jungjongho)](https://huggingface.co/jungjongho/wav2vec2-xlsr-korean-speech-emotion-recognition2_data_rebalance) | Individual developer | wav2vec2 XLSR | Korean |

</details>

See the [model card](https://huggingface.co/NoonChee-AI/Ullim-korean-speech-emotion-4class) for the datasets, the training configuration and how the encoder was chosen.

## Model overview

Ullim processes speech in four steps to classify emotion.

1. **Feature extractor**: normalizes the input level and converts the audio to log-mel features.
2. **Whisper-large-v3 encoder**: takes the features and produces an output at every layer. Its weights are frozen, and only the LoRA adapters on its attention projections are trained.
3. **Weighted sum of encoder layers**: multiplies the output of every layer by a learned weight and sums the results, instead of using only the last layer. How much each layer contributes is learned in training rather than fixed in advance.
4. **Classifier**: averages the weighted sum over the whole utterance into a single vector, then computes the probabilities of the four emotions.

Step 1 is implemented in [`ullim/feature_extraction_ullim.py`](ullim/feature_extraction_ullim.py), and steps 2 to 4 in [`ullim/modeling_ullim.py`](ullim/modeling_ullim.py).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ullim-architecture-dark.png">
    <img src="assets/ullim-architecture.png" alt="Ullim architecture: a frozen Whisper-large-v3 encoder with LoRA, a weighted sum of encoder layers and a classifier" width="680">
  </picture>
</p>

| Item | Description |
|---|---|
| Input | 16 kHz mono waveform (up to 10 seconds per utterance) |
| Output | 4 emotions: `neutral`, `happy`, `sad`, `angry` |
| Architecture | Whisper-large-v3 encoder (frozen) + LoRA + weighted sum of encoder layers + classifier |
| Parameters | 642,540,837 (5,571,877 trainable) |
| Weight file size | 1.3 GB |
| GPU memory use | 1.4 GB |
| Inference time | GPU 44 ms, CPU 274 ms (2-second utterance, RTX 4060, i7-13700F) |
| Version | 1.0.0 |

## Repository layout

```
ullim/configuration_ullim.py       Model configuration: emotion names, LoRA settings, default neutral_bias
ullim/feature_extraction_ullim.py  Feature extractor
ullim/modeling_ullim.py            Model: encoder, weighted sum of encoder layers, classifier
examples/classify_audio.py         Classify one audio file with the pipeline or by calling the model directly
tests/                             Unit tests for the feature extractor, the configuration and the model
assets/                            Figures used in the README files
CHANGELOG.md                       Changes in each version
requirements.txt                   Package versions the model was tested with
LICENSE                            Apache License 2.0
```

The three files in `ullim/` are the source for the copies on Hugging Face. They are versioned in this repository.

## Running the tests

```bash
pip install -r requirements.txt pytest
pytest
```

The tests do not download the model weights.

## Versions

Versions are published as tagged releases of this repository. The first release is 1.0.0. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

- The code in this repository and the model weights are released under the [Apache License 2.0](LICENSE).
- The encoder of the base model, [Whisper-large-v3](https://huggingface.co/openai/whisper-large-v3), is released under the Apache License 2.0, and its weights are included in the weight file of the model. These weights are the values published by OpenAI rounded to bfloat16, and the Whisper decoder is not included.
- The model was trained on data that was built with the support of the National Information Society Agency (NIA) and published on AI Hub ([aihub.or.kr](https://aihub.or.kr)). That data is not distributed with the model or this repository.
- The Hi, KIA dataset, which was used for evaluation, is released under CC BY 4.0 (Kim et al., APSIPA ASC 2022).

## Citation

```bibtex
@misc{noonchee2026ullim,
  title     = {NoonChee AI Ullim: Korean Speech Emotion Recognition (4-class)},
  author    = {{NoonChee@inDJ}},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/NoonChee-AI/Ullim-korean-speech-emotion-4class}
}
```

## Contact

Questions and bug reports are welcome at [GitHub Issues](https://github.com/NoonChee-AI/Ullim-SER/issues).

© 2026 inDJ
