# NoonChee AI Ullim: 한국어 음성 감정 인식 (4감정)

<p align="center">
  <br><br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/indj-logo-dark.png">
    <img src="assets/indj-logo.png" alt="inDJ" width="230">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> | 한국어 | <a href="https://huggingface.co/NoonChee-AI/Ullim-korean-speech-emotion-4class/blob/main/README.ko.md">허깅페이스</a>
</p>

Ullim은 한국어 음성에서 화자의 감정을 **중립 · 기쁨 · 슬픔 · 분노**로 분류하는 모델입니다. 공개된 음성 감정 모델 5개와 비교했을 때 **데이터셋 7개 모두에서 F1이 가장 높으며**, 이 가운데 3개는 학습에 사용하지 않은 데이터셋입니다. **[Whisper-large-v3](https://huggingface.co/openai/whisper-large-v3)** 인코더에 LoRA와 분류기를 결합한 구조로, 공개된 **한국어 감정 음성 데이터셋 4종**(약 41만 발화)으로 학습했습니다. inDJ가 개발했으며 **Apache-2.0** 라이선스로 공개합니다.

이 저장소에는 Ullim의 추론 코드와 사용 예시, 단위 테스트가 들어 있습니다. 모델 가중치는 허깅페이스의 [NoonChee-AI/Ullim-korean-speech-emotion-4class](https://huggingface.co/NoonChee-AI/Ullim-korean-speech-emotion-4class)에 공개되어 있으며, 데이터와 학습 방법은 허깅페이스 모델 카드에서 확인할 수 있습니다.

## 주요 특징

- **데이터셋 7개 모두에서 F1 1위**: 공개된 음성 감정 모델 5개와 비교한 결과입니다.
- **학습하지 않은 데이터에서도 높은 성능**: 학습에 사용하지 않은 데이터셋 3개의 평균 F1은 70.6으로, 2위 모델의 50.3보다 20.3점 높습니다.
- **음량과 소음에 좌우되지 않는 성능**: 입력 음량을 -12 dB에서 +12 dB까지 바꾸어도 분노 재현율의 차이는 0.3%p에 그치고, 배경 소음을 SNR 10 dB로 섞어도 F1은 0.7점만 낮아집니다.
- **빠른 처리 속도**: 2초 길이의 발화 하나를 처리하는 데 GPU에서 44 ms, CPU에서 274 ms가 걸립니다.
- **사용 환경에 맞춘 판정 기준**: `neutral_bias` 값으로 감정 판정 기준을 사용 환경에 맞게 조정할 수 있습니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ullim-performance-ko-dark.png">
    <img src="assets/ullim-performance-ko.png" alt="데이터셋별 4감정 macro-F1: Ullim과 공개 모델 5개 중 가장 높은 모델의 비교" width="680">
  </picture>
</p>

## 사용 방법

```bash
pip install "torch>=2.14.0" "transformers>=5.18.0" "peft>=0.21.2" "safetensors>=0.8.0"
```

- 음성 파일을 읽으려면 `ffmpeg`가 PATH에 등록되어 있어야 합니다.
- 모델을 불러올 때 [`ullim/`](ullim)의 코드가 함께 실행되므로 `trust_remote_code=True`를 지정해야 합니다.
- 처음 실행하면 가중치 파일(1.3 GB)을 자동으로 내려받습니다.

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

- **ffmpeg가 읽을 수 있는 형식**의 음성 파일이면 샘플링 레이트와 관계없이 입력할 수 있습니다. `pipeline`이 16 kHz 모노로 변환합니다.
- **발화의 앞 10초만 사용합니다.** 긴 녹음은 발화 단위로 나누어 입력하세요.
- **전처리기가 음량을 일정하게 정규화**하므로 미리 조정할 필요가 없습니다.

### 여러 파일 입력과 GPU 사용

```python
classifier = pipeline(
    "audio-classification",
    model="NoonChee-AI/Ullim-korean-speech-emotion-4class",
    trust_remote_code=True,
    device="cuda",
)
classifier(["first.wav", "second.wav"], top_k=None, batch_size=8)
```

- `device="cuda"`를 지정하면 모델이 GPU에서 실행됩니다.
- 파일 목록을 입력하면 `batch_size`개씩 묶어서 처리합니다. 길이가 서로 다른 발화를 함께 입력해도 됩니다.

### 전처리기와 모델 직접 호출

파형 배열을 직접 입력할 때는 16 kHz 모노 파형이어야 합니다. `sampling_rate`를 함께 전달하면, 샘플링 레이트가 16 kHz가 아닐 때 오류가 발생합니다.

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

### `neutral_bias` 설정

Ullim은 감정별로 같은 분량의 음성을 사용해 학습했습니다. 따라서 감정이 없는 발화가 대부분인 **실제 환경에서는 발화를 감정으로 판정하는 비율이 높게 나타납니다.** `neutral_bias`는 이 비율을 조정하는 값으로, 감정의 확률이 중립 확률의 `exp(neutral_bias)`배를 넘을 때만 감정으로 판정합니다. **기본값은 2.0**이며, 0에서 3 사이의 값으로 설정합니다.

값에 따라 가정하는 중립 발화의 비율은 아래와 같습니다. 사용 환경의 중립 발화 비율에 가까운 값을 선택하세요.

| `neutral_bias` | 가정하는 중립 발화 비율 |
|---:|---:|
| 0 | 25% |
| 1.0 | 48% |
| **2.0(기본값)** | 71% |
| 3.0 | 87% |

```python
classifier.model.config.neutral_bias = 0.0             # pipeline
logits = model(**features, neutral_bias=0.0).logits    # 직접 호출
```

- 값을 0에서 2.0으로 높이면 시험 세트에서 중립 발화를 감정으로 판정하는 비율이 **16.1%에서 4.5%로** 줄어듭니다. 감정 발화를 감정으로 판정하는 비율도 **94.2%에서 83.6%로** 함께 낮아집니다. 짧은 발화에서는 더 크게 낮아집니다(호출어 78.9%에서 40.1%로).
- 이 문서의 성능은 **`neutral_bias`를 0으로 설정하여 측정**했습니다. 같은 수치를 재현하려면 값을 0으로 설정하세요.

### 명령줄 예시

```bash
python examples/classify_audio.py NoonChee-AI/Ullim-korean-speech-emotion-4class speech.wav
python examples/classify_audio.py NoonChee-AI/Ullim-korean-speech-emotion-4class speech.wav --direct --neutral-bias 0
```

## 성능

공개된 음성 감정 모델 5개와 Ullim을 동일한 데이터셋 7개로 비교했습니다. 평가 지표는 4감정 macro-F1(%)이며, 굵은 글씨는 데이터셋별 1위를, 밑줄은 2위를 나타냅니다.

| 모델 | 스타일 낭독 | 대화 연기 | 문학 낭독 | 감정 낭독 | 일상 대화 | 1인 성우 | 호출어 | 평균 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ullim** | **91.1**\* | **62.1**\* | **87.1**\* | **86.2**\* | **54.5** | **97.7** | **59.6** | **76.9** |
| emotion2vec | 62.3 | 33.0 | <ins>70.5</ins> | 53.8 | 30.2 | <ins>74.2</ins> | 46.4 | <ins>52.9</ins> |
| SenseVoice | 51.0 | 14.1 | 61.1 | 49.1 | 21.4 | 31.2 | <ins>56.6</ins> | 40.7 |
| XLSR (Furence) | <ins>65.5</ins> | 18.3 | 67.2 | <ins>81.3</ins>\* | 32.5 | 66.6 | 29.0 | 51.5 |
| SenseVoice (RoboSEasy) | 44.5 | <ins>39.6</ins> | 40.7 | 41.0 | <ins>41.4</ins> | 47.0 | 34.8 | 41.3 |
| XLSR (jungjongho) | 47.2 | 21.7 | 43.3 | 45.9 | 28.0 | 43.7 | 30.9 | 37.2 |

- \*는 해당 모델이 그 데이터셋을 학습에 사용했다는 표시입니다. Ullim의 \* 값은 학습에 포함되지 않은 화자가 학습에 포함되지 않은 문장을 말한 발화로 측정했습니다.
- 평균은 데이터셋 7개의 F1을 평균한 값입니다.
- 감정 낭독은 Ullim과 XLSR (Furence)가 모두 학습에 사용한 데이터셋이어서, 두 모델이 모두 학습에 사용하지 않은 268발화로 측정했습니다.
- Ullim은 이 저장소의 코드로 `neutral_bias`를 0으로 설정하여 측정했습니다. 비교 모델은 공개된 가중치와 전처리를 그대로 사용했으며, 모든 모델에 동일한 음성 파일을 입력했습니다.

<details>
<summary>비교 모델</summary>

| 모델 | 제작사 | 기반 모델 | 언어 |
|---|---|---|---|
| **Ullim** | inDJ | Whisper-large-v3 | 한국어 |
| [emotion2vec](https://huggingface.co/emotion2vec/emotion2vec_plus_large) | 상하이교통대 · Alibaba | emotion2vec+ large | 다국어 |
| [SenseVoice](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) | Alibaba | SenseVoice-Small | 다국어 |
| [XLSR (Furence)](https://huggingface.co/furence-ai/korean-ser-wav2vec2-xlsr-4class) | Furence | wav2vec2 XLSR | 한국어 |
| [SenseVoice (RoboSEasy)](https://huggingface.co/roboseasylabs/SenseVoice-Small-ko) | RoboSEasy | SenseVoice-Small | 한국어 |
| [XLSR (jungjongho)](https://huggingface.co/jungjongho/wav2vec2-xlsr-korean-speech-emotion-recognition2_data_rebalance) | 개인 | wav2vec2 XLSR | 한국어 |

</details>

데이터셋에 대한 설명과 학습 설정, 인코더 선정 과정은 [모델 카드](https://huggingface.co/NoonChee-AI/Ullim-korean-speech-emotion-4class/blob/main/README.ko.md)에서 확인할 수 있습니다.

## 모델 개요

Ullim은 음성을 다음 네 단계로 처리해 감정을 분류합니다.

1. **전처리기**: 음량을 일정하게 정규화한 뒤 로그 멜 특징으로 변환합니다.
2. **Whisper-large-v3 인코더**: 로그 멜 특징을 받아 층마다 출력을 만듭니다. 인코더의 가중치는 고정하고, 어텐션 층에 적용한 LoRA만 학습했습니다.
3. **인코더 층별 가중합**: 마지막 층의 출력만 사용하는 대신, 모든 층의 출력에 학습된 가중치를 곱해 더합니다. 어느 층을 얼마나 사용할지를 미리 정하지 않고 학습으로 정하는 방식입니다.
4. **분류기**: 층별 가중합 결과를 발화의 처음부터 끝까지 평균해 하나로 만든 뒤, 4감정의 확률을 계산합니다.

1단계는 [`ullim/feature_extraction_ullim.py`](ullim/feature_extraction_ullim.py)에, 2-4단계는 [`ullim/modeling_ullim.py`](ullim/modeling_ullim.py)에 구현되어 있습니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ullim-architecture-ko-dark.png">
    <img src="assets/ullim-architecture-ko.png" alt="Ullim 구조: 고정한 Whisper-large-v3 인코더에 LoRA, 층별 가중합, 분류기를 결합한 구조" width="680">
  </picture>
</p>

| 항목 | 내용 |
|---|---|
| 입력 | 16 kHz 모노 음성 파형(발화당 최대 10초) |
| 출력 | 4감정: `neutral`(중립), `happy`(기쁨), `sad`(슬픔), `angry`(분노) |
| 구조 | Whisper-large-v3 인코더(고정) + LoRA + 인코더 층별 가중합 + 분류기 |
| 파라미터 수 | 642,540,837개(이 중 학습한 파라미터 5,571,877개) |
| 가중치 파일 크기 | 1.3 GB |
| GPU 메모리 사용량 | 1.4 GB |
| 처리 시간 | GPU 44 ms, CPU 274 ms (2초 발화 기준, RTX 4060, i7-13700F) |
| 버전 | 1.0.0 |

## 저장소 구성

```
ullim/configuration_ullim.py       모델 설정: 감정 이름, LoRA 설정, neutral_bias 기본값
ullim/feature_extraction_ullim.py  전처리기
ullim/modeling_ullim.py            모델: 인코더, 층별 가중합, 분류기
examples/classify_audio.py         pipeline 또는 직접 호출로 음성 파일 하나의 감정을 분류하는 예시
tests/                             전처리기 · 설정 · 모델의 단위 테스트
assets/                            README에 사용한 그림
CHANGELOG.md                       버전별 변경 기록(영문)
requirements.txt                   동작을 확인한 패키지 버전
LICENSE                            Apache License 2.0
```

`ullim/`의 세 파일은 허깅페이스 저장소에 올리는 코드의 원본이며, 버전은 이 저장소에서 관리합니다.

## 테스트 실행

```bash
pip install -r requirements.txt pytest
pytest
```

테스트를 실행할 때는 모델 가중치를 내려받지 않습니다.

## 버전

새 버전은 이 저장소의 릴리스(태그)로 공개합니다. 첫 릴리스는 1.0.0이며, 변경 내용은 [CHANGELOG.md](CHANGELOG.md)에서 확인할 수 있습니다.

## 라이선스

- 이 저장소의 코드와 모델 가중치는 [Apache License 2.0](LICENSE)으로 공개합니다.
- 기반 모델인 [Whisper-large-v3](https://huggingface.co/openai/whisper-large-v3)의 인코더는 Apache License 2.0으로 공개되어 있으며, 그 가중치는 모델의 가중치 파일에 함께 포함되어 있습니다. 포함된 가중치는 OpenAI가 공개한 값을 bfloat16으로 반올림한 것이며, Whisper의 디코더는 포함하지 않았습니다.
- 학습에는 한국지능정보사회진흥원(NIA)의 지원으로 구축되어 AI Hub([aihub.or.kr](https://aihub.or.kr))에 공개된 데이터를 사용했으며, 해당 데이터는 모델이나 이 저장소와 함께 배포하지 않습니다.
- 평가에 사용한 Hi, KIA는 CC BY 4.0 라이선스로 공개된 데이터셋입니다(Kim 외, APSIPA ASC 2022).

## 인용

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

## 문의

질문이나 오류 제보는 [GitHub Issues](https://github.com/NoonChee-AI/Ullim-SER/issues)에 남겨 주세요.

© 2026 inDJ
