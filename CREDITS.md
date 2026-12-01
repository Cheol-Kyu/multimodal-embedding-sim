# 출처 및 라이선스

## 모델
- **EmbeddingGemma 2** — Google DeepMind, Apache 2.0 — https://huggingface.co/google/embeddinggemma-2
- ONNX 변환본 — https://huggingface.co/onnx-community/embeddinggemma-2-ONNX
- **Transformers.js** — Hugging Face, Apache 2.0

## 샘플 소리 (`assets/audio/`)
K. J. Piczak, *ESC: Dataset for Environmental Sound Classification* (ESC-50), **CC BY-NC 3.0**, 원본 클립은 Freesound.org.
https://github.com/karolpiczak/ESC-50 — 16kHz 모노로 변환함.

| 파일 | ESC-50 클립 | 분류 |
|---|---|---|
| bird.wav | 1-54918-A-14 | chirping_birds |
| dog.wav | 1-30226-A-0 | dog |
| cat.wav | 2-110011-A-5 | cat |
| sea.wav | 2-125966-A-11 | sea_waves |
| car.wav | 1-18527-A-44 | engine |

## 샘플 사진 (`assets/img/`)
Hugging Face 공개 테스트 자료에서 가져와 512px로 줄였습니다. 라이선스가 명시되어 있지 않으므로, 외부에 공개 배포할 때는 CC0 사진으로 바꾸는 것을 권장합니다.

| 파일 | 출처 |
|---|---|
| bird.jpg | `hf-internal-testing/fixtures_image_utils/parrots.png` (Kodak 테스트 이미지) |
| car.jpg | `hf-internal-testing/fixtures_image_utils/car.jpg` |
| dog.jpg | `Xenova/transformers.js-docs/corgi.jpg` |
| cat.jpg | `Xenova/transformers.js-docs/cats.jpg` |
| sea.jpg | `Xenova/transformers.js-docs/beach.png` |
