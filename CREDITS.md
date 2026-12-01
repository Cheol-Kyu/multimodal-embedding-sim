# 출처 및 라이선스

## 모델
- **EmbeddingGemma 2** — Google DeepMind, Apache 2.0 — https://huggingface.co/google/embeddinggemma-2
- ONNX 변환본 — https://huggingface.co/onnx-community/embeddinggemma-2-ONNX
- **Transformers.js** — Hugging Face, Apache 2.0

## 샘플 사진 (`assets/img/`) — Open Images V7, 각 사진 **CC BY 2.0** (촬영자 표기)
긴 변 384px로 줄였습니다. 소리를 사진으로 직접 찍을 수 없는 개념은 관련 사물(괄호)로 대신했습니다.

| 개념 | 파일 | 촬영자 | 원본 |
|---|---|---|---|
| 강아지 | dog.jpg | Blind Werewolf | [Zeus](https://www.flickr.com/photos/blind-werewolf/469334309) |
| 고양이 | cat.jpg | muisstil | [Max](https://www.flickr.com/photos/80287074@N05/16412749190) |
| 새 | chirping_birds.jpg | Mark Turnauckas | [Sparrow](https://www.flickr.com/photos/marktee/6991171851) |
| 자동차 (자동차) | car_horn.jpg | Rachel Kramer Bussel | [photo.JPG](https://www.flickr.com/photos/rachelkramerbusseldotcom/9616988290) |
| 버스 | bus.jpg | Mikey | [49101 - YJ60KCU](https://www.flickr.com/photos/raver_mikey/7161598577) |
| 비행기 | airplane.jpg | Public.Resource.Org | [HORTEN Ho IX (GOTHA Go 229)](https://www.flickr.com/photos/publicresourceorg/493989973) |
| 피아노 | piano.jpg | Mark Barry | [IMG_0369.JPG](https://www.flickr.com/photos/markart/151489511) |
| 드럼 | drum_kit.jpg | Eduardo Otubo | [Pullovers](https://www.flickr.com/photos/otubo/3802881852) |
| 바이올린 | violin.jpg | Tim Regan | [My two potential new violins](https://www.flickr.com/photos/dumbledad/3987472042) |
| 마우스 | mouse_click.jpg | Juan Sebastian Torres | [green mouse](https://www.flickr.com/photos/torreic/3168002057) |
| 키보드 | keyboard_typing.jpg | Parker Knight | [Ed's Retirement Party : March 17, 2010 - 0060](https://www.flickr.com/photos/rocketboom/4442467842) |
| 휴대폰 | ringtone.jpg | Mike Lee | [iPhone 3gs pixel accurate blank screen](https://www.flickr.com/photos/curiouslee/4307951004) |

## 샘플 소리 (`assets/audio/`)
16kHz 모노 mp3로 변환, 최대 10초.

- **ESC-50** — K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, https://github.com/karolpiczak/ESC-50 , **CC BY-NC 3.0** (비영리, 원본은 Freesound.org)
- **FSD50K** — E. Fonseca et al., https://zenodo.org/records/4060432 , 클립별로 **CC0 또는 CC BY** 만 사용 (Freesound.org 업로더 표기)

| 개념 | 파일 | 출처 | 원본 · 라이선스 |
|---|---|---|---|
| 강아지 | dog.mp3 | ESC-50 | 4-183992-A-0.wav · CC BY-NC 3.0 |
| 고양이 | cat.mp3 | ESC-50 | 3-95695-B-5.wav · CC BY-NC 3.0 |
| 새 | chirping_birds.mp3 | ESC-50 | 5-257839-A-14.wav · CC BY-NC 3.0 |
| 자동차 | car_horn.mp3 | ESC-50 | 4-176631-A-43.wav · CC BY-NC 3.0 |
| 버스 | bus.mp3 | FSD50K | [freesound 111178](https://freesound.org/s/111178/) by NoiseCollector · CC BY 3.0 |
| 비행기 | airplane.mp3 | ESC-50 | 4-161099-B-47.wav · CC BY-NC 3.0 |
| 피아노 | piano.mp3 | FSD50K | [freesound 328545](https://freesound.org/s/328545/) by hmartelb · CC0 |
| 드럼 | drum_kit.mp3 | FSD50K | [freesound 426026](https://freesound.org/s/426026/) by eardeer · CC BY 3.0 |
| 바이올린 | violin.mp3 | FSD50K | [freesound 11471](https://freesound.org/s/11471/) by dobroide · CC BY 3.0 |
| 마우스 | mouse_click.mp3 | ESC-50 | 3-170851-A-31.wav · CC BY-NC 3.0 |
| 키보드 | keyboard_typing.mp3 | ESC-50 | 5-223099-B-32.wav · CC BY-NC 3.0 |
| 휴대폰 | ringtone.mp3 | FSD50K | [freesound 77929](https://freesound.org/s/77929/) by matzka · CC BY 3.0 |

## 모달리티 평균 벡터 (`data/means.json`)
샘플과 겹치지 않는 참조 자료로 계산: Transformers.js 문서용 공개 이미지 15장, ESC-50 fold 2 소리 48개, 직접 쓴 한국어 문장 48개.
