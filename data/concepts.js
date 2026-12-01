// 샘플 데이터와 "설명 문장 라이브러리"
// - samples: 같은 개념을 서로 다른 모달리티(이미지·소리·텍스트)로 표현한 묶음
// - anchors: 결과 생성(No-LLM)에 쓰는 설명 문장. 공통 공간에서 가장 가까운 문장을 "검색"해 결과를 만든다.

export const CONCEPTS = [
  {
    key: "bird", label: "새", color: "#d4a106",
    image: { src: "assets/img/bird.jpg", caption: "앵무새 사진" },
    audio: { src: "assets/audio/bird.wav", caption: "새 지저귀는 소리" },
    text: "새가 나뭇가지에 앉아 짹짹 지저귄다",
  },
  {
    key: "dog", label: "강아지", color: "#c2410c",
    image: { src: "assets/img/dog.jpg", caption: "강아지 사진" },
    audio: { src: "assets/audio/dog.wav", caption: "강아지 짖는 소리" },
    text: "강아지가 멍멍 짖는다",
  },
  {
    key: "cat", label: "고양이", color: "#7c3aed",
    image: { src: "assets/img/cat.jpg", caption: "고양이 사진" },
    audio: { src: "assets/audio/cat.wav", caption: "고양이 우는 소리" },
    text: "고양이가 야옹 하고 운다",
  },
  {
    key: "sea", label: "바다", color: "#0284c7",
    image: { src: "assets/img/sea.jpg", caption: "바닷가 사진" },
    audio: { src: "assets/audio/sea.wav", caption: "파도 소리" },
    text: "파도가 철썩이는 바닷가 모래사장",
  },
  {
    key: "car", label: "자동차", color: "#16a34a",
    image: { src: "assets/img/car.jpg", caption: "자동차 사진" },
    audio: { src: "assets/audio/car.wav", caption: "자동차 엔진 소리" },
    text: "도로 위를 달리는 자동차의 엔진 소리",
  },
];

// 결과 생성용 설명 문장 (샘플에 없는 개념도 섞어 두어 '검색'이 의미 있게 함)
export const ANCHORS = [
  { key: "bird", label: "새", desc: "깃털과 부리가 있는 새입니다. 날개로 날아다니며 맑은 소리로 지저귑니다." },
  { key: "dog", label: "강아지", desc: "사람과 친한 강아지입니다. 꼬리를 흔들고 멍멍 짖습니다." },
  { key: "cat", label: "고양이", desc: "부드러운 털을 가진 고양이입니다. 야옹 하고 울며 낮잠을 즐깁니다." },
  { key: "sea", label: "바다", desc: "넓고 푸른 바다입니다. 파도가 모래사장으로 밀려옵니다." },
  { key: "car", label: "자동차", desc: "바퀴 네 개로 도로를 달리는 자동차입니다. 엔진 소리를 내며 움직입니다." },
  { key: "rain", label: "비", desc: "하늘에서 빗방울이 떨어집니다. 주룩주룩 빗소리가 들립니다." },
  { key: "train", label: "기차", desc: "철로 위를 달리는 긴 기차입니다. 덜컹덜컹 소리를 냅니다." },
  { key: "cow", label: "소", desc: "풀을 먹는 소입니다. 음메 하고 웁니다." },
  { key: "piano", label: "피아노", desc: "건반을 눌러 연주하는 피아노입니다. 아름다운 음악이 흘러나옵니다." },
  { key: "speech", label: "사람의 말소리", desc: "사람이 이야기하는 목소리입니다. 말로 생각을 전합니다." },
  { key: "city", label: "도시", desc: "높은 건물과 많은 사람들이 있는 도시의 거리입니다." },
  { key: "forest", label: "숲", desc: "나무가 빽빽하게 자란 초록빛 숲입니다." },
  { key: "food", label: "음식", desc: "맛있게 차려진 음식입니다. 따뜻한 밥과 반찬이 있습니다." },
];

// EmbeddingGemma 2 권장 '대칭형 과제' 접두어 — 텍스트에만 붙인다 (이미지·소리는 접두어 없음)
export const TEXT_PREFIX = "task: classification | query: ";
