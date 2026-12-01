// EmbeddingGemma 2 추론 전용 Web Worker
// - 모든 계산은 브라우저(클라이언트)에서 실행됩니다. 서버/LLM API 호출 없음.
// - 메인 스레드(UI)가 멈추지 않도록 모델을 워커에서 돌립니다.

const params = new URL(self.location.href).searchParams;
const TJS_URL =
  params.get("tjs") ||
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
const MODEL_HOST = params.get("host"); // 테스트용: 모델 파일을 다른 호스트에서 받을 때

const MODEL_ID = "onnx-community/embeddinggemma-2-ONNX";
const ORT_VERSION = "1.31.0-dev.20260914-8d85527a0"; // transformers.js 4.3.2가 고정한 onnxruntime-web 버전

let T = null; // transformers.js 모듈
let processor = null;
let model = null;
let state = { device: null, audio: false };

const post = (type, data = {}) => self.postMessage({ type, ...data });

async function pickDevice(pref) {
  if (pref === "wasm") return "wasm";
  try {
    if (self.navigator?.gpu) {
      const adapter = await self.navigator.gpu.requestAdapter();
      // 소프트웨어 GPU(SwiftShader 등)는 CPU보다 느리므로 WASM 사용
      const fallback = adapter?.isFallbackAdapter || adapter?.info?.isFallbackAdapter ||
        /swiftshader/i.test(adapter?.info?.architecture || "") || /swiftshader/i.test(adapter?.info?.description || "");
      if (adapter && !fallback) return "webgpu";
    }
  } catch (_) {}
  return "wasm";
}

async function load({ withAudio, devicePref, imageBudget }) {
  if (!T) {
    T = await import(TJS_URL);
    if (MODEL_HOST) {
      T.env.remoteHost = MODEL_HOST;
    }
    T.env.allowLocalModels = false;
  }
  const device = state.device || (await pickDevice(devicePref));
  if (device === "wasm" && !state.wasmPathSet) {
    // 기본(asyncify) WASM 빌드에는 4비트 임베딩 연산(GatherBlockQuantized)이 없어
    // 해당 연산이 들어 있는 기본 SIMD 빌드를 지정한다.
    const v = T.env.backends.onnx.versions?.web || ORT_VERSION;
    const base = params.get("ort") || `https://cdn.jsdelivr.net/npm/onnxruntime-web@${v}/dist/`;
    T.env.backends.onnx.wasm.wasmPaths = {
      mjs: base + "ort-wasm-simd-threaded.mjs",
      wasm: base + "ort-wasm-simd-threaded.wasm",
    };
    state.wasmPathSet = true;
  }

  // 이전 모델이 있으면 메모리 해제 후 다시 로드 (소리 인코더 추가 시)
  if (model) {
    try { await model.dispose(); } catch (_) {}
    model = null;
  }

  const progress = (p) => {
    if (p.status === "progress" || p.status === "done" || p.status === "initiate") {
      post("progress", {
        file: p.file, status: p.status,
        loaded: p.loaded || 0, total: p.total || 0,
      });
    }
  };

  if (!processor) {
    processor = await T.AutoProcessor.from_pretrained(MODEL_ID, { progress_callback: progress });
  }
  processor.image_processor.max_soft_tokens = imageBudget || 70;

  // 필요한 인코더만 선택적으로 불러오기 (저사양 기기 메모리 절약)
  const config = await T.AutoConfig.from_pretrained(MODEL_ID);
  if (!withAudio) config.audio_config = null;

  // 4비트 양자화(q4): 텍스트 175MB + 이미지 109MB (+ 소리 189MB)
  const dtype = { model: "q4", vision_encoder: "q4" };
  if (withAudio) dtype.audio_encoder = "q4";

  const t0 = performance.now();
  try {
    model = await T.AutoModel.from_pretrained(MODEL_ID, {
      config, device, dtype, progress_callback: progress,
    });
  } catch (e) {
    if (device === "webgpu") {
      // WebGPU 실패 시: 런타임을 새로 띄워야 하므로 워커 재시작을 요청 → WASM(CPU)으로 다시 로드
      post("fallback", { msg: e.message });
      return;
    } else throw e;
  }
  state.device = state.device || device;
  state.audio = withAudio;
  post("loaded", { device: state.device, audio: withAudio, ms: performance.now() - t0 });
}

async function embed({ kind, payload }) {
  let inputs;
  if (kind === "text") {
    inputs = await processor([payload]);
  } else if (kind === "image") {
    // payload: Blob
    const image = await T.RawImage.fromBlob(payload);
    inputs = await processor(null, image);
  } else if (kind === "audio") {
    // payload: Float32Array (mono, 16kHz) — 디코딩은 메인 스레드에서 수행
    inputs = await processor(null, null, payload);
  } else throw new Error("unknown kind " + kind);

  const out = await model(inputs);
  const vec = Float32Array.from(out.sentence_embedding.data);
  return vec;
}

// 요청을 순서대로 하나씩 처리 (저사양 기기에서 동시 실행으로 메모리가 튀지 않게)
let queue = Promise.resolve();
self.onmessage = (ev) => {
  const msg = ev.data;
  queue = queue.then(async () => {
    try {
      if (msg.type === "load") {
        await load(msg);
      } else if (msg.type === "embed") {
        const t0 = performance.now();
        const vec = await embed(msg);
        self.postMessage({ type: "embedded", id: msg.id, vec, ms: performance.now() - t0 }, [vec.buffer]);
      }
    } catch (e) {
      post("error", { id: msg.id, msg: e?.message || String(e) });
    }
  });
};
