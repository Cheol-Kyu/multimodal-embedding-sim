import { CONCEPTS, ANCHORS, TEXT_PREFIX } from "../data/concepts.js";

// ─────────────────────────────────────────────
// 0. 기본 도구
// ─────────────────────────────────────────────
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null) n.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null) n.append(c.nodeType ? c : document.createTextNode(c));
  return n;
};
const SVGNS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs = {}) => {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};
const MOD = {
  img: { name: "이미지", icon: "🖼️", josa: "는", color: "var(--img)" },
  aud: { name: "소리", icon: "🔊", josa: "는", color: "var(--aud)" },
  txt: { name: "텍스트", icon: "📝", josa: "는", color: "var(--txt)" },
};
const conceptByKey = Object.fromEntries(CONCEPTS.map((c) => [c.key, c]));
const fmt = (x) => (x < 0 ? "-" : "") + Math.abs(x).toFixed(2).replace(/^0/, "");

// 벡터 연산
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const normalize = (v) => { const n = Math.hypot(...v) || 1; return Float32Array.from(v, (x) => x / n); };

// ─────────────────────────────────────────────
// 1. 워커(모델) 연결
// ─────────────────────────────────────────────
const qs = new URLSearchParams(location.search);
const workerQS = new URLSearchParams();
for (const k of ["tjs", "host"]) if (qs.get(k)) workerQS.set(k, qs.get(k));
for (const k of ["ort"]) if (qs.get(k)) workerQS.set(k, qs.get(k));
let worker = makeWorker();
function makeWorker() {
  const w = new Worker("js/worker.js?" + workerQS.toString(), { type: "module" });
  w.onmessage = onWorkerMessage;
  return w;
}
let forceWasm = qs.get("device") === "wasm";

let ready = false;
let audioReady = false;
let reqId = 0;
const pending = new Map();
let means = null;

const progressFiles = new Map();
function onWorkerMessage(ev) {
  const m = ev.data;
  if (m.type === "progress") {
    if (m.total) progressFiles.set(m.file, { loaded: m.loaded, total: m.total });
    let L = 0, T = 0;
    for (const f of progressFiles.values()) { L += f.loaded; T += f.total; }
    if (T) {
      $("#progressFill").style.width = ((100 * L) / T).toFixed(1) + "%";
      $("#progressText").textContent = `내려받는 중… ${(L / 1e6).toFixed(0)} / ${(T / 1e6).toFixed(0)} MB  (${m.file})`;
    }
  } else if (m.type === "loaded") onLoaded(m);
  else if (m.type === "embedded") {
    const p = pending.get(m.id); pending.delete(m.id); updateQueue();
    p?.resolve({ vec: m.vec, ms: m.ms });
  } else if (m.type === "error") {
    if (m.id != null && pending.has(m.id)) {
      const p = pending.get(m.id); pending.delete(m.id); updateQueue(); p.reject(new Error(m.msg));
    } else setStatus("오류: " + m.msg, "err");
  } else if (m.type === "log") console.log(m.msg);
  else if (m.type === "fallback") {
    // WebGPU 실패 → 워커를 새로 만들고 WASM(CPU)으로 다시 불러오기 (파일은 브라우저 캐시에서 재사용)
    console.warn("WebGPU 실패, WASM으로 전환:", m.msg);
    worker.terminate(); worker = makeWorker(); forceWasm = true;
    setStatus("이 기기의 GPU에서 실행할 수 없어 CPU(WASM) 모드로 다시 준비합니다…");
    startLoad();
  }
}

function embedRaw(kind, payload) {
  const id = ++reqId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    updateQueue();
    worker.postMessage({ type: "embed", id, kind, payload });
  });
}
function updateQueue() {
  $("#queueInfo").textContent = pending.size ? `⏳ 계산 대기 ${pending.size}개…` : "";
}
function setStatus(msg, cls = "") {
  const s = $("#statusLine"); s.textContent = msg; s.className = "status small " + cls;
}

// ─────────────────────────────────────────────
// 2. 모델 불러오기
// ─────────────────────────────────────────────
function updateSize() {
  const mb = 175 + 109 + ($("#optAudio").checked ? 189 : 0);
  $("#dlSize").textContent = `(약 ${mb}MB)`;
}
$("#optAudio").addEventListener("change", updateSize);

$("#btnLoad").addEventListener("click", () => startLoad());
async function startLoad() {
  if (!means) means = await (await fetch("data/means.json")).json();
  const withAudio = $("#optAudio").checked || audioReady;
  $("#btnLoad").disabled = true;
  $("#progressWrap").hidden = false;
  progressFiles.clear();
  setStatus("모델을 내려받고 이 기기에서 초기화하는 중입니다… (처음에는 몇 분 걸릴 수 있어요)");
  worker.postMessage({
    type: "load", withAudio,
    devicePref: $("#optWasm").checked || forceWasm ? "wasm" : "auto",
    imageBudget: 70, // 이미지 1장 = 최대 70토큰 (저사양 기기용 최소 예산)
  });
}

const anchorVecs = []; // 결과 생성용 설명 문장 벡터 (간극 보정 적용)
async function onLoaded(m) {
  ready = true; audioReady = m.audio;
  $("#progressFill").style.width = "100%";
  $("#progressText").textContent = "완료";
  const dev = m.device === "webgpu" ? "WebGPU(그래픽 가속)" : "WASM(CPU)";
  setStatus(`✅ 준비 완료 · 실행 장치: ${dev} · 정밀도: 4비트(q4) · 소리 인코더: ${m.audio ? "켜짐" : "꺼짐"} · 설명 문장 준비 중…`, "ok");
  if (!m.audio) {
    $("#btnLoad").disabled = false;
    $("#btnLoad").textContent = "소리 인코더 추가로 불러오기 (+189MB)";
    $("#optAudio").checked = true;
  } else {
    $("#btnLoad").textContent = "모델 준비 완료";
  }
  setInputsEnabled(true);
  if (!anchorVecs.length) {
    for (const a of ANCHORS) {
      const { vec } = await embedRaw("text", TEXT_PREFIX + `${a.label}: ${a.desc}`);
      anchorVecs.push({ ...a, raw: vec, c: center(vec, "txt") });
    }
  }
  setStatus(`✅ 준비 완료 · 실행 장치: ${dev} · 정밀도: 4비트(q4) · 소리 인코더: ${m.audio ? "켜짐" : "꺼짐"}`, "ok");
  renderAll();
}

function setInputsEnabled(on) {
  document.querySelectorAll(".needs-model").forEach((b) => {
    const isAudio = b.classList.contains("needs-audio");
    b.disabled = !on || (isAudio && !audioReady);
  });
}

// 모달리티 간극 보정: 모달리티별 평균 벡터를 빼고 다시 정규화
function center(vec, mod) {
  const m = means[mod];
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] - m[i];
  return normalize(out);
}

// ─────────────────────────────────────────────
// 3. 입력 처리 (이미지 / 소리 / 텍스트)
// ─────────────────────────────────────────────
const items = []; // 공통 공간에 놓인 점들
const cache = new Map(); // key → raw vector (같은 샘플을 다시 계산하지 않기)
let userCount = { img: 0, aud: 0, txt: 0 };
let selectedId = null;

async function decodeAudio16k(blob) {
  const ab = await blob.arrayBuffer();
  const AC = window.AudioContext || window.webkitAudioContext;
  let buf;
  try {
    const ctx = new AC({ sampleRate: 16000 });
    buf = await ctx.decodeAudioData(ab.slice(0));
    ctx.close();
  } catch (_) {
    const ctx = new AC();
    const b0 = await ctx.decodeAudioData(ab.slice(0));
    ctx.close();
    const off = new OfflineAudioContext(1, Math.ceil(b0.duration * 16000), 16000);
    const src = off.createBufferSource(); src.buffer = b0; src.connect(off.destination); src.start();
    buf = await off.startRendering();
  }
  // 모노로 합치고 최대 10초로 자르기 (저사양 기기 보호)
  const n = Math.min(buf.length, 16000 * 10);
  const out = new Float32Array(n);
  for (let ch = 0; ch < buf.numberOfChannels; ch++) {
    const d = buf.getChannelData(ch);
    for (let i = 0; i < n; i++) out[i] += d[i] / buf.numberOfChannels;
  }
  return out;
}

async function embedItem({ key, mod, payloadFn }) {
  if (cache.has(key)) return cache.get(key);
  const payload = await payloadFn();
  const kind = mod === "img" ? "image" : mod === "aud" ? "audio" : "text";
  const { vec, ms } = await embedRaw(kind, payload);
  cache.set(key, vec);
  console.log(`[embed] ${key} ${ms.toFixed(0)}ms`);
  return vec;
}

async function addItem(meta) {
  if (!ready) return;
  if (items.some((it) => it.key === meta.key)) { select(items.find((it) => it.key === meta.key).id); return; }
  meta.chip?.classList.add("busy");
  try {
    const raw = await embedItem(meta);
    const it = {
      id: "i" + Math.random().toString(36).slice(2, 8), key: meta.key, mod: meta.mod,
      concept: meta.concept || null, label: meta.label, thumb: meta.thumb || null,
      audioUrl: meta.audioUrl || null, text: meta.text || null, raw, c: center(raw, meta.mod),
    };
    items.push(it);
    meta.chip?.classList.remove("busy"); meta.chip?.classList.add("done");
    drawStrip({ img: "#vecImg", aud: "#vecAud", txt: "#vecTxt" }[it.mod], raw);
    selectedId = it.id;
    renderAll();
  } catch (e) {
    meta.chip?.classList.remove("busy");
    setStatus("계산 실패: " + e.message, "err");
  }
}

const sampleMeta = (c, mod) => {
  if (mod === "img") return { key: "img:" + c.key, mod, concept: c.key, label: c.label + " 사진", thumb: c.image.src, payloadFn: async () => (await fetch(c.image.src)).blob() };
  if (mod === "aud") return { key: "aud:" + c.key, mod, concept: c.key, label: c.label + " 소리", audioUrl: c.audio.src, payloadFn: async () => decodeAudio16k(await (await fetch(c.audio.src)).blob()) };
  return { key: "txt:" + c.key, mod, concept: c.key, label: `“${c.text}”`, text: c.text, payloadFn: async () => TEXT_PREFIX + c.text };
};

// 샘플 칩 만들기
for (const c of CONCEPTS) {
  const ci = el("button", { class: "chip needs-model", title: c.image.caption },
    el("img", { src: c.image.src, alt: "" }), c.label);
  ci.addEventListener("click", () => addItem({ ...sampleMeta(c, "img"), chip: ci }));
  $("#chipsImg").append(ci);

  const ca = el("button", { class: "chip needs-model needs-audio", title: c.audio.caption }, "🔉 " + c.label);
  ca.addEventListener("click", () => addItem({ ...sampleMeta(c, "aud"), chip: ca }));
  const play = el("button", { class: "chip", title: "들어 보기", "aria-label": c.label + " 소리 들어 보기" }, "▶");
  play.addEventListener("click", () => new Audio(c.audio.src).play());
  $("#chipsAud").append(el("span", { class: "chipgroup" }, ca, play));

  const ct = el("button", { class: "chip needs-model", title: c.text }, c.text.length > 12 ? c.text.slice(0, 12) + "…" : c.text);
  ct.addEventListener("click", () => addItem({ ...sampleMeta(c, "txt"), chip: ct }));
  $("#chipsTxt").append(ct);
  c._chips = { img: ci, aud: ca, txt: ct };
}

$("#btnAll").classList.add("needs-model");
$("#btnAll").addEventListener("click", async () => {
  $("#btnAll").disabled = true;
  const tasks = [];
  for (const mod of ["txt", "img", "aud"]) {
    if (mod === "aud" && !audioReady) continue;
    for (const c of CONCEPTS) tasks.push(addItem({ ...sampleMeta(c, mod), chip: c._chips[mod] }));
  }
  await Promise.all(tasks);
  $("#btnAll").disabled = false;
});
$("#btnClear").addEventListener("click", () => {
  items.length = 0; selectedId = null;
  document.querySelectorAll(".chip.done").forEach((c) => c.classList.remove("done"));
  renderAll();
});

// 사용자 입력
$("#fileImg").classList.add("needs-model");
$("#fileImg").addEventListener("change", (e) => {
  const f = e.target.files[0]; if (!f) return;
  const n = ++userCount.img;
  addItem({ key: "uimg:" + n + ":" + f.name, mod: "img", label: `내 사진 ${n}`, thumb: URL.createObjectURL(f), payloadFn: async () => f });
  e.target.value = "";
});
$("#fileAud").classList.add("needs-model", "needs-audio");
$("#fileAud").addEventListener("change", (e) => {
  const f = e.target.files[0]; if (!f) return;
  const n = ++userCount.aud;
  addItem({ key: "uaud:" + n + ":" + f.name, mod: "aud", label: `내 소리 ${n}`, audioUrl: URL.createObjectURL(f), payloadFn: () => decodeAudio16k(f) });
  e.target.value = "";
});
$("#btnRec").classList.add("needs-model", "needs-audio");
$("#btnRec").addEventListener("click", async () => {
  const btn = $("#btnRec");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const rec = new MediaRecorder(stream);
    const chunks = [];
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      btn.textContent = "🎙️ 5초 녹음"; btn.disabled = false;
      const blob = new Blob(chunks, { type: rec.mimeType });
      const n = ++userCount.aud;
      addItem({ key: "urec:" + n + ":" + Date.now(), mod: "aud", label: `내 녹음 ${n}`, audioUrl: URL.createObjectURL(blob), payloadFn: () => decodeAudio16k(blob) });
    };
    rec.start(); btn.disabled = true;
    let left = 5;
    btn.textContent = `🔴 녹음 중 ${left}`;
    const t = setInterval(() => { left--; btn.textContent = `🔴 녹음 중 ${left}`; if (left <= 0) { clearInterval(t); rec.stop(); } }, 1000);
  } catch (e) {
    setStatus("마이크를 사용할 수 없습니다: " + e.message, "err");
  }
});
$("#formTxt").addEventListener("submit", (e) => {
  e.preventDefault();
  const t = $("#inTxt").value.trim(); if (!t || !ready) return;
  ++userCount.txt;
  addItem({ key: "utxt:" + t, mod: "txt", label: `“${t}”`, text: t, payloadFn: async () => TEXT_PREFIX + t });
  $("#inTxt").value = "";
});
$("#formTxt button").classList.add("needs-model");
setInputsEnabled(false);

// ─────────────────────────────────────────────
// 4. 단일 모달 패널: 이미지끼리만 비교
// ─────────────────────────────────────────────
const singleImgs = CONCEPTS.map((c) => {
  const im = el("img", { src: c.image.src, alt: c.image.caption, title: c.image.caption });
  im.addEventListener("click", () => runSingle(c, im));
  $("#singlePick").append(im);
  return im;
});
async function runSingle(c, im) {
  if (!ready) { $("#singleResult").textContent = "먼저 위에서 모델을 불러오세요."; return; }
  singleImgs.forEach((x) => x.classList.toggle("sel", x === im));
  $("#singleResult").textContent = "이미지 특징을 계산하는 중…";
  const vecs = {};
  for (const cc of CONCEPTS) vecs[cc.key] = await embedItem(sampleMeta(cc, "img"));
  drawStrip("#singleVec", vecs[c.key]);
  const ranks = CONCEPTS.filter((cc) => cc.key !== c.key)
    .map((cc) => ({ cc, s: dot(center(vecs[c.key], "img"), center(vecs[cc.key], "img")) }))
    .sort((a, b) => b.s - a.s);
  const box = $("#singleRank"); box.innerHTML = "";
  const max = Math.max(...ranks.map((r) => Math.abs(r.s)), 0.01);
  for (const r of ranks) {
    box.append(el("div", { class: "r" }, el("img", { src: r.cc.image.src, alt: "" }),
      el("div", { class: "minibar" }, el("i", { style: `width:${Math.max(0, (100 * r.s) / max)}%` })), fmt(r.s)));
  }
  $("#singleResult").innerHTML = "";
  $("#singleResult").append(
    el("div", {}, "이 사진과 가장 닮은 다른 사진은 ", el("b", {}, r0(ranks).cc.label + " 사진"), "입니다."),
    el("div", { class: "muted" }, "하지만 ‘이게 무슨 소리와 어울리지?’, ‘어떤 글과 같은 뜻이지?’에는 답할 수 없어요. 사진 말고 다른 형태의 정보는 받아들이지 못하기 때문입니다."),
  );
}
const r0 = (a) => a[0];

// ─────────────────────────────────────────────
// 5. 유사도 계산 (세 가지 보기 방식)
// ─────────────────────────────────────────────
let simMode = "anchor";
document.querySelectorAll("#simMode button").forEach((b) =>
  b.addEventListener("click", () => {
    simMode = b.dataset.mode;
    document.querySelectorAll("#simMode button").forEach((x) => x.classList.toggle("on", x === b));
    renderAll();
  }));

// 텍스트 앵커 경유: 설명 문장들과의 유사도 분포(소프트맥스)로 바꾼 뒤 비교
function anchorProfile(it) {
  const s = anchorVecs.map((a) => dot(it.c, a.c) / 0.05);
  const mx = Math.max(...s);
  const e = s.map((x) => Math.exp(x - mx));
  const z = e.reduce((p, q) => p + q, 0);
  return normalize(e.map((x) => x / z));
}
function vecFor(it) {
  if (simMode === "raw") return it.raw;
  if (simMode === "anchor" && anchorVecs.length) return (it._p ??= anchorProfile(it));
  return it.c;
}
const sim = (a, b) => dot(vecFor(a), vecFor(b));

// ─────────────────────────────────────────────
// 6. 그리기: 공통 임베딩 공간(PCA 2D)
// ─────────────────────────────────────────────
function pca2(vectors) {
  const n = vectors.length, d = vectors[0].length;
  const mu = new Float64Array(d);
  for (const v of vectors) for (let i = 0; i < d; i++) mu[i] += v[i] / n;
  const X = vectors.map((v) => Float64Array.from(v, (x, i) => x - mu[i]));
  const comps = [];
  for (let k = 0; k < 2; k++) {
    let w = new Float64Array(d).map((_, i) => Math.sin(i * 12.9898 + k * 78.233)); // 결정적 초기값
    for (let it = 0; it < 60; it++) {
      const nw = new Float64Array(d);
      for (const x of X) {
        let p = 0; for (let i = 0; i < d; i++) p += x[i] * w[i];
        for (let i = 0; i < d; i++) nw[i] += p * x[i];
      }
      for (const c of comps) { let p = 0; for (let i = 0; i < d; i++) p += nw[i] * c[i]; for (let i = 0; i < d; i++) nw[i] -= p * c[i]; }
      const nn = Math.hypot(...nw) || 1; w = nw.map((x) => x / nn);
    }
    // 부호 고정 (화면이 뒤집히지 않도록)
    let s = 0; for (let i = 0; i < d; i++) s += w[i]; if (s < 0) w = w.map((x) => -x);
    comps.push(w);
  }
  return X.map((x) => comps.map((c) => { let p = 0; for (let i = 0; i < d; i++) p += x[i] * c[i]; return p; }));
}

function colorOf(it) {
  const k = it.concept || predictConcept(it)?.key;
  return conceptByKey[k]?.color || "#8a94a8";
}
function predictConcept(it) {
  if (!anchorVecs.length) return null;
  const s = anchorVecs.map((a) => ({ a, s: dot(it.c, a.c) })).sort((x, y) => y.s - x.s);
  return s[0].a;
}

function shapeFor(it, x, y, r) {
  if (it.mod === "img") return svg("circle", { cx: x, cy: y, r });
  if (it.mod === "aud") return svg("rect", { x: x - r * 0.9, y: y - r * 0.9, width: r * 1.8, height: r * 1.8, rx: 2 });
  return svg("path", { d: `M${x},${y - r * 1.15} L${x + r * 1.1},${y + r * 0.85} L${x - r * 1.1},${y + r * 0.85} Z` });
}

function renderSpace() {
  const S = $("#space"); S.innerHTML = "";
  $("#spaceEmpty").hidden = items.length > 0;
  if (items.length < 2) {
    if (items.length === 1) {
      const it = items[0];
      const g = shapeFor(it, 300, 210, 9); g.setAttribute("fill", colorOf(it)); g.classList.add("pt", "sel"); S.append(g);
      const t = svg("text", { x: 314, y: 214, class: "lbl" }); t.textContent = shortLabel(it); S.append(t);
    }
    return;
  }
  const P = pca2(items.map(vecFor));
  const xs = P.map((p) => p[0]), ys = P.map((p) => p[1]);
  const pad = 46, W = 600, H = 420;
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)], [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const sx = (x) => pad + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * pad);
  const sy = (y) => H - pad - ((y - y0) / (y1 - y0 || 1)) * (H - 2 * pad);
  const pos = new Map(items.map((it, i) => [it.id, [sx(P[i][0]), sy(P[i][1])]]));

  // 축 안내
  const ax = svg("text", { x: W - 8, y: H - 8, "text-anchor": "end", class: "lbl", fill: "var(--muted)" });
  ax.textContent = "의미 차원 1 →"; S.append(ax);
  const ay = svg("text", { x: 8, y: 16, class: "lbl" }); ay.textContent = "↑ 의미 차원 2"; S.append(ay);

  // 선택된 점에서 각 모달리티의 가장 가까운 점으로 선 긋기
  const sel = items.find((it) => it.id === selectedId);
  if (sel) {
    for (const mod of ["img", "aud", "txt"]) {
      const cands = items.filter((o) => o.mod === mod && o.id !== sel.id);
      if (!cands.length) continue;
      const best = cands.map((o) => ({ o, s: sim(sel, o) })).sort((a, b) => b.s - a.s)[0];
      const [ax1, ay1] = pos.get(sel.id), [bx, by] = pos.get(best.o.id);
      S.append(svg("line", { x1: ax1, y1: ay1, x2: bx, y2: by, class: "link", stroke: MOD[mod].color }));
      const tl = svg("text", { x: (ax1 + bx) / 2, y: (ay1 + by) / 2 - 4, class: "linklbl", fill: MOD[mod].color, "text-anchor": "middle" });
      tl.textContent = fmt(best.s); S.append(tl);
    }
  }
  for (const it of items) {
    const [x, y] = pos.get(it.id);
    const g = shapeFor(it, x, y, it.id === selectedId ? 10 : 8);
    g.setAttribute("fill", colorOf(it));
    g.classList.add("pt"); if (it.id === selectedId) g.classList.add("sel");
    if (!it.concept) { g.setAttribute("stroke-dasharray", "3 2"); g.setAttribute("stroke", "var(--ink)"); g.setAttribute("stroke-width", "1.5"); }
    const title = svg("title"); title.textContent = `${MOD[it.mod].name}: ${it.label}`; g.append(title);
    g.addEventListener("click", () => select(it.id));
    S.append(g);
    const right = x > W - 140; // 오른쪽 끝 점은 라벨을 왼쪽에 붙여 잘림 방지
    const t = svg("text", { x: right ? x - 12 : x + 12, y: y + 4, class: "lbl", "text-anchor": right ? "end" : "start" });
    t.textContent = shortLabel(it); S.append(t);
  }
}
const shortLabel = (it) => {
  const icon = { img: "🖼", aud: "🔊", txt: "📝" }[it.mod];
  if (it.mod === "txt") return icon + " " + (it.text.length > 9 ? it.text.slice(0, 9) + "…" : it.text);
  return icon + " " + it.label.replace(/ (사진|소리)$/, "");
};

function select(id) { selectedId = id; renderAll(); }

// ─────────────────────────────────────────────
// 7. 결과 생성 (No-LLM: 검색 + 템플릿)
// ─────────────────────────────────────────────
function renderResult() {
  const box = $("#resultBox"); box.innerHTML = "";
  const it = items.find((x) => x.id === selectedId);
  if (!it) { box.textContent = "공간 속 점을 하나 눌러 보세요."; return; }
  if (!anchorVecs.length) { box.textContent = "설명 문장을 준비하는 중…"; return; }

  const ranked = anchorVecs.map((a) => ({ a, s: dot(it.c, a.c) })).sort((x, y) => y.s - x.s);
  const top = ranked[0], second = ranked[1];
  const margin = top.s - second.s;
  const sure = margin > 0.04 ? "" : " (다른 후보와 점수 차이가 작아 확신이 낮아요)";

  const head = el("div", { class: "nn" });
  if (it.thumb) head.append(el("img", { src: it.thumb, alt: "" }));
  head.append(el("div", {}, el("b", {}, `${MOD[it.mod].icon} 선택한 입력: `), it.label));
  if (it.audioUrl) { const b = el("button", { class: "chip" }, "▶ 듣기"); b.onclick = () => new Audio(it.audioUrl).play(); head.append(b); }
  box.append(head);

  // 각 모달리티에서 가장 가까운 정보 찾기
  const near = {};
  for (const mod of ["img", "aud", "txt"]) {
    if (mod === it.mod) continue;
    const c = items.filter((o) => o.mod === mod);
    if (c.length) near[mod] = c.map((o) => ({ o, s: sim(it, o) })).sort((a, b) => b.s - a.s)[0];
  }
  const parts = [];
  if (near.img) parts.push(`사진 중에서는 「${near.img.o.label}」`);
  if (near.aud) parts.push(`소리 중에서는 「${near.aud.o.label}」`);
  if (near.txt) parts.push(`글 중에서는 ${near.txt.o.label}`);

  const gen = el("div", { class: "gen" },
    `이 ${MOD[it.mod].name}${MOD[it.mod].josa} 공통 임베딩 공간에서 「${top.a.label}」에 가장 가깝습니다${sure}. ${top.a.desc}`,
    parts.length ? ` 함께 놓인 정보 가운데 ${parts.join(", ")}과(와) 가장 가깝습니다.` : "");
  box.append(gen);

  const grid = el("div", { class: "result-grid" });
  const anch = el("div", { class: "anch" }, el("div", { class: "muted" }, "설명 문장과의 유사도 (간극 보정)"));
  const mx = Math.max(...ranked.slice(0, 5).map((r) => r.s), 0.01);
  for (const r of ranked.slice(0, 5)) {
    anch.append(el("div", { class: "r" }, r.a.label,
      el("div", { class: "minibar" }, el("i", { style: `width:${Math.max(0, (100 * r.s) / mx)}%` })), fmt(r.s)));
  }
  grid.append(anch);
  const nnBox = el("div", {}, el("div", { class: "muted" }, `다른 모달리티에서 가장 가까운 것 (${modeName()})`));
  for (const [mod, r] of Object.entries(near)) {
    const row = el("div", { class: "nn" });
    if (r.o.thumb) row.append(el("img", { src: r.o.thumb, alt: "" }));
    row.append(el("span", {}, `${MOD[mod].icon} ${r.o.label} · `, el("b", {}, fmt(r.s))));
    nnBox.append(row);
  }
  if (!Object.keys(near).length) nnBox.append(el("div", { class: "muted" }, "다른 모달리티의 입력을 더 넣어 보세요."));
  grid.append(nnBox);
  box.append(grid);
  box.append(el("p", { class: "muted" }, "※ 이 문장은 생성형 AI(LLM)가 쓴 것이 아닙니다. 미리 준비한 설명 문장 중 공통 공간에서 가장 가까운 것을 골라 틀에 끼운 결과입니다."));
}
const modeName = () => ({ center: "간극 보정", raw: "원본 코사인", anchor: "텍스트 앵커 경유" }[simMode]);

// ─────────────────────────────────────────────
// 8. 유사도 행렬 + 점수
// ─────────────────────────────────────────────
const order = { img: 0, aud: 1, txt: 2 };
const cIdx = Object.fromEntries(CONCEPTS.map((c, i) => [c.key, i]));
function renderMatrix() {
  const T = $("#matrix"); T.innerHTML = "";
  if (items.length < 2) { $("#scoreLine").textContent = "공간에 입력을 2개 이상 넣으면 행렬이 나타납니다."; return; }
  const L = [...items].sort((a, b) => order[a.mod] - order[b.mod] || (cIdx[a.concept] ?? 99) - (cIdx[b.concept] ?? 99));
  const M = L.map((a) => L.map((b) => sim(a, b)));
  const off = []; L.forEach((a, i) => L.forEach((b, j) => { if (i !== j) off.push(M[i][j]); }));
  const lo = Math.min(...off), hi = Math.max(...off);
  const head = el("tr", {}, el("th"));
  for (const b of L) head.append(el("th", { class: "colh m-" + b.mod }, shortLabel(b)));
  T.append(head);
  L.forEach((a, i) => {
    const tr = el("tr", {}, el("th", { class: "rowh m-" + a.mod }, shortLabel(a)));
    L.forEach((b, j) => {
      if (i === j) { tr.append(el("td", { class: "self" })); return; }
      const v = M[i][j], t = (v - lo) / (hi - lo || 1);
      const td = el("td", { title: `${a.label} ↔ ${b.label}: ${v.toFixed(3)}`, style: `background: rgba(var(--heat), ${(0.06 + 0.9 * t).toFixed(3)}); color: ${t > 0.55 ? "#fff" : "inherit"}` }, fmt(v));
      if (a.concept && a.concept === b.concept && a.mod !== b.mod) td.classList.add("pair");
      td.addEventListener("click", () => select(a.id));
      tr.append(td);
    });
    T.append(tr);
  });

  // 점수: 같은 개념·다른 모달리티 vs 다른 개념·다른 모달리티, 교차 모달 1순위 적중률
  let same = [], diff = [], hit = 0, tot = 0;
  for (const a of L) {
    if (!a.concept) continue;
    for (const b of L) if (b !== a && b.concept && b.mod !== a.mod) (b.concept === a.concept ? same : diff).push(sim(a, b));
    for (const mod of ["img", "aud", "txt"]) {
      if (mod === a.mod) continue;
      const c = L.filter((o) => o.mod === mod && o.concept);
      if (!c.some((o) => o.concept === a.concept)) continue;
      const best = c.map((o) => ({ o, s: sim(a, o) })).sort((x, y) => y.s - x.s)[0];
      tot++; if (best.o.concept === a.concept) hit++;
    }
  }
  const avg = (x) => x.reduce((p, q) => p + q, 0) / (x.length || 1);
  const sl = $("#scoreLine"); sl.innerHTML = "";
  if (same.length && diff.length) {
    sl.append("같은 개념·다른 모달리티 평균 ", el("b", {}, fmt(avg(same))), " vs 다른 개념 평균 ", el("b", { style: "color:var(--muted)" }, fmt(avg(diff))),
      ` · 다른 모달리티에서 짝을 1순위로 찾은 비율 `, el("b", {}, `${hit}/${tot} (${Math.round((100 * hit) / tot)}%)`), ` · 보기: ${modeName()}`);
  } else sl.textContent = "같은 개념을 서로 다른 모달리티로 넣으면 점수를 계산합니다.";
}

// ─────────────────────────────────────────────
// 9. 벡터 띠 그림 (768개 숫자 중 앞부분을 색으로)
// ─────────────────────────────────────────────
function drawStrip(sel, vec) {
  const cv = $(sel); const ctx = cv.getContext("2d");
  const n = 128, w = cv.width / n;
  let mx = 0; for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(vec[i]));
  for (let i = 0; i < n; i++) {
    const t = vec[i] / (mx || 1);
    ctx.fillStyle = t >= 0 ? `rgba(31,95,191,${Math.abs(t)})` : `rgba(224,122,18,${Math.abs(t)})`;
    ctx.clearRect(i * w, 0, w, cv.height); ctx.fillRect(i * w, 0, Math.ceil(w), cv.height);
  }
  cv.title = "768차원 벡터 중 앞 128개 값 (파랑=양수, 주황=음수)";
}

// 개념 색 범례
$("#conceptLegend").append(...CONCEPTS.map((c) => el("span", {}, el("i", { style: `background:${c.color}` }), c.label)),
  el("span", { class: "muted" }, "· 점선 테두리 = 직접 넣은 입력(가장 가까운 개념 색)"));

function renderAll() {
  items.forEach((it) => delete it._p);
  renderSpace(); renderMatrix(); renderResult();
}
renderAll();
