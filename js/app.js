// 공통 임베딩 공간 시뮬레이터 v2
// - 프리셋: 샘플 60개(이미지·소리·텍스트 각 20)의 임베딩을 같은 모델(q4)로 미리 계산해 두어 모델 없이 바로 실험
// - 선택: 모델을 불러오면 내 사진·소리·글을 이 기기에서 직접 임베딩
// - 3D: PCA 3성분으로 펼친 공통 공간을 캔버스에 그리고 끌어서 회전

const TEXT_PREFIX = "task: classification | query: ";
const VERSION = "v12"; // 배포마다 바꾸면 브라우저·GitHub Pages 캐시를 건너뜀
const PALETTE10 = ["#e6194b", "#3cb44b", "#f58231", "#4363d8", "#911eb4", "#0fa5a5", "#d4a106", "#f032e6", "#7a5c2e", "#808000"];
const GROUP_COLOR = { animal: "#d97706", nature: "#0284c7", human: "#db2777", home: "#7c3aed", city: "#16a34a", music: "#ca8a04", vehicle: "#16a34a", device: "#7c3aed", user: "#64748b" };
// 묶음 하나를 볼 때 개념별 색: 10개까지는 고정 팔레트, 그 이상은 색상환을 고르게 나눔
const conceptColor = (i, n) => (n <= 10 ? PALETTE10[i] : `hsl(${Math.round((i * 360) / n)}, 68%, 46%)`);

// ─────────────────────────────────────────────
// 0. 도구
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
const MOD = {
  img: { name: "이미지", icon: "🖼️", color: "#2f7de1" },
  aud: { name: "소리", icon: "🔊", color: "#1aa36b" },
  txt: { name: "텍스트", icon: "📝", color: "#e07a12" },
};
const fmt = (x) => (x < 0 ? "-" : "") + Math.abs(x).toFixed(2).replace(/^0/, "");
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const normalize = (v) => { let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; return Float32Array.from(v, (x) => x / n); };
const avg = (x) => x.reduce((p, q) => p + q, 0) / (x.length || 1);

// ─────────────────────────────────────────────
// 1. 상태
// ─────────────────────────────────────────────
let preset = null, means = null;
let concepts = [];            // [{key, ko, group, text, desc, proxy, image, audio}]
const conceptByKey = {};
let anchors = [];             // 결과 생성용 설명 문장 {key, ko, desc, c}
const items = [];             // 공간의 점 {id, key, mod, concept, group, label, thumb, audioUrl, text, raw, c, user}
let selectedId = null;
let group = "all";
const modOn = { img: true, aud: true, txt: true };
let simMode = "anchor";
let pair = "txt-img";

// ─────────────────────────────────────────────
// 2. 프리셋 불러오기 (모델 없이 바로 시작)
// ─────────────────────────────────────────────
function decodeVectors(p) {
  // int8 양자화 + 벡터별 배율 → Float32
  const bin = atob(p.vectors.data);
  const bytes = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = (bin.charCodeAt(i) << 24) >> 24;
  const out = {};
  p.vectors.keys.forEach((k, j) => {
    const s = p.vectors.scale[j];
    out[k] = Float32Array.from(bytes.subarray(j * p.dim, (j + 1) * p.dim), (x) => x * s);
  });
  return out;
}

async function init() {
  [preset, means] = await Promise.all([
    fetch("data/preset.json?" + VERSION).then((r) => r.json()),
    fetch("data/means.json?" + VERSION).then((r) => r.json()),
  ]);
  const V = decodeVectors(preset);
  concepts = preset.concepts;
  for (const c of concepts) conceptByKey[c.key] = c;
  anchors = concepts.map((c) => ({ key: c.key, ko: c.ko, desc: c.desc, group: c.group, pos: c.pos, c: center(V["anc:" + c.key], "txt") }));
  for (const c of concepts) {
    addPoint({ key: "img:" + c.key, mod: "img", concept: c.key, group: c.group, label: c.ko + " 사진", thumb: c.image.src, raw: V["img:" + c.key] });
    addPoint({ key: "aud:" + c.key, mod: "aud", concept: c.key, group: c.group, label: c.ko + " 소리", audioUrl: c.audio.src, raw: V["aud:" + c.key] });
    addPoint({ key: "txt:" + c.key, mod: "txt", concept: c.key, group: c.group, label: `“${c.text}”`, text: c.text, raw: V["txt:" + c.key] });
  }
  $("#presetInfo").innerHTML = "";
  $("#presetInfo").append(
    `샘플 ${concepts.length}개 개념 × 3 모달리티 = ${items.length}개 점. `,
    el("b", {}, `${preset.model} · ${preset.dtype} · 이미지 토큰 ${preset.imageBudget}`),
    " 설정으로 미리 계산한 임베딩(약 " + Math.round(preset.vectors.data.length / 1024) + "KB)을 불러왔습니다. 모델을 받지 않아도 바로 탐색할 수 있어요.");
  buildGroupSel(); buildSingle(); buildLegend();
  selectedId = (items.find((it) => it.key === "txt:chirping_birds") || items.find((it) => it.mod === "txt"))?.id ?? null;
  renderAll();
}

function center(vec, mod) {
  const m = means[mod];
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] - m[i];
  return normalize(out);
}
function addPoint(p) {
  const it = { id: "p" + items.length + "_" + Math.random().toString(36).slice(2, 6), user: false, ...p };
  it.c = center(it.raw, it.mod);
  items.push(it);
  return it;
}

// ─────────────────────────────────────────────
// 3. 묶음(프리셋) · 모달리티 필터
// ─────────────────────────────────────────────
function buildGroupSel() {
  const box = $("#groupSel");
  const opts = [["all", `전체 ${concepts.length}개`], ...Object.entries(preset.groups)];
  for (const [k, v] of opts) {
    const b = el("button", { "data-group": k, class: k === group ? "on" : "" }, v);
    b.addEventListener("click", () => {
      group = k;
      box.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      const sel = items.find((x) => x.id === selectedId);
      if (sel && !isVisible(sel)) selectedId = null;
      buildSingle(); buildLegend(); view.fit = true; renderAll();
    });
    box.append(b);
  }
  document.querySelectorAll(".modtoggles input").forEach((cb) => cb.addEventListener("change", () => {
    modOn[cb.dataset.mod] = cb.checked; view.fit = true; renderAll();
  }));
}
// 전체 보기: 묶음(5개) 색 / 묶음 하나 보기: 개념(10개)마다 다른 색
function colorOf(it) {
  if (it.user) return GROUP_COLOR.user;
  if (group === "all") return GROUP_COLOR[it.group];
  const vc = visibleConcepts();
  return conceptColor(vc.findIndex((c) => c.key === it.concept), vc.length);
}
function buildLegend() {
  const L = $("#groupLegend"); L.innerHTML = "";
  if (group === "all") for (const [k, v] of Object.entries(preset.groups)) L.append(el("span", {}, el("i", { style: `background:${GROUP_COLOR[k]}` }), v));
  else { const vc = visibleConcepts(); vc.forEach((c, i) => L.append(el("span", {}, el("i", { style: `background:${conceptColor(i, vc.length)}` }), c.ko))); }
  L.append(el("span", {}, el("i", { style: `background:${GROUP_COLOR.user}` }), "직접 넣은 입력"));
}
const isVisible = (it) => modOn[it.mod] && (it.user || group === "all" || it.group === group);
const visibleItems = () => items.filter(isVisible);
const visibleConcepts = () => concepts.filter((c) => group === "all" || c.group === group);

// ─────────────────────────────────────────────
// 4. 유사도 (세 가지 보기)
// ─────────────────────────────────────────────
document.querySelectorAll("#simMode button").forEach((b) => b.addEventListener("click", () => {
  simMode = b.dataset.mode;
  document.querySelectorAll("#simMode button").forEach((x) => x.classList.toggle("on", x === b));
  view.fit = true; renderAll();
}));
document.querySelectorAll("#pairSel button").forEach((b) => b.addEventListener("click", () => {
  pair = b.dataset.pair;
  document.querySelectorAll("#pairSel button").forEach((x) => x.classList.toggle("on", x === b));
  renderMatrix();
}));
function anchorProfile(it) {
  const s = anchors.map((a) => dot(it.c, a.c) / 0.05);
  const mx = Math.max(...s);
  return normalize(s.map((x) => Math.exp(x - mx)));
}
function vecFor(it) {
  if (simMode === "raw") return it.raw;
  if (simMode === "anchor") return (it._p ??= anchorProfile(it));
  return it.c;
}
const sim = (a, b) => dot(vecFor(a), vecFor(b));
const nearestIn = (it, mod, pool) => pool.filter((o) => o.mod === mod && o.id !== it.id)
  .map((o) => ({ o, s: sim(it, o) })).sort((a, b) => b.s - a.s)[0];

// ─────────────────────────────────────────────
// 5. PCA
// ─────────────────────────────────────────────
function pca(vectors, k = 3) {
  const n = vectors.length, d = vectors[0].length;
  const mu = new Float64Array(d);
  for (const v of vectors) for (let i = 0; i < d; i++) mu[i] += v[i] / n;
  const X = vectors.map((v) => Float64Array.from(v, (x, i) => x - mu[i]));
  const comps = [];
  for (let c = 0; c < k; c++) {
    let w = new Float64Array(d).map((_, i) => Math.sin(i * 12.9898 + c * 78.233));
    for (let it = 0; it < 50; it++) {
      const nw = new Float64Array(d);
      for (const x of X) { let p = 0; for (let i = 0; i < d; i++) p += x[i] * w[i]; for (let i = 0; i < d; i++) nw[i] += p * x[i]; }
      for (const q of comps) { let p = 0; for (let i = 0; i < d; i++) p += nw[i] * q[i]; for (let i = 0; i < d; i++) nw[i] -= p * q[i]; }
      let nn = 0; for (const x of nw) nn += x * x; nn = Math.sqrt(nn) || 1; w = nw.map((x) => x / nn);
    }
    let s = 0; for (let i = 0; i < d; i++) s += w[i]; if (s < 0) w = w.map((x) => -x);
    comps.push(w);
  }
  return X.map((x) => comps.map((q) => { let p = 0; for (let i = 0; i < d; i++) p += x[i] * q[i]; return p; }));
}

// ─────────────────────────────────────────────
// 6. 2D 공통 임베딩 공간 (개념도)
//    학습 포인트: "의미적으로 관련된 정보는 가까운 위치에 표현될 수 있음"
// ─────────────────────────────────────────────
const cv = $("#space3d");
const ctx = cv.getContext("2d");
const view = { fit: true, pos: new Map(), anchorPos: new Map(), W: 600, H: 440 };
let proj = []; // 화면 좌표 캐시 (클릭 판정)

// 개념 지도: 각 점을 '개념 설명 문장(앵커)들과 얼마나 가까운지'의 분포로 앵커 위치를 가중 평균한 곳에 놓는다.
// 앵커 위치는 설명 문장끼리의 유사도로 미리 배치(t-SNE 2D)해 두었다 → 관련 개념(예: 강아지·고양이)은 가까이,
// 그리고 사진·소리·글이 같은 개념을 가리키면 같은 자리에 모인다. 모든 값은 모델의 유사도에서 나온다.
function conceptMapPos(it) {
  const tau = preset.mapTau || 0.03;
  const s = anchors.map((a) => dot(it.c, a.c) / tau);
  const mx = Math.max(...s);
  const w = s.map((x) => Math.exp(x - mx)); const z = w.reduce((p, q) => p + q, 0);
  const out = [0, 0];
  anchors.forEach((a, j) => { out[0] += (w[j] / z) * a.pos[0]; out[1] += (w[j] / z) * a.pos[1]; });
  return out;
}
let mapMode = "concept";
function layout() {
  const vis = visibleItems();
  view.pos.clear(); view.anchorPos = new Map();
  let pts, ap = [];
  const vc = new Set(visibleConcepts().map((c) => c.key));
  if (mapMode === "concept") {
    pts = vis.map(conceptMapPos);
    ap = anchors.filter((a) => vc.has(a.key)).map((a) => [a.key, a.pos]);
  } else {
    if (vis.length < 2) { vis.forEach((it) => view.pos.set(it.id, [0, 0])); return; }
    pts = pca(vis.map(vecFor), 2);
  }
  const all = pts.concat(ap.map((x) => x[1]));
  if (!all.length) return;
  // 보이는 점들이 화면을 꽉 채우도록 [-1, 1]로 맞춘다 (가로·세로 같은 배율 → 거리 비율 유지)
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const half = Math.max(1e-6, (Math.max(...xs) - Math.min(...xs)) / 2, (Math.max(...ys) - Math.min(...ys)) / 2);
  const f = (p) => [(p[0] - cx) / half, (p[1] - cy) / half];
  vis.forEach((it, i) => view.pos.set(it.id, f(pts[i])));
  for (const [k, p] of ap) view.anchorPos.set(k, f(p));
}

function resizeCanvas() {
  const w = cv.parentElement.clientWidth;
  const h = Math.round(Math.min(Math.max(w * (w < 640 ? 1.0 : 0.62), 300), 520)); // 좁은 화면은 정사각형에 가깝게
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  cv.width = w * dpr; cv.height = h * dpr; cv.style.height = h + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  view.W = w; view.H = h;
}
const PAD = { l: 52, r: 44, t: 44, b: 44 };
function project([x, y]) {
  const w = view.W - PAD.l - PAD.r, h = view.H - PAD.t - PAD.b, s = Math.min(w, h) / 2;
  return [PAD.l + w / 2 + x * s, PAD.t + h / 2 - y * s];
}
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function shape(mod, x, y, r) {
  ctx.beginPath();
  if (mod === "img") ctx.arc(x, y, r, 0, Math.PI * 2);
  else if (mod === "aud") ctx.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8);
  else { ctx.moveTo(x, y - r * 1.2); ctx.lineTo(x + r * 1.1, y + r * 0.85); ctx.lineTo(x - r * 1.1, y + r * 0.85); ctx.closePath(); }
}
function hexA(hex, a) { // "#rrggbb" → rgba
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}
// 같은 개념의 세 점 + 그 개념의 중심
function conceptCluster(key) {
  const ps = visibleItems().filter((o) => o.concept === key).map((o) => project(view.pos.get(o.id)));
  if (!ps.length) return null;
  const cx = avg(ps.map((p) => p[0])), cy = avg(ps.map((p) => p[1]));
  const r = Math.max(...ps.map((p) => Math.hypot(p[0] - cx, p[1] - cy)));
  return { cx, cy, r, n: ps.length };
}

function draw() {
  const ink = cssVar("--ink"), muted = cssVar("--muted"), line = cssVar("--line"), card = cssVar("--card");
  ctx.clearRect(0, 0, view.W, view.H);
  const vis = visibleItems();
  // 축 (그림의 '의미 차원 1·2')
  ctx.strokeStyle = line; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(PAD.l - 10, view.H - PAD.b + 10); ctx.lineTo(view.W - PAD.r + 10, view.H - PAD.b + 10);
  ctx.moveTo(PAD.l - 10, view.H - PAD.b + 10); ctx.lineTo(PAD.l - 10, PAD.t - 16); ctx.stroke();
  ctx.fillStyle = muted; ctx.font = "12px 'Noto Sans KR', sans-serif";
  ctx.textAlign = "right"; ctx.fillText("의미 차원 1 →", view.W - PAD.r + 8, view.H - PAD.b + 26);
  ctx.save(); ctx.translate(PAD.l - 24, PAD.t + 40); ctx.rotate(-Math.PI / 2); ctx.textAlign = "right"; ctx.fillText("의미 차원 2 →", 0, 0); ctx.restore();
  if (!vis.length) {
    ctx.textAlign = "center"; ctx.fillText("표시할 점이 없어요. 위에서 묶음이나 모달리티를 골라 보세요.", view.W / 2, view.H / 2);
    proj = []; return;
  }

  // 묶음 영역: 같은 묶음(예: 동물)의 점들을 옅은 타원으로 감싸 '관련된 개념끼리 가깝다'를 보여 준다
  if (mapMode === "concept") {
    for (const [g, name] of Object.entries(preset.groups)) {
      const ps = vis.filter((o) => o.group === g).map((o) => project(view.pos.get(o.id)));
      if (ps.length < 2) continue;
      const cx = avg(ps.map((p) => p[0])), cy = avg(ps.map((p) => p[1]));
      const pad = Math.min(26, view.W * 0.05);
      const rx = Math.max(30, ...ps.map((p) => Math.abs(p[0] - cx))) + pad, ry = Math.max(26, ...ps.map((p) => Math.abs(p[1] - cy))) + pad;
      ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.fillStyle = hexA(GROUP_COLOR[g], 0.08); ctx.fill();
      ctx.strokeStyle = hexA(GROUP_COLOR[g], 0.35); ctx.setLineDash([6, 5]); ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]);
      ctx.font = "bold 13px 'Noto Sans KR', sans-serif"; ctx.textAlign = "center"; ctx.fillStyle = GROUP_COLOR[g];
      ctx.fillText(name, cx, cy - ry - 6);
    }
  }

  const sel = vis.find((x) => x.id === selectedId);
  const focus = new Set();
  const links = [];
  if (sel) {
    focus.add(sel.id);
    if (sel.concept) vis.filter((o) => o.concept === sel.concept).forEach((o) => focus.add(o.id));
    for (const mod of ["img", "aud", "txt"]) {
      if (mod === sel.mod) continue;
      const nn = nearestIn(sel, mod, vis);
      if (nn) { links.push({ o: nn.o, s: nn.s, mod }); focus.add(nn.o.id); }
    }
  }

  // 선택한 개념: 같은 의미 → 가까이 (원으로 묶기) / 가장 먼 개념 → 멀리 (화살표)
  const lesson = sel?.concept ? lessonFor(sel.concept) : null;
  if (lesson && mapMode === "concept") {
    const A = conceptCluster(sel.concept), B = conceptCluster(lesson.far.key);
    if (A) {
      ctx.beginPath(); ctx.arc(A.cx, A.cy, A.r + 18, 0, Math.PI * 2);
      ctx.strokeStyle = "#16a34a"; ctx.lineWidth = 2.5; ctx.stroke();
      ctx.font = "bold 12px 'Noto Sans KR', sans-serif"; ctx.textAlign = "center"; ctx.lineWidth = 4;
      const ty = A.cy + A.r + 34;
      ctx.strokeStyle = card; ctx.strokeText("같은 의미 → 가까이", A.cx, ty); ctx.fillStyle = "#16a34a"; ctx.fillText("같은 의미 → 가까이", A.cx, ty);
    }
    if (A && B) {
      ctx.setLineDash([8, 6]); ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(A.cx, A.cy); ctx.lineTo(B.cx, B.cy); ctx.stroke(); ctx.setLineDash([]);
      const mx = (A.cx + B.cx) / 2, my = (A.cy + B.cy) / 2 - 6;
      ctx.font = "bold 12px 'Noto Sans KR', sans-serif"; ctx.textAlign = "center"; ctx.lineWidth = 4;
      const t = `다른 의미(${conceptByKey[lesson.far.key].ko}) → 멀리`;
      ctx.strokeStyle = card; ctx.strokeText(t, mx, my); ctx.fillStyle = "#dc2626"; ctx.fillText(t, mx, my);
    }
  }

  proj = vis.map((it) => ({ it, p: project(view.pos.get(it.id) || [0, 0]) }));
  // 선택한 점 → 다른 모달리티에서 가장 가까운 점
  if (sel && !(lesson && mapMode === "concept")) {
    const ps = project(view.pos.get(sel.id));
    for (const l of links) {
      const q = project(view.pos.get(l.o.id));
      ctx.setLineDash([5, 4]); ctx.lineWidth = 2; ctx.strokeStyle = MOD[l.mod].color;
      ctx.beginPath(); ctx.moveTo(ps[0], ps[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); ctx.setLineDash([]);
    }
  }
  // 점들: 같은 개념의 점이 겹치지 않도록 모양별로 살짝 비켜 그린다
  const OFF = { img: [-9, 0], aud: [9, 0], txt: [0, -10] };
  const tight = mapMode === "concept";
  for (const h of proj) {
    const { it } = h;
    if (tight) h.p = [h.p[0] + OFF[it.mod][0], h.p[1] + OFF[it.mod][1]];
    const on = focus.has(it.id);
    ctx.globalAlpha = sel && !on ? 0.4 : 1;
    shape(it.mod, h.p[0], h.p[1], on ? 8 : 6.5);
    ctx.fillStyle = colorOf(it); ctx.fill();
    ctx.lineWidth = it.id === selectedId ? 2.5 : 1.2; ctx.strokeStyle = it.id === selectedId ? ink : card; ctx.stroke();
  }
  ctx.globalAlpha = 1;
  // 개념 이름: 개념 지도에서는 개념마다 한 번 (세 점 아래), PCA에서는 점마다
  ctx.font = "12px 'Noto Sans KR', sans-serif"; ctx.lineWidth = 3; ctx.textAlign = "center";
  if (tight) {
    for (const c of visibleConcepts()) {
      const C = conceptCluster(c.key); if (!C) continue;
      const on = sel?.concept === c.key;
      ctx.font = (on ? "bold 13px" : "12px") + " 'Noto Sans KR', sans-serif";
      ctx.globalAlpha = sel && !on ? 0.55 : 1;
      ctx.strokeStyle = card; ctx.strokeText(c.ko, C.cx, C.cy + 22); ctx.fillStyle = ink; ctx.fillText(c.ko, C.cx, C.cy + 22);
    }
    ctx.globalAlpha = 1;
  }
  for (const { it, p } of proj) {
    if (tight && !it.user) continue;
    const t = shortLabel(it);
    ctx.strokeStyle = card; ctx.strokeText(t, p[0], p[1] + 20); ctx.fillStyle = ink; ctx.fillText(t, p[0], p[1] + 20);
  }
}

const shortLabel = (it) => {
  const icon = { img: "🖼", aud: "🔊", txt: "📝" }[it.mod];
  if (it.user) return icon + " " + (it.text ? (it.text.length > 10 ? it.text.slice(0, 10) + "…" : it.text) : it.label);
  return icon + " " + conceptByKey[it.concept].ko;
};

// ── 학습 포인트: 선택한 개념의 세 모달리티 유사도 vs 가장 먼 개념과의 유사도 (모델이 계산한 값)
function lessonFor(key) {
  const mine = items.filter((o) => o.concept === key && !o.user);
  if (mine.length < 2) return null;
  const within = [];
  const csim = (a, b) => dot(a.c, b.c); // 간극 보정 코사인: 관련 정도의 '중간값'까지 살아 있다
  for (let i = 0; i < mine.length; i++) for (let j = i + 1; j < mine.length; j++) within.push(csim(mine[i], mine[j]));
  const others = concepts.filter((c) => c.key !== key).map((c) => {
    const os = items.filter((o) => o.concept === c.key && !o.user);
    const s = []; for (const a of mine) for (const b of os) if (a.mod !== b.mod) s.push(csim(a, b));
    return { key: c.key, s: avg(s), group: c.group };
  }).sort((a, b) => a.s - b.s);
  const near = others.filter((o) => o.group === conceptByKey[key].group).sort((a, b) => b.s - a.s)[0];
  return { within: avg(within), far: others[0], near };
}
function renderLesson() {
  const box = $("#lesson"); if (!box) return;
  const sel = items.find((x) => x.id === selectedId);
  const key = sel?.concept;
  box.innerHTML = "";
  box.append(el("div", { class: "lesson-title" }, "💡 학습 포인트: 의미적으로 관련된 정보는 가까운 위치에 표현될 수 있어요"));
  if (!key) { box.append(el("div", { class: "muted" }, "지도에서 점을 하나 눌러 보세요. 같은 개념의 사진·소리·글이 얼마나 가까운지 숫자로 보여 드려요.")); return; }
  const L = lessonFor(key); if (!L) return;
  const c = conceptByKey[key], far = conceptByKey[L.far.key], near = L.near && conceptByKey[L.near.key];
  const top = Math.max(L.within, 0.01);
  const bar = (label, v, color) => el("div", { class: "lbar" }, el("span", {}, label),
    el("div", { class: "minibar" }, el("i", { style: `width:${Math.max(2, Math.min(100, (100 * v) / top))}%; background:${color}` })), el("b", {}, fmt(v)));
  box.append(
    el("div", { class: "lesson-grid" },
      bar(`「${c.ko}」 사진·소리·글끼리`, L.within, "#16a34a"),
      near ? bar(`「${c.ko}」 ↔ 같은 묶음 「${near.ko}」`, L.near.s, "#d97706") : null,
      bar(`「${c.ko}」 ↔ 다른 묶음 「${far.ko}」`, L.far.s, "#dc2626")),
    el("div", { class: "muted" }, `숫자는 모델이 계산한 코사인 유사도(모달리티 간극 보정, 서로 다른 모달리티끼리의 평균)입니다. 클수록 공간에서 가깝습니다. 같은 개념은 모달리티가 달라도 가장 가깝고, 같은 묶음의 개념은 그다음, 관련 없는 개념은 가장 멉니다.`));
}

// 선택 · 마우스 올리기
cv.addEventListener("click", (e) => { const h = hitTest(e); if (h) select(h.it.id); });
cv.addEventListener("pointermove", (e) => hover(e));
cv.addEventListener("pointerleave", () => { $("#tip").hidden = true; });
document.querySelectorAll("#mapMode button").forEach((b) => b.addEventListener("click", () => {
  mapMode = b.dataset.map;
  document.querySelectorAll("#mapMode button").forEach((x) => x.classList.toggle("on", x === b));
  $("#mapHelp").textContent = MAP_HELP[mapMode];
  view.fit = true; renderAll();
}));
const MAP_HELP = {
  concept: "개념 지도: 각 점을 '개념 설명 문장'들과 얼마나 가까운지에 따라 놓았습니다. 같은 개념의 사진·소리·글은 한자리에, 관련된 개념은 가까이 모입니다.",
  pca: "PCA: 768차원 벡터를 가장 많이 퍼진 두 방향으로 그대로 잘라 본 그림입니다. 2차원으로 줄이면서 정보가 많이 사라져 군집이 흐릿하게 보입니다.",
};
function hitTest(e) {
  const r = cv.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  let best = null, bd = 14 * 14;
  for (const h of proj) { const d = (h.p[0] - x) ** 2 + (h.p[1] - y) ** 2; if (d <= bd) { bd = d; best = h; } }
  return best;
}
function hover(e) {
  const h = hitTest(e), tip = $("#tip");
  cv.style.cursor = h ? "pointer" : "default";
  if (!h) { tip.hidden = true; return; }
  tip.innerHTML = "";
  tip.append(`${MOD[h.it.mod].icon} ${h.it.label}`);
  if (h.it.thumb) tip.append(el("img", { src: h.it.thumb, alt: "" }));
  tip.style.left = Math.min(h.p[0] + 12, view.W - 150) + "px"; tip.style.top = h.p[1] + 12 + "px";
  tip.hidden = false;
}
let drawPending = false;
function requestDraw() { if (!drawPending) { drawPending = true; requestAnimationFrame(() => { drawPending = false; draw(); }); } }
window.addEventListener("resize", () => { resizeCanvas(); requestDraw(); });

function select(id) { selectedId = id; renderResult(); renderLesson(); requestDraw(); }

// ─────────────────────────────────────────────
// 7. 결과 생성 (No-LLM: 검색 + 템플릿)
// ─────────────────────────────────────────────
function renderResult() {
  const box = $("#resultBox"); box.innerHTML = "";
  const it = items.find((x) => x.id === selectedId);
  if (!it) { box.textContent = "공간 속 점을 하나 눌러 보세요."; return; }

  const ranked = anchors.map((a) => ({ a, s: dot(it.c, a.c) })).sort((x, y) => y.s - x.s);
  const top = ranked[0], margin = top.s - ranked[1].s;
  const sure = margin > 0.03 ? "" : " (다른 후보와 점수 차이가 작아 확신이 낮아요)";
  const pool = items.filter((o) => o.id !== it.id && !o.user); // 프리셋 샘플 전체에서 검색

  const head = el("div", { class: "nn" });
  if (it.thumb) head.append(el("img", { src: it.thumb, alt: "" }));
  head.append(el("div", {}, el("b", {}, `${MOD[it.mod].icon} 선택한 입력: `), it.label));
  if (it.audioUrl) { const b = el("button", { class: "chip" }, "▶ 듣기"); b.onclick = () => new Audio(it.audioUrl).play(); head.append(b); }
  box.append(head);
  const c = it.concept && conceptByKey[it.concept];
  if (c?.proxy && it.mod === "img") box.append(el("div", { class: "proxy" }, `소리를 사진으로 직접 찍을 수 없어 ‘${c.proxy}’ 사진으로 대신했어요`));
  if (c && it.mod === "img") box.append(el("div", { class: "credit" }, "사진: ", el("a", { href: c.image.url, target: "_blank", rel: "noopener" }, c.image.author || "Open Images"), " · CC BY 2.0"));
  if (c && it.mod === "aud") {
    const au = c.audio;
    box.append(el("div", { class: "credit" }, "소리: ", au.source === "FSD50K"
      ? el("a", { href: `https://freesound.org/s/${au.freesound}/`, target: "_blank", rel: "noopener" }, `${au.uploader} (FSD50K)`)
      : "ESC-50", au.source === "FSD50K" ? (au.license.includes("zero") ? " · CC0" : " · CC BY") : " · CC BY-NC 3.0"));
  }

  const near = {};
  for (const mod of ["img", "aud", "txt"]) if (mod !== it.mod) { const n = nearestIn(it, mod, pool); if (n) near[mod] = n; }
  const parts = [];
  if (near.img) parts.push(`사진 중에서는 「${near.img.o.label}」`);
  if (near.aud) parts.push(`소리 중에서는 「${near.aud.o.label}」`);
  if (near.txt) parts.push(`글 중에서는 ${near.txt.o.label}`);
  box.append(el("div", { class: "gen" },
    `이 ${MOD[it.mod].name}는 공통 임베딩 공간에서 「${top.a.ko}」에 가장 가깝습니다${sure}. ${top.a.desc}`,
    parts.length ? ` 샘플 ${items.filter((o) => !o.user).length}개 가운데 ${parts.join(", ")}과(와) 가장 가깝습니다.` : ""));

  const grid = el("div", { class: "result-grid" });
  const anch = el("div", { class: "anch" }, el("div", { class: "muted" }, `설명 문장 ${anchors.length}개 중 가까운 순 (간극 보정)`));
  const mx = Math.max(ranked[0].s, 0.01);
  for (const r of ranked.slice(0, 5)) anch.append(el("div", { class: "r" }, r.a.ko,
    el("div", { class: "minibar" }, el("i", { style: `width:${Math.max(0, (100 * r.s) / mx)}%` })), fmt(r.s)));
  grid.append(anch);
  const nnBox = el("div", {}, el("div", { class: "muted" }, `다른 모달리티에서 가장 가까운 것 (${modeName()})`));
  for (const [mod, r] of Object.entries(near)) {
    const row = el("div", { class: "nn" });
    if (r.o.thumb) row.append(el("img", { src: r.o.thumb, alt: "" }));
    const ok = it.concept && r.o.concept === it.concept ? " ✅" : "";
    row.append(el("span", {}, `${MOD[mod].icon} ${r.o.label} · `, el("b", {}, fmt(r.s)), ok));
    if (r.o.audioUrl) { const b = el("button", { class: "chip" }, "▶"); b.onclick = () => new Audio(r.o.audioUrl).play(); row.append(b); }
    nnBox.append(row);
  }
  grid.append(nnBox);
  box.append(grid);

  // 프리셋 검증: 이 기기에서 같은 샘플을 직접 계산해 미리 계산된 값과 비교
  if (!it.user) {
    const btn = el("button", { class: "btn ghost small-btn" }, "🔬 이 기기에서 직접 계산해 프리셋과 비교");
    const out = el("span", { class: "muted" }, ready ? "" : " (모델을 불러오면 사용할 수 있어요)");
    btn.disabled = !ready || (it.mod === "aud" && !audioReady);
    btn.onclick = async () => {
      btn.disabled = true; out.textContent = " 계산 중…";
      try {
        const v = await embedRaw(it.mod === "img" ? "image" : it.mod === "aud" ? "audio" : "text", await samplePayload(it));
        out.textContent = ` 미리 계산된 벡터와의 코사인 유사도 ${dot(normalize(v), normalize(it.raw)).toFixed(4)} (1에 가까울수록 같음)`;
      } catch (e) { out.textContent = " 실패: " + e.message; }
      btn.disabled = false;
    };
    box.append(el("div", { class: "check-live" }, btn, out));
  }
  box.append(el("p", { class: "muted" }, "※ 이 문장은 생성형 AI(LLM)가 쓴 것이 아닙니다. 미리 준비한 설명 문장 중 공통 공간에서 가장 가까운 것을 골라 틀에 끼운 결과입니다."));
}
const modeName = () => ({ center: "간극 보정", raw: "원본 코사인", anchor: "텍스트 앵커 경유" }[simMode]);
async function samplePayload(it) {
  const c = conceptByKey[it.concept];
  if (it.mod === "img") return (await fetch(c.image.src)).blob();
  if (it.mod === "aud") return decodeAudio16k(await (await fetch(c.audio.src)).blob());
  return TEXT_PREFIX + c.text;
}

// ─────────────────────────────────────────────
// 8. 유사도 행렬 (개념 × 개념, 모달리티 쌍 선택)
// ─────────────────────────────────────────────
function renderMatrix() {
  const T = $("#matrix"); T.innerHTML = "";
  const [ma, mb] = pair.split("-");
  const cs = visibleConcepts();
  const byKey = Object.fromEntries(items.filter((x) => !x.user).map((x) => [x.key, x]));
  const A = cs.map((c) => byKey[`${ma}:${c.key}`]), B = cs.map((c) => byKey[`${mb}:${c.key}`]);
  const M = A.map((a) => B.map((b) => sim(a, b)));
  const flat = M.flat(); const lo = Math.min(...flat), hi = Math.max(...flat);
  const dense = cs.length > 20;
  T.className = "matrix" + (dense ? " dense" : "");
  const MC = $("#matrixCanvas");
  if (cs.length > 40) {
    // 개념이 많으면 표 대신 캔버스로 그린다 (저사양 기기에서 수천 개의 칸을 만들지 않도록)
    T.hidden = true; MC.hidden = false;
    const cell = Math.max(3, Math.min(8, Math.floor((MC.parentElement.clientWidth - 10) / cs.length)));
    const W = cell * cs.length, dpr = Math.min(window.devicePixelRatio || 1, 2);
    MC.width = W * dpr; MC.height = W * dpr; MC.style.width = W + "px"; MC.style.height = W + "px";
    const g = MC.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const heat = cssVar("--heat"), ink = cssVar("--ink");
    M.forEach((row, i) => row.forEach((v, j) => {
      g.fillStyle = `rgba(${heat}, ${(0.05 + 0.92 * (v - lo) / (hi - lo || 1)).toFixed(3)})`; g.fillRect(j * cell, i * cell, cell, cell);
    }));
    // 묶음 경계선
    g.strokeStyle = ink; g.globalAlpha = 0.35; g.lineWidth = 1;
    cs.forEach((c, i) => { if (i && c.group !== cs[i - 1].group) { g.beginPath(); g.moveTo(0, i * cell); g.lineTo(W, i * cell); g.moveTo(i * cell, 0); g.lineTo(i * cell, W); g.stroke(); } });
    g.globalAlpha = 1;
    MC.onmousemove = (e) => {
      const r = MC.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / cell), j = Math.floor((e.clientX - r.left) / cell);
      if (M[i] && M[i][j] != null) MC.title = `${MOD[ma].name} ${cs[i].ko} ↔ ${MOD[mb].name} ${cs[j].ko}: ${M[i][j].toFixed(3)}`;
    };
    MC.onclick = (e) => { const r = MC.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / cell); if (A[i]) select(A[i].id); };
  } else { T.hidden = false; MC.hidden = true; }
  if (cs.length > 40) { scoreLine(M, cs, ma, mb); return; }
  const head = el("tr", {}, el("th", { class: "small muted" }, `${MOD[ma].icon}↓ ${MOD[mb].icon}→`));
  for (const c of cs) head.append(el("th", { class: "colh m-" + mb }, c.ko));
  T.append(head);
  A.forEach((a, i) => {
    const tr = el("tr", {}, el("th", { class: "rowh m-" + ma }, cs[i].ko));
    B.forEach((b, j) => {
      const v = M[i][j], t = (v - lo) / (hi - lo || 1);
      const td = el("td", {
        title: `${MOD[ma].name} ${cs[i].ko} ↔ ${MOD[mb].name} ${cs[j].ko}: ${v.toFixed(3)}`,
        style: `background: rgba(var(--heat), ${(0.05 + 0.92 * t).toFixed(3)}); color: ${t > 0.55 ? "#fff" : "inherit"}`,
      }, dense ? "" : fmt(v));
      if (i === j) td.classList.add("pair");
      td.addEventListener("click", () => select(a.id));
      tr.append(td);
    });
    T.append(tr);
  });
  scoreLine(M, cs, ma, mb);
}
function scoreLine(M, cs, ma, mb) {
  // 점수: 행→열, 열→행 1순위 적중
  let hitR = 0, hitC = 0, top5 = 0;
  const rank = (arr, i) => arr.filter((v) => v > arr[i]).length; // 0 = 1순위
  M.forEach((row, i) => { const r = rank(row, i); if (r === 0) hitR++; if (r < 5) top5++; });
  cs.forEach((_, j) => { const col = M.map((r) => r[j]); if (rank(col, j) === 0) hitC++; });
  const diag = M.map((r, i) => r[i]), off = [];
  M.forEach((r, i) => r.forEach((v, j) => { if (i !== j) off.push(v); }));
  const n = cs.length;
  const sl = $("#scoreLine"); sl.innerHTML = "";
  sl.append(`${MOD[ma].name}→${MOD[mb].name} 1순위 적중 `, el("b", {}, `${hitR}/${n}`),
    ` · ${MOD[mb].name}→${MOD[ma].name} `, el("b", {}, `${hitC}/${n}`),
    ` (무작위로 고르면 약 ${Math.round(100 / n)}%)`,
    n > 5 ? ` · 5순위 안에 들어온 비율 ` : "", n > 5 ? el("b", {}, `${top5}/${n}`) : "", ` · 같은 개념 평균 `, el("b", {}, fmt(avg(diag))),
    " vs 다른 개념 평균 ", el("b", { style: "color:var(--muted)" }, fmt(avg(off))), ` · 보기: ${modeName()}`);
}

// ─────────────────────────────────────────────
// 9. 단일 모달 패널 (사진끼리만 비교, 프리셋 사용)
// ─────────────────────────────────────────────
function buildSingle() {
  const box = $("#singlePick"); box.innerHTML = "";
  for (const c of visibleConcepts()) {
    const im = el("img", { src: c.image.src, alt: c.ko, title: c.ko + (c.proxy ? ` (${c.proxy})` : ""), loading: "lazy" });
    im.addEventListener("click", () => runSingle(c, im));
    box.append(im);
  }
}
function runSingle(c, im) {
  document.querySelectorAll("#singlePick img").forEach((x) => x.classList.toggle("sel", x === im));
  const me = items.find((x) => x.key === "img:" + c.key);
  drawStrip("#singleVec", me.raw);
  const ranks = items.filter((x) => x.mod === "img" && !x.user && x.id !== me.id)
    .map((x) => ({ x, s: dot(me.c, x.c) })).sort((a, b) => b.s - a.s).slice(0, 4);
  const box = $("#singleRank"); box.innerHTML = "";
  const mx = Math.max(ranks[0].s, 0.01);
  for (const r of ranks) box.append(el("div", { class: "r" }, el("img", { src: r.x.thumb, alt: "" }),
    el("div", { class: "minibar" }, el("i", { style: `width:${Math.max(0, (100 * r.s) / mx)}%` })), fmt(r.s)));
  $("#singleResult").innerHTML = "";
  $("#singleResult").append(
    el("div", {}, "이 사진과 가장 닮은 다른 사진은 ", el("b", {}, conceptByKey[ranks[0].x.concept].ko + " 사진"), "입니다."),
    el("div", { class: "muted" }, "하지만 ‘이게 무슨 소리와 어울리지?’, ‘어떤 글과 같은 뜻이지?’에는 답할 수 없어요. 사진 말고 다른 형태의 정보는 받아들이지 못하기 때문입니다."));
}

// ─────────────────────────────────────────────
// 10. 벡터 띠
// ─────────────────────────────────────────────
function drawStrip(sel, vec) {
  const c = $(sel), g = c.getContext("2d");
  const n = 128, w = c.width / n;
  let mx = 0; for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(vec[i]));
  g.clearRect(0, 0, c.width, c.height);
  for (let i = 0; i < n; i++) {
    const t = vec[i] / (mx || 1);
    g.fillStyle = t >= 0 ? `rgba(31,95,191,${Math.abs(t)})` : `rgba(224,122,18,${Math.abs(t)})`;
    g.fillRect(i * w, 0, Math.ceil(w), c.height);
  }
  c.title = "768차원 벡터 중 앞 128개 값 (파랑=양수, 주황=음수)";
}

// ─────────────────────────────────────────────
// 11. 모델(워커) — 직접 입력용
// ─────────────────────────────────────────────
const qs = new URLSearchParams(location.search);
const workerQS = new URLSearchParams({ v: VERSION });
for (const k of ["tjs", "host", "ort"]) if (qs.get(k)) workerQS.set(k, qs.get(k));
let forceWasm = qs.get("device") === "wasm";
let ready = false, audioReady = false, reqId = 0;
const pending = new Map();
const progressFiles = new Map();
let worker = makeWorker();
function makeWorker() {
  const w = new Worker("js/worker.js?" + workerQS.toString(), { type: "module" });
  w.onmessage = onWorkerMessage;
  return w;
}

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
    p?.resolve(m.vec);
  } else if (m.type === "error") {
    if (m.id != null && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); updateQueue(); p.reject(new Error(m.msg)); }
    else { setStatus("오류: " + m.msg, "err"); $("#btnLoad").disabled = false; }
  } else if (m.type === "log") console.log(m.msg);
  else if (m.type === "fallback") {
    console.warn("WebGPU 실패, WASM으로 전환:", m.msg);
    worker.terminate(); worker = makeWorker(); forceWasm = true;
    setStatus("이 기기의 GPU에서 실행할 수 없어 CPU(WASM) 모드로 다시 준비합니다…");
    startLoad();
  }
}
function embedRaw(kind, payload) {
  const id = ++reqId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject }); updateQueue();
    worker.postMessage({ type: "embed", id, kind, payload });
  });
}
function updateQueue() { $("#queueInfo").textContent = pending.size ? `⏳ 계산 중 ${pending.size}개…` : ""; }
function setStatus(msg, cls = "") { const s = $("#statusLine"); s.textContent = msg; s.className = "status small " + cls; }

function updateSize() { $("#dlSize").textContent = `(약 ${175 + 109 + ($("#optAudio").checked ? 189 : 0)}MB)`; }
$("#optAudio").addEventListener("change", updateSize);
$("#btnLoad").addEventListener("click", () => startLoad());
function startLoad() {
  const withAudio = $("#optAudio").checked || audioReady;
  $("#btnLoad").disabled = true; $("#progressWrap").hidden = false; progressFiles.clear();
  setStatus("모델을 내려받고 이 기기에서 초기화하는 중입니다… (처음에는 몇 분 걸릴 수 있어요)");
  worker.postMessage({ type: "load", withAudio, devicePref: $("#optWasm").checked || forceWasm ? "wasm" : "auto", imageBudget: preset?.imageBudget || 70 });
}
function onLoaded(m) {
  ready = true; audioReady = m.audio;
  $("#progressFill").style.width = "100%"; $("#progressText").textContent = "완료";
  const dev = m.device === "webgpu" ? "WebGPU(그래픽 가속)" : "WASM(CPU)";
  setStatus(`✅ 준비 완료 · 실행 장치: ${dev} · 정밀도: 4비트(q4) · 소리 인코더: ${m.audio ? "켜짐" : "꺼짐"}`, "ok");
  if (!m.audio) { $("#btnLoad").disabled = false; $("#btnLoad").textContent = "소리 인코더 추가로 불러오기 (+189MB)"; $("#optAudio").checked = true; }
  else $("#btnLoad").textContent = "모델 준비 완료";
  $("#inputHint").firstChild.textContent = "내 입력은 회색 점으로 공간에 추가됩니다. ";
  setInputsEnabled(); renderResult();
}
function setInputsEnabled() {
  $("#btnRec").disabled = !audioReady;
  $("#formTxt button").disabled = !ready;
  document.querySelectorAll(".needs-model-label").forEach((l) => {
    const isAud = !!l.querySelector("#fileAud");
    l.classList.toggle("disabled", !ready || (isAud && !audioReady));
  });
}
setInputsEnabled();

async function decodeAudio16k(blob) {
  const ab = await blob.arrayBuffer();
  const AC = window.AudioContext || window.webkitAudioContext;
  let buf;
  try { const c = new AC({ sampleRate: 16000 }); buf = await c.decodeAudioData(ab.slice(0)); c.close(); }
  catch (_) {
    const c = new AC(); const b0 = await c.decodeAudioData(ab.slice(0)); c.close();
    const off = new OfflineAudioContext(1, Math.ceil(b0.duration * 16000), 16000);
    const src = off.createBufferSource(); src.buffer = b0; src.connect(off.destination); src.start();
    buf = await off.startRendering();
  }
  const n = Math.min(buf.length, 16000 * 10); // 최대 10초 (저사양 기기 보호)
  const out = new Float32Array(n);
  for (let ch = 0; ch < buf.numberOfChannels; ch++) { const d = buf.getChannelData(ch); for (let i = 0; i < n; i++) out[i] += d[i] / buf.numberOfChannels; }
  return out;
}

const userCount = { img: 0, aud: 0, txt: 0 };
async function addUser(mod, label, payloadFn, extra = {}) {
  if (!ready) return;
  try {
    const raw = await embedRaw(mod === "img" ? "image" : mod === "aud" ? "audio" : "text", await payloadFn());
    const it = addPoint({ key: `user:${mod}:${Date.now()}`, mod, concept: null, group: "user", label, raw, user: true, ...extra });
    drawStrip({ img: "#vecImg", aud: "#vecAud", txt: "#vecTxt" }[mod], raw);
    modOn[mod] = true; document.querySelector(`.modtoggles input[data-mod=${mod}]`).checked = true;
    selectedId = it.id; view.fit = true; renderAll();
  } catch (e) { setStatus("계산 실패: " + e.message, "err"); }
}
$("#fileImg").addEventListener("change", (e) => {
  const f = e.target.files[0]; if (!f) return;
  addUser("img", `내 사진 ${++userCount.img}`, async () => f, { thumb: URL.createObjectURL(f) }); e.target.value = "";
});
$("#fileAud").addEventListener("change", (e) => {
  const f = e.target.files[0]; if (!f) return;
  addUser("aud", `내 소리 ${++userCount.aud}`, () => decodeAudio16k(f), { audioUrl: URL.createObjectURL(f) }); e.target.value = "";
});
$("#btnRec").addEventListener("click", async () => {
  const btn = $("#btnRec");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const rec = new MediaRecorder(stream); const chunks = [];
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = () => {
      stream.getTracks().forEach((t) => t.stop()); btn.textContent = "🎙️ 5초 녹음"; btn.disabled = false;
      const blob = new Blob(chunks, { type: rec.mimeType });
      addUser("aud", `내 녹음 ${++userCount.aud}`, () => decodeAudio16k(blob), { audioUrl: URL.createObjectURL(blob) });
    };
    rec.start(); btn.disabled = true;
    let left = 5; btn.textContent = `🔴 녹음 중 ${left}`;
    const t = setInterval(() => { left--; btn.textContent = `🔴 녹음 중 ${left}`; if (left <= 0) { clearInterval(t); rec.stop(); } }, 1000);
  } catch (e) { setStatus("마이크를 사용할 수 없습니다: " + e.message, "err"); }
});
$("#formTxt").addEventListener("submit", (e) => {
  e.preventDefault();
  const t = $("#inTxt").value.trim(); if (!t || !ready) return;
  addUser("txt", `“${t}”`, async () => TEXT_PREFIX + t, { text: t }); $("#inTxt").value = "";
});

// ─────────────────────────────────────────────
// 12. 전체 다시 그리기
// ─────────────────────────────────────────────
function renderAll() {
  items.forEach((it) => delete it._p);
  if (view.fit) { layout(); view.fit = false; }
  const vis = visibleItems();
  $("#cntImg").textContent = `(${vis.filter((x) => x.mod === "img").length}개 표시)`;
  $("#cntAud").textContent = `(${vis.filter((x) => x.mod === "aud").length}개 표시)`;
  $("#cntTxt").textContent = `(${vis.filter((x) => x.mod === "txt").length}개 표시)`;
  requestDraw(); renderResult(); renderLesson(); renderMatrix();
}

resizeCanvas();
init().catch((e) => setStatus("프리셋을 불러오지 못했습니다: " + e.message, "err"));
