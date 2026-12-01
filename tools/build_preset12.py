"""12개 개념 2D 프리셋 생성 — "의미적으로 관련된 정보는 가까이" 개념도용 (4개 묶음 × 3개) — 개념도(같은 개념은 모이고, 관련 개념은 가까이)에 맞춘 샘플 재선정 + 개념 지도 배치.

입력 (WORK 폴더, tools/compute_embeddings.mjs 계열 스크립트로 생성):
  emb20.json     후보 임베딩: text[key] = 문장 4개, img[OpenImagesID], aud[ESC-50 파일명]
  embanc.json    개념 설명(앵커) 임베딩: [key].grp = "묶음 — 개념: 설명"
  cand20.json    개념별 Open Images 후보(최대 30장)와 출처,  texts20.json  개념별 문장 후보 4개
  anchors20.json 앵커 문장 원문,  c50.json  개념 정의,  small/*.jpg 후보 사진,  vmeta/tmeta.csv 회전 정보
  ESC/mp3/*.mp3, ESC/list20.txt   ESC-50 후보 소리 (fold 2 제외, 개념당 32개)

선정 기준 (모두 간극 보정 후 코사인):
  1) 문장: 자기 개념 설명과의 유사도 − 다른 설명 중 최댓값(마진)이 가장 큰 것
  2) 사진: 마진 + 고른 문장과의 유사도
  3) 소리: 마진 + 고른 문장·사진과의 유사도
→ "모델이 그 개념으로 분명히 알아보고, 세 모달리티가 서로 가까운" 대표 예시를 고른다(큐레이션).

개념 지도: 앵커 20개의 서로 간 유사도로 t-SNE(3D) 배치 → 각 점은 앵커와의 유사도 분포(softmax, τ)로 가중 평균한 위치.

사용법: python3 build_preset12.py WORK ESC FSD REPO
"""
import base64, csv, json, os, shutil, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsne import tsne, mds

WORK, ESC, FSD, REPO = sys.argv[1:5]
TAU_MAP = 0.03
E = json.load(open(f"{WORK}/emb12.json"))
cand = json.load(open(f"{WORK}/cand100.json"))
CM = json.load(open(f"{WORK}/c12.json"))
fsd_cand = json.load(open(f"{FSD}/fsd_cand.json"))
means = {k: np.array(v) for k, v in json.load(open(f"{REPO}/data/means.json")).items() if k in ("img", "aud", "txt")}
CC = CM["concepts"]
K = [c["key"] for c in CC]
G = CM["groups"]
byk = {c["key"]: c for c in CC}

def cen(v, m):
    x = np.array(v, dtype=float) - means[m]
    return x / np.linalg.norm(x)

N = np.stack([cen(E["anchor"][k], "txt") for k in K])  # 앵커(묶음 이름이 들어간 설명)

def margin(v, i):
    s = N @ v
    return s[i] - np.max(np.delete(s, i))

esc_cat = {r["filename"].replace(".wav", ""): r["category"] for r in csv.DictReader(open(f"{WORK}/../dl/esc50.csv"))}
esc_list = [l.strip().replace(".wav", "") for l in open(f"{ESC}/list100.txt")]
fsd_info = {k: {x["fname"]: x for x in v} for k, v in fsd_cand.items()}
def aud_cands(k):
    if byk[k]["src"] == "esc": return [a for a in esc_list if esc_cat[a] == k]
    return ["fsd_" + x["fname"] for x in fsd_cand[k]]
def aud_mp3(a): return f"{FSD}/mp3/{a[4:]}.mp3" if a.startswith("fsd_") else f"{ESC}/mp3/{a}.mp3"

chosen = {}
for i, k in enumerate(K):
    tv = [cen(v, "txt") for v in E["text"][k]]
    ti = max(range(len(tv)), key=lambda j: margin(tv[j], i))
    t = tv[ti]
    imgs = [(c, cen(E["img"][c["id"]], "img")) for c in cand[k]]
    ci, iv = max(imgs, key=lambda x: margin(x[1], i) + x[1] @ t)
    auds = [(a, cen(E["aud"][a], "aud")) for a in aud_cands(k)]
    ca, av = max(auds, key=lambda x: margin(x[1], i) + x[1] @ t + x[1] @ iv)
    chosen[k] = dict(text=byk[k]["texts"][ti], tvec=E["text"][k][ti], img=ci, ivec=E["img"][ci["id"]], aud=ca, avec=E["aud"][ca],
                     n_img=len(imgs), n_aud=len(auds))

# 개념 지도: 앵커 배치 (결정적: MDS 초기값 + 고정 시드)
SN = N @ N.T
pos = tsne(1 - SN, perp=3, dim=2, init=mds(SN, k=2), iters=1000)
pos = pos / np.abs(pos).max()

# 회전 정보
rot = {}
for f in (f"{WORK}/vmeta.csv", f"{WORK}/tmeta.csv"):
    for r in csv.DictReader(open(f)):
        try:
            if r.get("Rotation"): rot[r["ImageID"]] = int(float(r["Rotation"]))
        except ValueError:
            pass

for d in ("assets/img", "assets/audio"):
    shutil.rmtree(f"{REPO}/{d}", ignore_errors=True)
    os.makedirs(f"{REPO}/{d}")
for k, ch in chosen.items():
    im = Image.open(f"{WORK}/small/{ch['img']['id']}.jpg")
    r = rot.get(ch["img"]["id"], 0)
    if r: im = im.rotate(-r, expand=True)
    im.save(f"{REPO}/assets/img/{k}.jpg", quality=80)
    shutil.copy(aud_mp3(ch["aud"]), f"{REPO}/assets/audio/{k}.mp3")

keys, vecs = [], []
for k in K:
    ch = chosen[k]
    for kk, v in ((f"img:{k}", ch["ivec"]), (f"aud:{k}", ch["avec"]), (f"txt:{k}", ch["tvec"]), (f"anc:{k}", E["anchor"][k])):
        keys.append(kk); vecs.append(np.array(v, dtype=np.float32))
scale = [float(np.abs(v).max() / 127) for v in vecs]
q = np.concatenate([np.round(v / s).astype(np.int8) for v, s in zip(vecs, scale)])

concepts = []
for i, k in enumerate(K):
    c0 = byk[k]; ch = chosen[k]; ci = ch["img"]
    if ch["aud"].startswith("fsd_"):
        fi = fsd_info[k][ch["aud"][4:]]
        audio = dict(src=f"assets/audio/{k}.mp3", source="FSD50K", freesound=fi["fname"], uploader=fi["uploader"], license=fi["license"], title=fi["title"])
    else:
        audio = dict(src=f"assets/audio/{k}.mp3", source="ESC-50", esc=ch["aud"] + ".wav", license="CC BY-NC 3.0")
    concepts.append(dict(key=k, ko=c0["ko"], group=c0["group"], text=ch["text"], desc=c0["desc"], anchorText=c0["anchor"], proxy=c0.get("proxy"),
        pos=[round(float(x), 4) for x in pos[i]],
        image=dict(src=f"assets/img/{k}.jpg", url=ci["url"], author=ci["author"], title=ci["title"], license="CC BY 2.0", oi=ci["id"], oiClass=ci["cls"]),
        audio=audio))
preset = dict(model="EmbeddingGemma 2", modelId="onnx-community/embeddinggemma-2-ONNX", dtype="q4", imageBudget=70,
              textPrefix="task: classification | query: ", dim=768, mapDim=2, groups=G, mapTau=TAU_MAP, concepts=concepts,
              vectors=dict(keys=keys, scale=[round(s, 8) for s in scale], data=base64.b64encode(q.tobytes()).decode()))
json.dump(preset, open(f"{REPO}/data/preset.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("preset KB", os.path.getsize(f"{REPO}/data/preset.json") // 1024)

# ── 평가 ──
mods = ["img", "aud", "txt"]
X = {"img": np.stack([cen(chosen[k]["ivec"], "img") for k in K]), "aud": np.stack([cen(chosen[k]["avec"], "aud") for k in K]),
     "txt": np.stack([cen(chosen[k]["tvec"], "txt") for k in K])}
def prof(Z, t):
    s = Z @ N.T / t; e = np.exp(s - s.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def nrm(Z): return Z / np.linalg.norm(Z, axis=1, keepdims=True)
def acc(A, B): return int(((A @ B.T).argmax(1) == np.arange(len(A))).sum())
def top5(A, B):
    M = A @ B.T; return int(sum((M[i] > M[i, i]).sum() < 5 for i in range(len(A))))
n = len(K)
for name, f in (("간극 보정", lambda Z: Z), ("텍스트 앵커", lambda Z: nrm(prof(Z, 0.05)))):
    a = {m: f(X[m]) for m in mods}
    print(f"[{name}] 텍스트→이미지 {acc(a['txt'],a['img'])}/{n} 이미지→텍스트 {acc(a['img'],a['txt'])}/{n} 텍스트→소리 {acc(a['txt'],a['aud'])}/{n} "
          f"소리→텍스트 {acc(a['aud'],a['txt'])}/{n} 이미지→소리 {acc(a['img'],a['aud'])}/{n} 소리→이미지 {acc(a['aud'],a['img'])}/{n} "
          f"| 5순위: 텍스트→이미지 {top5(a['txt'],a['img'])} 텍스트→소리 {top5(a['txt'],a['aud'])} 이미지→소리 {top5(a['img'],a['aud'])}")
for m in mods: print(f"  {m} → 자기 개념 설명 1순위 {int(((X[m] @ N.T).argmax(1) == np.arange(n)).sum())}/{n}")
allc = np.concatenate([X[m] for m in mods]); lab = np.array(list(range(n)) * 3); grp = [byk[k]["group"] for k in K]
P = prof(allc, TAU_MAP) @ pos
cent = np.stack([P[lab == i].mean(0) for i in range(n)])
within = np.mean([np.linalg.norm(P[lab == i] - cent[i], axis=1).mean() for i in range(n)])
Dc = np.linalg.norm(cent[:, None] - cent[None], axis=2); between = Dc[np.triu_indices(n, 1)].mean()
np.fill_diagonal(Dc, 1e9); nn = np.argsort(Dc, 1)[:, :3]
sem = np.mean([[grp[j] == grp[i] for j in nn[i]] for i in range(n)])
DI = np.linalg.norm(P[:, None] - P[None], axis=2); np.fill_diagonal(DI, 1e9)
print(f"[개념 지도 τ={TAU_MAP}] 군집 조밀도(안/밖 거리비) {within/between:.3f} · 이웃 개념이 같은 묶음 {sem:.0%} · 가장 가까운 점이 같은 개념 {np.mean(lab[DI.argmin(1)] == lab):.0%}")

with open(f"{REPO}/CREDITS.md", "w") as fo:
    fo.write("# 출처 및 라이선스\n\n## 모델\n- **EmbeddingGemma 2** — Google DeepMind, Apache 2.0 — https://huggingface.co/google/embeddinggemma-2\n"
             "- ONNX 변환본 — https://huggingface.co/onnx-community/embeddinggemma-2-ONNX\n- **Transformers.js** — Hugging Face, Apache 2.0\n\n"
             "## 샘플 사진 (`assets/img/`) — Open Images V7, 각 사진 **CC BY 2.0** (촬영자 표기)\n"
             "긴 변 384px로 줄였습니다. 소리를 사진으로 직접 찍을 수 없는 개념은 관련 사물(괄호)로 대신했습니다.\n\n"
             "| 개념 | 파일 | 촬영자 | 원본 |\n|---|---|---|---|\n")
    for c in concepts:
        p = f" ({c['proxy']})" if c["proxy"] else ""
        title = (c["image"]["title"] or "Flickr").replace("|", "/")[:60]
        fo.write(f"| {c['ko']}{p} | {c['key']}.jpg | {c['image']['author']} | [{title}]({c['image']['url']}) |\n")
    fo.write("\n## 샘플 소리 (`assets/audio/`)\n16kHz 모노 mp3로 변환, 최대 10초.\n\n"
             "- **ESC-50** — K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, https://github.com/karolpiczak/ESC-50 , **CC BY-NC 3.0** (비영리, 원본은 Freesound.org)\n"
             "- **FSD50K** — E. Fonseca et al., https://zenodo.org/records/4060432 , 클립별로 **CC0 또는 CC BY** 만 사용 (Freesound.org 업로더 표기)\n\n"
             "| 개념 | 파일 | 출처 | 원본 · 라이선스 |\n|---|---|---|---|\n")
    for c in concepts:
        au = c["audio"]
        if au["source"] == "FSD50K":
            lic = "CC0" if "zero" in au["license"] else "CC BY " + au["license"].rstrip("/").split("/")[-1]
            fo.write(f"| {c['ko']} | {c['key']}.mp3 | FSD50K | [freesound {au['freesound']}](https://freesound.org/s/{au['freesound']}/) by {au['uploader']} · {lic} |\n")
        else:
            fo.write(f"| {c['ko']} | {c['key']}.mp3 | ESC-50 | {au['esc']} · CC BY-NC 3.0 |\n")
    fo.write("\n## 모달리티 평균 벡터 (`data/means.json`)\n샘플과 겹치지 않는 참조 자료로 계산: Transformers.js 문서용 공개 이미지 15장, ESC-50 fold 2 소리 48개, 직접 쓴 한국어 문장 48개.\n")
