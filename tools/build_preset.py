"""프리셋(data/preset.json)과 샘플 파일(assets/)을 만드는 스크립트.

입력 (tools/compute_embeddings.mjs 로 만든 후보 임베딩 등):
  WORK/emb_all.json   후보 이미지·소리, 문장, 설명 문장의 임베딩 (EmbeddingGemma 2, q4, 이미지 토큰 70)
  WORK/c50.json       50개 개념 정의 (ESC-50 분류 기준)
  WORK/cand.json      개념별 Open Images 후보 사진 (CC BY 2.0)과 출처
  WORK/small/*.jpg    후보 사진 (긴 변 384px)
  ESC/list.txt, ESC/mp3/*.mp3   ESC-50 후보 소리 (16kHz 모노 mp3)

선정 방법: 개념마다 후보 8개 중 '그 개념의 문장·설명'과 (간극 보정 후) 가장 가까운 사진·소리를 고른다.
즉 샘플은 "모델이 잘 알아보는 대표 예시"로 큐레이션되어 있다. 무작위 후보 기준 점수도 함께 출력한다.

사용법: python3 build_preset.py WORK ESC REPO [KEEP]
  KEEP: 쉼표로 구분한 개념 키 목록 (주면 그 개념만 프리셋에 넣음)
"""
import base64, json, shutil, sys, csv
import numpy as np
from PIL import Image

WORK, ESC, REPO = sys.argv[1:4]
E = json.load(open(f"{WORK}/emb_all.json"))
D = json.load(open(f"{WORK}/c50.json"))
cand = json.load(open(f"{WORK}/cand.json"))
means = {k: np.array(v) for k, v in json.load(open(f"{REPO}/data/means.json")).items() if k in ("img", "aud", "txt")}
C, G, PROXY = D["C"], D["G"], D["PROXY"]
if len(sys.argv) > 4:
    keep = sys.argv[4].split(",")
    C = sorted([c for c in C if c[0] in keep], key=lambda c: [x[0] for x in D["C"]].index(c[0]))

rot = {}
for f in (f"{WORK}/vmeta.csv", f"{WORK}/tmeta.csv"):
    for r in csv.DictReader(open(f)):
        if r.get("Rotation"):
            try: rot[r["ImageID"]] = int(float(r["Rotation"]))
            except ValueError: pass

def cen(v, m):
    x = np.array(v) - means[m]
    return x / np.linalg.norm(x)

esc_list = [l.strip().replace(".wav", "") for l in open(f"{ESC}/list.txt")]
esc_cat = {}
for r in csv.DictReader(open(f"{WORK}/../dl/esc50.csv")):
    esc_cat[r["filename"].replace(".wav", "")] = r["category"]

chosen, used_img = {}, set()
rand_img, rand_aud = {}, {}
for key, g, ko, cls, txt, desc in C:
    t = (cen(E["text"][key], "txt") + cen(E["anchor"][key], "txt")) / 2
    imgs = [c for c in cand[key] if c["id"] not in used_img]
    si = sorted(imgs, key=lambda c: -float(cen(E["img"][c["id"]], "img") @ t))
    auds = [a for a in esc_list if esc_cat[a] == key]
    sa = sorted(auds, key=lambda a: -float(cen(E["aud"][a], "aud") @ t))
    chosen[key] = (si[0], sa[0])
    used_img.add(si[0]["id"])
    rand_img[key], rand_aud[key] = imgs, auds

# 파일 복사
for d in ("assets/img", "assets/audio"):
    shutil.rmtree(f"{REPO}/{d}", ignore_errors=True)
    shutil.os.makedirs(f"{REPO}/{d}")
for key, (ci, ca) in chosen.items():
    im = Image.open(f"{WORK}/small/{ci['id']}.jpg")
    r = rot.get(ci["id"], 0)
    if r: im = im.rotate(-r, expand=True)
    im.save(f"{REPO}/assets/img/{key}.jpg", quality=80)
    shutil.copy(f"{ESC}/mp3/{ca}.mp3", f"{REPO}/assets/audio/{key}.mp3")

# 벡터: int8 + 벡터별 배율
keys, vecs = [], []
for key, *_ in C:
    ci, ca = chosen[key]
    for k, v in ((f"img:{key}", E["img"][ci["id"]]), (f"aud:{key}", E["aud"][ca]),
                 (f"txt:{key}", E["text"][key]), (f"anc:{key}", E["anchor"][key])):
        keys.append(k); vecs.append(np.array(v, dtype=np.float32))
scale = [float(np.abs(v).max() / 127) for v in vecs]
q = np.concatenate([np.round(v / s).astype(np.int8) for v, s in zip(vecs, scale)])
err = min(float((np.round(v / s) * s) @ v / np.linalg.norm(np.round(v / s) * s) / np.linalg.norm(v)) for v, s in zip(vecs, scale))

concepts = []
for key, g, ko, cls, txt, desc in C:
    ci, ca = chosen[key]
    concepts.append(dict(key=key, ko=ko, group=g, text=txt, desc=desc, proxy=PROXY.get(key),
        image=dict(src=f"assets/img/{key}.jpg", url=ci["url"], author=ci["author"], title=ci["title"], license="CC BY 2.0", oi=ci["id"], oiClass=ci["cls"]),
        audio=dict(src=f"assets/audio/{key}.mp3", esc=ca + ".wav")))
preset = dict(model="EmbeddingGemma 2", modelId="onnx-community/embeddinggemma-2-ONNX", dtype="q4", imageBudget=70,
              textPrefix="task: classification | query: ", dim=768, groups=G, concepts=concepts,
              vectors=dict(keys=keys, scale=[round(s, 8) for s in scale], data=base64.b64encode(q.tobytes()).decode()))
json.dump(preset, open(f"{REPO}/data/preset.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("int8 최소 코사인", round(err, 5), "preset KB", len(json.dumps(preset)) // 1024)

# 평가
def acc(A, B):
    M = A @ B.T
    return int((M.argmax(1) == np.arange(len(A))).sum())
def stack(get): return np.stack([get(k) for k, *_ in C])
img = lambda k: cen(E["img"][chosen[k][0]["id"]], "img")
aud = lambda k: cen(E["aud"][chosen[k][1]], "aud")
txt = lambda k: cen(E["text"][k], "txt")
anc = np.stack([cen(E["anchor"][k], "txt") for k, *_ in C])
def prof(v):
    s = anc @ v / 0.05; e = np.exp(s - s.max()); return e / np.linalg.norm(e)
I, A, T = stack(img), stack(aud), stack(txt)
for name, f in (("간극 보정", lambda X: X), ("텍스트 앵커", lambda X: np.stack([prof(v) for v in X]))):
    i, a, t = f(I), f(A), f(T)
    print(f"[선정 샘플·{name}] 텍스트→이미지 {acc(t,i)}/{len(C)} 이미지→텍스트 {acc(i,t)}/{len(C)} 텍스트→소리 {acc(t,a)}/{len(C)} 소리→텍스트 {acc(a,t)}/{len(C)} 이미지→소리 {acc(i,a)}/{len(C)} 소리→이미지 {acc(a,i)}/{len(C)}")
# 무작위 후보 기준 (첫 번째 후보, 큐레이션 없음)
I0 = np.stack([cen(E["img"][rand_img[k][0]["id"]], "img") for k, *_ in C])
A0 = np.stack([cen(E["aud"][rand_aud[k][0]], "aud") for k, *_ in C])
print(f"[무작위 후보·간극 보정] 텍스트→이미지 {acc(T,I0)}/{len(C)} 텍스트→소리 {acc(T,A0)}/{len(C)} 이미지→소리 {acc(I0,A0)}/{len(C)}")
pi, pa, pt = [np.stack([prof(v) for v in X]) for X in (I0, A0, T)]
print(f"[무작위 후보·텍스트 앵커] 텍스트→이미지 {acc(pt,pi)}/{len(C)} 텍스트→소리 {acc(pt,pa)}/{len(C)} 이미지→소리 {acc(pi,pa)}/{len(C)}")

# 출처 표
with open(f"{REPO}/CREDITS.md", "w") as fo:
    fo.write("# 출처 및 라이선스\n\n## 모델\n- **EmbeddingGemma 2** — Google DeepMind, Apache 2.0 — https://huggingface.co/google/embeddinggemma-2\n"
             "- ONNX 변환본 — https://huggingface.co/onnx-community/embeddinggemma-2-ONNX\n- **Transformers.js** — Hugging Face, Apache 2.0\n\n"
             "## 샘플 사진 (`assets/img/`) — Open Images V7, 각 사진 **CC BY 2.0** (촬영자 표기)\n"
             "긴 변 384px로 줄였습니다. 소리를 사진으로 직접 찍을 수 없는 개념은 관련 사물(괄호)로 대신했습니다.\n\n"
             "| 개념 | 파일 | 촬영자 | 원본 |\n|---|---|---|---|\n")
    for c in concepts:
        p = f" ({c['proxy']})" if c["proxy"] else ""
        fo.write(f"| {c['ko']}{p} | {c['key']}.jpg | {c['image']['author']} | [{c['image']['title'] or 'Flickr'}]({c['image']['url']}) |\n")
    fo.write("\n## 샘플 소리 (`assets/audio/`) — ESC-50, **CC BY-NC 3.0** (비영리)\n"
             "K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, https://github.com/karolpiczak/ESC-50 "
             "(원본 클립은 Freesound.org). 16kHz 모노 mp3로 변환했습니다.\n\n| 개념 | 파일 | ESC-50 클립 |\n|---|---|---|\n")
    for c in concepts:
        fo.write(f"| {c['ko']} | {c['key']}.mp3 | {c['audio']['esc']} |\n")
    fo.write("\n## 모달리티 평균 벡터 (`data/means.json`)\n샘플과 겹치지 않는 참조 자료로 계산: Transformers.js 문서용 공개 이미지 15장, ESC-50 fold 2 소리 48개, 직접 쓴 한국어 문장 48개.\n")
