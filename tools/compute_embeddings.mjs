// 프리셋용 후보 임베딩 계산 (Node.js, CPU, q4, 이미지 토큰 70) — 결과는 tools/build_preset.py 입력
// 사용법: node compute_embeddings.mjs <작업폴더>  (models/, oi/, esc50/ 하위 폴더 필요)
import { env, AutoModel, AutoProcessor, RawImage } from "@huggingface/transformers";
import fs from "fs";
const S=process.argv[2];
env.allowRemoteModels=false; env.localModelPath=S+"/models/";
const id="onnx-community/embeddinggemma-2-ONNX";
const processor=await AutoProcessor.from_pretrained(id); processor.image_processor.max_soft_tokens=70;
const model=await AutoModel.from_pretrained(id,{device:"cpu",dtype:"q4"});
const emb=async(...a)=>Array.from((await model(await processor(...a))).sentence_embedding.data);
const P="task: classification | query: ";
const {C}=JSON.parse(fs.readFileSync(S+"/oi/c50.json"));
const cand=JSON.parse(fs.readFileSync(S+"/oi/cand.json"));
const out={text:{},anchor:{},img:{},aud:{}};
for(const [key,g,ko,cls,txt,desc] of C){ out.text[key]=await emb([P+txt]); out.anchor[key]=await emb([P+`${ko}: ${desc}`]); }
console.log("texts done");
let n=0;
for(const [key] of C) for(const c of cand[key]){ out.img[c.id]=await emb(null,await RawImage.read(S+"/oi/small/"+c.id+".jpg")); if(++n%50==0)console.log("img",n); }
const list=fs.readFileSync(S+"/esc50/list.txt","utf8").trim().split("\n");
n=0;
for(const f of list){ const b=fs.readFileSync(S+"/esc50/f32/"+f.replace(".wav",".f32")); out.aud[f.replace(".wav","")]=await emb(null,null,new Float32Array(b.buffer,b.byteOffset,b.length/4)); if(++n%50==0)console.log("aud",n); }
fs.writeFileSync(S+"/oi/emb_all.json",JSON.stringify(out));
console.log("DONE");
