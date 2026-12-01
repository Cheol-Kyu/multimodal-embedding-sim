// means.json 재생성 + 교차 모달 정렬 검증 스크립트 (Node.js)
// 사용법: npm i @huggingface/transformers@4.3.2 && node compute_means.mjs <데이터폴더> <로컬모델폴더/>
//  <데이터폴더>/ref/img/*, ref/aud/*.f32(16kHz mono float32), img/*, f32/*.f32 필요
import { env, AutoModel, AutoProcessor, RawImage } from "@huggingface/transformers";
import fs from "fs";
env.allowRemoteModels=false; env.localModelPath=process.argv[3];
const D=process.argv[2]; const id="onnx-community/embeddinggemma-2-ONNX";
const processor=await AutoProcessor.from_pretrained(id); processor.image_processor.max_soft_tokens=70;
const model=await AutoModel.from_pretrained(id,{device:"cpu",dtype:"q4"});
const emb=async(...a)=>Array.from((await model(await processor(...a))).sentence_embedding.data);
const f32=p=>{const b=fs.readFileSync(p);return new Float32Array(b.buffer,b.byteOffset,b.length/4);};
const P="task: classification | query: ";
// reference sets
const refI=[]; for(const f of fs.readdirSync(D+"/ref/img")) refI.push(await emb(null,await RawImage.read(D+"/ref/img/"+f)));
const refA=[]; for(const f of fs.readdirSync(D+"/ref/aud").filter(f=>f.endsWith(".f32"))) refA.push(await emb(null,null,f32(D+"/ref/aud/"+f)));
const refTxt=["비가 주룩주룩 내린다","까마귀가 까악 운다","수탉이 아침에 운다","소가 음메 하고 운다","돼지가 꿀꿀거린다","개구리가 개굴개굴 운다","시계 초침이 똑딱거린다","키보드를 두드리는 소리","구급차 사이렌이 울린다","기차가 철로 위를 달린다","헬리콥터가 하늘을 난다","교회 종이 울린다","사람이 걸어가는 발소리","아이들이 웃는 소리","아기가 운다","물방울이 떨어진다","천둥 번개가 친다","모닥불이 타닥타닥 탄다","비행기가 이륙한다","청소기를 돌린다","양이 매애 하고 운다","풀벌레가 운다","바람이 세차게 분다","공항의 비행기","나비가 꽃 위에 앉아 있다","도시의 거리 풍경","축구 경기를 하는 선수들","작은 집","산과 호수","뉴욕의 고층 빌딩","초원의 기린과 얼룩말","호랑이가 걸어간다","딱정벌레","빵 한 덩어리","우주비행사","웃고 있는 여성","맛있는 김치찌개 요리법","수학 시험 공부를 한다","컴퓨터 프로그래밍","축구공을 찬다","피아노를 연주한다","눈 덮인 산","사과와 바나나","학교 교실","책을 읽는 학생","별이 빛나는 밤하늘","자전거를 탄다","빨간 장미꽃"];
const refT=[]; for(const t of refTxt) refT.push(await emb([P+t]));
const mean=V=>{const m=new Array(768).fill(0);for(const v of V)v.forEach((x,i)=>m[i]+=x/V.length);return m;};
const M={img:mean(refI),aud:mean(refA),txt:mean(refT)};
fs.writeFileSync("means.json",JSON.stringify({n:{img:refI.length,aud:refA.length,txt:refT.length},img:M.img.map(x=>+x.toFixed(6)),aud:M.aud.map(x=>+x.toFixed(6)),txt:M.txt.map(x=>+x.toFixed(6))}));
// test set
const K=["bird","dog","cat","sea","car"];
const imgs={bird:"img/parrots.png",dog:"img/corgi.jpg",cat:"img/cats.jpg",sea:"img/beach.png",car:"img/car.jpg"};
const auds={bird:["1-100038-A-14","1-34495-A-14","1-38559-A-14"],dog:["dog_barking","1-30226-A-0","1-100032-A-0"],cat:["cat_meow","1-34094-A-5","1-47819-A-5"],sea:["1-28135-A-11","1-39901-A-11"],car:["1-17124-A-43","1-24074-A-43","1-18527-A-44"]};
const txts={bird:["노란 새가 나뭇가지에 앉아 지저귄다","새가 짹짹 노래한다"],dog:["강아지가 멍멍 짖는다","귀여운 개"],cat:["고양이가 야옹 하고 운다","소파 위에서 쉬는 고양이"],sea:["파도가 치는 바닷가 모래사장","푸른 바다"],car:["도로 위를 달리는 자동차가 경적을 울린다","빨간 자동차"]};
const items=[];
for(const k of K) items.push({k,m:"img",v:await emb(null,await RawImage.read(D+"/"+imgs[k]))});
for(const k of K) for(const a of auds[k]) items.push({k,m:"aud",v:await emb(null,null,f32(D+"/f32/"+a+".f32"))});
for(const k of K) for(const t of txts[k]) items.push({k,m:"txt",v:await emb([P+t])});
const norm=v=>{const n=Math.hypot(...v);return v.map(x=>x/n);};
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
for(const mode of ["raw","center"]){
 const V=items.map(it=>mode==="raw"?it.v:norm(it.v.map((x,i)=>x-M[it.m][i])));
 const pairs={}; 
 items.forEach((a,i)=>items.forEach((b,j)=>{ if(a.m===b.m) return; const key=a.m+"->"+b.m; pairs[key]??={ok:0,n:0,same:[],diff:[]};
  }));
 items.forEach((a,i)=>{ for(const m2 of ["img","aud","txt"]){ if(m2===a.m)continue; const cand=items.map((b,j)=>({b,s:dot(V[i],V[j])})).filter(o=>o.b.m===m2); cand.sort((x,y)=>y.s-x.s); const p=pairs[a.m+"->"+m2]; p.n++; if(cand[0].b.k===a.k)p.ok++; cand.forEach(o=>(o.b.k===a.k?p.same:p.diff).push(o.s)); }});
 const avg=a=>(a.reduce((s,x)=>s+x,0)/a.length).toFixed(3);
 console.log("==",mode); for(const [k,p] of Object.entries(pairs)) console.log(k.padEnd(9),`top1 ${p.ok}/${p.n}`,"same",avg(p.same),"diff",avg(p.diff));
}
