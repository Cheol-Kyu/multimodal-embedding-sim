"""개념 지도용 작은 t-SNE / MDS (numpy). 점이 20개뿐이라 정확 계산으로 충분."""
import numpy as np
def tsne(D, perp=8, dim=3, iters=600, seed=0, init=None):
    n=len(D); P=np.zeros((n,n)); logU=np.log(perp)
    for i in range(n):
        lo,hi,beta=0,np.inf,1.0; d=np.delete(D[i],i)
        for _ in range(60):
            p=np.exp(-d*beta); s=p.sum()+1e-12; H=np.log(s)+beta*(d*p).sum()/s
            if abs(H-logU)<1e-5: break
            if H>logU: lo=beta; beta=beta*2 if hi==np.inf else (beta+hi)/2
            else: hi=beta; beta=(beta+lo)/2
        P[i,np.arange(n)!=i]=p/s
    P=(P+P.T)/(2*n); P=np.maximum(P,1e-12)
    rng=np.random.default_rng(seed)
    Y=init.copy() if init is not None else rng.normal(0,1e-2,(n,dim))
    if init is not None: Y=Y/np.std(Y)*1e-2
    V=np.zeros_like(Y); gains=np.ones_like(Y)
    for it in range(iters):
        ex=4 if it<100 else 1; mom=0.5 if it<100 else 0.8
        sq=((Y[:,None]-Y[None])**2).sum(2); num=1/(1+sq); np.fill_diagonal(num,0); Q=np.maximum(num/num.sum(),1e-12)
        PQ=(ex*P-Q)*num; G=4*((np.diag(PQ.sum(1))-PQ)@Y)
        gains=np.where(np.sign(G)!=np.sign(V),gains+0.2,gains*0.8); gains=np.maximum(gains,0.01)
        V=mom*V-100*gains*G; Y=Y+V; Y-=Y.mean(0)
    return Y

def mds(S, k=3):
    """유사도 행렬 → 고전 MDS 좌표 (t-SNE 초기값)"""
    D2 = 2 - 2 * S; n = len(S); J = np.eye(n) - 1 / n; B = -0.5 * J @ D2 @ J
    w, v = np.linalg.eigh(B); i = np.argsort(w)[::-1][:k]
    return v[:, i] * np.sqrt(np.maximum(w[i], 0))
