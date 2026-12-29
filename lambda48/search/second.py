from data import *
X,y=get()
rng=np.random.default_rng(17763)
order=np.arange(len(X))
X,y=X[order],y[order]
T,l=X[50000:],y[50000:]
X,y=X[:50000],y[:50000]
def search(w,cycles=400):
    pool=w[None].copy()
    seen=set()
    for i in range(cycles):
        t=np.exp(rng.uniform(np.log(.012),np.log(.13)))
        ix=rng.choice(len(X),10000,replace=False)
        st=pool[int(rng.random()**2*len(pool))].copy()
        h=candidate_moves(X[ix],y[ix],A,st,float(rng.uniform(.04,.16)),breadth=19,scale=rng.uniform(.62,1.6),K=162)
        if i%3==0:
            src=pool[rng.integers(len(pool),size=(2,64))]
            hc=np.where(rng.random(src.shape[1:])<.5,src[0],src[1])
            h=np.vstack([h,hc])
        h=np.unique(h,axis=0)
        s=scoremat(X[ix[:3200]],y[ix[:3200]],A,h,t=t,frac=.15)
        h=h[(-s).argsort()[:19]]
        pool=np.unique(np.vstack([pool,h]),axis=0)
        scores=scoremat(X,y,A,pool,t=t,frac=rng.uniform(.1,.85))
        pool=pool[(-scores).argsort()[:16]]
        for p in pool[:6]:
            if raw(p) in seen:continue
            seen.add(raw(p))
            print(i,accuracy(X,y,A[p]),accuracy(T,l,A[p]),raw(p).hex(),flush=True)
logs=[s.split() for s in Path("evolve.log").read_text().splitlines()[:140]]
w=np.unique([vec(bytes.fromhex(s[-1])) for s in logs],axis=0)
ac=scoremat(X,y,A,w,t=.04,frac=.52)
used=[]
for p in w[np.argsort(-ac)]:
    if any((p!=z).sum()<6 for z in used):continue
    search(p,160)
    used.append(p)
    if len(used)==4:break
