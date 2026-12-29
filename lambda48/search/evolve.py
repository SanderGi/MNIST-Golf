from data import *
X,y=get()
k=int(sys.argv[1])
rng=np.random.default_rng(11171+k)
train,valid=np.arange(50000),np.arange(50000,60000)
T,l=X[valid],y[valid]
X,y=X[train],y[train]
logs=[s.split() for s in Path("a.log").read_text().splitlines()[:100]]
pool=np.unique([vec(bytes.fromhex(s[-1])) for s in logs if float(s[1])>.937],axis=0)
for i in range(560):
    t=rng.uniform(.018,.10)
    ix=rng.choice(len(X),9300,replace=False)
    a=pool[rng.integers(len(pool))]
    b=pool[int(rng.random()**2*len(pool))]
    m=np.where(rng.random(47)<rng.uniform(.12,.87),a,b)
    if i%3==0 or i<20:
        h=anneal(X[ix],y[ix],A,m,passes=8,seed=1037*i+k,t0=rng.uniform(.00002,.0003),t1=.000002,m0=rng.uniform(.06,.16),m1=rng.uniform(.025,.09),samples=4000)
    else:
        h=candidate_moves(X[ix],y[ix],A,b,rng.uniform(.038,.141),breadth=16,scale=rng.uniform(.75,1.48),K=160)
    src=pool[rng.integers(len(pool),size=(2,135))]
    hc=np.where(rng.random(src.shape[1:])<rng.uniform(.16,.84),src[0],src[1])
    h=np.unique(np.vstack([h,hc]),axis=0)
    sc=scoremat(X[ix[:2600]],y[ix[:2600]],A,h,t=t,frac=.18)
    choices=h[(-sc).argsort()[:12]]
    pool=np.unique(np.vstack([pool,choices]),axis=0)
    frac=rng.uniform(.10,.70)
    scores=scoremat(X,y,A,pool,t=t,frac=frac)
    ss=scores+rng.gumbel(size=len(scores))*rng.uniform(.00005,.00046)
    idx=np.argsort(-ss)
    pool=pool[idx[:26]]
    if i%5==0:
        for v in pool[:4]:
            print(i,accuracy(X,y,A[v]),accuracy(T,l,A[v]),raw(v).hex(),flush=True)
