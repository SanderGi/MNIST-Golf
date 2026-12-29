from data import *
X,y=get()
T,l=X[50000:],y[50000:]
X,y=X[:50000],y[:50000]
i0=int(sys.argv[1])
rng=np.random.default_rng(13001+i0)
starts=initial(X,y,A,478+i0,reg=1e-5)
def show(w,typ):
    print(typ,accuracy(X,y,A[w]),accuracy(T,l,A[w]),raw(w).hex(),flush=True)
show(base,'initial')
for i in range(270):
    start=base if i%3==0 else next(starts) if i%3==1 else rng.integers(0,95,size=47)
    p=27 if i%3!=0 else 17
    h=anneal(X,y,A,start,passes=p,seed=600*i+i0,t0=rng.uniform(.00006,.0006),t1=.000005,m0=rng.uniform(.10,.27),m1=rng.uniform(.018,.095),samples=5000)
    candidates=np.vstack([h[-4:],start])
    chosen=np.argmax(scoremat(X,y,A,candidates,t=.07,frac=.23))
    show(candidates[chosen],str(i))
