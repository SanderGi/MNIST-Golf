import os
os.environ['VECLIB_MAXIMUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
from pathlib import Path
here48=Path(__file__).resolve().parent
import ctypes, gzip
import numpy as np
from scipy.optimize import minimize
here=here48
def dataset(split):
    assert split=='train'
    root=here48.parent/'data'
    x=np.frombuffer(gzip.decompress((root/'train-images-idx3-ubyte.gz').read_bytes()),'u1',offset=16)
    y=np.frombuffer(gzip.decompress((root/'train-labels-idx1-ubyte.gz').read_bytes()),'u1',offset=8)
    assert len(y)==60000 and len(x)==60000*784
    return x.reshape(-1,28,28), y
import subprocess
a=np.arange(32,127,dtype=np.uint64)[:,None]**np.arange(11,21,dtype=np.uint64)
A=(-a.view('i8').astype('d')/2**63).astype('f')
A-=A.mean(1,keepdims=True)
def get():
    x,y=dataset('train')
    f=here48/'training.npy'
    if not f.exists():
        B=subprocess.run([str(here48/'features')],input=x.tobytes(),capture_output=True,check=True)
        np.save(f,np.frombuffer(B.stdout,'f').reshape(-1,47))
    return norm(np.load(f)),y.astype('i')
def raw(w):
    return b'M'+bytes((w+32).astype('u1'))
def vec(s):
    return np.frombuffer(s,'u1')[1:].astype('i')-32
base=vec(b'M W-_m780_8JSjZfQKM)zg=_zzuQY~Ct1TIj&gezhaB-+zqR')
def norm(X):
    return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-20)
def fit(X,y,reg=1e-4,maxiter=60,verbose=False):
    # optimize multinomial logistic loss in whitened space
    n,d=X.shape
    H=X.T@X/n
    val,vec=np.linalg.eigh(H)
    U=(vec/np.sqrt(np.maximum(val,1e-7)+reg*5)).astype('f')
    z=(X@U).astype('f')
    ind=np.arange(n)
    def func(w):
        v=w.reshape(-1,10).astype('f')
        s=z@v
        s-=s.max(1,keepdims=True)
        ex=np.exp(s)
        sums=ex.sum(1)
        loss=(np.log(sums)-s[ind,y]).mean(dtype=np.float64) + reg*.5*((U@v)**2).sum()
        prob=ex/sums[:,None]
        prob[ind,y]-=1
        g=z.T@prob/n+reg*(U.T@(U@v))
        return loss,g.flatten().astype('d')
    opt=minimize(func,np.zeros(d*10),method='L-BFGS-B',jac=True,options={'maxiter':maxiter,'ftol':1e-8,'gtol':1e-6})
    if verbose:print(opt.nit,opt.fun)
    return (U@opt.x.reshape(-1,10)).astype('f')

def accuracy(X,y,W):
    return ((X@W).argmax(-1)==y).mean(-1)
def initial(X,y,A,seed,reg=1e-4):
    """Weighted least-squares approximation of the continuous solution. Condition
    the Gaussian on individual rows, choosing random orders and signal scales."""
    rng=np.random.default_rng(seed)
    W=fit(X,y,reg=reg)
    n,d=X.shape
    p=X@W
    p=np.exp(p-p.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    h=np.zeros((d,10,d,10))
    for i in range(10):
        for j in range(i):
            H=X.T@(X*(p[:,i:i+1]*p[:,j:j+1]))/n
            h[:,i,:,i]+=H;h[:,j,:,j]+=H;h[:,i,:,j]-=H;h[:,j,:,i]-=H
    h=h.reshape(d*10,d*10)+reg*np.eye(d*10)
    for u in range(10000):
        order=rng.permutation(d)
        ix=(order[:,None]*10+np.arange(10)).ravel()
        M=h[np.ix_(ix,ix)].copy()
        M.ravel()[::d*10+1]+=reg*rng.uniform(0,1.5)
        L=np.linalg.cholesky(M[::-1,::-1])[::-1,::-1].T.copy()
        w=W[order].astype('d')*(rng.uniform(.55,.96)/W.std())
        idx=np.zeros(d,np.int32)
        for i in range(d):
            block=L[10*i:10*i+10,10*i:10*i+10]
            diff=(A-w[i])@block.T
            cost=(diff*diff).sum(1)
            cost[250:]=np.inf
            k=np.argmin(cost)
            idx[order[i]]=k
            if i<d-1:
                r=L[10*(i+1):,10*i:10*i+10]@(A[k]-w[i])
                from scipy.linalg import solve_triangular
                w[i+1:]-=solve_triangular(L[10*(i+1):,10*(i+1):],r,lower=True,check_finite=False).reshape(-1,10)
        yield idx
def anneal(X,y,A,w,passes=30,seed=2,t0=.001,t1=.00003,m0=.25,m1=.07,samples=5000):
    an=ctypes.CDLL(str(here/'search.so')).anneal
    ptr=ctypes.c_void_p
    an.argtypes=[ctypes.c_int]*3+[ptr]*4+[ctypes.c_int]*2+[ctypes.c_float]*4+[ctypes.c_int,ptr]
    an.restype=None
    w=w.copy().astype('i');xt=np.ascontiguousarray(X.T,dtype='f');yy=np.ascontiguousarray(y,dtype='i')
    A=np.ascontiguousarray(A,dtype='f')
    hist=np.empty((passes,len(w)),dtype='i')
    an(len(X),len(w),min(250,len(A)),xt.ctypes.data,yy.ctypes.data,A.ctypes.data,w.ctypes.data,passes,seed,t0,t1,m0,m1,samples,hist.ctypes.data)
    return hist
def candidate_moves(X,y,A,w,t,breadth=20,scale=1.,K=80):
    n,d=X.shape
    P=X@A[w]
    ind=np.arange(n);labels=P[ind,y].copy()
    P[ind,y]=-5
    # Smooth first and second variation of a robust classification objective
    prob=np.exp((P-P.max(axis=1,keepdims=True))/(t*.8));prob/=prob.sum(1,keepdims=True)
    m=labels-P.max(axis=1)
    a=np.clip(-m/t,-10,10)
    h=1/(1+np.exp(-a))
    f=h*(1-h)
    g=.7*f+.3*h
    p=prob*g[:,None]
    p[ind,y]=-g
    G=X.T@p
    H=np.zeros((10,10,d,d),dtype='f')
    weights=(f*(.85-.75*h)*scale/t)[:,None]*prob
    for i in range(10):
        sel=np.where(y==i)[0]
        for j in range(10):
            if i==j:continue
            ix=sel[weights[sel,j]>1e-4]
            z=X[ix]*np.sqrt(weights[ix,j,None])
            block=z.T@z
            H[i,i]+=block;H[j,j]+=block;H[i,j]-=block;H[j,i]-=block
    H=H.transpose(2,0,3,1).copy().reshape(d*10,d*10)
    ix=np.arange(d)
    B=H.reshape(d,10,d,10)[ix,:,ix,:]
    delta=A[None,:,:]-A[w,None,:]
    cost=((.5*(delta@B)+G[:,None,:])*delta).sum(axis=2)
    cost[ix,w]=np.inf
    idx=np.argpartition(cost,breadth,axis=1)[:,:breadth]
    vals=cost[ix[:,None],idx].ravel()
    dv=delta[ix[:,None],idx]
    full=(dv@H.reshape(d,10,d*10)).reshape(-1,d,10).transpose(1,0,2)
    cross=(full@dv.transpose(0,2,1)).transpose(1,0,2).reshape(d*breadth,-1)
    pair=cross+vals[:,None]+vals[None,:]
    for i in range(d):pair[i*breadth:(i+1)*breadth,:(i+1)*breadth]=np.inf
    I,J=np.unravel_index(np.argpartition(pair.ravel(),K)[:K],pair.shape)
    h=np.tile(w,(K+K//2+1,1))
    idx=idx.ravel()
    h[np.arange(K),I//breadth]=idx[I]
    h[np.arange(K),J//breadth]=idx[J]
    I=np.argpartition(vals,K//2)[:K//2]
    h[np.arange(K,K+K//2),I//breadth]=idx[I]
    return h
def scoremat(X,y,A,h,t=.07,frac=.35):
    out=[]
    for batch in range(0,len(h),20):
        p=X@A[h[batch:batch+20]]
        ix=(np.arange(len(p))[:,None],np.arange(len(y)),y)
        label=p[ix]; p[ix]=-np.inf
        m=label-p.max(2)
        out.extend((np.clip(.5+m*(.5/t),0,1).mean(1)*(1-frac)+(m>0).mean(1)*frac))
    return np.array(out)
