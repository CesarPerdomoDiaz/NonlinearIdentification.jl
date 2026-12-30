"""Similarity of wrong assignments in the slow design of docs/weighted_pilot.md. Python with NumPy.

Written apart from the study, with a simulator and a generator of its own. One cosine per rotation is pooled over 2,000 windows, and one is taken inside
each panel of four windows, which is the unit that the test ranks. Synthetic data.
"""
import numpy as np
N=1500; pole=.98
T=np.arange(N); start=np.r_[60,300,600,900,1200]; dw=np.r_[12,15,15,15,15]
blk=np.searchsorted(start,T,side='right')-1
hold=np.where(T>=60,20*blk+(T-start[blk])//dw[blk],-1); sdlev=np.repeat([1,.1,.1,.1,.1],20)
def simulate(rng,n,shared):
    pre=rng.standard_normal((n,60)); lev=rng.standard_normal((n,100))*sdlev
    q=rng.standard_normal((n,N))
    for t in range(1,N): q[:,t]=.8*q[:,t-1]+.6*q[:,t]
    s=np.where((T>=300)&shared,.04,.4); e=s*q
    x=u=np.zeros(n); U=np.empty((n,N))
    for t in range(N):
        r=pre[:,t] if t<60 else lev[:,hold[t]]
        u=pole*u+(1-pole)*np.clip(r-.55*(x+e[:,t]),-1,1); U[:,t]=u; x=.65*x+.7*u+.08*u*u
    return pre,lev,e,U,s
def rotations(lev):
    L=lev.reshape(-1,5,20); return np.stack([np.roll(L,-j,axis=2).reshape(-1,100) for j in range(20)],1)
def features(pre,levels):
    f=v=m=np.zeros(levels.shape[:2]); F=np.empty((*f.shape,N)); V=F.copy()
    for t in range(N):
        r=pre[:,t][:,None] if t<60 else levels[:,:,hold[t]]
        f=pole*f+(1-pole)*np.clip(r,-1,1); v=pole*v+(1-pole)*np.clip(r-.55*m,-1,1); m=.65*m+.7*v+.08*v*v
        F[...,t]=f; V[...,t]=v
    return F*F,V*V
rows=slice(83,1499)
def weights(s):
    s1=np.r_[s[1:],s[-1]]; return 1/(s1**2+.65**2*s**2-2*.65*.8*s*s1)
rng=np.random.default_rng(777); shared=True
pre,lev,e,U,s=simulate(rng,512,shared); w=weights(s)[rows]
F,V=features(pre,lev[:,None]); X=np.stack([np.ones(F[:,0,rows].size),F[:,0,rows].ravel(),V[:,0,rows].ravel()],1)
sw=np.sqrt(np.tile(w,512)); b=np.linalg.lstsq(X*sw[:,None],sw*.2*U[:,rows].ravel()**2,rcond=None)[0]
B=np.zeros(20);C=np.zeros(20);D=0.;panel=[]
for _ in range(500):
    pre,lev,e,U,s=simulate(rng,4,shared); F,V=features(pre,rotations(lev))
    z=(b[0]+b[1]*F+b[2]*V)[...,rows]; d=.2*U[:,rows]**2
    bj=(w*z*d[:,None]).sum((0,-1)); cj=(w*z*z).sum((0,-1)); dd=(w*d*d).sum()
    B+=bj;C+=cj;D+=dd; panel.append(bj/np.sqrt(cj*dd))
P=np.array(panel); q=B/np.sqrt(C*D)
print('pooled over 2000 windows, one cosine per rotation: right %.3f, wrong median %.3f max %.3f'%(q[0],np.median(q[1:]),q[1:].max()))
print('within a 4-window panel: right median %.3f, wrong median %.3f'%(np.median(P[:,0]),np.median(P[:,1:])))
m=P[:,1:].max(1); print('closest of the 19 wrong assignments in a panel: median %.3f, 90%% quantile %.3f, max %.3f'%(np.median(m),np.quantile(m,.9),m.max()))
print('panels where some wrong assignment exceeds 0.63: %.1f%%'%(100*(m>.63).mean()))
