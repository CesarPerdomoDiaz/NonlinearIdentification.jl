"""Delay changes after the pilot. Use OPENBLAS_NUM_THREADS=1."""
import numpy as np
from feedback_delay_split import SCHEDULE, sample, select, design, reject
from feedback_residual_weights import scales, statistics


def record(r,e,before,after,limit=1.):
    applied = r.copy()
    for start,stop,lag in ((0,60,before),(60,1500,after)):
        idx = np.arange(start,stop)-lag
        applied[:,start:stop] = np.where(idx<0,0.,r[:,idx])
    v,_ = design(applied,e,limit,0)
    u = np.pad(v[:,:,6],((0,0),(2,1)))
    pilot = select(r[:,:60],u[:,:60])
    err = v[:,81:,8]-v[:,81:,5:8] @ np.array([.65,.7,.08])
    np.testing.assert_allclose(err,e[:,84:]-.65*e[:,83:-1],atol=2e-15,rtol=0)
    return pilot,err,u[:,83:-1]


def block(r,e,before,after,audit=False):
    pilot,err,u = record(r,e,before,after)
    residual = np.stack((err,err-.1*u),axis=2)
    sigma = scales(residual)
    values = {k:statistics(r,np.full(len(r),k),residual,sigma)
              for k in set([0,12,*pilot])}
    frozen = np.stack([values[k][:,i] for i,k in enumerate(pilot)],axis=1)
    scores = np.stack((frozen,values[after],np.maximum(values[0],values[12])),axis=3)
    if audit:
        changed = r.copy()
        changed[:,60:] = 0.
        assert np.array_equal(record(changed,e,before,after)[0],pilot)
        assert np.all(sum(reject(np.roll(scores[:,:1],j,axis=0)) for j in range(20)) == 1)
    ranks = (scores>=scores[0]).sum(axis=0)
    return pilot, ranks


def fixtures():
    for seed,scale,shared,before,after in ((20270116,.35,True,0,0),(20270116,1.,False,0,0),
                                        (20270119,1.,True,12,12),(20270119,1.,True,12,0),
                                        (20270119,1.,True,0,12)):
        r,e = sample(32,seed)
        pilot,ranks = block(scale*r*SCHEDULE,e*SCHEDULE if shared else e,before,after)
        for k,m in zip(pilot,ranks):
            print(k,*m.ravel())


if __name__ == "__main__":
    import sys
    if "--fixtures" in sys.argv:
        fixtures()
    else:
        r,e = sample(512,20270119)
        for a,b in ((0,0),(12,12),(12,0),(0,12)):
            rows = [block(r[i:i+32]*SCHEDULE,e[i:i+32]*SCHEDULE,a,b,i==0)
                    for i in range(0,len(r),32)]
            pilot,ranks = (np.concatenate(x) for x in zip(*rows))
            tests = ranks==1
            d = tests[:,1].astype(float)-tests[:,1,1:2]
            print(a,b,"correct prefix, suffix",(pilot==a).sum(),(pilot==b).sum(),
                  "pilot, actual, max",tests.sum(axis=0))
            print("power vs actual",d.mean(axis=0),d.std(axis=0,ddof=1)/np.sqrt(len(r)))
