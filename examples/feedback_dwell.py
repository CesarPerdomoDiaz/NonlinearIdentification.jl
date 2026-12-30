"""Prespecified dwell groups aligned with conditional rotations."""
import numpy as np
from feedback_memory import simulate, sample, select, SCHEDULE, instruments, energy, errors
from feedback_delay_split import shift, reject


def hold(r,mode):
    if mode not in ("iid","three","step"):
        raise ValueError("unrecognized dwell design")
    out = r.copy()
    for start,stop in ((60,300),(300,1500)):
        step = (12 if start==60 else 15) if mode=="step" else (3 if mode=="three" else 1)
        out[:,start:stop] = np.repeat(r[:,start:stop:step],step,axis=1)
    return out


def evaluate(base,e,mode,audit):
    r = hold(base,mode)
    y,u,v = simulate(r,e,.75)
    lag = select(r[:,:60],v[:,:60])
    residual = errors(y,u)
    np.testing.assert_allclose(residual[:,:,0],e[:,84:]-.65*e[:,83:-1],atol=2e-15,rtol=0)
    scores = energy(instruments(r,lag),residual)
    if audit:
        for j in range(20):
            rotated = np.column_stack((base[:,:60],shift(base,j,60)))
            np.testing.assert_array_equal(hold(rotated,mode)[:,60:],shift(r,j,60))
        assert np.all(sum(reject(np.roll(scores[:,:1],j,axis=0)) for j in range(20)) == 1)
    return reject(scores),np.mean((.2*u[:,83:-1]**2)**2,axis=1),np.mean(abs(v[:,83:-1])==1.,axis=1)


if __name__=="__main__":
    r,e = sample(512,20270125)
    for name,noise in (("shared",e*SCHEDULE),("stationary",e)):
        for mode in ("iid","three","step"):
            rows = [evaluate(r[i:i+32]*SCHEDULE,noise[i:i+32],mode,i==0)
                    for i in range(0,len(r),32)]
            m,ms,sat = (np.concatenate(v) for v in zip(*rows))
            if mode=="iid":
                baseline = m[:,1,2]
            d = m[:,1,2].astype(float)-baseline
            print(name,mode,m.sum(axis=0),"RMS",np.sqrt(ms.mean()),"saturated",sat.mean(),
                  "filtered change",d.mean(),d.std(ddof=1)/np.sqrt(len(d)))
