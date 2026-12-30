"""Conditional scale estimates for a prespecified structural vector only."""
import numpy as np
from feedback_delay_weights import (sample, SCHEDULE, design, project,
                                    shift, reject, block as controls)


def scales(residual):
    # Suffix starts at target index 84. Each candidate gets its own scales.
    if residual.ndim != 3 or residual.shape[1] != 1416 or not np.isfinite(residual).all():
        raise ValueError("expected finite aligned candidate residuals")
    rms = np.sqrt(np.mean(residual**2,axis=1,keepdims=True))
    out = np.empty_like(residual, dtype=float)
    for start, stop in ((0,216),(216,516),(516,816),(816,1116),(1116,1416)):
        local = np.sqrt(np.mean(residual[:,start:stop]**2, axis=1,keepdims=True))
        out[:,start:stop] = np.where(rms>0, np.maximum(local,.01*rms), 1.)
    if not np.isfinite(out).all() or np.any(out <= 0):
        raise ValueError("invalid conditional scales")
    return out


def statistics(r, delay, residual, sigma):
    times = np.arange(23,1439)[None,:]-delay[:,None]
    rows = np.arange(len(r))[:,None]
    result = np.empty((20,len(r),2))
    for j in range(20):
        log = shift(r,j,60)
        z,p,q = (log[rows,times-k] for k in range(3))
        iv = np.stack((z,p,q,z*z,np.ones_like(z)),axis=2)
        for k in range(2):
            data = np.concatenate((iv,residual[:,:,k:k+1]),axis=2)
            v = project(data/sigma[:,:,k:k+1])
            result[j,:,k] = (v[:,:,0]**2).sum(axis=1)
    if not np.isfinite(result).all():
        raise ValueError("incomplete orbit")
    return result


def block(r,e,audit):
    base, _, delay = controls(r,e,audit)
    v,_ = design(r,e,1,0)
    u = v[:,81:,6]
    err = v[:,81:,8]-v[:,81:,5:8] @ np.array([.65,.7,.08])
    residual = np.stack((err,err-.1*u),axis=2)
    sigma = scales(residual)
    orbit = statistics(r,delay,residual,sigma)
    if audit:
        changed = residual[:1]*7.
        test = statistics(r[:1],delay[:1],changed,scales(changed))
        np.testing.assert_allclose(orbit[:,:1],test,rtol=1e-10,atol=1e-11)
        zero = np.zeros_like(changed)
        assert not reject(statistics(r[:1],delay[:1],zero,scales(zero))).any()
        assert np.all(sum(reject(np.roll(test,j,axis=0)) for j in range(20)) == 1)
        for j in range(20):
            rp = np.column_stack((r[:1,:60],shift(r[:1],j,60)))
            moved = statistics(rp,delay[:1],residual[:1],sigma[:1])
            np.testing.assert_allclose(moved,np.roll(orbit[:,:1],-j,axis=0),atol=1e-11)
    return np.concatenate((base[:,:,:3],reject(orbit)[:,:,None]),axis=2)


if __name__ == "__main__":
    r,e = sample(512,20270116)
    for scale in (.35,1.):
        for name,noise in (("shared",e*SCHEDULE),("stationary sensor",e)):
            x = r*scale*SCHEDULE
            m = np.vstack([block(x[i:i+32], noise[i:i+32],i==0) for i in range(0,len(r),32)])
            d = m[:,:,3].astype(float)-m[:,:,0]
            print(scale,name,"plain, scheduled, max, residual",m.sum(axis=0))
            print("residual vs plain",d.mean(axis=0),d.std(axis=0,ddof=1)/np.sqrt(len(d)))
