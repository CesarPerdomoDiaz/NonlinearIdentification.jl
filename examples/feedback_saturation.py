"""Assignment-only saturation controls. Use OPENBLAS_NUM_THREADS=1."""
import numpy as np
from feedback_latency import record, scales, sample, SCHEDULE, reject
from feedback_delay_split import shift


def energy(square, residual, sigma, audit=False):
    # Compare one column and that column plus an intercept by partialling
    # out the weighted constant separately for each fixed candidate.
    w = 1./sigma
    y = residual*w
    x = square[:,:,None]*w
    ww = (w*w).sum(axis=1)
    xx = (x*x).sum(axis=1)
    centered = x-w*((w*x).sum(axis=1)/ww)[:,None,:]
    cc = (centered*centered).sum(axis=1)
    if np.any(xx <= 0) or np.any(cc <= 1e-20*xx):
        raise ValueError("unexcited or constant assigned square")
    plain = (x*y).sum(axis=1)**2/xx
    intercept = (w*y).sum(axis=1)**2/ww+(centered*y).sum(axis=1)**2/cc
    if audit:
        for i in range(len(x)):
            for k in range(2):
                matrix = np.column_stack((x[i,:,k],w[i,:,k]))
                q = np.linalg.qr(matrix,mode="reduced")[0]
                check = np.cumsum((q.T@y[i,:,k])**2)
                np.testing.assert_allclose(check,[plain[i,k],intercept[i,k]],atol=1e-10)
    return np.stack((plain,intercept),axis=-1)


def scores(r,delay,residual,audit=False):
    sigma = scales(residual)
    times = np.arange(23,1439)[None,:]-delay[:,None]
    rows = np.arange(len(r))[:,None]
    values = np.empty((20,len(r),2,3,2))
    for j in range(20):
        z = shift(r,j,60)[rows,times]
        for k,limit in enumerate((np.inf,1.,.5)):
            square = np.clip(z,-limit,limit)**2
            values[j,:,:,k,:] = energy(square,residual,sigma,audit and j==0)
    return values


def block(r,e,audit):
    delay,err,u = record(r,e,0,0)
    residual = np.stack((err,err-.2*u*u),axis=2)
    values = scores(r,delay,residual,audit)
    if audit:
        assert np.all(sum(reject(np.roll(values[:,:1],j,axis=0)) for j in range(20)) == 1)
        assert not reject(scores(r[:1],delay[:1],np.zeros_like(residual[:1]))).any()
        for j in range(20):
            changed = np.column_stack((r[:1,:60],shift(r[:1],j,60)))
            moved = scores(changed,delay[:1],residual[:1])
            np.testing.assert_allclose(moved,np.roll(values[:,:1],-j,axis=0),atol=1e-11)
    return reject(values)


def study(x,noise):
    m = np.vstack([block(x[i:i+32],noise[i:i+32],i==0) for i in range(0,len(x),32)])
    d = m[:,1].astype(float)-m[:,1,:1]
    print("true and quadratic, raw / clip 1 / clip .5, without and with constant")
    print(m.sum(axis=0))
    print("power vs raw",d.mean(axis=0),d.std(axis=0,ddof=1)/np.sqrt(len(d)))


if __name__ == "__main__":
    r,e = sample(512,20270120)
    for scale in (.35,1.):
        for name,noise in (("shared",e*SCHEDULE),("stationary sensor",e)):
            print(scale,name)
            study(r*scale*SCHEDULE,noise)
