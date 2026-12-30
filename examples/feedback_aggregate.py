"""Aggregate prespecified reference scores symmetrically over the orbit."""
import numpy as np
from feedback_saturation import scores, record, sample, SCHEDULE, reject


def aggregate(values):
    if values.shape[0] != 20 or values.shape[-1] != 2 or not np.isfinite(values).all():
        raise ValueError("two finite scores for each of twenty assignments required")
    # Sort before accumulating so an orbit rotation cannot change rounding.
    ordered = np.sort(values, axis=0)
    center, sd = ordered.mean(axis=0), ordered.std(axis=0)
    variable = (ordered[0] != ordered[-1]) & (sd>0)
    z = np.divide(values-center, sd, out=np.zeros_like(values), where=variable)
    return np.stack((values[...,0], values[...,1], values.max(axis=-1),
                     values.sum(axis=-1), z.max(axis=-1)), axis=-1)


def block(r,e,audit):
    delay,err,u = record(r,e,0,0)
    residual = np.stack((err,err-.2*u*u),axis=2)
    values = scores(r,delay,residual)[:,:,:,1:,0]
    stats = aggregate(values)
    if audit:
        sums = 0
        for j in range(20):
            moved = aggregate(np.roll(values[:,:1], j, axis=0))
            np.testing.assert_array_equal(moved, np.roll(stats[:,:1], j, axis=0))
            sums += reject(moved).astype(int)
        assert np.all(sums == 1)
        assert not reject(aggregate(np.full_like(values,.1))).any()
    return reject(stats)


def study(x,noise):
    m = np.vstack([block(x[i:i+32],noise[i:i+32],i==0) for i in range(0,len(x),32)])
    d = m[:,1].astype(float)-m[:,1,:1]
    print("clip 1, clip .5, max, sum, standardized max",m.sum(axis=0))
    print("power vs 1",d.mean(axis=0),d.std(axis=0,ddof=1)/np.sqrt(len(d)))


if __name__ == "__main__":
    r,e = sample(512,20270121)
    for scale in (.35,1.):
        for name,noise in (("shared",e*SCHEDULE),("stationary sensor",e)):
            print(scale,name)
            study(r*scale*SCHEDULE,noise)
