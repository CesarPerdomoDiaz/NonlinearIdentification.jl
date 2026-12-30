"""Prespecified and adaptive delay tests under reference transport latency."""
import numpy as np
from feedback_delay_search import energies, decisions, sample, SCHEDULE


def compare(r, e, delay):
    delays = (*range(0,24,3),13)
    v = energies(r, e, delay, delays)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite projected statistic")
    statistics = np.stack((v[...,0],v[...,delays.index(delay)],
                           v[..., :8].max(axis=-1),v.max(axis=-1)),axis=-1)
    reject = (statistics[0] > statistics[1:]).all(axis=0)
    np.testing.assert_array_equal(reject[...,2], decisions(v[..., :8])[0][...,2])
    return reject


if __name__ == "__main__":
    r, e = sample(512, 20270112)
    for name,x,y in (("strong",r,e), ("both",r*SCHEDULE,e*SCHEDULE)):
        for delay in (12,13):
            reject = np.vstack([compare(x[i:i+32], y[i:i+32], delay)
                                for i in range(0,len(r),32)])
            delta = reject.astype(float)-reject[:,:,1:2]
            print(name, delay, "zero, actual, eight, nine", reject.sum(axis=0))
            print("difference vs actual",delta.mean(axis=0),"SE",delta.std(axis=0,ddof=1)/np.sqrt(len(r)))
