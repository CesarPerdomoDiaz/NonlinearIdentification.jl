"""Condition on an independent prefix of the assigned sequence in each run."""
import numpy as np
from feedback_delay_pilot import sample, SCHEDULE, DELAYS, design, reject
from feedback_noise_oracle import project


def select(ref, command):
    x = np.stack([ref[:, 21-k:60-k] for k in DELAYS], axis=2)
    u = command[:, 21:60]
    x = x-x.mean(axis=1, keepdims=True)
    u = u-u.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(x, axis=1)*np.linalg.norm(u, axis=1)[:,None]
    if not np.isfinite(denom).all() or np.any(denom <= 0):
        raise ValueError("unexcited prefix")
    return np.asarray(DELAYS)[np.argmax(abs((x*u[:,:,None]).sum(axis=1))/denom,axis=1)]


def shift(r, j, start):
    high = np.roll(r[:, start:300], j*((300-start)//20), axis=1)
    low = np.roll(r[:,300:].reshape(-1,4,300), 15*j, axis=2)
    return np.column_stack((high, low.reshape(len(r),-1)))


def scores(ref, residual, start, delay):
    # Rebuild lags on the suffix only. Inputs in the first 24 samples
    # of the suffix supply history but none supplies an earlier target.
    times = np.arange(23, 1499-start)[None,:]-np.asarray(delay).reshape(-1,1)
    rows = np.arange(len(ref))[:,None]
    out = []
    for j in range(20):
        log = shift(ref, j, start)
        z, p, q = (log[rows,times-k] for k in range(3))
        iv = np.stack((z,p,q,z*z,np.ones_like(z)),axis=2)
        m = project(np.concatenate((iv, residual[:,start:]),axis=2))
        out.append((m*m).sum(axis=1))
    return np.stack(out)


def record(r, e, delay, audit=False):
    applied = np.zeros_like(r)
    applied[:,delay:] = r[:,:r.shape[1]-delay]
    v, _ = design(applied,e,1,0)
    command = np.pad(v[:,:,6], ((0,0),(2,1)))
    chosen = select(r, command)
    if audit:
        rp, up = r.copy(), command.copy()
        rp[:,60:] = up[:,60:] = np.nan
        np.testing.assert_array_equal(chosen, select(rp,up))
        for j in range(20):
            changed = np.column_stack((r[:,:60],shift(r,j,60)))
            np.testing.assert_array_equal(select(changed,command), chosen)
            np.testing.assert_array_equal(shift(changed,20-j,60), r[:,60:])
    error = v[:,21:,8] - v[:,21:,5:8] @ np.array([.65,.7,.08])
    np.testing.assert_allclose(error,e[:,24:]-.65*e[:,23:-1],atol=2e-15,rtol=0)
    residual = np.stack((error,error-.1*command[:,23:-1]),axis=2)
    local = scores(r,residual,60,chosen)
    truth = scores(r,residual,60,delay)
    full = scores(r,residual,0,delay)
    ok = chosen == delay
    np.testing.assert_allclose(local[:,ok], truth[:,ok], atol=1e-12)
    return np.stack((local, truth, full),axis=-1), ok


def panels(r, e, audit):
    first, ok1 = record(r[::2],e[::2],12,audit)
    results = []
    for lag in (12,0):
        second, ok2 = record(r[1::2],e[1::2],lag,audit)
        tests = np.stack((second,first+second),axis=2)
        if audit:
            counts = sum(reject(np.roll(tests[:,:1], j, axis=0)) for j in range(20))
            assert np.all(counts == 1)
        results.append((reject(tests),ok1,ok2))
    return results


def report(rows):
    for lag, batch in zip((12,0), zip(*rows)):
        tests, ok1, ok2 = [np.concatenate(v) for v in zip(*batch)]
        print("delay",lag,"correct",ok1.sum(),ok2.sum(),"second / both, null / shifted, selected / true suffix / true full")
        print(tests.sum(axis=0))
        diff = tests[:,:,1,:2].astype(float)-tests[:,:,1,2:3]
        print("power vs full",diff.mean(axis=0),diff.std(axis=0,ddof=1)/np.sqrt(len(diff)))


if __name__ == "__main__":
    r,e = sample(1024,20270114)
    for scale in (.35,1.):
        print("SD",scale)
        report([panels(scale*r[i:i+64]*SCHEDULE, e[i:i+64]*SCHEDULE, i==0)
                for i in range(0,len(r),64)])
