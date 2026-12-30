"""Instrument delay search under a fixed structural null. Use one BLAS thread."""
import numpy as np
from feedback_blocks import sample, SCHEDULE, rotate
from feedback_noise_oracle import design, project, TRUTH


def decisions(values):
    # axes: assignment, panel, candidate vector, delay
    if values.shape[0] != 20 or values.shape[2:] != (2,8) or not np.isfinite(values).all():
        raise ValueError("need a complete search for every assignment")
    winner = values[0].argmax(axis=-1)
    frozen = np.take_along_axis(values, winner[None, :, :, None], axis=-1)[..., 0]
    scores = np.stack((values[..., 0], frozen, values.max(axis=-1)), axis=-1)
    reject = (scores[0] > scores[1:]).all(axis=0)
    assert np.all(~reject[..., 2] | reject[..., 1])
    return reject, winner


def energies(r, e, delay=0, delays=tuple(range(0,24,3))):
    if delay < 0 or delay > 21 or any(k < 0 or k > 21 for k in delays):
        raise ValueError("outside the common warm-up")
    applied = np.zeros_like(r)
    applied[:, delay:] = r[:, :r.shape[1]-delay]
    v, _ = design(applied, e, 1, 0)
    error = v[:, 21:, 8]-v[:, 21:, 5:8] @ TRUTH
    np.testing.assert_allclose(error, e[:, 24:]-.65*e[:, 23:-1], atol=2e-15, rtol=0)
    residual = np.stack((error, error-.1*v[:, 21:, 6]), axis=2)
    values = np.empty((20, len(r), 2, len(delays)))
    for j in range(20):
        log = rotate(r,j)
        for k, lag in enumerate(delays):
            start = 23-lag
            z, prev, prev2 = (log[:, i:i+1476] for i in (start, start-1, start-2))
            iv = np.stack((z,prev,prev2,z*z,np.ones_like(z)),axis=2)
            p = project(np.concatenate((iv,residual),axis=2))
            values[j, :, :, k] = (p*p).sum(axis=1)
    return values


def block(r, e, audit):
    values = energies(r, e)
    if audit:
        checks = [decisions(np.roll(values[:, :1], j, axis=0))[0] for j in range(20)]
        counts = np.sum(checks, axis=0)[0]
        np.testing.assert_array_equal(counts[:, [0,2]], np.ones((2,2)))
        assert not decisions(np.ones_like(values))[0].any()
        print("rotated rejections", counts)
    return decisions(values)


if __name__ == "__main__":
    r, e = sample(512, 20270111)
    for name,x,y in (("strong",r,e), ("both",r*SCHEDULE,e*SCHEDULE)):
        rows = [block(x[i:i+32], y[i:i+32], i == 0) for i in range(0,len(r),32)]
        reject, winners = (np.vstack(v) for v in zip(*rows))
        delta = reject.astype(float)-reject[:,:,1:2]
        print(name, "fixed, frozen, reselected", reject.sum(axis=0),
              "chose zero", (winners == 0).sum(axis=0))
        print("difference", delta.mean(axis=0), "SE", delta.std(axis=0,ddof=1)/np.sqrt(len(r)))
