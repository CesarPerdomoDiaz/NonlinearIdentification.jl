"""Assignment controls for a fixed closed-loop vector. Set OPENBLAS_NUM_THREADS=1."""
import numpy as np
from feedback_noise_oracle import design, draws, project, SD, RHO, TRUTH
from feedback_reference_test import probabilities, scores

SCHEDULE = np.repeat([1., .1, .1, .1, .1], 300)


def rotate(logged, j):
    return np.roll(logged.reshape(-1, 5, 300), 15*j, axis=2).reshape(logged.shape)


def blocked(logged, residual):
    values = []
    for j in range(20):
        log = rotate(logged, j)
        z = log[:, 2:-1]
        iv = np.stack((z, log[:, 1:-2], log[:, :-3], z*z, np.ones_like(z)), axis=2)
        m = project(np.concatenate((iv, residual), axis=2))
        values.append((m*m).sum(axis=1))
    return np.stack(values)


def block(r, e, contamination=0, audit=False):
    v, logged = design(r, e, 1, contamination)
    error = v[:, :, 8] - v[:, :, 5:8] @ TRUTH
    np.testing.assert_allclose(error, e[:, 3:]-TRUTH[0]*e[:, 2:-1], atol=2e-15, rtol=0)
    residual = np.stack((error, error-.1*v[:, :, 6]), axis=2)
    raw, local = scores(logged, residual), blocked(logged, residual)
    np.testing.assert_array_equal(raw[0], local[0])
    if audit:
        for j in range(20):
            orbit = blocked(rotate(logged[:1], j), residual[:1])
            np.testing.assert_array_equal(orbit, np.roll(local[:, :1], -j, axis=0))
        assert np.all(probabilities(np.ones_like(local)) == 1.)
    return np.column_stack([np.rint(20*probabilities(t)).astype(int) for t in (raw, local)])


def sample(count, seed):
    r, noise = draws(count, 1500, seed)
    e = SD*noise
    for t in range(1, 1500):
        e[:, t] = RHO*e[:, t-1]+np.sqrt(1-RHO**2)*e[:, t]
    return r, e


def study():
    r, e = sample(512, 20270108)
    for name, ref, sensor in (("constant", r, e), ("reference", r*SCHEDULE, e),
                              ("both", r*SCHEDULE, e*SCHEDULE)):
        ranks = np.vstack([block(ref[i:i+32], sensor[i:i+32], audit=i == 0)
                           for i in range(0,len(r),32)])
        reject = ranks == 1
        diff = reject[:, 2:].astype(float)-reject[:, :2]
        print(name, "global then blocked", reject.sum(axis=0), "paired", diff.mean(axis=0),
              "SE", diff.std(axis=0,ddof=1)/np.sqrt(len(r)))
        print("first32", ranks[:32].sum(axis=0), reject[:32].sum(axis=0))


if __name__ == "__main__":
    study()
