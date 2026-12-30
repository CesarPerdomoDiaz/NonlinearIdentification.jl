"""Finite reference-assignment test for the fixed structural-vector example."""
import numpy as np
from feedback_noise_oracle import design, draws, whiten, project, SD, RHO, TRUTH, CUTOFF


def probabilities(stat):
    if stat.shape[0] != 20 or not np.isfinite(stat).all():
        raise ValueError("need a complete orbit of finite statistics")
    return (stat >= stat[0]).mean(axis=0)


def scores(logged, residual):
    if logged.shape[1] != 1500 or residual.shape[:2] != (len(logged), 1497):
        raise ValueError("expected the full 1500 commands and 1497 aligned residuals")
    values = []
    for shift in range(0, 1500, 75):
        log = np.roll(logged, shift, axis=1)
        z = log[:, 2:-1]
        instruments = np.stack((z, log[:, 1:-2], log[:, :-3], z*z, np.ones_like(z)), axis=2)
        m = project(np.concatenate((instruments, residual), axis=2))
        values.append((m*m).sum(axis=1))
    return np.stack(values)


def block(r, e, contamination, audit=False):
    v, logged = design(r, e, 1, contamination)
    error = v[:, :, 8] - v[:, :, 5:8] @ TRUTH
    residual = np.stack((error, error-.1*v[:, :, 6]), axis=2)
    orbit = scores(logged, residual)
    full = np.concatenate((v[:, :, :5], residual), axis=2)
    np.testing.assert_allclose(orbit[0], (project(full)**2).sum(axis=1), atol=1e-12)
    if audit:
        p = []
        for j in range(20):
            shifted = scores(np.roll(logged[:1], 75*j, axis=1), residual[:1])
            np.testing.assert_allclose(shifted, np.roll(orbit[:, :1], -j, axis=0), atol=1e-12)
            p.append(probabilities(shifted))
        np.testing.assert_array_equal((np.stack(p) <= .05).sum(axis=0), [[1, 1]])
        assert np.all(probabilities(np.ones_like(orbit)) == 1.)
    oracle = (project(whiten(full))**2).sum(axis=1) > CUTOFF
    return np.column_stack((probabilities(orbit) <= .05, oracle))


if __name__ == "__main__":
    r, noise = draws(512, 1500, 20270107)
    e = SD*noise
    for t in range(1, 1500):
        e[:, t] = RHO*e[:, t-1]+np.sqrt(1-RHO**2)*e[:, t]
    for scale, contamination in ((1, 0), (.01, 0), (1, 2)):
        rows = np.vstack([block(scale*r[i:i+32], e[i:i+32], contamination,
                                i == 0 and scale == 1 and contamination == 0)
                          for i in range(0,512,32)])
        diff = rows[:, :2].astype(float)-rows[:, 2:]
        print(scale, contamination, "reference then oracle", rows.sum(axis=0),
              "difference", diff.mean(axis=0), "SE", diff.std(axis=0, ddof=1)/np.sqrt(len(rows)))
