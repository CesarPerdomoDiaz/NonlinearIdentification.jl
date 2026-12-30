"""Rotate the sensor release schedule on paired synthetic trajectories."""
import numpy as np
from scipy.signal import lfilter


def trajectory(rng):
    u, v = rng.uniform(-1, 1, (2, 4096, 2)).transpose(2, 0, 1)
    noise = lfilter([0.03], [1., -0.8], v, axis=1)
    gain = np.full_like(u, 0.65)
    gain[1, 2048:] = -0.45
    y = (0.1 + gain[:, 5:] * u[:, 2:-3] - 0.2 * u[:, 1:-4]
         + 0.3 * u[:, :-5]**2 + noise[:, 5:])
    x = np.stack((np.ones_like(y), u[:, 2:-3], u[:, 1:-4], u[:, :-5]**2), axis=-1)
    return x.reshape(-1, 4), y.ravel()


def compare(x, y, decay, spot_check):
    # For prefix ending at acquisition k of record two the final
    # zero-based regression row index is (4096 - 5) + k - 6.
    base = 4096 - 5 - 6
    target = np.arange(2049, 2177)
    origin = target - 3
    lag = (origin[None, :] - np.arange(32)[:, None]) % 32
    last = base + np.vstack((origin, origin - lag))
    moments = x[:, :, None] * np.column_stack((x, y))[:, None, :]
    accum = lfilter([1.], [1., -decay], moments, axis=0)
    used, where = np.unique(last.ravel(), return_inverse=True)
    coef = np.linalg.solve(accum[used, :, :4], accum[used, :, 4:])[:, :, 0]
    if spot_check:
        for i in range(len(used)):
            n = used[i] + 1
            w = decay ** (np.arange(n-1, -1, -1) / 2)
            ref = np.linalg.lstsq(x[:n] * w[:, None], y[:n] * w, rcond=None)[0]
            np.testing.assert_allclose(coef[i], ref, rtol=0, atol=1e-10)
    fitted = coef[where.reshape(last.shape)]
    pred = np.einsum("ijk,jk->ij", fitted, x[base + target])
    return np.sqrt(np.mean((pred - y[base + target])**2, axis=1))


if __name__ == "__main__":
    rng = np.random.Generator(np.random.PCG64(20261222))
    draws = [trajectory(rng) for _ in range(64)]
    for decay in (1., 0.98):
        values = np.array([compare(x, y, decay, i == 0) for i, (x, y) in enumerate(draws)])
        diff = values[:, 1:] - values[:, :1]
        paired = diff.mean(axis=1)
        means = diff.mean(axis=0)
        print("decay, immediate, delayed, difference, paired SE, min/max phase means")
        print(decay, values[:, 0].mean(), values[:, 1:].mean(),
              paired.mean(), paired.std(ddof=1) / np.sqrt(len(paired)), means.min(), means.max())
