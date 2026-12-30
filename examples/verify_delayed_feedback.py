"""Independent delivered-prefix regression for delayed_feedback.jl. Requires NumPy."""
import sys
import numpy as np


def data():
    z = np.arange(1, 16 * 768 * 2 + 1, dtype=np.uint64)
    z = z * np.uint64(0x9E3779B97F4A7C15) + np.uint64(20261223)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    draws = ((z ^ (z >> 31)) >> 11).astype(float).reshape(16, 768, 2) / 2**52 - 1
    # Keep index zero as explicit prehistory.
    y = np.zeros((16, 769))
    u = np.zeros_like(y)
    for k in range(1, 769):
        v, r = draws[:, k-1].T
        x = u[:, max(0, k-3)]
        y[:, k] = 0.92*y[:, k-1] + 0.30*x + 0.12*x**2 + 0.12*v
        u[:, k] = np.clip(0.8*r - 0.35*y[:, k//8*8], -1, 1)
    return y, u


def block_forecasts(y, u):
    origins = np.arange(8, 766)
    inputs = u[origins[:, None] - np.arange(8)]
    common = np.column_stack((np.ones(len(inputs)), inputs, inputs**2))
    predictions = np.empty((79, 8, 3))
    for age in range(8):
        x = np.column_stack((common, y[origins-age]))
        for i, d in enumerate(range(128, 760, 8)):
            rows = d - 10
            coef, _, rank, _ = np.linalg.lstsq(x[:rows], y[11:d+1], rcond=None)
            assert rank == 18
            # age 0 at t>d is intentionally invalid. It never feeds another fit.
            if age in (0, 7):
                predictions[i, :, 0 if age == 7 else 2] = x[d-8:d] @ coef
            predictions[i, age, 1] = x[d-8+age] @ coef
    return predictions.reshape(-1, 3)


if __name__ == "__main__":
    outputs, inputs = data()
    preds = np.stack([block_forecasts(y, u) for y, u in zip(outputs, inputs)])
    np.testing.assert_allclose(preds[:, ::8, 1], preds[:, ::8, 2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(preds[:, 7::8, 0], preds[:, 7::8, 1], atol=1e-12, rtol=0)
    err = preds - outputs[:, 131:763, None]
    rmse = np.sqrt(np.mean(err**2, axis=1))
    release = np.sqrt(np.mean(err[:, ::8]**2, axis=1))
    np.set_printoptions(precision=13)
    print("mean RMSE: fixed, clock, invalid", rmse.mean(axis=0))
    print("release only", release.mean(axis=0))
    for j in (0, 2):
        delta = rmse[:, j] - rmse[:, 1]
        print(j, "minus clock, paired SE", delta.mean(), delta.std(ddof=1)/4)
    print("age-specific mean RMSE")
    print(np.sqrt(np.mean(err.reshape(16, 79, 8, 3)**2, axis=1)).mean(axis=0))
    digest = 0
    for run, panel in enumerate(preds, 1):
        for t, values in enumerate(panel, 128):
            for v in (run, t+3, t//8*8-10, *np.rint(values * 1e7)):
                digest = (digest * 131 + int(v)) % 2**64
    print("checksum", hex(digest))
    if len(sys.argv) > 1:
        ref = np.loadtxt(sys.argv[1], delimiter=",")
        t = np.tile(np.arange(128, 760), 16)
        np.testing.assert_array_equal(ref[:, 0], np.repeat(np.arange(1, 17), 632))
        np.testing.assert_array_equal(ref[:, 1], t + 3)
        np.testing.assert_array_equal(ref[:, 2], t//8*8 - 10)
        np.testing.assert_allclose(ref[:, 3:], preds.reshape(-1, 3), atol=1e-10, rtol=0)
        print("max absolute difference", abs(ref[:, 3:] - preds.reshape(-1, 3)).max())
