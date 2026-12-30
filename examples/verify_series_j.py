"""Independent fixed ARX reconstruction from the original R fixture, using NumPy."""
import argparse
from pathlib import Path
import numpy as np
from series_j import source


def verify(file, local=None):
    x, y = map(np.array, source(local))
    # With an intercept and unpenalized linear regressors, solving in original
    # units must give the same physical forecasts as Julia's standardized fit.
    def design(start, stop):
        target = np.arange(start + 8, stop)
        origin = target - 3
        X = np.column_stack([np.ones(len(target)), y[origin], y[origin-1]]
                            + [x[origin-j] for j in range(4)])
        return X, y[target]

    def forecast(start, stop):
        X, b = design(0, start)
        A, truth = design(start, stop)
        return A @ np.linalg.lstsq(X, b, rcond=None)[0], truth

    errors = []
    for a, b in [(100, 155), (155, 210)]:
        pred, truth = forecast(a, b)
        errors.append(np.sqrt(np.mean((pred-truth)**2)))
    print("Mean fold RMSE", np.mean(errors))
    pred, truth = forecast(210, 296)
    exported = np.loadtxt(file, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(exported[:, 0], np.arange(219, 297))
    np.testing.assert_allclose(exported[:, 1], pred, rtol=0, atol=1e-10)
    print("Maximum forecast difference", np.max(np.abs(pred-exported[:, 1])))
    for label, estimate in [("ARX", pred), ("Persistence", y[215:293])]:
        e = estimate-truth
        print(label, "RMSE, MAE, bias", np.sqrt(np.mean(e**2)), np.mean(np.abs(e)), np.mean(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    verify(args.predictions, args.source)
