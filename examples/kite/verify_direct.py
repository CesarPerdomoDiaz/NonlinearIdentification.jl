"""Independent check of the development-only one-second kite example.

Uses NumPy and the attributed, bundled development CSV only. Reconstructs
the trials and all three fits without reading any Julia model parameters.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def trials():
    source = Path(__file__).with_name("reelout_01_55.csv")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != "7c47b6294150a371a5214c81bbf4c062c0bb95fe03289b9b6211ac9c883279e5":
        raise ValueError("unexpected development extract")
    data = np.loadtxt(source, delimiter=",", skiprows=1, usecols=(0, 2, 3, 4))
    for cycle in range(1, 56):
        _, heading, steering, speed = data[data[:, 0] == cycle].T
        delta = np.diff(heading)
        rate = np.r_[np.nan, np.arctan2(np.sin(delta), np.cos(delta)) / 0.1]
        origin = np.arange(19, len(rate) - 10)  # zero based
        v = speed[origin]
        cols = [np.ones_like(v), v]
        for lag in range(10):
            s = steering[origin - lag] / 100
            cols.extend((s, v * s, v * s * np.abs(s)))
        cols.extend(rate[origin - lag] for lag in range(10))
        yield np.column_stack(cols), rate[origin + 10], origin


def support(x, y):
    """Greedy reduction of residual sum of squares via fresh projection."""
    chosen = []
    remaining = list(range(x.shape[1]))
    for _ in range(8):
        design = x[:, chosen]
        residuals = x[:, remaining]
        if chosen:
            residuals -= design @ np.linalg.lstsq(design, residuals, rcond=None)[0]
        gains = np.abs(y @ residuals) / np.linalg.norm(residuals, axis=0)
        chosen.append(remaining.pop(int(np.argmax(gains))))
    return chosen


def check(directory):
    data = list(trials())
    x = np.vstack([a for a, _, _ in data[:40]])
    y = np.concatenate([b for _, b, _ in data[:40]])
    models = [[1, 3, 32], support(x, y), list(range(42))]
    coeffs = [np.linalg.lstsq(x[:, i], y, rcond=None)[0] for i in models]
    rows, errors = [], []
    for cycle, (a, b, origin) in enumerate(data[40:], 41):
        forecast = np.column_stack([a[:, i] @ c for i, c in zip(models, coeffs)])
        rows.append(np.column_stack((np.full_like(origin, cycle), origin + 1,
                                     origin + 11, forecast)))
        errors.append(np.sqrt(np.mean((b[:, None] - forecast) ** 2, axis=0)))
    reference = np.vstack(rows)
    exported = np.loadtxt(directory / "predictions.csv", delimiter=",", skiprows=1)
    np.testing.assert_equal(exported.shape, (12686, 6))
    np.testing.assert_array_equal(exported[:, :3], reference[:, :3])
    np.testing.assert_allclose(exported[:, 3:], reference[:, 3:], rtol=0, atol=1e-10,
                               equal_nan=False)
    print("Maximum absolute differences (law, sparse, dense)",
          np.abs(exported[:, 3:] - reference[:, 3:]).max(axis=0))
    print("Mean cycle RMSE (rad/s)", np.mean(errors, axis=0))
    print("Cycles with lower dense than sparse RMSE",
          np.sum(np.array(errors)[:, 2] < np.array(errors)[:, 1]), "of 15")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
