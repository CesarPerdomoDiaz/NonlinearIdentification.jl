"""Rebuild the four-step mirror design directly from the pinned CubeSpec arrays.

M. Floren et al., KU Leuven, CC BY 4.0. See benchmarks/SOURCES.md.
"""
import argparse
import hashlib
import io
from pathlib import Path
import tomllib

import numpy as np


PINS = tomllib.loads((Path(__file__).resolve().parents[1] /
                      "benchmarks/sources.toml").read_text(encoding="utf-8"))


def windows(root, amplitude, split):
    nr = 6 if split == "train" else 3

    def load(signal):
        name = f"{signal}_{amplitude}_{split}.npy"
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != PINS[name]["sha256"]:
            raise ValueError(f"{name} failed its SHA-256 check")
        a = np.load(io.BytesIO(raw), allow_pickle=False)
        if a.shape != (8192, 3, nr, 2):
            raise ValueError(f"{name} has unexpected dimensions")
        return a

    u, y = load("u"), load("y") * 1e6
    origins = np.arange(2, 8192 - 4)
    for r in range(nr):
        for p in (0, 1):
            X = np.column_stack([np.ones(len(origins))]
                                + [y[origins-j, :, r, p] for j in range(3)]
                                + [u[origins-j, :, r, p] for j in range(2)])
            yield f"{split}_r{r+1}_p{p+1}", X, y[origins + 4, :, r, p], y[origins, :, r, p]


def verify(root, predictions):
    train = list(windows(root, "100mV", "train"))
    X, y = (np.vstack([row[i] for row in train]) for i in (1, 2))
    b, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank != 16 or X.shape != (98232, 16):
        raise ValueError("unexpected mirror design")
    for amp in ("100mV", "200mV", "300mV"):
        errors, difference = [], 0.0
        for label, x, truth, persistence in windows(root, amp, "test"):
            path = predictions / f"{amp}_{label}.f64"
            exported = np.fromfile(path, dtype="<f8").reshape(8186, 3)
            reference = x @ b
            np.testing.assert_allclose(exported, reference, rtol=0, atol=1e-8, equal_nan=False)
            difference = max(difference, np.max(np.abs(exported - reference)))
            errors.append(np.sqrt(np.mean((np.stack([persistence, reference]) - truth)**2, axis=1)))
        print(amp, "mean persistence and model RMSE", np.mean(errors, axis=(0, 2)),
              "max forecast difference", difference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    verify(args.data, args.predictions)
