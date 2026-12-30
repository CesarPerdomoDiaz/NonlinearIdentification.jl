"""Compute the table of offset_table.jl with NumPy alone and compare it with offset_table.csv.

    python examples/verify_offset_table.py
"""
import csv
from pathlib import Path

import numpy as np

HORIZON = HOLD = 4


def draws(seed, n):
    x, out = seed, []
    for _ in range(n):
        x = (1103515245 * x + 12345) % 2**31
        out.append(x / 2**30 - 1)
    return np.array(out)


def record(seed, n=600):
    u, noise = np.repeat(draws(seed, n // HOLD), HOLD), draws(seed + 1, n)
    y, position, speed = np.zeros(n), 0.0, 0.0
    for k in range(n):
        y[k] = position + 0.05 * noise[k]
        position, speed = position + speed, 0.8 * speed + 0.5 * u[k]
    return y, u


def design(y, u):
    """Rows of all origins with one earlier sample, and the outputs HORIZON samples later."""
    o = np.arange(1, len(y) - HORIZON)
    return o, np.column_stack([np.ones(len(o)), y[o], y[o - 1], u[o], u[o - 1]]), y[o + HORIZON]


training = [design(*record(seed)) for seed in (11, 21, 31)]
coefficients = np.linalg.lstsq(np.vstack([t[1] for t in training]),
                               np.concatenate([t[2] for t in training]), rcond=None)[0]
y, u = record(41)
origin, X, target = design(y, u)
errors = [X @ coefficients - target, y[origin] - target,
          y[origin] + HORIZON * (y[origin] - y[origin - 1]) - target]

with open(Path(__file__).with_name("offset_table.csv"), newline="") as f:
    stored = list(csv.reader(f))[1:]
assert [row[0] for row in stored] == ["all", "0", "1", "2", "3"]
for name, count, *values in stored:
    use = np.ones(len(origin), bool) if name == "all" else origin % HOLD == int(name)
    own = [f(e[use]) for e in errors
           for f in (lambda e: np.sqrt(np.mean(e**2)), lambda e: np.percentile(np.abs(e), 99))]
    assert int(count) == use.sum()
    np.testing.assert_allclose(np.array(values, float), own, rtol=1e-9)
    print(name, count, *(f"{v:.3f}" for v in own))
print("The stored table agrees.")
