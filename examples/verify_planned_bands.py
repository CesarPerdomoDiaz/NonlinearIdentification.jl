"""Exact and Monte Carlo checks for calibration with a fixed unit roster."""
from fractions import Fraction
from math import ceil, comb, sqrt

import numpy as np


LEVEL = Fraction(9, 10)
PANELS = 200_000


def exact(n, mechanism):
    rank = ceil(LEVEL * (n + 1))
    # m is the number of observable unit maxima. Conditional on m they
    # are iid U(0, upper) for these two mechanisms, with different upper.
    p = Fraction(1) if mechanism == "complete" else LEVEL
    upper = LEVEL if mechanism == "tail" else Fraction(1)
    issue = hit = Fraction(0)
    for m in range(rank, n + 1):
        mass = comb(n, m) * p**m * (1 - p)**(n - m)
        issue += mass
        hit += mass * upper * rank / (m + 1)
    return issue, 1 - issue, issue - hit, hit / issue


def simulate(n, rng):
    k = ceil(LEVEL * (n + 1))
    counts = {name: [0, 0] for name in ("complete", "random", "tail")}
    for _ in range(PANELS // 1000):
        scores = rng.random((1000, n))
        fresh = rng.random(1000)
        random_loss = rng.random(scores.shape) < 0.1
        base = np.partition(scores, k - 1, axis=1)[:, k - 1]
        for name, mask in (("complete", False), ("random", random_loss), ("tail", scores > 0.9)):
            padded = np.where(mask, np.inf, scores)
            cutoff = np.partition(padded, k - 1, axis=1)[:, k - 1]
            assert np.all(cutoff >= base)
            finite = np.isfinite(cutoff)
            counts[name][0] += int(finite.sum())
            counts[name][1] += int((finite & (fresh > cutoff)).sum())
    return counts


if __name__ == "__main__":
    rng = np.random.Generator(np.random.PCG64(20261219))
    print("n mechanism issued misses | issue abstain joint_miss covered_if_issued")
    for n in (19, 29):
        for mechanism, (issued, missed) in simulate(n, rng).items():
            expected = exact(n, mechanism)
            empirical = (issued / PANELS, 1 - issued / PANELS,
                         missed / PANELS, 1 - missed / issued)
            for estimate, truth, size in zip(empirical, expected, (PANELS, PANELS, PANELS, issued)):
                p = float(truth)
                assert abs(estimate - p) <= 6 * sqrt(p * (1 - p) / size) + 1 / size
            assert expected[2] <= 1 - LEVEL
            print(n, mechanism, issued, missed, *(f"{float(x):.8f}" for x in expected))
        assert exact(n, "tail")[3] == LEVEL * exact(n, "random")[3] < LEVEL
