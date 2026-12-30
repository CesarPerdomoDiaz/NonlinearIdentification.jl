"""Paired sensitivity to unit overlap in CV and incomplete calibration."""
from itertools import combinations
from fractions import Fraction
from math import ceil
import numpy as np
from verify_unit_bands import generate, records, errors


def deletion():
    total = random_hits = worst_hits = abstain = 0
    for test in range(20):
        cal = [s for s in range(20) if s != test]
        for missing in combinations(cal, 2):
            # ceil(18 * 0.9) = 17 for the 17 remaining calibration units.
            remaining = [s for s in cal if s not in missing]
            random_hits += test <= remaining[16]
            worst_hits += test <= cal[16]
            abstain += np.isinf(sorted(remaining + [np.inf] * 2)[17])
            total += 1
    print("deletion", total, Fraction(random_hits, total), Fraction(worst_hits, total),
          Fraction(int(abstain), total))


def budget():
    # For 90% calibration with two arbitrary missing scores, find the
    # smallest n that still gives a finite bound by padding with infinity.
    rank = lambda n: ceil(Fraction(9, 10) * (n + 1))
    n = next(n for n in range(3, 100) if rank(n) <= n - 2)
    assert n == 29 and rank(n) == 27
    hits = np.zeros(3, dtype=int)
    total = 0
    for test in range(n + 1):
        cal = [s for s in range(n + 1) if s != test]
        for missing in combinations(cal, 2):
            kept = [s for s in cal if s not in missing]
            hits += [test <= cal[:-2][rank(n - 2) - 1],
                     test <= cal[:-2][rank(n) - 1],
                     test <= kept[rank(n) - 1]]
            total += 1
    print("minimum budget", n, "worst deletion: complete cases / padded, random: padded",
          [Fraction(int(h), total) for h in hits])


def compare(y, u):
    units = np.arange(12) // 2
    shifted = units.copy()
    shifted[1::2] = (units[1::2] - 1) % 6
    out = []
    for groups in (units, shifted):
        loss = np.zeros((2, 6))
        for i in range(6):
            tr, va = np.flatnonzero(groups != i), np.flatnonzero(groups == i)
            overlap = set(units[va]) & set(units[tr])
            assert len(overlap) == (0 if groups is units else 2)
            for j in range(2):
                e = errors(y[:12], u[:12], tr, va, j + 1)
                loss[j, i] = np.mean(np.sqrt(np.mean(e**2, axis=1)))
        avg = loss.mean(axis=1)
        j = int(avg[0] - avg[1] > .005)
        # Discard the extra 16 imbalance-only runs after the first four.
        err = errors(y, u, np.arange(12), np.r_[12:16, 32:108], 1+j)
        peaks = err.reshape(20, 4, 45).max(axis=(1, 2))
        radius = np.sort(peaks[:-1])[17]
        out.append([j, avg[j], np.sqrt(np.mean(err[-4]**2)), peaks[-1] <= radius])
    return np.array(out)


if __name__ == "__main__":
    deletion()
    budget()
    values = np.array([compare(y,u) for v in generate(True) for y,u in zip(*records(v))])
    assert values[:,0,0].sum() == 1187 and values[:,0,3].sum() == 3666
    diff = values[:,1] - values[:,0]
    print("changed", np.count_nonzero(diff[:,0]))
    print("quadratic, selected CV RMSE, fresh RMSE, coverage", values.mean(axis=0))
    print("changes", diff.sum(axis=0), diff.mean(axis=0), diff.std(axis=0, ddof=1)/64)
