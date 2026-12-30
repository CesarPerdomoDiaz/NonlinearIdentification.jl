"""Fresh panel control for the finite-sample rank of a 90% band."""
import sys
import numpy as np
from jump_budget import GRID, decide, evaluate, units, screen, paired, rank


def metrics(scores, k, order):
    cal = scores[k, :-1, 0]
    if not 1 <= order <= len(cal):
        raise ValueError("invalid calibration rank")
    radius = np.sort(cal)[order-1]
    test = scores[k, -1]
    return np.array([2*radius, test[0] <= radius, test[2]])


def check_ranks():
    # Exhaust every assignment of one unit to test, including conservative ties.
    for n, lower, upper, prob in ((19, 18, 18, 0.), (29, 27, 27, 0.), (38, 35, 36, .1)):
        assert upper == rank(n)+1
        for ties in (False, True):
            values = np.arange(n+1, dtype=float)
            if ties:
                values //= 6
            hits = []
            for j in range(n+1):
                scores = np.zeros((1, n+1, 3))
                scores[0, :, 0] = np.roll(values, j)
                low, high = (metrics(scores, 0, k) for k in (lower, upper))
                hits.append((1-prob)*low[1] + prob*high[1])
            if ties:
                assert np.mean(hits) >= .9-1e-14
            else:
                np.testing.assert_allclose(np.mean(hits), .9, rtol=0, atol=1e-14)


def panel(y, u):
    guard, _, ref = decide(y[:20], u[:20], 0.5)
    scores = evaluate(y, u, np.arange(20), np.arange(20, 59), 0.5, GRID)
    chosen = screen(guard, ref, scores[:, :19, 2])
    screened = metrics(scores[:, 19:], chosen, 18)
    low = metrics(scores, ref, 35)
    high = metrics(scores, ref, 36)
    assert np.all(low <= high)
    # Expectation over a single independent rank draw for the whole unit.
    randomized = .9*low + .1*high
    rows = [screened, randomized, high]
    for n in (29, 39):
        k = decide(y[:n], u[:n], 0.5)[-1]
        complete = evaluate(y, u, np.arange(n), np.arange(n, 59), 0.5, GRID)
        rows.append(metrics(complete, k, rank(58-n)+1))
    return np.stack(rows)


def report(rows):
    assert np.isfinite(rows).all()
    for name, result in zip(("pilot", "random", "ceil", "29/29", "39/19"), rows.mean(axis=0)):
        print(name, *result)
    for i in (0, 2, 3, 4):
        print(i, "minus random", [paired(v) for v in (rows[:, i]-rows[:, 1]).T])


if __name__ == "__main__":
    check_ranks()
    for mixed, seed in ((True, 20270103), (False, 20270104)):
        if len(sys.argv) > 1 and str(seed) != sys.argv[1]:
            continue
        print("seed", seed)
        data = units(256, seed, mixed=mixed, count=59)
        report(np.stack([panel(y, u) for y, u in zip(*data)]))
