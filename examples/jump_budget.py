"""Matched unit budgets. Run with OPENBLAS_NUM_THREADS=1."""
import numpy as np
from jump_pilot import GRID, evaluate, units, paired, screen

NAMES = ("pilot guard", "pilot four", "cal guard", "cal four", "cal minimum",
         "train guard", "train four", "train minimum")


def rank(n):
    return (9*(n+1)+9)//10 - 1  # zero based


def decide(y, u, bound):
    training = np.arange(len(y))
    scores = np.concatenate([
        evaluate(y, u, np.setdiff1d(training, fold), fold, bound, GRID)
        for fold in np.array_split(training, 4)
    ], axis=1)
    clean = scores[:, :, 2].mean(axis=1)
    robust = np.sort(scores[:, :, 0], axis=1)[:, rank(len(y))]
    guard = np.argmin(np.where(clean <= 1.10*clean.min(), robust, np.inf))
    return np.array([guard, 4, clean.argmin()])


def assess(y, u, n, start, choices, bound):
    scores = evaluate(y, u, np.arange(n), np.arange(start, 59), bound, GRID)
    radius = np.sort(scores[:, :-1, 0], axis=1)[:, rank(58-start)]
    test = scores[:, -1]
    result = np.column_stack((2*radius, test[:, 0] <= radius, test[:, 2]))
    return result[choices]


def panel(y, u, bound=0.5):
    if y.shape != (59, 129) or u.shape != y.shape:
        raise ValueError("need 59 independent units with prehistory")
    small = decide(y[:20], u[:20], bound)
    pilot = evaluate(y[:39], u[:39], np.arange(20), np.arange(20, 39),
                     bound, GRID)[:, :, 2]
    selected = [screen(k, small[-1], pilot) for k in small[:2]]
    large = decide(y[:39], u[:39], bound)
    choices = np.r_[selected, small, large]
    result = np.vstack((assess(y, u, 20, 39, selected, bound),
                        assess(y, u, 20, 20, small, bound),
                        assess(y, u, 39, 39, large, bound)))
    error = result[:, 2]
    return choices, np.column_stack((result, error > 1.10*error[[4]*5+[7]*3],
                                     error > 1.10*error[4]))


def report(rows):
    choices, metrics = (np.stack(col) for col in zip(*rows))
    assert np.isfinite(metrics).all()
    for i, label in enumerate(NAMES):
        m = metrics[:, i]
        print(label, *[round(v, 9) for v in (m[:, 0].mean(), m[:, 1].sum(),
                                            m[:, 2].mean(), *m[:, 3:].sum(axis=0))])
        if i < 2:
            distinct = choices[:, i+2] != choices[:, 4]
            keep = choices[:, i] != choices[:, 4]
            assert np.all(~keep | distinct)
            print("proposed, kept, misses on kept", distinct.sum(), keep.sum(), m[keep, 3].sum())
    for i in (1, 4, 7):
        print("pilot guard minus", NAMES[i], [paired(v) for v in
                                              (metrics[:, 0]-metrics[:, i]).T])
    d = metrics[:, 0, 0]-0.98*metrics[:, 4, 0]
    print("width minus 98% of reference", paired(d))


if __name__ == "__main__":
    import sys
    for mixed, seed in ((True, 20270101), (False, 20270102)):
        if len(sys.argv) > 1 and str(seed) != sys.argv[1]:
            continue
        print("seed", seed)
        rows = [panel(y, u) for y, u in zip(*units(256, seed, mixed=mixed, count=59))]
        report(rows[:32])
        report(rows)
