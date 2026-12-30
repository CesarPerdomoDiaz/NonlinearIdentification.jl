"""Exploratory paired decomposition on the same panels as jump_budget.py."""
import numpy as np
from jump_budget import decide, screen, evaluate, units, GRID, paired, rank


def decompose(y, u, bound=0.5):
    guard, _, ref = decide(y[:20], u[:20], bound)
    # The model path is frozen. Select using only the first 19 clean errors.
    scores = evaluate(y, u, np.arange(20), np.arange(20, 59), bound, GRID)
    chosen = screen(guard, ref, scores[:, :19, 2])

    def metrics(k, start):
        cal = scores[k, start:-1, 0]
        radius = np.sort(cal)[rank(len(cal))]
        return np.array([2*radius, scores[k, -1, 0] <= radius, scores[k, -1, 2]])

    screened = metrics(chosen, 19)
    idle = metrics(ref, 19)
    expanded = metrics(ref, 0)
    if chosen == ref:
        np.testing.assert_array_equal(screened, idle)
    assert idle[2] == expanded[2]
    return screened, idle, expanded


def report(rows):
    s, i, e = (np.stack(col) for col in zip(*rows))
    np.testing.assert_allclose(s-e, (s-i)+(i-e), atol=1e-14)
    for label, m in (("screened", s), ("idle", i), ("expanded", e)):
        print(label, m[:, 0].mean(), m[:, 1].sum(), m[:, 2].mean())
    for label, d in (("selection", s-i), ("calibration size", i-e), ("total", s-e)):
        print(label, [paired(v) for v in d.T])


if __name__ == "__main__":
    for mixed, seed in ((True, 20270101), (False, 20270102)):
        print("seed", seed)
        report([decompose(y, u) for y, u in zip(*units(256, seed, mixed=mixed, count=59))])
