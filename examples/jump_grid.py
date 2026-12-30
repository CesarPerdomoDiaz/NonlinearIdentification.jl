"""Matched sensitivity to adding the four-term model. NumPy only."""
import numpy as np
from verify_jump_selection import SIZES, evaluate, units, paired

GRID = tuple(range(6))


def choose(scores, grid):
    rmse = scores[list(grid), :, 2].mean(axis=1)
    robust = np.sort(scores[list(grid), :, 0], axis=1)[:, 17]
    eligible = rmse <= 1.10*rmse.min()
    return grid[np.argmin(np.where(eligible, robust, np.inf))], grid[np.argmin(rmse)]


def experiment(y, u, bound):
    inner = []
    for valid in np.arange(20).reshape(4, 5):
        train = np.setdiff1d(np.arange(20), valid)
        inner.append(evaluate(y, u, train, valid, bound, GRID))
    scores = np.concatenate(inner, axis=1)
    old, old_min = choose(scores, SIZES)
    new, new_min = choose(scores, GRID)
    decisions = np.array([old, new, 4, old_min, new_min])
    evaluation = evaluate(y, u, np.arange(20), np.arange(20, 40), bound, GRID)
    radius = np.sort(evaluation[:, :-1, 0], axis=1)[:, 17]
    test = evaluation[:, -1]
    metrics = np.column_stack((2*radius, test[:, 0] <= radius, test[:, 2]))
    return decisions, metrics[decisions]


def study(panels=256, seed=20261230, bound=0.5):
    rows = [experiment(y, u, bound) for y, u in zip(*units(panels, seed, mixed=True, count=40))]
    return tuple(np.stack(col) for col in zip(*rows))


if __name__ == "__main__":
    decisions, metrics = study()
    print("changed", np.count_nonzero(decisions[:, 0] != decisions[:, 1]))
    for i, label in enumerate(("original", "expanded", "fixed four", "original min", "expanded min")):
        m = metrics[:, i]
        print(label, np.bincount(decisions[:, i], minlength=6),
              "width, hits, RMSE", m[:, 0].mean(), m[:, 1].sum(), m[:, 2].mean())
        if i != 1:
            print("expanded minus", label, [paired(v) for v in (metrics[:, 1]-m).T])
    for i in (0, 1):
        print("constraint misses", i, np.count_nonzero(metrics[:, i, 2] > 1.10*metrics[:, i+3, 2]))
