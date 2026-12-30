"""Independent unit pilot before calibrating a band. NumPy only."""
import numpy as np
from jump_grid import GRID, choose, evaluate, units, paired


def propose(y, u, bound):
    inner = []
    for valid in np.arange(20).reshape(4, 5):
        train = np.setdiff1d(np.arange(20), valid)
        inner.append(evaluate(y, u, train, valid, bound, GRID))
    return choose(np.concatenate(inner, axis=1), GRID)


def screen(proposed, reference, pilot):
    if pilot.shape != (6, 19) or not np.isfinite(pilot).all():
        raise ValueError("need finite clean RMSEs on 19 pilot units")
    difference = pilot[proposed] - 1.10*pilot[reference]
    return proposed if np.sort(difference)[17] <= 0 else reference


def experiment(y, u, bound, audit):
    proposed, reference = propose(y[:20], u[:20], bound)
    training = np.arange(20)
    # Both calls to evaluate refit identical training-only models.
    pilot = evaluate(y, u, training, np.arange(20, 39), bound, GRID)[:, :, 2]
    selected = screen(proposed, reference, pilot)
    if audit:
        yp, up = y.copy(), u.copy()
        yp[39:], up[39:] = np.nan, np.nan
        np.testing.assert_array_equal(evaluate(yp, up, training, np.arange(20, 39),
                                              bound, GRID)[:, :, 2], pilot)
    choices = np.array([proposed, selected, reference, 4])
    evaluation = evaluate(y, u, training, np.arange(39, 59), bound, GRID)
    radius = np.sort(evaluation[:, :-1, 0], axis=1)[:, 17]
    test = evaluation[:, -1]
    metrics = np.column_stack((2*radius, test[:, 0] <= radius, test[:, 2],
                               test[:, 2] > 1.10*test[reference, 2]))
    return choices, metrics[choices]


def study(panels=256, seed=20261231, bound=0.5):
    rows = [experiment(y, u, bound, i < 3)
            for i, (y, u) in enumerate(zip(*units(panels, seed, mixed=True, count=59)))]
    return tuple(np.stack(col) for col in zip(*rows))


def report(choices, metrics):
    print("panels", len(choices))
    print("different proposals", np.count_nonzero(choices[:, 0] != choices[:, 2]))
    keep = choices[:, 1] != choices[:, 2]
    print("distinct surviving, violations", keep.sum(), metrics[keep, 1, 3].sum())
    for i, label in enumerate(("proposal", "pilot", "reference", "fixed four")):
        m = metrics[:, i]
        print(label, np.bincount(choices[:, i], minlength=6),
              "width, hits, RMSE, violations", m[:, 0].mean(), m[:, 1].sum(),
              m[:, 2].mean(), m[:, 3].sum())
        if i != 1:
            print("pilot minus", label, [paired(v) for v in (metrics[:, 1]-m).T])


if __name__ == "__main__":
    result = study()
    report(*(v[:32] for v in result))
    report(*result)
