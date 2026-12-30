"""A training-only clean RMSE constraint on one-change width selection."""
import numpy as np
from verify_jump_selection import SIZES, evaluate, units, paired


RULES = ("fixed three", "robust", "nominal", "guarded", "min RMSE")


def choose(y, u, bound):
    """Four whole-unit folds. Calibration and test units are excluded."""
    if y.shape != (20, 129) or u.shape != y.shape:
        raise ValueError("expected 20 training units and explicit prehistory")
    folds = []
    for valid in np.arange(20).reshape(4, 5):
        train = np.setdiff1d(np.arange(20), valid)
        folds.append(evaluate(y, u, train, valid, bound))
    scores = np.concatenate(folds, axis=1)
    criteria = np.sort(scores[:, :, :2], axis=1)[:, 17]
    rmse = scores[:, :, 2].mean(axis=1)
    allowed = rmse <= 1.10*rmse.min()
    guarded = np.argmin(np.where(allowed, criteria[:, 0], np.inf))
    assert allowed[guarded]
    return np.array([SIZES.index(3), *criteria.argmin(axis=0), guarded, rmse.argmin()])


def panel(y, u, bound, audit=False):
    policy = choose(y[:20], u[:20], bound)
    if audit:
        yp, up = y.copy(), u.copy()
        yp[20:] = np.nan
        up[20:] = np.nan
        np.testing.assert_array_equal(policy, choose(yp[:20], up[:20], bound))
        # Verify the training moments are unaffected by arbitrary unused units.
        train, valid = np.arange(15), np.arange(15, 20)
        np.testing.assert_array_equal(evaluate(yp, up, train, valid, bound),
                                      evaluate(y, u, train, valid, bound))
    result = evaluate(y, u, np.arange(20), np.arange(20, 40), bound)
    radii = np.sort(result[:, :-1, 0], axis=1)[:, 17]
    metrics = np.column_stack((2*radii, result[:, -1, 0] <= radii, result[:, -1, 2]))
    return np.array(SIZES)[policy], metrics[policy]


def study(panels=256, seed=20261229, bound=0.5):
    rows = [panel(y, u, bound, audit=i < 3)
            for i, (y, u) in enumerate(zip(*units(panels, seed, mixed=True, count=40)))]
    return tuple(np.stack(col) for col in zip(*rows))


def report(sizes, metrics):
    print("panels", len(sizes), "term counts", SIZES)
    for name, k, row in zip(RULES, sizes.T, metrics.transpose(1, 0, 2)):
        print(name, [int((k == n).sum()) for n in SIZES], "width/hits/clean RMSE",
              row[:, 0].mean(), row[:, 1].sum(), row[:, 2].mean())
    for i in (0, 1, 2, 4):
        print("guarded minus", RULES[i],
              [paired(v) for v in (metrics[:, 3]-metrics[:, i]).T])
    ratios = metrics[:, 3, 2]/metrics[:, 4, 2]
    print("same size as min RMSE", int((sizes[:, 3] == sizes[:, 4]).sum()))
    print("test ratios >1.10", int((ratios > 1.10).sum()), "5/50/95/max",
          np.quantile(ratios, [0.05, 0.5, 0.95, 1.]))


if __name__ == "__main__":
    results = study()
    report(*(v[:32] for v in results))
    report(*results)
