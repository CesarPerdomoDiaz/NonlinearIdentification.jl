"""Whole-unit prediction bands for bounded command logging errors. NumPy only."""
from itertools import product
import numpy as np
from verify_feedback_selection import units, models, errors


def predictions(bank, y, u):
    """Forecast before scoring as c + l*delta + q*delta**2."""
    coef, terms = [], []
    for d in (32, 64, 112):
        for age, (path, b) in enumerate(zip(*bank)):
            x = u[:, d+age-np.arange(8)]
            a = np.zeros(18)
            a[[0, 1, *path]] = b
            c = a[0] + a[1]*y[:, d] + x @ a[2:10] + (x*x) @ a[10:]
            linear = a[2:10].sum() + 2*x @ a[10:]
            terms.append(np.stack((np.zeros_like(x), a[2:10] + 2*x*a[10:],
                                   np.broadcast_to(a[10:], x.shape))))
            coef.append(np.stack((c, linear, np.full_like(c, a[10:].sum()))))
    return np.stack(coef, axis=-1), np.stack(terms, axis=2)


def extrema(coef, bound, center=0.):
    """Offset extrema, also used to bound predictions from a recorded history."""
    c, linear, q = coef
    left, right = center-bound, center+bound

    def value(x):
        return c + x*(linear + x*q)

    v = np.divide(-linear, 2*q, out=np.zeros_like(linear), where=q != 0)
    candidates = np.stack((value(left), value(right), value(np.clip(v, left, right))))
    return candidates.min(axis=0), candidates.max(axis=0)


def rank18(scores):
    assert scores.shape == (19,)
    return np.sort(scores)[17]


def covers(lo, hi, radius):
    return np.all((lo <= radius) & (hi >= -radius))


def intersection(test, bound):
    """Intersection of correction ranges over every possible logged offset."""
    _, linear, q = test
    vertex = np.divide(-linear, 2*q, out=np.zeros_like(linear), where=q != 0)
    # For q>0 the sliding minimum is convex and largest at an endpoint.
    # The sliding maximum is smallest nearest the vertex. Reverse for q<0.
    centers = (-bound, bound, np.clip(vertex, -bound, bound))
    low, high = zip(*(extrema(test, bound, shift) for shift in centers))
    return np.max(low, axis=0), np.min(high, axis=0)


def panel(coef, terms, bound):
    c = coef[0]
    clean = np.max(abs(c), axis=1)
    r = rank18(clean[:-1])
    lo, hi = extrema(coef, bound)
    worst = np.maximum(-lo, hi).max(axis=1)
    s = rank18(worst[:-1])
    assert np.all(worst + 1e-12 >= clean)
    # Exploratory control with an arbitrary bounded error per sample.
    # No cross-products, so minimization and maximization separate by lag.
    down, up = extrema(terms, bound)
    box = np.maximum(-c-down.sum(axis=-1), c+up.sum(axis=-1)).max(axis=1)
    assert np.all(box + 1e-12 >= worst)
    box_radius = rank18(box[:-1])
    test = coef[:, -1]
    widths, hits = [], []
    for shift in (-bound, 0., bound):
        low, high = extrema(test, bound, shift)
        # Actual intervals at deployment use the range of the predictions
        # only. Subtracting the target here is just for checking coverage.
        widths.append(np.mean(high-low) + 2*r)
        hits.append(covers(low, high, r))
    lower, upper = intersection(test, bound)
    continuous = covers(lower, upper, r)
    assert (clean[-1] <= r) <= continuous <= all(hits)
    return (clean[-1] <= r, worst[-1] <= r, worst[-1] <= s, all(hits),
            2*r, 2*s, *widths, continuous, box[-1] <= s, box[-1] <= box_radius, 2*box_radius,
            box[-1] > worst[-1]+1e-12)


def check_box(bank, y, u, terms, coef, bound):
    """Enumerate extrema of the active raw terms for one complete test unit."""
    low, high = extrema(terms, bound)
    for j in range(24):
        d, age = (32, 64, 112)[j//8], j % 8
        path, b = bank[0][age], bank[1][age]
        x = u[d+age-np.arange(8)]
        choices = []
        for lag in range(8):
            linear, square = lag+2, lag+10
            if linear not in path and square not in path:
                choices.append([x[lag]])
                continue
            left, right = x[lag]-bound, x[lag]+bound
            candidates = [left, right]
            if square in path:
                slope = b[path.index(linear)+2] if linear in path else 0.
                q = b[path.index(square)+2]
                if q != 0:
                    candidates.append(np.clip(-slope/(2*q), left, right))
            choices.append(candidates)
        grid = np.array(list(product(*choices)))
        a = np.column_stack((np.ones(len(grid)), np.full(len(grid), y[d]), grid, grid*grid))
        e = a[:, [0, 1, *path]] @ b - y[d+age+3]
        predicted = coef[0, j] + np.array([low[j].sum(), high[j].sum()])
        np.testing.assert_allclose([min(e), max(e)], predicted, atol=1e-12, rtol=0.)


def study(panels=512, seed=20261225, nominal=0., difference=False, mixed=False):
    synthetic = np.array([[1., 0.], [1., 2.], [-1., 0.]])
    low, high = extrema(synthetic, 1.)
    np.testing.assert_allclose(low, [-1., -2.])
    np.testing.assert_allclose(high, [1.25, 2.])
    # For f(x)=1+x-x^2 the largest moving minimum occurs at center 0.5.
    lower, upper = intersection(synthetic, 1.)
    np.testing.assert_allclose(lower, [0.25, 0.])
    np.testing.assert_allclose(upper, [1., 0.])
    bounds = (0.1, 0.5, 2.)
    results = []
    nonlinear = 0
    interior = np.zeros(len(bounds), dtype=int)
    for i, (y, u) in enumerate(zip(*units(panels, seed, mixed=mixed))):
        if difference:
            y = np.diff(y, axis=1, prepend=0.)
        u = u + nominal
        bank = models(y[:4], u[:4])
        nonlinear += sum(any(j >= 10 for j in path) for path in bank[0])
        coef, terms = predictions(bank, y[4:], u[4:])
        targets = [d+age+3 for d in (32, 64, 112) for age in range(8)]
        coef[0] -= y[4:, targets]
        for j, bound in enumerate(bounds):
            c, linear, q = coef
            lo, hi = extrema(coef, bound)
            endpoints = abs(c+q*bound**2) + abs(linear)*bound
            interior[j] += np.count_nonzero(np.maximum(-lo, hi) > endpoints+1e-12)
        if i < 3:
            for bound in bounds:
                lo, hi = extrema(coef, bound)
                check_box(bank, y[-1], u[-1], terms[:, -1], coef[:, -1], bound)
                lower, upper = intersection(coef[:, -1], bound)
                for offset in np.linspace(-bound, bound, 33):
                    left, right = extrema(coef[:, -1], bound, offset)
                    assert np.all((left <= lower+1e-12) & (upper <= right+1e-12))
                    direct = errors(bank, y[4:], u[4:]+offset)
                    c, linear, q = coef
                    signed = c + offset*(linear + offset*q)
                    np.testing.assert_allclose(abs(signed), direct, atol=1e-12, rtol=0.)
                    assert np.all((lo-1e-12 <= signed) & (signed <= hi+1e-12))
        rows = [panel(coef, terms, bound) for bound in bounds]
        for bound, row in zip(bounds, rows):
            if row[3] and not row[-1]:
                # A continuous miss hidden by the three-point check.
                test = coef[:, -1]
                lower, upper = intersection(test, bound)
                r = row[4]/2
                for j in np.flatnonzero((lower > r) | (upper < -r)):
                    c, linear, q = test[:, j]
                    center = -linear/(2*q)
                    assert abs(center) <= bound
                    correction = center + np.linspace(-bound, bound, 10001)
                    residual = c + correction*(linear + correction*q)
                    assert np.min(abs(residual)) > r
                    print("miss: panel, delivery, age, offset, min abs error, radius",
                          i+1, (32, 64, 112)[j//8], j % 8, center, np.min(abs(residual)), r)
        results.append(rows)
    print("mixed", mixed, "nominal", nominal, "difference", difference, "models including squares", nonlinear,
          "origin score increases from interior extrema", interior)
    return bounds, np.array(results)


def report(nominal, difference=False, mixed=False):
    bounds, results = study(seed=20261226 if mixed else 20261225, nominal=nominal, difference=difference, mixed=mixed)
    print("B, clean hits, naive all, robust all, union three shifts, widths clean robust union(-B,0,+B), union all hits")
    for bound, rows in zip(bounds, results.transpose(1, 0, 2)):
        print(bound, rows[:, :4].sum(axis=0).astype(int), rows[:, 4:9].mean(axis=0), int(rows[:, 9].sum()))
        print("sample-varying errors: scalar hits, box hits, box width, increased test scores",
              int(rows[:, 10].sum()), int(rows[:, 11].sum()), rows[:, 12].mean(), int(rows[:, 13].sum()))
        for a, b in ((2, 1), (2, 0), (5, 4), (7, 5), (9, 2), (11, 10), (12, 5)):
            diff = rows[:, a]-rows[:, b]
            print(a, "minus", b, "paired mean, SE", diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff)))


if __name__ == "__main__":
    report(0.)
    # Exploratory rerun with matched +2 logs to exercise selected squares.
    report(2.)
    # Exploratory mixed-sign response. Only the recorded output changes.
    report(0., difference=True)
    # Fresh panels with opposing command effects in the plant itself.
    report(0., mixed=True)
