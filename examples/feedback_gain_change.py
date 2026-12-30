"""Training-prefix scaling across a recorded gain change. NumPy, optional mpmath."""
import numpy as np
from verify_delayed_feedback import data


def calibration(x):
    first = x[1:9]
    return first.mean(), first.std() or 1.


def design(raw, transform):
    # Columns: intercept, 8 commands, 8 squares, 8 outputs, response.
    x = (raw[:, :8] - transform[0])/transform[1]
    return np.column_stack((np.ones(len(x)), x, x*x, raw[:, 8:]))


def change_coordinates(r, old, new):
    # z_new = a + b*z_old for every command in the entire history.
    a, b = (old[0]-new[0])/new[1], old[1]/new[1]
    out = r.copy()
    c, x, x2 = r[:, :1], r[:, 1:9], r[:, 9:17]
    out[:, 1:9] = a*c + b*x
    out[:, 9:17] = a*a*c + 2*a*b*x + b*b*x2
    return out


def rescale(r, old):
    """Pool weighted moments of all command lags using only the factor."""
    c, x = r[:, :1], r[:, 1:9]
    mass = 8*np.sum(c*c)
    mean = np.sum(c*x)/mass
    center = old[0] + mean*old[1]
    shift = (center-old[0])/old[1]
    scale = old[1]*np.sqrt(np.sum((x-shift*c)**2)/mass)
    updated = (center, scale or 1.)
    return change_coordinates(r, old, updated), updated


def solve(matrix, point, age):
    cols = [*range(17), 17+age]
    coef, _, rank, _ = np.linalg.lstsq(matrix[:, cols], matrix[:, -1],
                                       rcond=18*np.finfo(float).eps)
    return point[cols] @ coef, rank


def experiment(before, after, runs=6):
    y, u = data()
    frozen = calibration(0.5 + before*u[0])
    rows = np.empty((0, 17))
    r = np.zeros((26, 26))
    results = []
    # Exploratory control. Move the running factor at the first delivery
    # of each trial, before accumulating any rows in the new coordinates.
    adaptive = r.copy()
    rolling = frozen
    early = r.copy()
    current = frozen
    for run in range(runs):
        x = 0.5 + (before if run < 3 else after)*u[run]
        fresh = calibration(x)
        early = change_coordinates(early, current, fresh)
        current = fresh
        origins = np.arange(8, 766)
        lags = origins[:, None] - np.arange(8)
        block = np.column_stack((x[lags], y[run, lags], y[run, origins+3]))
        start = 0
        for d in range(8, 769, 8):
            end = max(0, d-10)
            n = end-start
            if n:
                new = block[start:end]
                rows = np.vstack((rows, new))
                weights = np.sqrt(0.98**np.arange(n-1, -1, -1))[:, None]
                r = np.linalg.qr(np.vstack((r*0.98**(n/2),
                                            design(new, frozen)*weights)), mode="r")
                early = np.linalg.qr(np.vstack((early*0.98**(n/2),
                                                design(new, fresh)*weights)), mode="r")
                adaptive = np.linalg.qr(np.vstack((adaptive*0.98**(n/2),
                                                   design(new, rolling)*weights)), mode="r")
                adaptive, rolling = rescale(adaptive, rolling)
            start = end
            if d not in (128, 384, 752):
                continue
            assert len(rows) == run*758 + d-10
            weights = np.sqrt(0.98**np.arange(len(rows)-1, -1, -1))[:, None]
            fixed = design(rows, frozen)*weights
            rebuilt = design(rows, fresh)*weights
            moved = change_coordinates(r, frozen, fresh)
            for age in range(8):
                # Query uses only commands through d+age and output at d.
                query = np.zeros((1, 17))
                query[0, :8] = x[d+age-np.arange(8)]
                query[0, 8+age] = y[run, d]
                z, v = design(query, frozen)[0], design(query, fresh)[0]
                joint = solve(r, z, age)
                dense = solve(fixed, z, age)
                rebased = solve(moved, v, age)
                online = solve(early, v, age)
                tracked = solve(adaptive, design(query, rolling)[0], age)
                ref = solve(rebuilt, v, age)
                results.append([run+1, d, age, *joint, *dense, *rebased, *ref, *online, *tracked])
    return np.array(results)


def report(rows):
    for name, a, b in (("fixed QR vs fixed dense", 3, 5),
                       ("fixed dense vs rebuilt", 5, 9),
                       ("moved QR vs rebuilt", 7, 9),
                       ("early QR vs rebuilt", 11, 9),
                       ("rolling QR vs rebuilt", 13, 9)):
        gap = abs(rows[:, a]-rows[:, b])
        diff = np.count_nonzero(rows[:, a+1] != rows[:, b+1])
        print(name, "rank mismatches", diff, "max gap", gap.max(),
              "at run, delivery, age", rows[gap.argmax(), :3].astype(int))


def high_precision(run, d, age, digits):
    """Spot check unscaled raw rows after a gain decrease. Requires mpmath."""
    import mpmath as mp
    y, u = data()
    with mp.workdps(digits):
        gram = mp.matrix(18)
        rhs = mp.matrix(18, 1)
        weight = mp.mpf(1)
        for k in range(run-1, -1, -1):
            x = 0.5 + (1. if k < 3 else 1e-6)*u[k]
            # Use Float64 recordings, then square and accumulate in high precision.
            def regressor(t):
                v = [mp.mpf(float(x[t-i])) for i in range(8)]
                return [mp.mpf(1), *v, *(z*z for z in v), mp.mpf(float(y[k, t-age]))]
            if k == run-1:
                point = regressor(d+age)
            for target in range(d if k == run-1 else 768, 10, -1):
                row = regressor(target-3)
                for j, value in enumerate(row):
                    w = weight*value
                    rhs[j] += w*float(y[k, target])
                    for i in range(j+1):
                        gram[j, i] += w*row[i]
                weight *= mp.mpf(0.98)
        for j in range(18):
            for i in range(j):
                gram[i, j] = gram[j, i]
        return float(mp.fdot(point, mp.lu_solve(gram, rhs)))


if __name__ == "__main__":
    import sys
    for start, end in ((1e-6, 1.), (1., 1e-6)):
        rows = experiment(start, end, runs=12)
        assert rows.shape == (288, 15) and np.isfinite(rows).all()
        print(start, "to", end)
        for group in (rows[:72], rows[72:144], rows[144:]):
            print("runs", int(group[0, 0]), "-", int(group[-1, 0]))
            print("ranks fixed QR, dense, moved QR, rebuilt, early QR, rolling QR",
                  [np.unique(group[:, j]).astype(int).tolist() for j in (4, 6, 8, 10, 12, 14)])
            report(group)
        if start == 1. and "--precision" in sys.argv:
            for point in ((5, 384, 4), (7, 752, 7)):
                row, = rows[(rows[:, :3] == point).all(axis=1)]
                truth = high_precision(*point, 70)
                assert truth == high_precision(*point, 50)
                print(point, "70-digit reference", truth)
                print("absolute errors fixed QR, dense, moved QR, rebuilt, early QR, rolling QR",
                      abs(row[3::2] - truth))
    if "--sensitivity" in sys.argv:
        for ratio in (10, 100, 1000, 10000):
            for start, end in ((1.0, 1.0/ratio), (1.0/ratio, 1.0)):
                rows = experiment(start, end, runs=12)[72:]
                print(start, end, "gaps frozen moved early rolling vs fresh",
                      abs(rows[:, [3, 7, 11, 13]] - rows[:, [9]]).max(axis=0),
                      "ranks", np.unique(rows[:, 4::2]))
