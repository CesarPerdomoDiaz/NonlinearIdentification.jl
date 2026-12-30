"""Compare fixed physical supports under changes of command coordinates."""
import numpy as np
from feedback_gain_change import calibration, design, rescale
from verify_delayed_feedback import data


def support(a, age, mode, transform):
    if mode == "full":
        return a[:, [*range(17), 17+age]]
    squares = a[:, 9:17]
    if mode == "physical":
        # x^2 - center^2. The intercept absorbs the constant for OLS.
        center, scale = transform
        squares = (scale*scale)*squares + (2*center*scale)*a[:, 1:9]
    elif mode != "positions":
        raise ValueError(mode)
    return np.column_stack((a[:, 0], squares, a[:, 17+age]))


def solve(a, query, age, mode, transform):
    x = support(a, age, mode, transform)
    point = support(design(query, transform), age, mode, transform)[0]
    b, _, rank, _ = np.linalg.lstsq(x, a[:, -1], rcond=x.shape[1]*np.finfo(float).eps)
    return point @ b, rank


def select(a, query, age, transform, physical=False):
    """Force intercept and delivered output, then add three terms by residual gain."""
    point = design(query, transform)[0]
    cols = [0, 17+age, *range(1, 17)]
    x = a[:, cols]
    v = point[cols]
    if physical:
        # (x^2 - center^2)/scale, with intercept forced throughout selection.
        center, scale = transform
        x[:, 10:] = scale*x[:, 10:] + 2*center*x[:, 2:10]
        v[10:] = scale*v[10:] + 2*center*v[2:10]
    selected = [0, 1]
    remaining = list(range(2, 18))
    for _ in range(3):
        q = np.linalg.qr(x[:, selected], mode="reduced")[0]
        candidates = x[:, remaining]
        orthogonal = candidates - q @ (q.T @ candidates)
        gains = (a[:, -1] @ orthogonal)**2/np.sum(orthogonal**2, axis=0)
        selected.append(remaining.pop(int(np.argmax(gains))))
    coef, _, rank, _ = np.linalg.lstsq(x[:, selected], a[:, -1],
                                       rcond=5*np.finfo(float).eps)
    assert rank == 5
    return selected[2:], v[selected] @ coef


def refit_path(a, age):
    """Check selected indices by fitting every raw candidate from scratch."""
    chosen = [0, 17+age]
    target = a[:, -1]
    for _ in range(3):
        def rss(j):
            x = a[:, chosen + [j]]
            coef = np.linalg.lstsq(x, target, rcond=None)[0]
            residual = target - x @ coef
            return residual @ residual
        chosen.append(min((j for j in range(1, 17) if j not in chosen), key=rss))
    return [j+1 for j in chosen[2:]]  # zero-based positions after the two forced terms


def experiment(tiny, selections=None, shift=2):
    digest = 0
    y, u = data()
    if tiny:
        u[0, 1:9] *= 1e-8
    raw = (0., 1.)
    initial = current = calibration(u[0])
    fixed, rolling = np.zeros((26, 26)), np.zeros((26, 26))
    history = np.empty((0, 17))
    results = []
    for run in range(4):
        offset = shift if run >= 2 else 0
        x = u[run] + offset
        start = 11
        for d in range(16, 769, 8):
            targets = np.arange(start, d+1)
            start = d+1
            lags = targets[:, None] - 3 - np.arange(8)
            new = np.column_stack((x[lags], y[run, lags], y[run, targets]))
            history = np.vstack((history, new))
            n = len(new)
            w = np.sqrt(0.98**np.arange(n-1, -1, -1))[:, None]
            fixed = np.linalg.qr(np.vstack((fixed*0.98**(n/2),
                                           design(new, initial)*w)), mode="r")
            rolling = np.linalg.qr(np.vstack((rolling*0.98**(n/2),
                                             design(new, current)*w)), mode="r")
            rolling, current = rescale(rolling, current)
            if d not in (128, 384, 752):
                continue
            assert len(history) == run*758 + d-10
            weights = np.sqrt(0.98**np.arange(len(history)-1, -1, -1))[:, None]
            dense = design(history, raw)*weights
            centered = design(history, current)*weights
            for age in range(8):
                query = np.zeros((1, 17))
                query[0, :8] = x[d+age-np.arange(8)]
                query[0, 8+age] = y[run, d]
                full = solve(dense, query, age, "full", raw)
                sparse = solve(dense, query, age, "positions", raw)
                if selections is not None:
                    # Exploratory check, separate from the fixed-support protocol.
                    path, pred = select(dense, query, age, raw)
                    assert path == refit_path(dense, age)
                    # One-based dictionary indices [1, Y, eight U, eight U^2].
                    for value in (run+1, d, age, *(j+1 for j in path), round(pred*1e7)):
                        digest = (131*digest + int(value)) % 2**64
                    for physical in (False, True):
                        other, value = select(rolling, query, age, current, physical)
                        selections.append((offset, physical, path != other,
                                           set(path) != set(other), abs(value-pred)))
                assert full[1] == 18 and sparse[1] == 10
                positional = solve(rolling, query, age, "positions", current)
                check = solve(centered, query, age, "positions", current)
                for name, estimate, ref in (
                    ("frozen", solve(fixed, query, age, "full", initial), full),
                    ("rolling", solve(rolling, query, age, "full", current), full),
                    ("positions", positional, sparse),
                    ("dense positions", check, sparse),
                    ("QR vs dense positions", positional, check),
                    ("physical", solve(rolling, query, age, "physical", current), sparse),
                ):
                    results.append((offset, name, abs(estimate[0]-ref[0]), estimate[1] != ref[1]))
    if selections is not None:
        print("raw selection digest", tiny, shift, hex(digest))
    return results


if __name__ == "__main__":
    for tiny in (False, True):
        selections = []
        rows = experiment(tiny, selections)
        for offset in (0, 2):
            print("tiny", tiny, "offset", offset, "max gap, count >1e-9, rank disagreements")
            for name in sorted({r[1] for r in rows}):
                gaps, ranks = np.array([r[2:] for r in rows if r[:2] == (offset, name)]).T
                assert len(gaps) == 48 and np.isfinite(gaps).all()
                if name in ("rolling", "physical", "QR vs dense positions"):
                    assert gaps.max() < 1e-9 and not ranks.any()
                print(name, gaps.max(), int((gaps > 1e-9).sum()), int(ranks.sum()))
            for physical in (False, True):
                path, terms, error = np.array([s[2:] for s in selections
                                               if s[:2] == (offset, physical)]).T
                assert len(path) == 48
                if physical:
                    assert not path.any() and error.max() < 1e-9
                print("selection physical", physical, "different paths, sets, max gap",
                      int(path.sum()), int(terms.sum()), error.max())
        # Matched exploratory control. Keep the same runs, omit the offset.
        control = []
        experiment(tiny, control, shift=0)
        for series, label in ((selections, "shift"), (control, "control")):
            after = [s for s in series if not s[1]][48:]
            assert len(after) == 48
            print(label, "runs 3 and 4, changed sets, max gap",
                  sum(s[3] for s in after), max(s[4] for s in after))
