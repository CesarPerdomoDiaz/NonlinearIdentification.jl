"""Dense check of feedback_selection.jl. Run with OPENBLAS_NUM_THREADS=1."""
import numpy as np
from feedback_sparse_offset import select


def units(panels, seed, *, mixed=False, count=24):
    n = panels*count
    z = np.arange(1, n*257+1, dtype=np.uint64)
    z = z*np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed)
    z = (z ^ (z >> 30))*np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27))*np.uint64(0x94D049BB133111EB)
    draws = ((z ^ (z >> 31)) >> 11).astype(float).reshape(n, 257)/2**52 - 1
    gain = 0.30 + 0.06*draws[:, 0]
    y = np.zeros((n, 129))
    u = np.zeros_like(y)
    for k in range(1, 129):
        v = u[:, max(0, k-3)]
        drive = v - 1.30*u[:, max(0, k-4)] if mixed else v
        y[:, k] = (0.65 if mixed else 0.92)*y[:, k-1] + gain*drive + 0.12*v*v + 0.12*draws[:, 2*k-1]
        u[:, k] = np.clip(0.8*draws[:, 2*k] - 0.35*y[:, k//8*8], -1, 1)
    return y.reshape(panels, count, 129), u.reshape(panels, count, 129)


def models(y, u):
    origins = np.arange(8, 126)
    lag = origins[:, None] - np.arange(8)
    x, history = u[:, lag].reshape(-1, 8), y[:, lag].reshape(-1, 8)
    a = np.column_stack((np.ones(len(x)), x, x*x, history, y[:, 11:].ravel()))
    paths, fits = [], []
    for age in range(8):
        path, _ = select(a, np.zeros((1, 17)), age, (0., 1.))
        cols = [0, 17+age, *(j-1 for j in path)]
        b, _, rank, _ = np.linalg.lstsq(a[:, cols], a[:, -1], rcond=None)
        assert rank == 5
        paths.append(path)
        fits.append(b)
    return paths, fits


def errors(model, y, u):
    scores = []
    for d in (32, 64, 112):
        for age, (path, coef) in enumerate(zip(*model)):
            x = u[:, d+age-np.arange(8)]
            a = np.column_stack((np.ones(len(y)), y[:, d], x, x*x))
            scores.append(abs(y[:, d+age+3] - a[:, [0, 1, *path]] @ coef))
    return np.array(scores).T


def compare(cal, test):
    radius = np.sort(cal.max(axis=1))[17]
    separate = np.sort(cal, axis=0)[17]
    return (float(test.max() <= radius), 2*radius,
            float(np.all(test <= separate)), 2*separate.mean(),
            np.mean(test <= separate))


def experiment(panels=128, seed=20261224):
    outcomes, changed = [], []
    for y, u in zip(*units(panels, seed)):
        base = models(y[:4], u[:4])
        shifted = models(y[:4], u[:4]+2)
        changed.append(sum(set(a) != set(b) for a, b in zip(base[0], shifted[0])))
        a = errors(base, y[4:], u[4:])
        b = errors(base, y[4:], u[4:]+2)
        c = errors(shifted, y[4:], u[4:]+2)
        outcomes.append([compare(a[:-1], a[-1]), compare(a[:-1], b[-1]),
                         compare(b[:-1], b[-1]), compare(c[:-1], c[-1])])
    return np.array(outcomes), np.array(changed)


if __name__ == "__main__":
    results, changes = experiment()
    print("changed sets", changes.sum())
    print("whole hits, width, pointwise whole hits, width, per-origin coverage")
    summary = results.mean(axis=0)
    summary[:, [0, 2]] *= len(results)
    print(summary)
    for i, j in ((1, 0), (2, 1), (3, 2), (3, 0)):
        delta = results[:, i] - results[:, j]
        print(i, "minus", j, "means", delta.mean(axis=0),
              "paired SE", delta.std(axis=0, ddof=1)/np.sqrt(len(results)))
