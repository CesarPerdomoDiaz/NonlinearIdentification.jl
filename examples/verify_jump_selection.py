"""Dense grouped training-only size selection. Set OPENBLAS_NUM_THREADS=1."""
import numpy as np
from verify_feedback_selection import units
from feedback_bias_change import ORIGINS, one_change, paired

SIZES = (0, 1, 2, 3, 5)


def fit_path(y, u, sizes=SIZES):
    if not sizes or any(s not in range(6) for s in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("use distinct sizes between zero and five")
    origins = np.arange(8, 126)
    lag = origins[:, None] - np.arange(8)
    x = u[:, lag].reshape(-1, 8)
    history = y[:, lag].reshape(-1, 8)
    target = y[:, 11:].ravel()
    fits = np.zeros((len(sizes), 8, 18))
    for age in range(8):
        a = np.column_stack((np.ones(len(x)), history[:, age], x, x*x))
        chosen = [0, 1]
        rest = list(range(2, 18))
        for size in range(6):
            if size in sizes:
                coef, _, rank, _ = np.linalg.lstsq(a[:, chosen], target, rcond=None)
                assert rank == size+2
                fits[sizes.index(size), age, chosen] = coef
            if size == 5:
                break
            q = np.linalg.qr(a[:, chosen], mode="reduced")[0]
            z = a[:, rest]
            v = z - q @ (q.T @ z)
            gains = (target @ v)**2 / np.sum(v*v, axis=0)
            chosen.append(rest.pop(int(np.argmax(gains))))
    return fits


def evaluate(y, u, train, valid, bound, sizes=SIZES):
    # Exclude the explicit prehistory at index zero from both transforms.
    def transform(v):
        samples = v[train, 1:]
        scale = samples.std() or 1.
        return (v-samples.mean())/scale, scale
    y, sy = transform(y)
    u, su = transform(u)
    a = fit_path(y[train], u[train], sizes)[:, None, ORIGINS % 8, :]
    x = u[valid][:, ORIGINS[:, None]-np.arange(8)]
    latest = y[valid][:, ORIGINS//8*8]
    linear, square = a[..., 2:10], a[..., 10:]
    pred = a[..., 0] + a[..., 1]*latest + ((linear+square*x)*x).sum(axis=-1)
    error = pred - y[valid][:, ORIGINS+3]
    terms = np.stack((np.zeros_like(linear*x), linear+2*square*x,
                      np.broadcast_to(square, (len(sizes), len(valid), 24, 8))))
    lo, hi = one_change(terms, bound/su)
    robust = np.maximum(hi+error[..., None], -lo-error[..., None]).max(axis=(-1, -2))
    return np.stack((robust, abs(error).max(axis=-1),
                     np.sqrt(np.mean(error**2, axis=-1))), axis=-1)*sy


def panel(y, u, bound):
    folds = []
    for valid in np.arange(20).reshape(4, 5):
        train = np.setdiff1d(np.arange(20), valid)
        folds.append(evaluate(y, u, train, valid, bound))
    criteria = np.sort(np.concatenate(folds, axis=1), axis=1)[:, 17, :2]
    selected = [SIZES.index(3), *criteria.argmin(axis=0)]
    result = evaluate(y, u, np.arange(20), np.arange(20, 40), bound)
    radii = np.sort(result[:, :-1, 0], axis=1)[:, 17]
    metrics = np.column_stack((2*radii, result[:, -1, 0] <= radii, result[:, -1, 2]))
    return np.array(SIZES)[selected], metrics[selected], metrics


def study(panels=256, seed=20261228, bound=0.5):
    rows = [panel(y, u, bound) for y, u in zip(*units(panels, seed, mixed=True, count=40))]
    return tuple(np.stack(col) for col in zip(*rows))


def report(sizes, metrics, fixed):
    print("panels", len(sizes), "term counts", SIZES)
    for name, k, row in zip(("three", "robust", "nominal"), sizes.T, metrics.transpose(1, 0, 2)):
        print(name, [(k == n).sum() for n in SIZES], "width/hits/clean RMSE",
              row[:, 0].mean(), row[:, 1].sum(), row[:, 2].mean())
    for i in (0, 2):
        print("robust minus", i, [paired(v) for v in (metrics[:, 1]-metrics[:, i]).T])
    print("fixed means", fixed.mean(axis=0))


if __name__ == "__main__":
    results = study()
    report(*(v[:32] for v in results))
    report(*results)
