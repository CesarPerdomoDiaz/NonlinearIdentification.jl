"""Whole-unit calibration for one abrupt command logging change. NumPy only."""
from itertools import combinations, product
import numpy as np
from bounded_feedback_offset import extrema, predictions
from verify_feedback_selection import units, models

NAMES = ("constant", "boundary", "any", "free")
ORIGINS = np.array([d+a for d in (32, 64, 112) for a in range(8)])


def one_change(terms, bound):
    # Lags are newest first. Split j separates the j latest samples
    # from the earlier ones. Split zero includes no change.
    prefix = np.cumsum(terms, axis=-1)
    recent = np.zeros_like(terms)
    recent[..., 1:] = prefix[..., :-1]
    earlier = prefix[..., -1:] - recent
    a, b = extrema(recent, bound)
    c, d = extrema(earlier, bound)
    return a+c, b+d


def scores(residual, terms, bound):
    lo, hi = one_change(terms, bound)
    peak = np.maximum(hi + residual[..., None], -lo - residual[..., None])
    # At t=d+age the latest multiple of eight is d. Exactly age samples
    # in the history are later than d.
    aligned = peak[:, np.arange(len(ORIGINS)), ORIGINS % 8]
    lower, upper = extrema(terms, bound)
    free = np.maximum(upper.sum(axis=-1)+residual, -lower.sum(axis=-1)-residual)
    result = np.stack((peak[..., 0], aligned, peak.max(axis=-1), free))
    assert np.min(np.diff(result, axis=0)) > -1e-11
    # Any assignment on at most three active lags extends to a sequence
    # with at most two changes. Inactive lags can keep the previous level.
    assert np.max(np.count_nonzero(np.any(terms != 0, axis=0), axis=-1)) <= 3
    return result.max(axis=-1)


def partition_ranges(terms, bound, changes):
    """Extrema for each jump budget up to changes. Last axis is ordered lags."""
    n = terms.shape[-1]
    if not 0 <= changes < n or not np.isfinite(bound) or bound < 0:
        raise ValueError("invalid change budget or bound")
    prefix = np.cumsum(terms, axis=-1)
    prefix = np.concatenate((np.zeros_like(prefix[..., :1]), prefix), axis=-1)
    # Row h uses h constant segments. Equal adjacent levels are permitted.
    # D[h,j] optimizes the first j lags over all starts of the last segment.
    low = np.full(prefix.shape[1:], np.inf)
    high = -low
    low[..., 0] = high[..., 0] = 0.
    result = []
    for h in range(1, changes+2):
        down = np.full_like(low, np.inf)
        up = -down
        for j in range(h, n+1):
            segment = prefix[..., j:j+1] - prefix[..., h-1:j]
            a, b = extrema(segment, bound)
            down[..., j] = np.min(low[..., h-1:j]+a, axis=-1)
            up[..., j] = np.max(high[..., h-1:j]+b, axis=-1)
        low, high = down, up
        result.append((low[..., -1].copy(), high[..., -1].copy()))
    return result


def check_partitions():
    # Exhaustive dense checks separate from the fitted sparse controls.
    rng = np.random.default_rng(20261227)
    terms = rng.normal(size=(3, 32, 8))
    terms[0] = 0.
    for changes, pair in enumerate(partition_ranges(terms, 0.5, 7)):
        partitions = []
        for cuts in combinations(range(1, 8), changes):
            segments = np.split(terms, cuts, axis=-1)
            ranges = [extrema(group.sum(axis=-1), 0.5) for group in segments]
            partitions.append(np.sum(ranges, axis=0))
        values = np.stack(partitions)
        expected = [values[:, 0].min(axis=0), values[:, 1].max(axis=0)]
        np.testing.assert_allclose(pair, expected, atol=1e-11, rtol=0.)


def verify(bank, y, u, terms, bound):
    """Check all splits on raw selected features, including stationary points."""
    lo, hi = one_change(terms, bound)
    # Recheck the sparse shortcuts by general segmentation.
    ranges = partition_ranges(terms, bound, 2)
    np.testing.assert_allclose(ranges[0], [lo[:, 0], hi[:, 0]], atol=1e-11, rtol=0.)
    np.testing.assert_allclose(ranges[1], [lo.min(axis=-1), hi.max(axis=-1)], atol=1e-11, rtol=0.)
    free = [x.sum(axis=-1) for x in extrema(terms, bound)]
    np.testing.assert_allclose(ranges[2], free, atol=1e-11, rtol=0.)
    for j, t in enumerate(ORIGINS):
        age = t % 8
        path, b = bank[0][age], bank[1][age]
        x = u[t-np.arange(8)]

        def response(errors):
            v = x + errors
            row = np.r_[1., y[t-age], v, v*v]
            return row[[0, 1, *path]] @ b

        base = response(0.)
        # Obtain each segment's quadratic independently by three probes.
        def choices(mask):
            plus = response(mask.astype(float)) - base
            minus = response(-mask.astype(float)) - base
            q = (plus+minus)/2
            levels = [-bound, bound]
            if abs(q) > 1e-12:
                levels.append(np.clip((minus-plus)/(4*q), -bound, bound))
            return levels

        for split in range(8):
            mask = np.arange(8) < split
            values = [response(np.where(mask, a, c))-base
                      for a, c in product(choices(mask), choices(~mask))]
            np.testing.assert_allclose([lo[j, split], hi[j, split]],
                                       [min(values), max(values)], atol=1e-11, rtol=0.)
        # Construct a pair of piecewise constant witnesses for free extrema.
        active = np.flatnonzero(np.any(terms[:, j] != 0, axis=0))
        opts = [choices(np.arange(8) == k) for k in active]
        values = []
        for levels in product(*opts):
            sequence = np.zeros(8)
            if len(active):
                sequence[:] = levels[0]
                for k, v in zip(active, levels):
                    sequence[k:] = v
            assert np.count_nonzero(np.diff(sequence)) <= 2
            values.append(response(sequence)-base)
        limits = [v.sum() for v in extrema(terms[:, j], bound)]
        np.testing.assert_allclose(limits, [min(values), max(values)], atol=1e-11, rtol=0.)


def study(panels=512, seed=20261227, difference=False):
    bounds = (0.1, 0.5, 2.)
    results = []
    profiles = {"constant sign": 0, "one reversal": 0, "two reversals": 0, "square": 0}
    for i, (y, u) in enumerate(zip(*units(panels, seed, mixed=True))):
        if difference:
            y = np.diff(y, axis=1, prepend=0.)
        bank = models(y[:4], u[:4])
        # Order by command lag, not by greedy selection order.
        for path, b in zip(*bank):
            if max(path) >= 10:
                profiles["square"] += 1
            else:
                signs = np.sign(b[2:][np.argsort(path)])
                reversals = np.count_nonzero(np.diff(signs))
                profiles[("constant sign", "one reversal", "two reversals")[reversals]] += 1
        coef, terms = predictions(bank, y[4:], u[4:])
        residual = coef[0] - y[4:, ORIGINS+3]
        panel = []
        for bound in bounds:
            if i < 3:
                verify(bank, y[-1], u[-1], terms[:, -1], bound)
            peaks = scores(residual, terms, bound)
            radii = np.sort(peaks[:, :-1], axis=1)[:, 17]
            panel.append((radii, peaks[:, -1]))
        results.append(panel)
    print("ordered supports", profiles)
    return bounds, np.array(results)


def paired(d):
    return float(d.mean()), float(d.std(ddof=1)/np.sqrt(len(d)))


def report(difference):
    print("first difference of logged output", difference)
    bounds, results = study(difference=difference)
    print("order", NAMES)
    for bound, panel in zip(bounds, results.transpose(1, 0, 2, 3)):
        radii, test = panel[:, 0], panel[:, 1]
        hits = (test[:, None, :] <= radii[:, :, None]).astype(int)
        print("bound", bound, "widths", 2*radii.mean(axis=0))
        print("rows calibration, columns test")
        print(hits.sum(axis=0))
        print("larger unit scores vs previous", (np.diff(test, axis=1) > 1e-11).sum(axis=0))
        for a, b in ((1, 0), (2, 1), (2, 0), (3, 2)):
            print(NAMES[a], "minus", NAMES[b], "on", NAMES[a],
                  "paired coverage and width with SE",
                  paired(hits[:, a, a]-hits[:, b, a]), paired(2*(radii[:, a]-radii[:, b])))


if __name__ == "__main__":
    # One change need not suffice for three ordered signs (+,-,+).
    toy = np.zeros((3, 1, 24, 8))
    toy[1, :, :, :3] = [1., -1., 1.]
    np.testing.assert_array_equal(scores(np.zeros((1, 24)), toy, 1.)[:, 0], [1., 1., 1., 3.])
    check_partitions()
    report(False)
    # Exploratory matched stress check after the one-change and free
    # unit scores agreed for the original plant measurement.
    report(True)
