"""Independent check for feedback_bands.jl. Requires NumPy. No measured data."""
import sys
import numpy as np


def draws():
    # Vectorized counter progression for the Julia example's SplitMix64 stream.
    z = np.arange(1, 512 * 30 * 81 + 1, dtype=np.uint64)
    z = z * np.uint64(0x9E3779B97F4A7C15) + np.uint64(20261215)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    v = ((z ^ (z >> 31)) >> 11).astype(float).reshape(512, 30, 81) / 2**52 - 1
    return v


def simulate(v):
    gain = 0.7 + 0.18 * v[:, :, 0]
    feedback = np.full(30, 0.4)
    feedback[-1] = 1.4
    x = e = 0.
    y = np.empty((512, 30, 64))
    u = np.empty_like(y)
    for k in range(64):
        e = 0.8 * e + 0.08 * v[:, :, k + 17]
        y[:, :, k] = x + e
        ref = 1.4 * v[:, :, 1 + k // 4]
        a = np.clip(ref - feedback * y[:, :, k], -1, 1)
        u[:, :, k] = a
        x = 0.72 * x + gain * a + 0.17 * a**2
    return y[:, :, 16:], u[:, :, 16:]


def errors(y, u, train, test, degree):
    # Rebuild windows without the package's lag or fitting helpers.
    ym, um = y[train].mean(), u[train].mean()
    ys, us = y[train].std(), u[train].std()
    a, b = (y - ym) / ys, (u - um) / us
    base = [np.ones_like(a[:, 1:-2]), a[:, 1:-2], a[:, :-3], b[:, 1:-2], b[:, :-3]]
    if degree == 2:
        base.append(b[:, 1:-2]**2)
    design = np.stack(base, axis=-1)
    coef, _, rank, _ = np.linalg.lstsq(design[train].reshape(-1, len(base)),
                                        a[train, 3:].ravel(), rcond=None)
    assert rank == len(base)
    return abs(design[test] @ coef * ys + ym - y[test, 3:])


def select(y, u, drop):
    batch = np.arange(9) // 3
    keep = batch != drop
    losses = []
    for degree in (1, 2):
        folds = []
        for j in np.unique(batch[keep]):
            tr = np.flatnonzero(keep & (batch != j))
            val = np.flatnonzero(batch == j)
            err = errors(y, u, tr, val, degree)
            folds.append(np.sqrt((err**2).mean(axis=1)).mean())
        losses.append(np.mean(folds))
    return int(losses[0] - losses[1] > 0.005)


def study(panels, check_path=None):
    choices, hits, widths, decisions = [], [], [], []
    clips = np.zeros(2, dtype=int)
    rotated = ties = 0
    for v in panels:
        outputs, inputs = simulate(v)
        clips += (abs(inputs[:, -2:]) == 1).sum(axis=(0, 2))
        for y, u in zip(outputs, inputs):
            picks = [select(y, u, j) for j in (-1, 0, 1, 2)]
            choices.append(picks)
            err = errors(y, u, np.arange(9), np.arange(9, 30), 1 + picks[0])
            cal = err[:19]
            radius = np.sort(cal.max(axis=1))[17]
            point = np.sort(cal, axis=0)[17]
            widths.append((radius, point.mean()))
            ok = err[19:, None, :] <= np.stack([np.full(45, radius), point])
            # Rotate the held-out unit among the 20 matched runs without refitting.
            maxima = err[:20].max(axis=1)
            rank = 1 + (maxima[:, None] > maxima[None, :]).sum(axis=1)
            assert bool(rank[-1] <= 18) == bool(ok[0, 0].all())
            ties += int(len(np.unique(maxima)) < 20)
            rotated += int((rank <= 18).sum())
            hits.append(ok)
            decisions.append("".join(map(str, picks + ok.ravel().astype(int).tolist())))
    c = np.array(choices)
    h = np.array(hits)
    flips = c[:, 1:] != c[:, :1]
    print("quadratic, changed deletions, panels with change:",
          c[:, 0].sum(), flips.sum(), flips.any(axis=1).sum())
    print("mean half-widths:", np.mean(widths, axis=0))
    print("matched/shifted rows, simultaneous/pointwise columns")
    print("whole runs", h.all(axis=3).sum(axis=0))
    print("target hits", h.sum(axis=(0, 3)))
    print("clipped commands", clips)
    print("rotated successes, tied panels", rotated, ties)
    # Order-sensitive regression check over the complete decision stream.
    digest = 0
    for bit in "".join(decisions):
        digest = (digest * 131 + int(bit)) % 2**64
    print("decision checksum", hex(digest))
    if check_path:
        with open(check_path, encoding="ascii") as f:
            actual = f.read().splitlines()
        assert len(actual) == len(decisions)
        for i, (a, b) in enumerate(zip(actual, decisions), 1):
            assert a == b, f"decision mismatch in panel {i}"
        print("all decisions match")


if __name__ == "__main__":
    if sys.argv[1:] == ["--replicate"]:
        rng = np.random.Generator(np.random.PCG64(20261216))
        study((2 * rng.random((512, 30, 81)) - 1 for _ in range(8)))
    else:
        study([draws()], sys.argv[1] if len(sys.argv) > 1 else None)
