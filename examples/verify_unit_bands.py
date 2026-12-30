"""NumPy reconstruction of unit_bands.jl, plus a separate PCG64 replication."""
from itertools import permutations
import sys
import numpy as np
from verify_feedback_bands import errors

COUNTS = [2] * 6 + [20] + [4] * 19
SIZE = sum(1 + 80 * n for n in COUNTS)


def exact():
    hits = np.zeros(2, dtype=int)
    for repeated, test in permutations(range(20), 2):
        cal = [i for i in range(20) if i != test]
        pooled = sorted(cal + [repeated] * 19)
        hits += [test <= cal[17], test <= pooled[35]]
    np.testing.assert_array_equal(hits, [342, 326])
    return hits


def generate(replication):
    rng = np.random.Generator(np.random.PCG64(20261218))
    for start in range(0, 4096 if replication else 512, 64):
        if replication:
            yield 2 * rng.random((64, SIZE)) - 1
        else:
            z = np.arange(start * SIZE + 1, (start + 64) * SIZE + 1, dtype=np.uint64)
            z = z * np.uint64(0x9E3779B97F4A7C15) + np.uint64(20261217)
            z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
            yield ((z ^ (z >> 31)) >> 11).astype(float).reshape(64, SIZE) / 2**52 - 1


def records(v):
    offsets = np.cumsum([0] + [1 + 80 * n for n in COUNTS])
    gain = 0.7 + 0.18 * np.repeat(v[:, offsets[:-1]], COUNTS, axis=1)
    draws = np.delete(v, offsets[:-1], axis=1).reshape(len(v), sum(COUNTS), 80)
    x = e = 0.
    y = np.empty((*gain.shape, 64))
    u = np.empty_like(y)
    for k in range(64):
        e = 0.8 * e + 0.08 * draws[:, :, 16 + k]
        y[:, :, k] = x + e
        a = np.clip(1.4 * draws[:, :, k // 4] - 0.4 * y[:, :, k], -1, 1)
        u[:, :, k] = a
        x = 0.72 * x + gain * a + 0.17 * a**2
    return y[:, :, 16:], u[:, :, 16:]


def panel(y, u):
    units = np.arange(12) // 2
    loss = np.zeros((2, 6))
    for i in range(6):
        tr, va = np.flatnonzero(units != i), np.flatnonzero(units == i)
        for j in range(2):
            e = errors(y[:12], u[:12], tr, va, j + 1)
            loss[j, i] = np.mean(np.sqrt(np.mean(e**2, axis=1)))
    quadratic = int(loss[0].mean() - loss[1].mean() > 0.005)
    scores = errors(y, u, np.arange(12), np.arange(12, len(y)), quadratic + 1).max(axis=1)
    assert np.isfinite(scores).all()
    balanced = np.r_[scores[:4], scores[20:]].reshape(20, 4)
    first, worst = balanced[:, 0], balanced.max(axis=1)
    pooled = balanced[:-1].ravel()
    uneven = np.r_[scores[:20], first[1:-1]]
    widths = np.array([np.sort(first[:-1])[17], np.sort(worst[:-1])[17],
                       np.sort(pooled)[69], np.sort(uneven)[35]])
    hits = np.array([first[-1], worst[-1]])[:, None] <= widths
    for j, s in enumerate((first, worst)):
        ranks = 1 + (s[:, None] > s[None, :]).sum(axis=1)
        assert np.sum(ranks <= 18) == 18 and hits[j, j] == (ranks[-1] <= 18)
    return quadratic, widths, hits, balanced


def study(replication=False):
    data = [panel(y, u) for v in generate(replication) for y, u in zip(*records(v))]
    chosen, widths, hits, scores = map(np.array, zip(*data))
    # Center within each panel so between-fit differences do not inflate dependence.
    centered = scores - scores.mean(axis=1, keepdims=True)
    corr = np.corrcoef(centered.reshape(-1, 4).T)
    print("exact negative control", exact())
    print("panels, quadratic", len(data), chosen.sum())
    print("mean correlation of repeat scores", corr[np.triu_indices(4, 1)].mean())
    print("columns: first, maximum, balanced pool, uneven pool")
    print("mean radii", widths.mean(axis=0))
    print("first run, four runs", hits.sum(axis=0))
    for j in range(2):
        delta = hits[:, j, 2:].astype(int) - hits[:, j, j, None]
        print("pool differences, paired SE", delta.mean(axis=0),
              delta.std(axis=0, ddof=1) / np.sqrt(len(data)))
    checksum = 0
    for choice, covered in zip(chosen, hits):
        for bit in [choice, *covered.ravel()]:
            checksum = (131 * checksum + int(bit)) % 2**64
    print("decision checksum", hex(checksum))


if __name__ == "__main__":
    study("--replicate" in sys.argv)
