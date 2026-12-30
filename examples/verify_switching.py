"""Exact Python reference for the input-only switching experiment (stdlib)."""
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import prod


def row(history):
    return [1, *history, *map(prod, combinations_with_replacement(history, 2))]


def reduce_row(history, pivots):
    x = list(map(Fraction, row(history)))
    for i, v in sorted(pivots.items()):
        if x[i]:
            x = [a - x[i] * b for a, b in zip(x, v)]
    return x


def changes(history):
    return [i for i in range(4) if history[i] != history[i + 1]]


def eligible(history, stage):
    c = changes(history)
    return len(c) <= 1 or (len(c) == 2 and c[1] - c[0] <= stage)


def check(levels):
    grid = list(product(levels, repeat=5))
    for stage in range(4):
        train = [h for h in grid if eligible(h, stage)]
        pivots = {}
        for h in train:
            v = reduce_row(h, pivots)
            if any(v):
                i = next(i for i, x in enumerate(v) if x)
                pivots[i] = [x / v[i] for x in v]
        outside = {h for h in grid if any(reduce_row(h, pivots))}
        predicted = {h for h in grid if any(j - i > stage
                     for i in changes(h) for j in changes(h))}
        assert outside == predicted
        print(len(levels), stage, len(train), len(pivots), len(outside))


if __name__ == "__main__":
    print("levels stage rows rank outside")
    check((-1, 0, 1))
    check((-1, 1))
