"""Matched loss of a batch. Run with Python 3 and NumPy from the repo root."""
from collections import Counter
from itertools import product

import numpy as np

from verify_switching import changes, reduce_row, row


GRID = list(product((-1, 0, 1), repeat=5))
PROBES = np.array([row(h) for h in GRID], dtype=float)


def balanced_assignment():
    # Exploratory feasibility solution. Group sign-reversed histories together.
    # Columns index the six canonical (start, middle, end) triples.
    triples = [(0, 1, -1), (0, 1, 0), (1, -1, 0), (1, -1, 1), (1, 0, -1), (1, 0, 1)]
    allocation = {(0, 1): "201120", (0, 2): "120102", (0, 3): "201012",
                  (1, 2): "112200", (1, 3): "001221", (2, 3): "122100"}
    result = {}
    for h in GRID:
        if len(changes(h)) == 2:
            i, j = changes(h)
            t = (h[0], h[i + 1], h[-1])
            k = triples.index(max(t, tuple(-x for x in t)))
            result[h] = int(allocation[i, j][k])
    return result


def batches(plan):
    allocation = balanced_assignment()
    groups = [[], [], []]
    for h in GRID:
        c = changes(h)
        if len(c) <= 1:
            for group in groups:
                group.append(h)
        elif len(c) == 2:
            # XOR of zero-based switch positions groups disjoint pairs.
            if plan == "balanced":
                i = allocation[h]
            elif plan == "distributed":
                i = (h[0] + h[-1]) % 3
            else:
                i = (c[0] ^ c[1]) - 1
            groups[i].append(h)
    assert all(len(group) == 51 for group in groups)
    if plan == "balanced":
        for g in groups:
            assert all(Counter(col) == {-1: 17, 0: 17, 1: 17} for col in zip(*g))
            pairs = Counter(tuple(changes(h)) for h in g if len(changes(h)) == 2)
            assert len(pairs) == 6 and set(pairs.values()) == {4}
    return groups


def assess(groups, lost):
    records = [(i, h) for i, g in enumerate(groups) if i != lost for h in g]
    pivots = {}
    for _, h in records:
        v = reduce_row(h, pivots)
        if any(v):
            k = next(k for k, x in enumerate(v) if x)
            pivots[k] = [x / v[k] for x in v]
    mask = np.array([not any(reduce_row(h, pivots)) for h in GRID])
    x = np.array([row(h) for _, h in records], dtype=float)
    z = np.array([[i == j for j in range(3)] for i, _ in records], dtype=float)
    weights = PROBES @ np.linalg.pinv(x, rcond=1e-10)
    error = np.linalg.norm(weights @ x - PROBES, axis=1)
    np.testing.assert_array_equal(error < 1e-9, mask)
    assert np.linalg.matrix_rank(x) == len(pivots)
    # Check estimable functionals with an independent, full-rank QR solve.
    cols = sorted(pivots)
    q, r = np.linalg.qr(x[:, cols])
    ref = np.linalg.solve(r.T, PROBES[mask][:, cols].T).T @ q.T
    np.testing.assert_allclose(ref, weights[mask], atol=1e-11, rtol=0)
    # Each shock is independent, with variance one. The second model
    # averages individual and shared shock variances at fixed marginal SD.
    iid = np.sum(weights**2, axis=1)
    shared = np.sum((weights @ z)**2, axis=1)
    sd = np.sqrt(np.column_stack((iid, (iid + shared) / 2)))
    # Independent check using the dense covariance on the QR weights.
    cov = (np.eye(len(records)) + z @ z.T) / 2
    np.testing.assert_allclose(sd[mask, 1]**2, np.diag(ref @ cov @ ref.T), atol=1e-11, rtol=0)
    sd[~mask] = np.nan
    return len(pivots), mask, sd


if __name__ == "__main__":
    plans = {p: batches(p) for p in ("concentrated", "distributed", "balanced")}
    pooled = Counter(sum(plans["concentrated"], []))
    assert all(Counter(sum(groups, [])) == pooled for groups in plans.values())
    results = {(plan, lost): assess(groups, lost)
               for plan, groups in plans.items()
               for lost in range(3)}
    common = np.logical_and.reduce([m for _, m, _ in results.values()])
    assert common.sum() == 27
    for (plan, _), (rank, mask, _) in results.items():
        expected = (19, 168) if plan == "concentrated" else (21, 0)
        assert (rank, (~mask).sum()) == expected
    print("common histories", common.sum())
    print("plan lost rank outside iid shared common_iid common_shared")
    for (plan, lost), (rank, mask, sd) in results.items():
        worst = np.r_[sd[mask].max(axis=0), sd[common].max(axis=0)]
        print(plan, lost + 1, rank, (~mask).sum(), *(f"{v:.6f}" for v in worst))
