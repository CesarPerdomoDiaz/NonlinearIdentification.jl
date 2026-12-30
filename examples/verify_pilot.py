"""Cross-check the Julia pilot planner with SciPy beta quantiles and integer sums."""
from fractions import Fraction
from math import ceil, comb

import numpy as np
from scipy.stats import beta, binom

from issuance_budget import issued

LEVEL = Fraction(181, 200)
GRID = np.arange(10, 2001, 5)


def at_least(n, k, milli, threshold):
    """Pr(X <= k) >= threshold by summing integer binomial weights."""
    terms = sum(comb(n, i) * milli**i * (1000 - milli)**(n-i) for i in range(k + 1))
    return terms * threshold.denominator >= threshold.numerator * 1000**n


def pilot_grid(m):
    losses = np.arange(m + 1)
    upper = np.full(m + 1, 1000, dtype=int)
    upper[:-1] = np.ceil(1000 * beta.ppf(.99, losses[:-1] + 1, m - losses[:-1])).astype(int)
    # Verify both sides of the rounded quantile in the independent
    # success-count representation, including all losses and no losses.
    assert np.all(binom.cdf(losses[:-1], m, upper[:-1] / 1000) <= .01 + 1e-12)
    assert np.all(binom.cdf(losses[:-1], m, (upper[:-1] - 1) / 1000) > .01 - 1e-12)
    for x in range(m):
        k = m - x - 1
        p = int(upper[x])
        # Exact complementary tail; use the shorter side for large m.
        def valid(q):
            if k <= x:
                return at_least(m, k, 1000 - q, Fraction(99, 100))
            mass = sum(comb(m, i) * q**i * (1000-q)**(m-i) for i in range(x + 1))
            return 100 * mass <= 1000**m
        assert valid(p) and not valid(p - 1)
    return upper


def design(batch):
    groups = GRID // batch
    allowed = (GRID - (181 * (GRID + 1) + 199) // 200) // batch
    # Largest acceptable outage rate for each roster size. The grid
    # is not monotone in size. Verify every decision boundary exactly.
    caps = np.floor(1000 * beta.ppf(.04, allowed + 1, groups - allowed)).astype(int)
    for n, k, p in zip(groups.tolist(), allowed.tolist(), caps.tolist()):
        assert at_least(n, k, p, Fraction(24, 25))
        assert not at_least(n, k, p + 1, Fraction(24, 25))
    result = np.full(1001, -1, dtype=int)
    for p in range(int(caps.max()) + 1):
        result[p] = GRID[np.flatnonzero(caps >= p)[0]]
    return result


def summarize(m, batch, policy, sizes):
    weights = binom.pmf(np.arange(m + 1), m, .05)
    planned = sizes > 0
    mass = weights[planned].sum()
    mean_n = np.dot(weights[planned], sizes[planned])/mass if mass else float("nan")
    print(f"{m:4} {batch} {policy:6} plan={mass:.7f} E[n|plan]={mean_n:.2f}", end="")
    for d in (20, 10):
        probs = {n: issued(int(n), batch, d, LEVEL) for n in np.unique(sizes[planned])}
        issuance = sum(weights[i] * float(probs[sizes[i]]) for i in np.flatnonzero(planned))
        low = sum(weights[i] for i in np.flatnonzero(planned)
                  if probs[sizes[i]] < Fraction(24, 25))
        abstain = mass - issuance
        assert abs(weights[~planned].sum() + abstain + issuance - 1) < 1e-12
        if d == 20 and policy == "upper":
            assert low <= .01 and abstain <= .0496
        print(f" | p={1/d:.2f} abstain={abstain:.7f} issue={issuance:.7f} low={low:.7f}", end="")
    print()


if __name__ == "__main__":
    plans = {b: design(b) for b in (1, 5)}
    for m in (50, 200, 1000):
        upper = pilot_grid(m)
        for b, table in plans.items():
            raw = table[np.arange(m + 1) * (1000 // m)]
            safe = table[upper]
            summarize(m, b, "raw", raw)
            summarize(m, b, "upper", safe)
            ok = np.flatnonzero(safe > 0)
            print("last feasible loss count", ok[-1] if ok.size else None)
            print("pilot examples (losses, upper per mille, n)",
                  [(x, int(upper[x]), int(safe[x])) for x in (0, m//40, m//20, m//10)])
