"""Finite issuance grid under shared outages. Python standard library only."""
from fractions import Fraction
from math import ceil, comb

TARGET = Fraction(19, 20)
LEVELS = (Fraction(9, 10), Fraction(181, 200))


def issued(n, batch, denominator, level):
    """Each batch is lost independently with probability 1/denominator."""
    assert n % batch == 0
    groups = n // batch
    rank = ceil((n + 1) * level)
    allowed = (n - rank) // batch
    # Binomial lower tail in integer weights, starting from zero outages.
    term = (denominator - 1)**groups
    mass = 0
    for lost in range(allowed + 1):
        mass += term
        term = term * (groups - lost) // ((lost + 1) * (denominator - 1))
    return Fraction(mass, denominator**groups)


def direct(n, batch, denominator, level):
    # Independent summation over the number of observable batches.
    groups = n // batch
    rank = ceil((n + 1) * level)
    return Fraction(sum(comb(groups, good) * (denominator - 1)**good
                        for good in range(groups + 1) if batch * good >= rank),
                    denominator**groups)


def grid(batch, denominator, level):
    rows = {n: issued(n, batch, denominator, level) for n in range(10, 2001, 5)}
    first = next((n for n, p in rows.items() if p >= TARGET), None)
    last_bad = max(n for n, p in rows.items() if p < TARGET)
    best = max(rows, key=rows.get)
    checks = {10, last_bad, best}
    if first is not None:
        checks.update([first - 5, first, first + 5])
    for n in checks:
        assert rows[n] == direct(n, batch, denominator, level)
    if first is None:
        return None, (best, float(rows[best])), last_bad
    rank = ceil((first + 1) * level)
    # P(miss | issued) <= P(complete-data miss) / P(issued).
    lower = 1 - Fraction(first + 1 - rank, first + 1) / rows[first]
    if level == LEVELS[1]:
        assert lower >= LEVELS[0]
    return (first, rank, float(rows[first]), float(rows[first + 5]), float(lower)), last_bad


if __name__ == "__main__":
    print("loss, group, level: (first, rank, issue, next issue, conditional lower bound), last failure")
    print("If none: None, (best n, best issue), last failure")
    for d in (20, 10):
        for size in (1, 5):
            for q in LEVELS:
                print(1/d, size, float(q), grid(size, d, q))
