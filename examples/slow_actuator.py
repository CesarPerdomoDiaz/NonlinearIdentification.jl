"""Slow actuator study, second program, written from the protocol text alone.

    slow_actuator.py check   software check with seed 20271399
    slow_actuator.py run     the registered study, once
    slow_actuator.py run "pole 0.99" changing   only these cases, after a crash

CSV goes to standard output, timing to standard error.
"""
import os
import sys
import time
from collections import namedtuple

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

T = 1500                    # samples per window
FIRST, LAST = 84, 1499      # scored transitions, inclusive
WINDOWS = 24                # windows per panel
REASSIGNMENTS = 199
CUTOFF = 10                 # reject at this rank or lower
DEPARTURE = 0.2             # the gated departure, also the pilot's target
STARTS = (61, 301, 601, 901, 1201)      # first sample of each block
HOLDS = (60, 75, 75, 75, 75)            # samples per held level
SCALES = np.array([1.0, 0.1, 0.1, 0.1, 0.1])
ENDS = (300, 600, 900, 1200, 1499)      # last scored transition of each block
FLOOR = 1e-4
Z95 = 1.959963984540054
HEADER = "case,seed,candidate,rejections,panels,wilson_low,wilson_high,rank_sum,b0,b1,b2"

# early and late are the sensor scale s up to t = 300 and after it.
Law = namedtuple("Law", "early late correlation pole departure", defaults=(DEPARTURE,))
STATIONARY = Law(0.4, 0.4, 0.8, 0.98)
CHANGING = Law(0.4, 0.04, 0.8, 0.98)
# These rows keep the stationary pilot: the test does not know what changed.
SENSITIVITY = (("pole 0.97", STATIONARY._replace(pole=0.97)),
               ("pole 0.99", STATIONARY._replace(pole=0.99)),
               ("noise +25%", STATIONARY._replace(early=0.5, late=0.5)),
               ("correlation 0.9", STATIONARY._replace(correlation=0.9)),
               ("departure 0.15", STATIONARY._replace(departure=0.15)))

# ---------------------------------------------------------------- draws

GAMMA = 0x9E3779B97F4A7C15
_U = np.uint64


def mix(a):
    """G of the protocol on an array of unsigned 64-bit integers."""
    a = np.atleast_1d(np.asarray(a, dtype=_U)) + _U(GAMMA)
    a = (a ^ (a >> _U(30))) * _U(0xBF58476D1CE4E5B9)
    a = (a ^ (a >> _U(27))) * _U(0x94D049BB133111EB)
    return a ^ (a >> _U(31))


def make_key(seed, panel, window, stream):
    """Keys for broadcast arrays of panels and windows."""
    k = mix(mix(np.array([seed], dtype=_U)) ^ np.asarray(panel, dtype=_U))
    return mix(mix(k ^ np.asarray(window, dtype=_U)) ^ _U(stream))


def draws(key, count):
    """draw(key, 1..count) along a new last axis."""
    steps = np.arange(1, count + 1, dtype=_U) * _U(GAMMA)
    return mix(np.asarray(key, dtype=_U)[..., None] + steps)


def uniforms(key, count):
    return ((draws(key, count) >> _U(11)).astype(np.float64) + 0.5) / 2.0**53


def normals(key, count):
    u = uniforms(key, 2 * count)
    return np.sqrt(-2.0 * np.log(u[..., 0::2])) * np.cos(2.0 * np.pi * u[..., 1::2])


def permutations(key, count):
    """p[..., j, b, h]: the level that hold h receives, for `count` reassignments."""
    d = draws(key, 15 * count).reshape(np.shape(key) + (count, 5, 3))
    p = np.broadcast_to(np.arange(4), d.shape[:-1] + (4,)).copy()
    for i in (3, 2, 1):
        k = (d[..., 3 - i] % _U(i + 1)).astype(np.int64)[..., None]
        other = np.take_along_axis(p, k, -1)
        np.put_along_axis(p, k, p[..., i:i + 1].copy(), -1)
        p[..., i:i + 1] = other
    return p

# ---------------------------------------------------------------- simulation


def scale(law):
    """s[t] at index t, for t = 1..T (index 0 is unused)."""
    s = np.full(T + 1, law.early)
    s[301:] = law.late
    return s


def assignment(seed, panel, window):
    """First 60 samples (60, N) and scaled held levels (N, 5, 4)."""
    n = normals(make_key(seed, panel, window, 1), 80)
    return n[:, :60].T, n[:, 60:].reshape(-1, 5, 4) * SCALES[:, None]


def expand(prefix, levels):
    """Reference r[t, N] at index t, for t = 1..T."""
    r = np.empty((T + 1, levels.shape[0]))
    r[0] = 0.0
    r[1:61] = prefix
    for b, (start, hold) in enumerate(zip(STARTS, HOLDS)):
        for h in range(4):
            r[start + h * hold:start + (h + 1) * hold] = levels[:, b, h]
    return r


def sensor(seed, panel, window, law):
    """Sensor error e[t, N] at index t, for t = 1..T."""
    g = normals(make_key(seed, panel, window, 2), T).T
    a, c = law.correlation, np.sqrt(1.0 - law.correlation**2)
    if law.correlation == 0.8:
        c = 0.6
    q = np.zeros((T + 1, g.shape[1]))
    q[1] = g[0]
    for t in range(2, T + 1):
        q[t] = a * q[t - 1] + c * g[t - 1]
    return q * scale(law)[:, None]


def loop(r, e, pole):
    """Closed loop from zero states. Returns x and u at index t."""
    x = np.zeros((T + 2, r.shape[1]))
    u = np.zeros((T + 1, r.shape[1]))
    for t in range(1, T + 1):
        c = np.minimum(np.maximum(r[t] - 0.55 * (x[t] + e[t]), -1.0), 1.0)
        u[t] = pole * u[t - 1] + (1.0 - pole) * c
        x[t + 1] = 0.65 * x[t] + 0.7 * u[t] + 0.08 * u[t] ** 2
    return x, u


def filtered(r):
    """The assignment filter f at index t, always with the assumed pole."""
    f = np.zeros_like(r)
    c = np.minimum(np.maximum(r, -1.0), 1.0)
    for t in range(1, T + 1):
        f[t] = 0.98 * f[t - 1] + 0.02 * c[t]
    return f


def pilot(seed, count, law):
    """Coefficients b0, b1, b2 from panel 0, windows 1 to count."""
    s = scale(law)
    t = np.arange(FIRST, LAST + 1)
    a = law.correlation
    weight = 1.0 / (s[t + 1]**2 + 0.65**2 * s[t]**2 - 2 * 0.65 * a * s[t] * s[t + 1])
    gram, moment = np.zeros((3, 3)), np.zeros(3)
    for first in range(1, count + 1, 128):
        window = np.arange(first, min(first + 128, count + 1))
        r = expand(*assignment(seed, 0, window))
        _, u = loop(r, sensor(seed, 0, window, law), law.pole)
        _, v = loop(r, np.zeros_like(r), 0.98)
        f = filtered(r)
        design = np.stack([np.ones((t.size, window.size)), f[t]**2, v[t]**2])
        gram += np.einsum("itn,t,jtn->ij", design, weight, design)
        moment += np.einsum("itn,t,tn->i", design, weight, DEPARTURE * u[t]**2)
    return np.linalg.solve(gram, moment)

# ---------------------------------------------------------------- test


def block_weights(residual):
    """Weights (N, 5) from a residual (1416, N) over the scored transitions."""
    square = residual**2
    whole = square.mean(axis=0)
    weight = np.empty((residual.shape[1], 5))
    first = FIRST
    for b, last in enumerate(ENDS):
        mean = square[first - FIRST:last + 1 - FIRST].mean(axis=0)
        weight[:, b] = 1.0 / np.maximum(mean, FLOOR * whole)
        first = last + 1
    return weight


def scores(prefix, levels, truth, change, b):
    """Scores (2, A) of the truth and the departure for A assignments.

    levels is (K, A, 5, 4). truth is E and change is the departure times u^2,
    both (1416, K).
    """
    shape = levels.shape[:2]
    f, v, m = np.zeros(shape[0]), np.zeros(shape[0]), np.zeros(shape[0])
    for r in prefix:                                    # t = 1..60 is common
        f = 0.98 * f + 0.02 * np.minimum(np.maximum(r, -1.0), 1.0)
        v = 0.98 * v + 0.02 * np.minimum(np.maximum(r - 0.55 * m, -1.0), 1.0)
        m = 0.65 * m + 0.7 * v + 0.08 * v * v
    f, v, m = (np.repeat(a[:, None], shape[1], axis=1) for a in (f, v, m))
    a, z, v2 = np.empty(shape), np.empty(shape), np.empty(shape)
    sums = np.zeros((3, 5) + shape)                     # z E, z change, z^2
    b0, b1, b2 = (float(value) for value in b)
    t = 61
    for block, hold in enumerate(HOLDS):
        with_truth, with_change, energy = sums[:, block]
        for h in range(4):
            level = np.ascontiguousarray(levels[:, :, block, h])
            push = 0.02 * np.minimum(np.maximum(level, -1.0), 1.0)
            for t in range(t, min(t + hold, LAST + 1)):
                f *= 0.98
                f += push
                np.multiply(m, -0.55, out=a)
                a += level
                np.maximum(a, -1.0, out=a)
                np.minimum(a, 1.0, out=a)
                a *= 0.02
                v *= 0.98
                v += a
                np.multiply(v, v, out=v2)
                m *= 0.65
                np.multiply(v, 0.7, out=a)
                m += a
                np.multiply(v2, 0.08, out=a)
                m += a
                if t >= FIRST:
                    np.multiply(f, f, out=z)
                    z *= b1
                    v2 *= b2
                    z += v2
                    z += b0
                    np.multiply(z, truth[t - FIRST, :, None], out=a)
                    with_truth += a
                    np.multiply(z, change[t - FIRST, :, None], out=a)
                    with_change += a
                    z *= z
                    energy += z
            t += 1
    result = np.empty((2, shape[1]))
    for i, residual in enumerate((truth, truth - change)):
        w = block_weights(residual).T[:, :, None]       # (5, K, 1)
        top = sums[0] - sums[1] if i else sums[0]
        result[i] = -(w * top).sum((0, 1)) / np.sqrt((w * sums[2]).sum((0, 1)))
    return result


def ranks(score):
    """Rank of assignment 0. Ties count against rejection."""
    return 1 + (score[..., 1:] >= score[..., :1]).sum(axis=-1)


def panel_scores(seed, panels, law, b, windows=WINDOWS, count=REASSIGNMENTS):
    """Scores (len(panels), 2, 1 + count). Column 0 is the actual assignment."""
    panels = np.asarray(panels)
    panel = np.repeat(panels, windows)
    window = np.tile(np.arange(1, windows + 1), panels.size)
    prefix, levels = assignment(seed, panel, window)
    e = sensor(seed, panel, window, law)
    _, u = loop(expand(prefix, levels), e, law.pole)
    truth = e[FIRST + 1:LAST + 2] - 0.65 * e[FIRST:LAST + 1]
    change = law.departure * u[FIRST:LAST + 1]**2
    result = np.empty((panels.size, 2, 1 + count))
    for i in range(panels.size):
        part = slice(i * windows, (i + 1) * windows)
        p = permutations(make_key(seed, panel[part], window[part], 3), count)
        own = levels[part][:, None]
        moved = np.take_along_axis(np.broadcast_to(own, p.shape), p, -1)
        result[i] = scores(prefix[:, part], np.concatenate([own, moved], axis=1),
                           truth[:, part], change[:, part], b)
    return result


def tally(job):
    """Rejections and rank sums of a group of panels, for both candidates."""
    seed, panels, law, b = job
    rank = ranks(panel_scores(seed, panels, law, b))
    return (rank <= CUTOFF).sum(axis=0), rank.sum(axis=0)

# ---------------------------------------------------------------- report


def wilson(k, n):
    p, z2 = k / n, Z95**2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return centre - half, centre + half


def study(cases, pilots, processes):
    """cases: (name, seed, panels, law, pilot name). pilots: name -> arguments."""
    print(HEADER, flush=True)
    start = time.perf_counter()
    fitted = {name: pilot(*arguments) for name, arguments in pilots.items()}
    print(f"pilots {time.perf_counter() - start:.1f} s", file=sys.stderr, flush=True)
    pool = None
    if processes > 1:
        import multiprocessing
        pool = multiprocessing.get_context("spawn").Pool(processes)
    try:
        for name, seed, panels, law, source in cases:
            b = fitted[source]
            jobs = [(seed, range(i, min(i + 8, panels + 1)), law, b)
                    for i in range(1, panels + 1, 8)]
            parts = list((pool.imap_unordered if pool else map)(tally, jobs))
            rejected = sum(part[0] for part in parts)
            rank_sum = sum(part[1] for part in parts)
            for i, candidate in enumerate(("truth", "departure")):
                low, high = wilson(int(rejected[i]), panels)
                print(f"{name},{seed},{candidate},{rejected[i]},{panels},{low:.6f},"
                      f"{high:.6f},{rank_sum[i]}," + ",".join(f"{c:.12g}" for c in b),
                      flush=True)
            print(f"{name} {time.perf_counter() - start:.1f} s", file=sys.stderr, flush=True)
    finally:
        if pool:
            pool.terminate()
            pool.join()


def check():
    seed = 20271399
    rows = (("stationary", STATIONARY), ("changing", CHANGING)) + SENSITIVITY
    study([("check " + name, seed, 24, law, "changing" if name == "changing" else "stationary")
           for name, law in rows],
          {"stationary": (seed, 16, STATIONARY), "changing": (seed, 16, CHANGING)}, 1)


def run(names=()):
    """All cases in protocol order, or only the named ones (the crash rule)."""
    cases = [("stationary", 20271303, 2048, STATIONARY, "stationary"),
             ("changing", 20271304, 2048, CHANGING, "changing")]
    cases += [(name, 20271305 + i, 512, law, "stationary")
              for i, (name, law) in enumerate(SENSITIVITY)]
    unknown = set(names) - {case[0] for case in cases}
    if unknown:
        sys.exit(f"unknown case: {', '.join(sorted(unknown))}")
    if names:
        cases = [case for case in cases if case[0] in names]
    pilots = {"stationary": (20271301, 512, STATIONARY), "changing": (20271302, 512, CHANGING)}
    study(cases, {case[4]: pilots[case[4]] for case in cases}, min(4, os.cpu_count() or 1))


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:2] == ["run"]:
        run(sys.argv[2:])
    else:
        sys.exit(__doc__)
