"""Checks of slow_actuator.py. No registered seed is used here."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slow_actuator as s
import numpy as np

SEED = 990000001
MASK = 2**64 - 1


def G(a):
    a = (a + 0x9E3779B97F4A7C15) & MASK
    a = ((a ^ (a >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    a = ((a ^ (a >> 27)) * 0x94D049BB133111EB) & MASK
    return a ^ (a >> 31)


def key(seed, panel, window, stream):
    return G(G(G(G(seed) ^ panel) ^ window) ^ stream)


def draw(k, i):
    return G((k + i * 0x9E3779B97F4A7C15) & MASK)


def uniform(k, i):
    return ((draw(k, i) >> 11) + 0.5) / 2**53


def normal(k, i):
    return math.sqrt(-2 * math.log(uniform(k, 2 * i - 1))) * math.cos(2 * math.pi * uniform(k, 2 * i))


def clip(a):
    return max(-1.0, min(1.0, a))


def shuffle(k, j, b):
    p = [0, 1, 2, 3]
    for i in (3, 2, 1):
        o = draw(k, 3 * (5 * (j - 1) + b - 1) + 4 - i) % (i + 1)
        p[i], p[o] = p[o], p[i]
    return p


def plain_scores(seed, panel, windows, count, law, b):
    """The whole test in scalar Python, one sample at a time."""
    top = [[0.0] * (count + 1) for _ in range(2)]
    low = [[0.0] * (count + 1) for _ in range(2)]
    for w in range(1, windows + 1):
        k1, k2, k3 = (key(seed, panel, w, stream) for stream in (1, 2, 3))
        start = [normal(k1, i) for i in range(1, 61)]
        held = [normal(k1, i) for i in range(61, 81)]

        def reference(j):
            r = [0.0] + start
            for block in range(1, 6):
                p = shuffle(k3, j, block) if j else [0, 1, 2, 3]
                for h in range(4):
                    level = held[4 * (block - 1) + p[h]] * (1.0 if block == 1 else 0.1)
                    r += [level] * (60 if block == 1 else 75)
            return r

        size = [0.0] + [law.early if t <= 300 else law.late for t in range(1, 1501)]
        q, e = 0.0, [0.0]
        for t in range(1, 1501):
            g = normal(k2, t)
            a = law.correlation
            q = g if t == 1 else a * q + math.sqrt(1 - a * a) * g
            e.append(size[t] * q)
        r, x, u, y, applied = reference(0), 0.0, 0.0, [0.0], [0.0]
        for t in range(1, 1501):
            y.append(x + e[t])
            u = law.pole * u + (1 - law.pole) * clip(r[t] - 0.55 * y[t])
            applied.append(u)
            x = 0.65 * x + 0.7 * u + 0.08 * u * u
        # The residuals come from the measured record, not from the sensor error.
        fits = [[y[t + 1] - 0.65 * y[t] - 0.7 * applied[t] - c * applied[t]**2
                 for t in range(84, 1500)] for c in (0.08, 0.08 + law.departure)]
        weights = []
        for residual in fits:
            floor = 1e-4 * sum(v * v for v in residual) / 1416
            row = []
            for first, last in ((84, 300), (301, 600), (601, 900), (901, 1200), (1201, 1499)):
                part = residual[first - 84:last - 83]
                row += [1 / max(floor, sum(v * v for v in part) / len(part))] * len(part)
            weights.append(row)
        for j in range(count + 1):
            r, f, v, m = reference(j), 0.0, 0.0, 0.0
            for t in range(1, 1500):
                f = 0.98 * f + 0.02 * clip(r[t])
                v = 0.98 * v + 0.02 * clip(r[t] - 0.55 * m)
                m = 0.65 * m + 0.7 * v + 0.08 * v * v
                if t >= 84:
                    z = b[0] + b[1] * f * f + b[2] * v * v
                    for i in range(2):
                        top[i][j] += weights[i][t - 84] * z * fits[i][t - 84]
                        low[i][j] += weights[i][t - 84] * z * z
    return [[-n / math.sqrt(d) for n, d in zip(top[i], low[i])] for i in range(2)]


class Draws(unittest.TestCase):
    def test_published_splitmix_values(self):
        self.assertEqual(int(s.mix(0)[0]), 0xE220A8397B1DCDAF)
        self.assertEqual(int(s.mix(1234567)[0]), 6457827717110365317)
        self.assertEqual(int(s.draws(np.uint64(1234567), 1)[0]), 3203168211198807973)

    def test_keys_and_draws_match_plain_integers(self):
        for seed, panel, window, stream in ((SEED, 0, 1, 1), (SEED, 2048, 24, 3), (SEED + 7, 17, 512, 2)):
            k = s.make_key(seed, panel, [window], stream)
            self.assertEqual(int(k[0]), key(seed, panel, window, stream))
            got = s.draws(k, 3000)[0]
            self.assertEqual([int(v) for v in got], [draw(int(k[0]), i) for i in range(1, 3001)])
            n = s.normals(k, 50)[0]
            for i in range(50):
                self.assertAlmostEqual(n[i], normal(int(k[0]), i + 1), delta=1e-13)

    def test_permutations(self):
        k = s.make_key(SEED, 1, np.arange(1, 201), 3)
        p = s.permutations(k, 199)
        self.assertTrue((np.sort(p, axis=-1) == np.arange(4)).all())
        for w, j, b in ((0, 1, 1), (3, 199, 5), (150, 77, 2), (199, 120, 4)):
            self.assertEqual(list(p[w, j - 1, b - 1]), shuffle(int(k[w]), j, b))
        code = p @ np.array([64, 16, 4, 1])
        for b in range(5):
            _, n = np.unique(code[:, :, b], return_counts=True)
            self.assertEqual(n.size, 24)
            expected = 200 * 199 / 24
            chi2 = ((n - expected)**2 / expected).sum()
            print(f"  block {b + 1}: chi2 over 24 orders {chi2:.1f} (23 df, 0.1% limit 49.7)")
            self.assertLess(chi2, 49.7)


class Test(unittest.TestCase):
    def test_scores_match_scalar_python(self):
        b = (0.001, 0.05, 0.12)
        laws = (s.STATIONARY, s.CHANGING, s.Law(0.5, 0.5, 0.9, 0.97),
                s.STATIONARY._replace(departure=0.15))
        worst = 0.0
        for panel, law in enumerate(laws, 1):
            got = s.panel_scores(SEED, [panel], law, b, windows=2, count=4)[0]
            worst = max(worst, np.abs(got - np.array(plain_scores(SEED, panel, 2, 4, law, b))).max())
        print(f"  largest score difference from scalar Python {worst:.1e}")
        self.assertLess(worst, 1e-10)

    def test_size_when_residual_ignores_assignment(self):
        # Random walks with a changing scale: far from the study's noise law,
        # but independent of the assignment, so the size must still be 5%.
        panels, k = 1200, 4
        rng = np.random.default_rng(990000002)
        rank = np.empty(panels, dtype=int)
        for i in range(panels):
            window = np.arange(1, k + 1)
            prefix, levels = s.assignment(SEED + 2, i + 1, window)
            p = s.permutations(s.make_key(SEED + 2, i + 1, window, 3), 199)
            own = levels[:, None]
            moved = np.take_along_axis(np.broadcast_to(own, p.shape), p, -1)
            noise = rng.standard_normal((1416, k)).cumsum(axis=0) * np.exp(rng.standard_normal(k))
            score = s.scores(prefix, np.concatenate([own, moved], axis=1), noise,
                             np.zeros((1416, k)), (0.001, 0.05, 0.12))
            rank[i] = s.ranks(score[0])
        rejected = int((rank <= 10).sum())
        z = (rank.mean() - 100.5) / (math.sqrt((200**2 - 1) / 12) / math.sqrt(panels))
        print(f"  size {rejected}/{panels} = {rejected / panels:.4f}, mean rank {rank.mean():.1f} (z {z:.2f})")
        self.assertLess(abs(rejected / panels - 0.05), 3.3 * math.sqrt(0.05 * 0.95 / panels))
        self.assertLess(abs(z), 3.3)

    def test_ties_count_against_rejection(self):
        self.assertEqual(int(s.ranks(np.array([1.0, 1.0, 0.5, 2.0]))), 3)

    def test_wilson(self):
        low, high = s.wilson(126, 512)
        self.assertEqual((round(low, 4), round(high, 4)), (0.2108, 0.2852))


if __name__ == "__main__":
    unittest.main(verbosity=2)
