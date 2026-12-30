"""Cheap deterministic probes for the assignment replay. No panel draws."""
from pathlib import Path
import sys
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import feedback_numpy as f
import replay_closed_loop as r


class OrbitTest(unittest.TestCase):
    def test_group(self):
        for j in range(20):
            assert_array_equal(f.PERM[j, :60], f.T[:60])
            assert_array_equal(f.HELD[f.PERM[j]], f.PERM[j, f.HELD])
            for k in range(20):
                assert_array_equal(f.PERM[j, f.PERM[k]], f.PERM[(j+k) % 20])
        self.assertEqual(len(r.START)*4, 400)
        self.assertEqual(len(r.PHASE)*4, 392)
        self.assertEqual(r.PHASE[0], 89)
        self.assertEqual(r.PHASE[-1], 1490)
        self.assertRaises(KeyError, f.panel_arrays, "other")

    def test_state(self):
        x = np.zeros((1, 4, 1500))
        x[0, 0, -1] = 2.
        for reset in (True, False):
            z = f.linear(x, reset, .75)
            self.assertEqual(z[0, 0, -1], .25)
            self.assertEqual(z[0, 1, 0], 0 if reset else .1875)
            u, y = f.loop(x, reset, .75, np.zeros_like(x))
            self.assertEqual(y[0, 1, 0], 0 if reset else .18)
            self.assertEqual(u[0, 0, -1], .25)
            p = x.copy()
            p[0, 1, 0] = 3.
            ar = f.linear(p, reset, .8, True)
            self.assertAlmostEqual(ar[0, 1, 0], 3. if reset else .8*1.2+.6*3)
        f1 = np.broadcast_to(f.T, (2, 20, 4, 1500))
        assert_array_equal(f.lag_square(f1, np.array([3, 21]))[:, 0, 2, 0], [80**2, 62**2])

    def test_transition(self):
        self.assertAlmostEqual(1/f.known(True)[216], .05256)
        self.assertAlmostEqual(1/f.known(True)[217], .000612)
        assert_allclose(1/f.known(False), .0612)
        e = np.zeros((1, 4, 1416))
        e[0, 0, 216] = 2.
        values = np.stack([f.precision(e, m)[0] for m in ("R", "B", "C", "BC")])
        assert_allclose(values[:, 0, 216], [75, 3540000, 75, 3540000])
        assert_allclose(values[:, 0, 217], [75, 75, 3540000, 3540000])
        assert_allclose(values[:, 1:], 1.)

    def test_projection(self):
        x = np.arange(6000).reshape(1, 4, 1500)
        raw = np.sin(.017*x) + np.cos(.39*x)
        e = .4*np.cos(.05*x)
        for reset in (True, False):
            held = raw[..., f.HELD]
            orbit = f.rotated(held)
            ar = f.linear(e, reset, .8, True)
            err, _, _, _, _ = f.record(held, ar, True, reset, .98, False)
            z = r.predict(*f.features(orbit, reset, .98), [.02, .2, .08])
            w = f.precision(err)
            scores = f.signed(z, err, w)[0]
            direct = []
            for v in z[0]:
                a, b = (np.sqrt(w[0])*q for q in (v, err[0]))
                direct.append(-np.vdot(a, b)/np.linalg.norm(a))
            assert_allclose(scores, direct, atol=1e-10)
            self.assertFalse(f.decisions(f.signed(z, np.zeros_like(err), w))[0])
            self.assertRaises(ArithmeticError, f.signed, 0*z, err, w)
        self.assertRaises(ValueError, f.decisions, np.zeros((3, 19)))
        self.assertRaises(ValueError, f.decisions, np.full((2, 20), np.nan))

    def test_intervention(self):
        raw = np.zeros((1, 4, 1500))
        raw[..., 60], raw[..., 73] = 1., -1.
        shock = np.full_like(raw, -.4)
        for sign in (-1, 1):
            changed = r.intervene(raw, shock, sign)
            assert_allclose(changed[..., 66], sign*.4)
            assert_allclose(changed[..., 78], -sign*.4)
            assert_array_equal(abs(changed), abs(shock))
            assert_array_equal(changed[..., 79:], shock[..., 79:])
            assert_array_equal(changed[..., :66], shock[..., :66])


if __name__ == "__main__":
    unittest.main()
