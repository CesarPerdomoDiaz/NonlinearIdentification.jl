"""Independent first-panel score audit at the original spent budget seeds."""
from pathlib import Path
import math
import sys
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import feedback_numpy as f

ROWS = np.array([i for i in range(6000) if 83 <= i % 1500 <= 1498])


def direct(base, shock, held, shared, reset, plant):
    ar = x = u = 0.
    signal, command, error, applied = [], [], [], []
    for i, g in enumerate(shock):
        t = i % 1500
        if not i or (reset and not t):
            ar, x, u = g, 0., 0.
        else:
            ar = .8*ar + .6*g
        e = ar * (.1 if shared and t >= 300 else 1.)
        width = 12 if t < 300 else 15
        source = i - t % width if held and t >= 60 else i
        z = base[source]
        v = min(1., max(-1., z - .55*(x+e)))
        u += (1-plant)*(v-u)
        x = .65*x + .7*u + .08*u*u
        signal.append(z)
        command.append(v)
        error.append(e)
        applied.append(u)
    lags = range(0, 22, 3)
    lag = max(lags, key=lambda k: abs(np.corrcoef(signal[21-k:60-k], command[21:60])[0, 1]))
    err = np.array(error)[ROWS+1] - .65*np.array(error)[ROWS]
    return np.array(signal), err, .2*np.array(applied)[ROWS]**2, lag


def scalar(signal, reset, pole, lag, e):
    weight = np.zeros(6000)
    for b in range(4):
        window = e[1416*b:1416*(b+1)]
        floor = 1e-4 * math.fsum(u*u for u in window)/1416
        for group in range(5):
            lo = max(83, 300*group-1)
            hi = 300*(group+1)-1
            q = math.fsum(u*u for u in window[lo-83:hi-83])/(hi-lo)
            weight[1500*b+lo:1500*b+hi] = 1/max(q, floor) if floor else 1.
    result = []
    for j in range(20):
        state, m, q, row = 0., 0., 0., 0
        for i in range(6000):
            t = i % 1500
            if reset and not t:
                state = 0.
            width = 12 if t < 300 else 15
            local = t-60 if t < 300 else t % 300
            src = i if t < 60 else i-local + (local-width*j) % (20*width)
            state += (1-pole)*(min(1., max(-1., signal[src]))-state)
            if 83 <= t+lag <= 1498:
                a = weight[i+lag]*state*state
                m += a*e[row]
                q += a*state*state
                row += 1
        assert row == 5664 and q > 0.
        result.append(m*m/q)
    return np.array(result)


def verify(seed):
    with np.load(f.ROOT / "outputs" / "closed_loop" / f"{seed}.npz", allow_pickle=False) as data:
        expected = data["bits"][0]
        multiplier = data["multiplier"] if seed == 20270129 else None
    r0, g0 = f.draws(1, 6000, seed)
    base, shock = r0.reshape(1, 4, 1500)*f.SCALE, .4*g0.reshape(1, 4, 1500)
    errors = []
    for c in range(8):
        held, shared, reset = c >= 4, c % 4 < 2, c % 2 == 0
        r = np.take(base, f.HELD, axis=-1) if held else base
        ar = f.linear(shock, reset, .8, True)
        orbit = f.rotated(r)
        for plant in ((.75, .98) if seed == 20270129 else (.75,) if seed == 20270126 else (.98,)):
            sig, e0, d0, delay = direct(base.ravel(), shock.ravel(), held, shared, reset, plant)
            e, d, lag, *_ = f.record(r, ar, shared, reset, plant, True)
            assert_array_equal(r.ravel(), sig)
            assert lag[0] == delay
            assert_allclose(e.ravel(), e0, rtol=0, atol=1e-12)
            assert_allclose(d.ravel(), d0, rtol=0, atol=1e-12)
            for pole in ((.75,) if plant == .75 else (.98, .75)):
                z = f.lag_square(f.linear(orbit, reset, pole), lag)
                if seed == 20270126:
                    cols = (0, 1)
                elif seed == 20270127:
                    cols = (0, 2) if pole == .98 else (1, 3)
                else:
                    cols = (0, 3) if plant == .75 else (1, 4, 6) if pole == .98 else (2, 5, 7)
                for k, col in enumerate(cols):
                    amount = (0., 1., multiplier[c] if multiplier is not None else 0.)[k]
                    ref = scalar(sig, reset, pole, delay, e0-amount*d0)
                    v = e-amount*d
                    actual = f.signed(z, v, f.precision(v))[0]**2
                    assert_allclose(actual, ref, rtol=1e-10, atol=1e-9)
                    assert (ref[0] > max(ref[1:])) == (actual[0] > max(actual[1:])) == expected[c, col]
                    errors.append(np.max(abs(actual-ref)))
    assert len(errors) == expected.size
    print(seed, len(errors)*20, "scores", len(errors), "decisions, max error", max(errors))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] != ["--replay"]:
        raise SystemExit("use --replay after running the NumPy budget studies")
    for spent in (20270126, 20270127, 20270129):
        verify(spent)
