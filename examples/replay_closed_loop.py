"""Independent, opt-in NumPy replay of the spent four-window panels only."""
import sys
import time
import numpy as np
from feedback_numpy import (ROOT, SPENT, T, SCALE, ORIGIN, HELD, PERM, panel_arrays,
    linear, rotated, record, known, precision, signed, decisions, lag_square, features, pilot)

# Order for the eight cells is identical to docs/feedback_pilot.md.
def histories(seed):
    base, noise = panel_arrays(seed)
    for start in range(0, len(base), 32):
        sl = slice(start, start + 32)
        for reset in (True, False):
            ar = linear(noise[sl], reset, .8, True)
            for held in (False, True):
                r = np.take(base[sl], HELD, axis=-1) if held else base[sl]
                yield sl, 4 * held + (not reset), r, rotated(r), ar, reset


def budget(seed, multiplier=None):
    """26 fast, 27 slow with mismatch, 29 both with independent RMS pilot."""
    use_fast, use_slow = seed != 20270127, seed != 20270126
    bits = np.empty((512, 8, {20270126: 2, 20270127: 4, 20270129: 8}[seed]), bool)
    poles = ([.75] if use_fast else []) + ([.98] if use_slow else [])
    sums = np.zeros((8, len(poles)))
    clips = np.zeros_like(sums, dtype=int)
    edge = np.zeros((512, 8, len(poles), 3, 2))
    lag_zero = np.zeros_like(clips)
    for sl, offset, r, orbit, ar, reset in histories(seed):
        fast_filter = linear(orbit, reset, .75)
        if use_slow:
            slow_filter = linear(orbit, reset, .98)
        for changing in (True, False):
            c = offset + 2 * (not changing)
            scores = []
            for k, pole in enumerate(poles):
                e, d, lag, saturation, boundary = record(r, ar, changing, reset, pole, True)
                sums[c, k] += np.sum(d**2)
                clips[c, k] += saturation
                edge[sl, c, k] = boundary
                lag_zero[c, k] += (lag == 0).sum()
                z = lag_square(fast_filter, lag)
                if pole == .75:
                    scores += [signed(z, v, precision(v))**2 for v in (e, e-d)]
                else:
                    slow = lag_square(slow_filter, lag)
                    candidates = [e, e-d]
                    if multiplier is not None:
                        candidates.append(e - multiplier[c]*d)
                    for v in candidates:
                        w = precision(v)
                        scores += [signed(x, v, w)**2 for x in (slow, z)]
            if use_fast and use_slow:
                # F0 S0 M0 F S M S* M*
                scores = [scores[i] for i in (0, 2, 3, 1, 4, 5, 6, 7)]
            bits[sl, c] = decisions(np.stack(scores, axis=-1))
    diff = edge[:, ::2] - edge[:, 1::2]
    out = dict(bits=bits, rms=np.sqrt(sums/(512*5664)), saturated=clips/(512*5664),
               edge_rms=np.sqrt(np.mean(diff**2, axis=(0, 3))), lag_zero=lag_zero)
    if multiplier is not None:
        out["multiplier"] = multiplier
    return out


def predict(f, a, beta):
    return beta[0] + beta[1]*f + beta[2]*a


def weighted(seed, beta):
    """One predictor per cell and matched pole, never recalibrated on outcomes."""
    ablation = seed == 20270201
    bits = np.empty((512, 8, 2, 8) if ablation else (512, 8, 3, 3), bool)
    energy = np.zeros((8, 3, 3))
    for sl, offset, r, orbit, ar, reset in histories(seed):
        fast = features(orbit, reset, .75)
        for k, pole in enumerate((.75, .98)):
            template = fast if k == 0 else features(orbit, reset, pole)
            for changing in (True, False):
                c = offset + 2 * (not changing)
                w = known(changing)
                e, d, *_ = record(r, ar, changing, reset, pole, False)
                z = predict(*template, beta[c, k])
                if ablation:
                    scores = []
                    for v in (e, e-d):
                        for weight in (w, precision(v)):
                            s = signed(z, v, weight)
                            scores += [s, s**2]
                    bits[sl, c, k] = decisions(np.stack(scores, axis=-1))
                else:
                    # M reuses the same physical history as S with F's frozen z.
                    for arm in ([0] if k == 0 else [1, 2]):
                        if arm == 2:
                            z = predict(*fast, beta[c, 0])
                        x = z[:, 0]
                        energy[c, arm] += [np.sum(w*x*x), np.sum(w*d*d), np.sum(w*x*d)]
                        values = [signed(z, v, w) for v in (e, e-d, e-.2*x)]
                        bits[sl, c, arm] = decisions(np.stack(values, axis=-1))
    if ablation:
        return dict(bits=bits)
    return dict(bits=bits, cosine=energy[..., 2] / np.sqrt(energy[..., 0]*energy[..., 1]))


def held_panels(seed):
    base, noise = panel_arrays(seed)
    for i in range(0, len(base), 32):
        sl = slice(i, i + 32)
        r = np.take(base[sl], HELD, axis=-1)
        orbit = rotated(r)
        yield sl, base[sl], noise[sl], r, orbit, features(orbit, True, .75)


def boundary(beta):
    bits = np.empty((256, 2, 10), bool)
    for sl, _, noise, r, _, template in held_panels(20270202):
        ar = linear(noise, True, .8, True)
        for k, changing in enumerate((True, False)):
            z = predict(*template, beta[4 + 2*k, 0])
            e, d, *_ = record(r, ar, changing, True, .75, False)
            scores = []
            for v in (e, e-d):
                scores.append(signed(z, v, known(changing)))
                scores.extend(signed(z, v, precision(v, arm)) for arm in ("R", "B", "C", "BC"))
            bits[sl, k] = decisions(np.stack(scores, axis=-1))
    return dict(bits=bits)


START = np.flatnonzero((T >= 60) & (HELD == T))
PHASE = START[START+5 >= 83] + 5


def intervene(base, noise, direction):
    shock = noise.copy()
    cmp = np.sign(abs(base[..., START]) - abs(base[..., START+1]))
    idx = START + 6
    shock[..., idx] = np.where(cmp == 0, shock[..., idx],
                               direction*cmp*abs(shock[..., idx]))
    return shock


def dependence(beta):
    bits = np.empty((256, 20), bool)
    means = np.empty((256, 3, 4))
    for sl, base, noise, r, orbit, template in held_panels(20270211):
        z = predict(*template, beta[6, 0])
        x = orbit[..., PHASE] / SCALE[PHASE]
        centered = x**2 - 1.
        scores = []
        for k, sign in enumerate((0, -1, 1)):
            shock = intervene(base, noise, sign) if sign else noise
            ar = linear(shock, True, .8, True)
            e, d, *_ = record(r, ar, False, True, .75, False)
            s = signed(z, e, known(False))
            v = e[:, None, :, PHASE-83] / .4
            def moment(product):
                return -product.mean(axis=(2, 3))
            D = moment(centered*v)
            L = moment(x*v)
            H = moment(centered*(v**2-.3825))
            scores.extend((s, s**2, D, D**2, L**2, H**2))
            means[sl, k] = np.column_stack([p[:, 0] for p in (s, D, L, H)])
            if sign == 0:
                alt = signed(z, e-d, known(False))
        scores.extend((alt, alt**2))
        bits[sl] = decisions(np.stack(scores, axis=-1))
    return dict(bits=bits, moments=means.mean(axis=0), se=means.std(axis=0, ddof=1)/16)


def run():
    logs = ROOT / "outputs" / "closed_loop"
    logs.mkdir(exist_ok=True, parents=True)
    for seed in SPENT:
        start = time.perf_counter()
        if seed == 20270128:
            multiplier = pilot(False)
            result = dict(multiplier=multiplier)
        elif seed == 20270130:
            beta = pilot(True)
            result = dict(beta=beta)
        elif seed in (20270126, 20270127, 20270129):
            result = budget(seed, multiplier if seed == 20270129 else None)
        elif seed in (20270131, 20270201):
            result = weighted(seed, beta)
        elif seed == 20270202:
            result = boundary(beta)
        elif seed == 20270211:
            result = dependence(beta)
        else:
            raise ValueError("unregistered replay")
        # Only Boolean decisions and summary statistics leave memory.
        np.savez_compressed(logs / f"{seed}.npz", **result)
        print(seed, f"{time.perf_counter()-start:.2f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--replay"] and __debug__:
        run()
    elif len(sys.argv) == 1:
        np.testing.assert_array_equal(PERM[1, PERM[19]], T)
        print("Orbit fixture passed. Use --replay to reconstruct spent panels.")
    else:
        raise SystemExit("use Python without -O and with optional --replay only")
