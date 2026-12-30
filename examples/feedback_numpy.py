"""NumPy reconstruction of the spent four-window assignment experiments.

All indices in this file are zero based. Only the original NumPy SplitMix64
normal generator and prefix correlation routine are shared with the one-window
examples. No Julia/JS output enters the simulation.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from feedback_noise_oracle import draws
from feedback_delay_split import select

# The only panels accepted by the four-window replay, including the two pilots.
SPENT = {20270126: 512, 20270127: 512, 20270128: 128, 20270129: 512,
         20270130: 128, 20270131: 512, 20270201: 512, 20270202: 256, 20270211: 256}
T = np.arange(1500)
SCALE = np.where(T < 300, 1., .1)
ORIGIN = slice(83, 1499)
BLOCKS = (slice(0, 216), *(slice(i, i + 300) for i in range(216, 1416, 300)))
HELD = np.where(T < 60, T, T - T % np.where(T < 300, 12, 15))
# Each suffix block contains 20 units. Permute whole units, jointly
# over all five blocks and four windows. Keep every prefix in place.
PERM = np.tile(T, (20, 1))
for block in np.array_split(T, 5):
    idx = block[block >= 60]
    units = idx.reshape(20, -1)
    PERM[:, idx] = np.stack([np.roll(units, j, axis=0).ravel() for j in range(20)])


def panel_arrays(seed):
    a, b = draws(SPENT[seed], 6000, seed)
    return (a.reshape(-1, 4, 1500) * SCALE, b.reshape(-1, 4, 1500) * .4)


def rotated(r):
    # panel, assignment, window, sample
    return np.take(r, PERM, axis=-1).swapaxes(1, 2).copy()


def linear(x, reset, pole, shock=False):
    """IIR with optional reset. First sensor draw already has stationary scale."""
    stream = x.reshape(-1, 1500 if reset else 6000)
    if shock:
        drive = .6 * stream
        drive[:, 0] = stream[:, 0]
    else:
        drive = (1 - pole) * np.clip(stream, -1., 1.)
    return lfilter([1.], [1., -pole], drive, axis=1).reshape(x.shape)


def loop(r, reset, pole, noise=None):
    """Advance the plant through every command, including window ends."""
    n = 1500 if reset else 6000
    drive = r if noise is None else r - .55 * noise
    seq = np.ascontiguousarray(drive.reshape(-1, n).T)
    act = np.empty_like(seq)
    if noise is not None:
        state = np.empty_like(seq)
    x, previous = np.zeros(seq.shape[1]), np.zeros(seq.shape[1])
    for t, requested in enumerate(seq):
        if noise is not None:
            state[t] = x
        cmd = np.clip(requested - .55 * x, -1., 1.)
        previous = pole * previous + (1 - pole) * cmd
        act[t] = previous
        x = .65 * x + previous * (.7 + .08 * previous)
    u = act.T.reshape(r.shape)
    if noise is None:
        return u
    return u, state.T.reshape(r.shape) + noise


def record(r, ar, changing, reset, pole, lagged):
    e = ar * SCALE if changing else ar
    u, y = loop(r, reset, pole, e)
    cmd = np.clip(r - .55 * y, -1., 1.)
    a = u[..., ORIGIN]
    err = y[..., 84:] - .65 * y[..., ORIGIN] - a * (.7 + .08 * a)
    ref = e[..., 84:] - .65 * e[..., ORIGIN]
    if not np.all(np.abs(err - ref) < 1e-12):
        raise ArithmeticError("structural residual mismatch")
    d = .2 * a**2
    lag = select(r[:, 0, :60], cmd[:, 0, :60]) if lagged else None
    clipped = (abs(cmd[..., ORIGIN]) == 1.).sum()
    return err, d, lag, clipped, u[:, 1:, (0, 83)]


def known(changing):
    s = .4 * (SCALE if changing else np.ones(1500))
    # Innovation contribution plus inherited noise, including the scale change.
    return 1. / ((.6 * s[84:])**2 + (.8 * s[84:] - .65 * s[ORIGIN])**2)


def precision(e, arm="R"):
    """Candidate-specific block precisions. B moves one weight, C omits
    one residual from the first low block scale. Neither drops a score."""
    if e.shape[-2:] != (4, 1416) or arm not in ("R", "B", "C", "BC"):
        raise ValueError("invalid four-window residual or boundary arm")
    square = e * e
    floor = 1e-4 * square.mean(axis=-1, keepdims=True)

    def estimate(block):
        ms = np.maximum(square[..., block].mean(axis=-1, keepdims=True), floor)
        return 1. / np.where(floor == 0., 1., ms)

    w = np.empty_like(square)
    for block in BLOCKS:
        w[..., block] = estimate(block)
    if "B" in arm:
        w[..., 216] = w[..., 215]
    if "C" in arm:
        w[..., 217:516] = estimate(slice(217, 516))
    if not (np.isfinite(w) & (w > 0)).all():
        raise ArithmeticError("invalid weight")
    return w


def signed(z, e, w):
    if z.shape != (len(e), 20, 4, 1416) or e.shape[1:] != (4, 1416):
        raise ValueError("incomplete orbit")
    weight = np.broadcast_to(w, e.shape)
    numerator = np.einsum("njwt,nwt->nj", z, weight * e)
    norm2 = np.einsum("njwt,njwt,nwt->nj", z, z, weight)
    if not (np.isfinite(norm2) & (norm2 > 0.) & np.isfinite(numerator)).all():
        raise ArithmeticError("unexcited or nonfinite projection")
    return -numerator / np.sqrt(norm2)


def decisions(scores):
    if scores.shape[1] != 20 or not np.isfinite(scores).all():
        raise ValueError("expected 20 finite scores per orbit")
    return scores[:, 0] > scores[:, 1:].max(axis=1)


def lag_square(f, lag):
    if not lag.any():
        return f[..., ORIGIN]**2
    idx = T[ORIGIN] - lag[:, None, None, None]
    return np.take_along_axis(f, idx, axis=-1)**2


def features(r, reset, pole):
    f = linear(r, reset, pole)[..., ORIGIN]**2
    a = loop(r, reset, pole)[..., ORIGIN]**2
    return f, a


def pilot(project):
    """Two distinct development experiments, each pooled across all rows."""
    raw, shock = panel_arrays(20270130 if project else 20270128)
    result = np.empty((8, 2, 3)) if project else np.empty((8, 2))
    for held in (False, True):
        r = raw[..., HELD].copy() if held else raw
        for reset in (True, False):
            ar = linear(shock, reset, .8, True)
            for k, pole in enumerate((.75, .98)):
                if project:
                    f, a = features(r, reset, pole)
                    design = np.stack([np.ones_like(f), f, a], axis=-1)
                for changing in (True, False):
                    c = 4 * held + 2 * (not changing) + (not reset)
                    d = record(r, ar, changing, reset, pole, False)[1]
                    if project:
                        root = np.sqrt(known(changing))
                        X = (design * root[:, None]).reshape(-1, 3)
                        y = (d * root).ravel()
                        b, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
                        if rank != 3:
                            raise ArithmeticError("rank-deficient projection pilot")
                        result[c, k] = b
                    else:
                        result[c, k] = np.sum(d**2)
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite pilot")
    return result if project else np.sqrt(result[:, 0] / result[:, 1])
