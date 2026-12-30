"""Independent delay pilot and matched two-record randomization controls."""
import numpy as np
from feedback_delay_search import energies, sample, SCHEDULE
from feedback_noise_oracle import design

DELAYS = tuple(range(0, 24, 3))


def choose(r, command):
    # Pilot-only centered correlations on the common set of command origins.
    u = command[:, 23:-1]
    u = u-u.mean(axis=1, keepdims=True)
    ref = np.stack([r[:, 23-k:-1-k] for k in DELAYS], axis=2)
    ref = ref-ref.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(u, axis=1)[:, None]*np.linalg.norm(ref, axis=1)
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError("unexcited or nonfinite pilot")
    return np.argmax(abs((ref*u[:, :, None]).sum(axis=1))/norm, axis=1)


def pilot(r, e):
    applied = np.zeros_like(r)
    applied[:, 12:] = r[:, :-12]
    v, _ = design(applied, e, 1, 0)
    # design returns commands 2 to 1498. Restore unused edge slots.
    command = np.pad(v[:, :, 6], ((0,0),(2,1)))
    return choose(r, command)


def reject(scores):
    if scores.shape[0] != 20 or not np.isfinite(scores).all():
        raise ValueError("need a complete orbit")
    return (scores[0] > scores[1:]).all(axis=0)


def block(r, e, audit):
    first, second = r[::2], r[1::2]
    noise1, noise2 = e[::2], e[1::2]
    chosen = pilot(first, noise1)
    if audit:
        rp, ep = r.copy(), e.copy()
        rp[1::2] = ep[1::2] = np.nan
        np.testing.assert_array_equal(chosen, pilot(rp[::2], ep[::2]))
    early = energies(first, noise1, 12).max(axis=-1)
    results = []
    for delay in (12, 0):
        v = energies(second, noise2, delay)
        frozen = np.take_along_axis(v, chosen[None, :, None, None], axis=-1)[..., 0]
        adapted = v.max(axis=-1)
        scores = np.stack((frozen, v[..., DELAYS.index(delay)], adapted, early+adapted), axis=-1)
        if audit:
            # Cycle possible identities. A fixed pilot conditions on the first
            # record. Only the combined statistic rotates both records.
            counts = sum(reject(np.roll(scores[:, :1], j, axis=0)) for j in range(20))
            np.testing.assert_array_equal(counts, np.ones_like(counts))
        results.append(reject(scores))
    return chosen, *results


def study(scale, count=512, seed=20270113):
    ref, sensor = sample(2*count, seed)
    ref *= scale*SCHEDULE
    sensor *= SCHEDULE
    rows = [block(ref[i:i+64], sensor[i:i+64], i == 0) for i in range(0,len(ref),64)]
    return tuple(np.concatenate(x) for x in zip(*rows))


if __name__ == "__main__":
    for scale in (.35, 1.):
        chosen, same, changed = study(scale)
        print("SD", scale, "chosen", np.bincount(chosen, minlength=8))
        for delay, result in ((12,same),(0,changed)):
            diff = result.astype(float)-result[:, :, 0:1]
            print(delay, "pilot, actual, search, both", result.sum(axis=0))
            print("vs pilot", diff.mean(axis=0), diff.std(axis=0, ddof=1)/np.sqrt(len(diff)))
