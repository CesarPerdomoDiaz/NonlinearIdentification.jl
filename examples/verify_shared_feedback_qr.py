"""Dense, weighted reference for shared_feedback_qr.jl. Requires NumPy."""
import numpy as np
from verify_delayed_feedback import data


def reference(delta):
    y, u = (panel[0] for panel in data())
    x = 0.5 + delta*u
    x = (x - x[1:9].mean())/(x[1:9].std() or 1.)
    # No target within ten samples of a gap is eligible.
    targets = np.arange(11, 753)
    gaps = np.array([81, 249, 497])
    distance = targets[:, None] - gaps
    targets = targets[~np.any((distance >= 0) & (distance <= 10), axis=1)]
    assert len(targets) == 709
    commands = x[targets[:, None] - 3 - np.arange(8)]
    digest = 0
    count = 0
    for d in range(128, 753, 8):
        if np.any((d - 7 <= gaps) & (gaps <= d)):
            continue
        n = np.searchsorted(targets, d, side="right")
        w = np.sqrt(0.98**np.arange(n-1, -1, -1))
        for age in range(8):
            a = np.column_stack((np.ones(n), y[targets[:n]-3-age],
                                 commands[:n], commands[:n]**2))
            b, _, rank, _ = np.linalg.lstsq(a*w[:, None], y[targets[:n]]*w,
                                            rcond=18*np.finfo(float).eps)
            assert rank == (18 if delta else 2)
            v = x[d+age-np.arange(8)]
            pred = np.r_[1., y[d], v, v**2] @ b
            digest = (131*digest + round(pred*1e6)) % 2**64
            count += 1
    assert count == 616
    return hex(digest)


if __name__ == "__main__":
    for delta in (1e-6, 0.):
        print(delta, reference(delta))
