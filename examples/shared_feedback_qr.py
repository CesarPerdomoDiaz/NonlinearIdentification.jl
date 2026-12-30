"""Shared augmented QR on fixed delivered prefixes. Run with NumPy."""
import numpy as np
from verify_delayed_feedback import data


def compare(y, u):
    origins = np.arange(8, 766)
    history = origins[:, None] - np.arange(8)
    commands = u[history]
    design = np.column_stack((np.ones(len(origins)), commands, commands**2, y[history], y[11:]))
    r = np.zeros((26, 26))
    previous = 0
    results = []
    for delivered in range(8, 760, 8):
        end = max(0, delivered - 10)
        if end > previous:
            r = np.linalg.qr(np.vstack((r, design[previous:end])), mode="r")
        previous = end
        if delivered < 128:
            continue
        for age in range(8):
            cols = [*range(17), 17 + age]
            # Do not discard any rows when taking columns from the joint R.
            fits = [np.linalg.lstsq(a[:, cols], a[:, -1], rcond=18*np.finfo(float).eps)
                    for a in (design[:end], r)]
            (dense, _, rank, s), (small, _, rank_r, _) = fits
            x = design[delivered + age - 8, cols]
            results.append((rank, rank_r, s[0]/s[-1] if s[-1] else np.inf,
                            abs(x @ dense - x @ small), np.max(abs(dense - small))))
    return np.array(results)


def report(name, rows):
    ranks, qr, cond, pred, coef = rows.T
    print(name, len(rows), int(ranks.min()), int(ranks.max()), int(qr.min()), int(qr.max()),
          int(np.count_nonzero(ranks != qr)), cond.max(), pred.max(), coef.max())


def payload(terms):
    p = terms + 1
    return 8 * (2 * 11 + 2 * p**2 + p)


if __name__ == "__main__":
    y, u = data()
    rows = np.vstack([compare(a, b) for a, b in zip(y, u)])
    print("design cases dense_min dense_max qr_min qr_max rank_mismatches max_cond max_pred_gap max_coef_gap")
    report("baseline", rows)
    assert np.all(rows[:, :2] == 18) and rows[:, 3].max() < 1e-10
    for delta in (1e-3, 1e-6, 1e-7, 0):
        x = 0.5 + delta*u[0]
        report(delta, compare(y[0], x))
        # Exploratory follow-up. Freeze a common input transform at t=8,
        # before the first eligible training row at target 11.
        first = x[1:9]
        scaled = (x - first.mean()) / (first.std() or 1.)
        check = compare(y[0], scaled)
        report(f"scaled-{delta}", check)
        assert np.all(check[:, :2] == (18 if delta else 2)) and check[:, 3].max() < 1e-10
    print("projected OnlineQR array bytes, eight vs shared", 8*payload(18), payload(25))
