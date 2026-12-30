"""Independent, data-free replay of docs/partial_visits.md on NumPy.

Default execution uses hand-constructed fixtures. A replay requires the
complete per-panel Julia record and the registered protocol. No seed or
panel-count switches are accepted.
"""
import argparse
import csv
from hashlib import sha256
from itertools import product
import math
from pathlib import Path
import re
import struct
import numpy as np


MASKS = ("clean", "independent", "informative")
METHODS = ("joint", "separate", "bonferroni")
POLICIES = ("strict", "padded")
ARMS = tuple(product(MASKS, METHODS, POLICIES))
N = 1024


def uniforms(address):
    a, b = struct.unpack_from(">QQ", sha256(address.encode("ascii")).digest())
    return (a >> 11) / 2**53, (b >> 11) / 2**53


def observations(draw):
    """Rebuild the roster by rig and visit. No serialized Julia arrays."""
    inputs = np.zeros((26, 2, 48))
    outputs = np.zeros_like(inputs)
    independent = np.zeros(20, dtype=bool)
    informative = np.zeros_like(independent)
    for i in range(26):
        g = 0.4 + 0.4 * draw(i+1, 0, 0)[0]
        if i >= 6:
            independent[i-6] = draw(i+1, 0, 1)[0] < 0.05
            informative[i-6] = abs(g-0.6) > 0.19
        for v in range(2):
            u, y = inputs[i, v], outputs[i, v]
            error = 0.
            for k in range(47):
                a, b = draw(i+1, v+1, k+1)
                u[k] = 2*a - 1
                error = 0.7*error + 0.12*(b-0.5)
                y[k+1] = 0.5*y[k] + g*u[k] + 0.035*u[k]**2 + error
    return inputs, outputs, (np.zeros_like(independent), independent, informative)


def fit(x, target, p):
    # Solve independently in physical coordinates. The two dictionaries
    # include the intercept and linear terms, so centering preserves their span.
    design = x.reshape(-1, 4)[:, :p]
    if np.linalg.matrix_rank(design) != p:
        raise ArithmeticError("rank-deficient development fold")
    q, r = np.linalg.qr(design, mode="reduced")
    return np.linalg.solve(r, q.T @ target.ravel())


def forecast_errors(u, y, h):
    # Each rig is its own axis. Neither histories nor folds can cross rigs.
    x = np.stack((np.ones_like(u), y, u, u*u), axis=-1)[:, :, :-h, :]
    target = y[:, :, h:]
    losses = []
    for p in (3, 4):
        visit_errors = []
        for held in range(6):
            train = np.delete(np.arange(6), held)
            beta = fit(x[train], target[train], p)
            residual = x[held, :, :, :p] @ beta - target[held]
            visit_errors.extend(np.sqrt(np.mean(residual**2, axis=1)))
        losses.append(math.fsum(visit_errors)/12)
    p = 3 if losses[0] <= min(losses)+0.001 else 4
    beta = fit(x[:6], target[:6], p)
    err = x[6:, :, :, :p] @ beta - target[6:]
    if not np.isfinite(err).all():
        raise ArithmeticError("nonfinite reference forecast")
    return ("affine" if p == 3 else "quadratic"), np.max(np.abs(err), axis=(1, 2))


def score(scores, lost, method, policy):
    """Order surviving values at the original rank. Never shrink the rank."""
    count = int(lost[:-1].sum())
    k = 19 if method == "bonferroni" else 18
    cal = scores[:-1][~lost[:-1]]
    issued = len(cal) >= k and (policy == "padded" or count == 0)
    if issued:
        if method == "joint":
            w = np.repeat(sorted(map(max, cal))[k-1], 2)
        else:
            w = np.array([sorted(col)[k-1] for col in cal.T])
    else:
        w = np.full(2, np.inf)
    hits = (scores[-1] <= w) & issued & ~lost[-1]
    return (issued, bool(lost[-1]), count, False, bool(hits[0]), bool(hits[1]),
            bool(hits.all()), float(w[0]), float(w[1]))


def reconstruct(draw):
    u, y, masks = observations(draw)
    a, first = forecast_errors(u, y, 1)
    b, second = forecast_errors(u, y, 2)
    scores = np.column_stack((first, second))
    return {(m, method, policy): (a, b) + score(scores, masks[i], method, policy)
            for i, m in enumerate(MASKS)
            for method, policy in product(METHODS, POLICIES)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fixture():
    # All results follow from addresses or order statistics. No random panel.
    a, b = uniforms("")
    require(a == (0xe3b0c44298fc1c14 >> 11) / 2**53 and
            b == (0x9afbf4c8996fb924 >> 11) / 2**53, "digest mapping")
    lost = np.zeros(20, dtype=bool)
    for shift in range(3):
        v = np.arange(1., 21.)
        scores = np.column_stack((v, 2*np.roll(v, shift)))
        events = [[score(np.roll(scores, i, axis=0), lost, m, "strict")[6]
                   for i in range(20)] for m in METHODS]
        require(sum(events[1]) == 18-shift, "separate marginal bands")
        require(sum(events[0]) >= 18 and sum(events[2]) >= 18, "simultaneous bands")
    scores = np.ones((20, 2))
    lost[4] = True
    require(not score(scores, lost, "joint", "strict")[0], "strict issuance")
    require(score(scores, lost, "joint", "padded")[6], "ties must cover")
    require(not score(scores, lost, "bonferroni", "padded")[0], "rank 19")
    lost[-1] = True
    require(not score(scores, lost, "joint", "padded")[6], "incomplete fresh rig")
    # Alternating commands with an exact one-step quadratic transfer.
    def fixed(i, v, t):
        return ((0.5, 0.5) if v == 0 else
                ((0.5, 0., 0.75, 0.375, 0.25, 0.875)[(t+i+v) % 6], 0.5))
    u, y, _ = observations(fixed)
    winner, errors = forecast_errors(u, y, 1)
    require(winner == "quadratic" and max(errors) < 1e-12, "one-step recovery")
    require(len(reconstruct(fixed)) == 18, "arm count")


HEADER = ("panel,winner1,winner2,mask,method,policy,issued,incomplete,"
          "hit1,hit2,hit,width1,width2,lost,failed").split(",")


def compare(values, j, arm, reference):
    a, b, issued, incomplete, lost, failed, h1, h2, hit, *widths = reference
    expected = [str(j), a, b, *arm, *(str(int(v)) for v in
                (issued, incomplete, h1, h2, hit, lost, failed))]
    msg = f"panel {j}, {arm}"
    require(len(values) == len(HEADER) and values[:11]+values[13:] == expected,
            f"decision or identity mismatch at {msg}")
    maximum = 0.
    for cell, width in zip(values[11:13], widths):
        if not issued:
            require(cell == "Inf", f"unissued width at {msg}")
        else:
            error = abs(float(cell)-width)
            require(float(cell) >= 0 and error <= 1e-10*(1+abs(width)),
                    f"width disagreement at {msg}")
            maximum = max(maximum, error)
    return maximum


def replay(path):
    # Validate that the entire first-run ledger exists before reconstructing
    # any of its addressed panels. Reject omissions, duplicates and extra rows.
    with path.open(newline="", encoding="ascii") as f:
        rows = csv.reader(f, strict=True)
        require(next(rows, []) == HEADER, "ledger header")
        for j in range(1, N+1):
            for arm in ARMS:
                v = next(rows, [])
                require(len(v) == len(HEADER) and v[0] == str(j)
                        and tuple(v[3:6]) == arm, "incomplete or misordered ledger")
        require(next(rows, None) is None, "rows beyond protocol")
        f.seek(0)
        rows = csv.reader(f, strict=True)
        next(rows)
        doc = Path(__file__).resolve().parents[1] / "docs" / "partial_visits.md"
        seeds = re.findall(r"^Assessment seed = ([0-9a-f]{64})$", doc.read_text("utf8"), re.M)
        require(len(seeds) == 1, "no unique registration")
        discrepancy = 0.
        joint = {a: 0 for a in ARMS}
        for j in range(1, N+1):
            def at(i, visit, t):
                return uniforms(f"partial-visits/v1/{seeds[0]}/{j}/{i}/{visit}/{t}")
            results = reconstruct(at)
            for arm in ARMS:
                error = compare(next(rows), j, arm, results[arm])
                discrepancy = max(discrepancy, error)
                joint[arm] += results[arm][8]
        require(next(rows, None) is None, "extra ledger row")
    for arm, count in joint.items():
        print(*arm, count, "/", N)
    print(f"Verified {N*len(ARMS)} rows, largest width difference {discrepancy:.9g}")


def check_comparison():
    v = "1,affine,quadratic,clean,joint,strict,1,0,1,0,0,0.2,0.2,0,0".split(",")
    ref = ("affine", "quadratic", True, False, 0, False, True, False, False, 0.2, 0.2)
    require(compare(v, 1, ARMS[0], ref) == 0, "valid ledger rejected")
    for i in range(len(v)):
        bad = v.copy()
        bad[i] = "NaN" if i in (11, 12) else "corrupted"
        try:
            compare(bad, 1, ARMS[0], ref)
        except ValueError:
            continue
        raise AssertionError(f"accepted corrupted field {HEADER[i]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, metavar="JULIA_LEDGER")
    args = parser.parse_args()
    fixture()
    check_comparison()
    print("Independent partial-visit fixtures passed")
    if args.replay is not None:
        replay(args.replay)
