"""Invert the 20-assignment 5% joint test without a parameter grid."""
import numpy as np
from feedback_blocks import sample, SCHEDULE, rotate, blocked
from feedback_noise_oracle import design, project, TRUTH

ALL = [(-np.inf, np.inf)]
TOL = 1e-11


def intervals(M):
    """Solve [1,b]' M [1,b] <= 0. Flag ambiguous curvature or roots."""
    c, d, a = M[0, 0], M[0, 1], M[1, 1]
    disc = d*d-a*c
    if abs(a) <= TOL or abs(disc) <= TOL*max(d*d, abs(a*c), TOL):
        return ALL, True
    if disc < 0:
        return (ALL if a < 0 else []), False
    q = -d-np.copysign(np.sqrt(disc), d)
    lo, hi = sorted((q/a, c/q))
    for b in (lo, hi):
        assert abs((a*b+2*d)*b+c) <= 1e-8*(1+abs(a*b*b)+abs(c))
    return ([(lo, hi)] if a > 0 else [(-np.inf, lo), (hi, np.inf)]), False


def merge(parts):
    out = []
    for lo, hi in sorted(parts):
        if out and lo <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], hi)
        else:
            out.append((lo, hi))
    return out


def invert(forms, known):
    """Columns are [response, -command, -past output, -command squared]."""
    parts = []
    fixed = np.array([[1., 0.], [0., 1.], [.65, 0.], [.08, 0.]])
    uncertain = False
    for M in forms:
        if known:
            reduced = fixed.T @ M @ fixed
        else:
            A, B, D = M[:2, :2], M[:2, 2:], M[2:, 2:]
            minimum = np.linalg.eigvalsh(D)[0]
            if minimum < -TOL:
                return ALL, False
            if minimum <= TOL:
                uncertain = True
                continue
            solution = np.linalg.solve(D, B.T)
            reduced = A-B @ solution
            if np.linalg.norm(reduced-reduced.T) > 1e-9:
                uncertain = True
                continue
        pieces, flag = intervals(reduced)
        if not flag and pieces == ALL:
            return ALL, False
        uncertain |= flag
        parts.extend(pieces)
    return (ALL, True) if uncertain else (merge(parts), False)


def contains(parts, value):
    return any(lo <= value <= hi for lo, hi in parts)


def summarize(forms, truth):
    results = []
    for known in (True, False):
        pieces, flag = invert(forms, known)
        excluded = [not contains(pieces, b) for b in (.7, .8)]
        if known and not flag:
            np.testing.assert_array_equal(excluded, truth)
        assert np.all(~np.array(excluded) | truth)
        length = sum(hi-lo for lo, hi in pieces)
        results.append((*excluded, np.isfinite(length) and bool(pieces),
                        pieces == ALL, len(pieces)>1, not pieces, flag, length))
    return results


def batch(r, e, *, audit=None):
    v, logged = design(r, e, 1, 0)
    W = v[:, :, [8, 6, 5, 7]].copy()
    W[:, :, 1:] *= -1
    error = v[:, :, 8] - v[:, :, 5:8] @ TRUTH
    direct = blocked(logged, np.stack((error, error-.1*v[:, :, 6]), axis=2))
    grams = []
    for j in range(20):
        log = rotate(logged, j)
        z = log[:, 2:-1]
        iv = np.stack((z, log[:, 1:-2], log[:, :-3], z*z, np.ones_like(z)), axis=2)
        projected = project(np.concatenate((iv, W), axis=2))
        grams.append(projected.transpose(0, 2, 1) @ projected)
    grams = np.stack(grams)
    for k, b in enumerate((.7, .8)):
        h = np.array([1., b, .65, .08])
        np.testing.assert_allclose(h @ grams @ h, direct[:, :, k], atol=1e-10)
    reject = (direct[0] > direct[1:]).all(axis=0)
    scale = np.maximum(1., abs(grams).max(axis=(0, 2, 3)))
    forms = (grams[0]-grams[1:])/scale[None, :, None, None]
    samples = forms.swapaxes(0, 1)
    if audit is not None:
        audit(samples)
    return np.array([summarize(f, check) for f, check in zip(samples, reject)])


def checks():
    assert invert([np.diag([1., 1., -1., 1.])], False) == (ALL, False)
    assert invert([np.diag([1., 1., 0., 1.])], False) == (ALL, True)
    assert invert([np.diag([1., -1., 1., 1.])], False) == ([(-np.inf,-1.),(1.,np.inf)], False)
    assert invert([np.eye(4)], False) == ([], False)
    assert intervals(np.zeros((2,2))) == (ALL, True)
    m = np.eye(4)
    m[0,2] = m[2,0] = 2.
    np.testing.assert_allclose(invert([m], False)[0], [[-np.sqrt(3), np.sqrt(3)]])
    assert merge([(1,3),(-2,1),(4,5)]) == [(-2,3),(4,5)]


if __name__ == "__main__":
    checks()
    r, e = sample(512, 20270109)
    for name, x, y in (("strong",r,e), ("weak",.01*r,e), ("both",r*SCHEDULE,e*SCHEDULE)):
        rows = np.vstack([batch(x[i:i+32], y[i:i+32]) for i in range(0,len(r),32)])
        print(name, "exclude .7, .8, bounded, all, disconnected, empty, ambiguous")
        for m in rows.transpose(1,0,2):
            lengths = m[m[:,2] == 1, -1]
            print(m[:,:-1].sum(axis=0).astype(int), np.median(lengths) if lengths.size else None)
        diff = rows[:,0,1]-rows[:,1,1]
        print("power loss", diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff)))
