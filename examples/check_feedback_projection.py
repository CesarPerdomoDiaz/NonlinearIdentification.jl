"""Cross-check Schur projections with bordered determinants and companion roots."""
import numpy as np
from feedback_projection import batch, sample, SCHEDULE, invert


def determinant_set(forms, known):
    if known:
        v = np.array([1., 0., .65, .08])
        c, d, a = v @ forms @ v, (v @ forms)[:, 1], forms[:, 1, 1]
    else:
        # Sylvester criterion for the two nuisance directions. No matrix solves.
        det = np.linalg.det(forms[:, 2:, 2:])
        if np.any((forms[:, 2, 2] < 0) | (det < 0)):
            return [(-np.inf, np.inf)]
        assert (det > 0).all() and (forms[:, 2, 2] > 0).all()
        def minor(j, k):
            return np.linalg.det(forms[:, [j, 2, 3], :][:, :, [k, 2, 3]])
        c, d, a = minor(0, 0), minor(0, 1), minor(1, 1)
    segments = []
    for A, B, C in zip(a, 2*d, c):
        roots = np.roots([A, B, C])
        assert len(roots) == 2
        if not np.isreal(roots).all():
            if A < 0:
                return [(-np.inf, np.inf)]
            continue
        left, right = sorted(roots.real)
        if A < 0:
            segments.extend([(-np.inf, left), (right, np.inf)])
        else:
            segments.append((left, right))
    # Count open intervals as we sweep endpoints, starts before ends at a tie.
    result = []
    active = 0
    events = [(x, k) for segment in segments for k, x in enumerate(segment)]
    for x, k in sorted(events):
        if not active:
            start = x
        active += 1-2*k
        if not active:
            result.append((start, x))
    assert active == 0
    return result


def compare(samples):
    for f in samples:
        for known in (True, False):
            pieces, ambiguous = invert(f, known)
            assert not ambiguous
            reference = determinant_set(f, known)
            np.testing.assert_allclose(pieces, reference, rtol=1e-8, atol=1e-9)


if __name__ == "__main__":
    r, e = sample(512, 20270109)
    for name, x, y in (("strong",r,e), ("weak",.01*r,e), ("both",r*SCHEDULE,e*SCHEDULE)):
        for i in range(0,len(r),32):
            batch(x[i:i+32], y[i:i+32], audit=compare)
        print(name, "passed", 2*len(r))
