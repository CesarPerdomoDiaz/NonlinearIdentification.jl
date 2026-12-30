"""Blockwise projected moments. Run with OPENBLAS_NUM_THREADS=1."""
import numpy as np
from feedback_blocks import SCHEDULE
from feedback_noise_oracle import design, draws, SD, RHO, project
from feedback_projection import invert


class BlockQR:
    """One block of assignments and aligned targets y[t+1] at a time."""
    def __init__(self):
        self.factor = np.zeros((20, 9, 9))
        self.lags = np.zeros((20, 2))
        self.rows = 0
        self.closed = False
        self.pending = None

    def append(self, reference, command, output, targets, *, last=False):
        # The next output closes a block. The last command has no target.
        n = 299 if last else 300
        if self.closed or any(v.shape != (300,) for v in (reference, command, output)):
            raise ValueError("need a complete new assignment block")
        if targets.shape != (n,) or not all(np.isfinite(v).all() for v in
                                            (reference, command, output, targets)):
            raise ValueError("missing or nonfinite observations")
        if self.pending is not None and self.pending != output[0]:
            raise ValueError("the closing target must equal the next block's first output")
        if not np.array_equal(targets[:299], output[1:]):
            raise ValueError("misaligned within-block targets")
        start = 2 if not self.rows else 0
        r = np.stack([np.roll(reference, 15*j) for j in range(20)])
        extended = np.hstack((self.lags, r))
        z = r[:, start:n]
        iv = np.stack((z, extended[:, start+1:n+1], extended[:, start:n],
                       z*z, np.ones_like(z)), axis=2)
        u = command[start:n]
        w = np.column_stack((targets[start:], -u, -output[start:n], -u*u))
        block = np.concatenate((iv, np.broadcast_to(w, (20, n-start, 4))), axis=2)
        candidate = np.linalg.qr(np.concatenate((self.factor, block), axis=1), mode="r")
        if not np.isfinite(candidate).all():
            raise ValueError("nonfinite factor")
        self.factor = candidate
        self.lags[:] = r[:, -2:]
        self.rows += n-start
        self.pending = None if last else float(targets[-1])
        self.closed = last

    def moments(self):
        if not self.closed:
            raise ValueError("unfinished record")
        singular = np.linalg.svd(self.factor[:, :5, :5], compute_uv=False)
        if np.any(singular[:, -1] <= self.rows*np.finfo(float).eps*singular[:, 0]):
            raise ValueError("rank deficient assignment")
        projected = self.factor[:, :5, 5:]
        return projected.transpose(0, 2, 1) @ projected


def ranks(grams):
    return [int(np.sum(values >= values[0])) for values in
            (h @ grams @ h for h in (np.array([1., b, .65, .08]) for b in (.7, .8)))]


def compare(r, e):
    v, _ = design(r[None, :], e[None, :], 1, 0)
    # Independent simulation for streaming. The dense oracle above is test-only.
    state = BlockQR()
    x = 0.
    for offset in range(0, len(r), 300):
        final = offset+300 == len(r)
        ref = r[offset:offset+300]
        y, u = np.empty(300), np.empty(300)
        for i in range(300):
            y[i] = x+e[offset+i]
            u[i] = np.clip(ref[i]-.55*y[i], -1, 1)
            x = .65*x+.7*u[i]+.08*u[i]**2
        targets = y[1:] if final else np.r_[y[1:], x+e[offset+300]]
        state.append(ref, u, y, targets, last=final)
    assert state.rows == len(r)-3
    qr = state.moments()
    w = v[:, :, [8,6,5,7]].copy()
    w[:, :, 1:] *= -1
    dense = []
    for j in range(20):
        log = np.roll(r.reshape(-1,300),15*j,axis=1).reshape(1,-1)
        z = log[:, 2:-1]
        iv = np.stack((z,log[:, 1:-2],log[:, :-3],z*z,np.ones_like(z)),axis=2)
        p = project(np.concatenate((iv,w),axis=2))[0]
        dense.append(p.T @ p)
    dense = np.stack(dense)
    err = np.linalg.norm(dense-qr,axis=(1,2))/np.maximum(1.,np.linalg.norm(dense,axis=(1,2)))
    assert err.max() < 1e-10
    assert ranks(dense) == ranks(qr)
    for known in (True, False):
        (a, af), (b, bf) = [invert((m[0]-m[1:])/max(1.,abs(m).max()), known)
                            for m in (dense, qr)]
        assert af == bf and len(a) == len(b)
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-7)
    return err.max()


def checks():
    z = np.zeros(300)
    s = BlockQR()
    with np.testing.assert_raises(ValueError):
        s.append(z[:-1], z, z, z)
    with np.testing.assert_raises(ValueError):
        s.moments()
    s.append(z, z, z, z[:-1], last=True)
    with np.testing.assert_raises(ValueError):
        s.moments()
    with np.testing.assert_raises(ValueError):
        s.append(z, z, z, z)
    s = BlockQR()
    s.append(z, z, z, np.r_[z[:-1], 1.])
    before = s.factor.copy()
    with np.testing.assert_raises(ValueError):
        s.append(z, z, z, z)
    with np.testing.assert_raises(ValueError):
        s.append(z, z, np.r_[1., z[:-1]], np.ones(300))
    assert s.rows == 298 and s.pending == 1.
    np.testing.assert_array_equal(s.factor, before)
    s.append(z, z, np.r_[1., z[:-1]], z[:-1], last=True)
    assert s.rows == 597
    print("retained array bytes", s.factor.nbytes+s.lags.nbytes)


if __name__ == "__main__":
    checks()
    for n, count in ((1500,32),(30000,1)):
        r, noise = draws(count, n, 20270110)
        e = SD*noise
        for t in range(1, n):
            e[:,t] = RHO*e[:,t-1]+np.sqrt(1-RHO**2)*e[:,t]
        scale = np.tile(SCHEDULE, n//1500)
        for name, x, y in (("strong",r,e), ("weak",.01*r,e), ("both",r*scale,e*scale)):
            print(n, name, max(compare(a, b) for a,b in zip(x,y)))
