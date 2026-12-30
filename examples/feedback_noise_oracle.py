"""Known-noise full-vector diagnostic. Run with OPENBLAS_NUM_THREADS=1."""
import numpy as np

A, RHO, SD = .65, .8, .4
TRUTH = np.array([A, .7, .08])
CUTOFF = 11.0704976935


def whiten(v, a=A, rho=RHO, sd=SD):
    """Time is the penultimate axis. Scale residuals to unit variance."""
    if abs(rho) >= 1 or sd <= 0:
        raise ValueError("need a stationary sensor and positive sensor SD")
    # Apply 1-rho*L except to the first row. The resulting covariance
    # divided by sd^2 is tridiagonal. Factor it one row at a time.
    out = np.empty_like(v, dtype=float)
    d = np.sqrt(1+a*a-2*a*rho)
    out[..., 0, :] = v[..., 0, :]/d
    innovation = 1-rho*rho
    for t in range(1, v.shape[-2]):
        sub = -a*innovation/d
        d = np.sqrt((1+a*a)*innovation-sub*sub)
        out[..., t, :] = (v[..., t, :] - rho*v[..., t-1, :] - sub*out[..., t-1, :])/d
    return out/sd


def check():
    for n in (1, 2, 31):
        for a, rho in ((A, RHO), (.7, 0.), (-.3, .95), (0., -.4)):
            eye = np.eye(n+1)
            diff = eye[1:]-a*eye[:-1]
            t = np.arange(n+1)
            cov = SD**2 * rho**abs(t[:, None]-t)
            dense = np.linalg.cholesky(diff @ cov @ diff.T)
            np.testing.assert_allclose(whiten(np.eye(n), a, rho) @ dense,
                                       np.eye(n), atol=1e-12, rtol=0)


def draws(count, n, seed):
    # SplitMix64 followed by Box-Muller, two normals per sample.
    x = np.arange(1, 2*count*n+1, dtype=np.uint64)
    x = x*np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed)
    x = (x ^ (x >> 30))*np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27))*np.uint64(0x94D049BB133111EB)
    p = ((x ^ (x >> 31)) >> 11).astype(float).reshape(count, n, 2)/2**53
    radius = np.sqrt(-2*np.log1p(-p[:, :, 0]))
    angle = 2*np.pi*p[:, :, 1]
    return radius*np.cos(angle), radius*np.sin(angle)


def project(v):
    q, r = np.linalg.qr(v[:, :, :5], mode="reduced")
    assert np.all(np.linalg.matrix_rank(r) == 5)
    return q.transpose(0, 2, 1) @ v[:, :, 5:]


def design(r, e, limit, contamination):
    x, u = np.zeros_like(e), np.zeros_like(e)
    for k in range(e.shape[1]-1):
        u[:, k] = np.clip(r[:, k]-.55*(x[:, k]+e[:, k]), -limit, limit)
        x[:, k+1] = A*x[:, k]+.7*u[:, k]+.08*u[:, k]**2
    y, logged = x+e, r+contamination*e
    z = logged[:, 2:-1]
    cmd = u[:, 2:-1]
    v = np.stack((z, logged[:, 1:-2], logged[:, :-3], z*z, np.ones_like(z),
                  y[:, 2:-1], cmd, cmd*cmd, y[:, 3:]), axis=2)
    return v, logged


def experiment(r, e, limit, contamination):
    v, _ = design(r, e, limit, contamination)
    raw = project(v)
    errors = []
    for matrix in (v[:, :, 5:], raw):
        err = []
        for m in matrix:
            b, _, rank, _ = np.linalg.lstsq(m[:, :3], m[:, 3], rcond=None)
            err.append(np.linalg.norm(b-TRUTH) if rank == 3 else np.nan)
        errors.append(err)
    tests = []
    for m in (project(whiten(v)), raw/(SD*np.sqrt(1+A*A-2*A*RHO))):
        residual = m[:, :, 3] - m[:, :, :3] @ TRUTH
        for offset in (0., .1):
            tests.append(((residual-offset*m[:, :, 1])**2).sum(axis=1))
    return np.column_stack((*errors, *tests))


def study(count=512, seed=20270105):
    r, noise = draws(count, 1500, seed)
    e = SD*noise
    for t in range(1, 1500):
        e[:, t] = RHO*e[:, t-1] + np.sqrt(1-RHO**2)*e[:, t]
    for scale, limit, contamination in ((1,4,0),(1,1,0),(.01,4,0),(.01,1,0),(1,1,2)):
        rows = np.vstack([experiment(scale*r[i:i+32], e[i:i+32], limit, contamination)
                          for i in range(0,count,32)])
        reject = rows[:, 2:] > CUTOFF
        assert np.isfinite(rows[:, 2:]).all()
        p = reject.mean(axis=0)
        print(scale, limit, contamination, "rank failures", np.isnan(rows[:, :2]).sum(axis=0),
              "median", np.nanmedian(rows[:, :2], axis=0), "reject", reject.sum(axis=0),
              "SE", np.sqrt(p*(1-p)/count), "first32", reject[:32].sum(axis=0))


if __name__ == "__main__":
    check()
    study()
