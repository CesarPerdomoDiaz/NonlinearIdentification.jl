"""Model and timestamp sensitivity of the fixed-vector simulation check."""
import numpy as np
from feedback_noise_oracle import A, RHO, SD, TRUTH, CUTOFF, draws, whiten, project


def panel_block(r, noise):
    e = SD*noise
    x = np.zeros_like(e)
    u = np.zeros_like(e)
    for k in range(e.shape[1]-1):
        e[:, k+1] = RHO*e[:, k]+np.sqrt(1-RHO**2)*e[:, k+1]
        u[:, k] = np.clip(r[:, k]-.55*(x[:, k]+e[:, k]), -1., 1.)
        x[:, k+1] = A*x[:, k]+.7*u[:, k]+.08*u[:, k]**2
    y = x+e
    cmd = u[:, 2:-1]
    regressors = np.stack((y[:, 2:-1], cmd, cmd*cmd), axis=-1)
    residual = y[:, 3:]-regressors @ TRUTH
    np.testing.assert_allclose(residual, e[:, 3:]-A*e[:, 2:-1], atol=2e-15, rtol=0)
    reject = np.empty((len(r), 3, 3), dtype=bool)
    for i, log in enumerate((r[:, :-1], r[:, :-1]+2*e[:, :-1], r[:, :-1]+2*e[:, 1:])):
        z = log[:, 2:]
        values = np.stack((z, log[:, 1:-1], log[:, :-2], z*z, np.ones_like(z),
                           residual), axis=2)
        for j, rho in enumerate((.7, .8, .9)):
            moment = project(whiten(values, rho=rho))[:, :, 0]
            reject[:, i, j] = np.sum(moment**2, axis=1) > CUTOFF
    return reject


if __name__ == "__main__":
    r, noise = draws(512, 1500, 20270106)
    reject = np.concatenate([panel_block(r[i:i+64], noise[i:i+64]) for i in range(0,512,64)])
    delta = reject.astype(float)-reject[:, 0:1, 1:2]
    print("rows clean, current, forward. Columns .7, .8, .9")
    print(reject.sum(axis=0))
    print(delta.mean(axis=0))
    print(delta.std(axis=0, ddof=1)/np.sqrt(len(r)))
