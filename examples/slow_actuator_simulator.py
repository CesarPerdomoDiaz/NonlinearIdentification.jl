"""A second simulator, written from the equations of the protocol. Shares no code with slow_actuator.jl or slow_actuator.py.
Differences on purpose: residuals come from the measured record y and the applied input u with the
candidate's coefficients (never from e or u^2 directly); every lane gets its own full reference;
draws are either NumPy PCG64 with uniform permutations by argsort ("pcg"), or the protocol's integers ("spec").
"""
import numpy as np
N, LO, HI = 1500, 84, 1499
BL = [(61, 300, 60, 1.0)] + [(a, a+299, 75, .1) for a in (301, 601, 901, 1201)]
SEG = [(84, 300), (301, 600), (601, 900), (901, 1200), (1201, 1499)]
U = np.uint64; GO = U(0x9E3779B97F4A7C15)
def sm(a):
    a = a + GO; a = (a ^ (a >> U(30)))*U(0xBF58476D1CE4E5B9); a = (a ^ (a >> U(27)))*U(0x94D049BB133111EB)
    return a ^ (a >> U(31))
def skey(seed, panel, win, stream):
    a = sm(np.array([seed], dtype=U)); a = sm(a ^ np.asarray(panel, dtype=U)); a = sm(a ^ np.asarray(win, dtype=U))
    return sm(a ^ U(stream))
def sdraw(k, i): return sm(k[:, None] + np.asarray(i, dtype=U)[None]*GO)
def snorm(k, n):
    i = np.arange(1, n+1)
    un = lambda j: ((sdraw(k, j) >> U(11)).astype(float) + .5)/2.0**53
    return np.sqrt(-2*np.log(un(2*i-1)))*np.cos(2*np.pi*un(2*i))
def spec(seed, panel, win, M):
    """prefix/held normals (W,80), sensor normals (W,N), hold->level maps (W,M,5,4) without the identity"""
    a, b, k = snorm(skey(seed, panel, win, 1), 80), snorm(skey(seed, panel, win, 2), N), skey(seed, panel, win, 3)
    P = np.empty((len(a), M, 5, 4), dtype=int)
    for j in range(1, M+1):
        for c in range(1, 6):
            p = np.tile(np.arange(4), (len(a), 1)); row = np.arange(len(a))
            for i in (3, 2, 1):
                q = (sdraw(k, [3*(5*(j-1)+c-1)+4-i])[:, 0] % U(i+1)).astype(int)
                t = p[row, i].copy(); p[row, i] = p[row, q]; p[row, q] = t
            P[:, j-1, c-1] = p
    return a, b, P
def pcg(rng, W, M):
    return rng.standard_normal((W, 80)), rng.standard_normal((W, N)), np.argsort(rng.random((W, M, 5, 4)), axis=-1)

def acquire(a, g, pole=.98, ar=.8, noise=1., changing=False, plant=(.65, .7, .08), clip=1., reset=None):
    """Measured y[1..N+1 as 0..N], applied u (index t-1) for each window. The held design is the actual one."""
    W = len(a); r = np.empty((W, N)); r[:, :60] = a[:, :60]
    for b, (s, e, h, sc) in enumerate(BL): r[:, s-1:e] = np.repeat(a[:, 60+4*b:64+4*b]*sc, h, axis=1)
    q = np.empty((W, N)); q[:, 0] = g[:, 0]
    for t in range(1, N): q[:, t] = ar*q[:, t-1] + np.sqrt(1-ar*ar)*g[:, t]
    s = np.full(N, .4*noise);
    if changing: s[300:] = .04*noise
    e = q*s; x = np.zeros(W); act = np.zeros(W); y = np.empty((W, N)); u = np.empty((W, N))
    for t in range(N):
        y[:, t] = x + e[:, t]
        act = pole*act + (1-pole)*np.clip(r[:, t] - .55*y[:, t], -clip, clip); u[:, t] = act
        x = plant[0]*x + plant[1]*act + plant[2]*act**2
    return y, u

def resid(y, u, cand):
    """R[t], t = 84..1499, of y[t+1] = c0 y[t] + c1 u[t] + c2 u[t]^2"""
    i = np.arange(LO-1, HI)
    return y[:, i+1] - cand[0]*y[:, i] - cand[1]*u[:, i] - cand[2]*u[:, i]**2
def weights(R):
    ms = (R**2).mean(1, keepdims=True); w = np.empty_like(R)
    for a, b in SEG:
        w[:, a-LO:b-LO+1] = 1/np.maximum((R[:, a-LO:b-LO+1]**2).mean(1, keepdims=True), 1e-4*ms)
    return w

def predictors(a, P):
    """yield (t, f^2, v^2) for lanes (W, 1+M): lane 0 is the actual assignment"""
    W, M = P.shape[:2]
    lev = np.empty((W, M+1, 5, 4)); held = a[:, 60:].reshape(W, 5, 4)*np.array([b[3] for b in BL])[:, None]
    lev[:, 0] = held
    for b in range(5): lev[:, 1:, b] = np.take_along_axis(held[:, None, b].repeat(M, 1), P[:, :, b], 2) if M else 0
    f = np.zeros((W, M+1)); v = f.copy(); m = f.copy()
    for t in range(1, HI+1):
        if t <= 60: r = a[:, t-1:t]
        else:
            b = min((t-1)//300, 4) if t > 300 else 0; r = lev[:, :, b, (t-BL[b][0])//BL[b][2]]
        f = .98*f + .02*np.clip(r, -1, 1)
        v = .98*v + .02*np.clip(r - .55*m, -1, 1)
        vv = v*v; m = .65*m + .7*v + .08*vv
        if t >= LO: yield t, f*f, vv

def pilot(a, g, changing=False):
    y, u = acquire(a, g, changing=changing); s = np.full(N+2, .4)
    if changing: s[301:] = .04
    G = np.zeros((3, 3)); h = np.zeros(3)
    for t, F, V in predictors(a, np.empty((len(a), 0, 5, 4), dtype=int)):
        w = 1/(s[t+1]**2 + .65**2*s[t]**2 - 2*.65*.8*s[t]*s[t+1])
        X = np.stack([np.ones(len(a)), F[:, 0], V[:, 0]]); G += w*X@X.T; h += w*X@(.2*u[:, t-1]**2)
    return np.linalg.solve(G, h)

def ranks(a, P, y, u, cands, beta, K=24):
    """Rank of the actual assignment per panel and candidate; windows are ordered panel by panel."""
    R = [resid(y, u, c) for c in cands]; w = [weights(r) for r in R]; W, M = P.shape[:2]
    top = np.zeros((len(cands), W, M+1)); bot = np.zeros_like(top)
    for t, F, V in predictors(a, P):
        z = beta[0] + beta[1]*F + beta[2]*V; zz = z*z
        for c in range(len(cands)):
            top[c] -= (w[c][:, t-LO]*R[c][:, t-LO])[:, None]*z; bot[c] += w[c][:, t-LO, None]*zz
    S = top.reshape(len(cands), W//K, K, M+1).sum(2)/np.sqrt(bot.reshape(len(cands), W//K, K, M+1).sum(2))
    return 1 + (S[..., 1:] >= S[..., :1]).sum(-1)          # (candidates, panels)
def wilson(x, n, z=1.959963984540054):
    p = x/n; d = 1+z*z/n; c = (p+z*z/2/n)/d; h = z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return 100*(c-h), 100*(c+h)
def show(name, k):
    x, n = int((k <= 10).sum()), k.size; lo, hi = wilson(x, n)
    print(f"{name:58s} {x:5d}/{n} = {100*x/n:6.2f}% [{lo:.2f}, {hi:.2f}]", flush=True)
TRUE, WRONG = (.65, .7, .08), (.65, .7, .28)
