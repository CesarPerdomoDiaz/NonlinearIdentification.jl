"""Invented analytical displacement fixtures. No device input or key reader."""
from math import sin, atan
import hashlib

LENS = (211,253,237,281)


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def training(device=1, mode="sine"):
    """Choose position first, then manufacture sample forces by inverse dynamics."""
    rows = ["servo-training-v1\tindex\tposition_m\tapplied_N"]
    for i, n in enumerate(LENS):
        a = .72 + .065*i + .012*(device % 4)
        w = (2.65, 2.94, 3.13, 2.82)[i] + .009*((device % 5)-2)
        def pos(t):
            return a*sin(w*t + .37*i + .23*device) + .043*sin(4.5*t-.14*device+i)
        def balance(t):
            q0, qm, qp = pos(t), pos(t-.02), pos(t+.02)
            v = (qp-qm)/.04
            if mode == "linear":
                drag = .625*v
            elif mode == "sine":
                # Arbitrary monotone load, held well away from any data source.
                drag = (.18 + .012*device)*v + .36*atan(1.7*v)
            else:
                raise ValueError(mode)
            return (qp-2*q0+qm)/.0004 + 8*q0 + drag
        u = balance(.01)
        for k in range(1,n+1):
            t = (k-1)*.02
            if k > 1:
                u = 2*balance(t)-u
            if abs(u) >= 7.5:
                raise ValueError("fixture out of box")
            field = repr(u) if k != n else "NA"
            rows.append(f"invented_{device}_{i}\t{k}\t{pos(t)!r}\t{field}")
    return ("\n".join(rows)+"\n").encode("ascii")


def plan(horizon=106, kp=11., kd=2.3):
    rows = [f"servo-plan-v1\ttoy\t{kp}\t{kd}\t{horizon}"]
    for k in range(1,8):
        rows.append(f"prefix\t{k}\t{.003*k}\t{(-1)**k*.375}")
    for k in range(8,7+horizon):
        rows.append(f"reference\t{k}\t{.41*sin(k*.057)-.1}")
    return ("\n".join(rows)+"\n").encode("ascii")


def frozen(training_digest):
    """Literal test laws for fixed-vector checks, independent of calibration."""
    lines = ["servo-laws-v1\t" + training_digest,
             "viscous\t1.1",
             "dry\t0.5\t0.2\t0.01",
             "weakening\t0.35\t0.11\t0.05\t0.2\t0.3",
             "table\t0.11\t0.17\t0.41\t0.62\t0.86\t0.95\t1.25\t1.42",
             "signed\t-0.09\t0.23\t0.4\t0.3\t0.4\t0.52\t0.61\t0.78"]
    return ("\n".join(lines)+"\n").encode("ascii")
