"""Training-only audit of a state initializer with known applied loads."""
from math import sin, cos, sqrt, fsum
from cmath import exp
import sys
from verify_servo_training import FIXED, A, read


def quadratic(y):
    # Columns 1, t, t^2-4 at t=-3:3 are mutually orthogonal.
    avg = fsum(y)/7
    slope = fsum(t*q for t, q in zip(range(-3,4), y))/28
    quad = fsum((t*t-4)*q for t, q in zip(range(-3,4), y))/84
    return avg+2*slope, avg+3*slope+5*quad


def raw(y, u):
    return y[-2], y[-1]


def polynomial(y, u):
    return quadratic(y)


def corrected(y, u):
    # Subtract inertial displacement caused by measured loads and
    # spring force. A quadratic then admits unknown constant friction.
    z = [0., 0.]
    for j in range(1,6):
        a = (u[j-1]+u[j])/2 - 8*y[j]
        z.append(2*z[-1]-z[-2]+.02**2*a)
    a, b = quadratic([x-t for x, t in zip(y, z)])
    return a+z[-2], b+z[-1]


def state(fn, y, u):
    p, q = fn(y, u)
    return q, 50*(q-p)


def audit():
    _, data = read(A/"training.tsv")
    for fn in (raw, polynomial, corrected):
        # Linear observation sensitivity conditional on the actual forces.
        weights = [state(fn,[float(i==j) for i in range(7)],[0.]*7) for j in range(7)]
        def bound(g):
            gain = lambda w: abs(sum(c*exp(1j*w*i/50) for i,c in enumerate(g)))
            return .00016*(gain(41)+.42*gain(83))
        ripple = [bound(g) for g in zip(*weights)]
        # Translation should not alter the interval speed.
        assert abs(fsum(w[0] for w in weights)-1.) < 1e-14
        assert abs(fsum(w[1] for w in weights)) < 1e-12
        errors, bias = [], []
        for i, (_, _, _, _, _, phase) in enumerate(FIXED, 1):
            block = [row for row in data if row[0]==f"train{i}"][:7]
            y, u = [float(row[2]) for row in block], [float(row[3]) for row in block]
            true = [q-.00016*(sin(41*k/50+phase)+.42*cos(83*k/50-.7*phase)) for k,q in enumerate(y)]
            target = state(raw, true, u)
            errors.append([a-b for a,b in zip(state(fn,y,u), target)])
            bias.append([a-b for a,b in zip(state(fn,true,u), target)])
            assert all(abs(a-b)<=x+1e-13 for a,b,x in zip(errors[-1],bias[-1],ripple))
        rms = lambda col: sqrt(fsum(v*v for v in col)/len(col))
        err = [rms(vals) for vals in zip(*errors)]
        ideal = [rms(vals) for vals in zip(*bias)]
        envelope = [max(map(abs,vals))+limit for vals,limit in zip(zip(*bias),ripple)]
        print(fn.__name__, "q and interval speed in SI")
        print("  training RMS",err,"noiseless RMS",ideal)
        print("  ripple bound",ripple,"bias plus bound",envelope)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise SystemExit("use without -O or arguments")
    audit()
