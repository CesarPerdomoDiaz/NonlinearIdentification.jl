"""Training-only arithmetic audit. CPython standard library, no assessment API."""
from bisect import bisect_left
from hashlib import sha256
from math import cos, exp, fsum, hypot, isfinite, sin, sqrt, tanh
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / "logs"
A, B = ROOT/"training_inputs", ROOT/"training_outputs"
METHODS = ("viscous", "dry", "weakening", "table", "signed")
KNOTS = (.045, .115, .22, .38, .66, 1.05, 1.55, 2.35)
FIXED = [(211,.035,.16,.115,2.4,.28), (253,-.08,-.24,.185,4.,1.30),
         (237,.11,-.10,.235,5.1,2.35), (281,-.05,.32,.255,3.3,3.10)]


def read(path):
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    return sha256(raw).hexdigest(), [x.split("\t") for x in raw.decode().splitlines()]


def friction(name, p):
    if name == "viscous":
        return lambda v: p[0]*v
    if name in ("dry", "weakening"):
        def drag(v):
            shoulder = p[3]*exp(-(v/p[4])**2) if name == "weakening" else 0.
            return v*(p[0]+abs(v)*p[2]) + (p[1]+shoulder)*tanh(v/.045)
        return drag

    # Integrate the odd linear interpolant by splitting at its actual
    # breakpoints. No use of the local quadratic formula or its derivative.
    def raw(v):
        s = abs(v)
        j = bisect_left(KNOTS, s)
        if j == len(KNOTS):
            z = p[-1]
        else:
            x0, f0 = (KNOTS[j-1], p[j-1]) if j else (0., 0.)
            z = f0 + (s-x0)*(p[j]-f0)/(KNOTS[j]-x0)
        return -z if v < 0 else z

    def averaged(v):
        if v < 0:
            return -averaged(-v)
        j = bisect_left(KNOTS, v-.02)
        if j == len(KNOTS) or KNOTS[j] >= v+.02:
            return raw(v)
        lo, mid, hi = v-.02, KNOTS[j], v+.02
        return ((raw(lo)+raw(mid))*(mid-lo)+(raw(mid)+raw(hi))*(hi-mid))/.08
    return averaged


def control(r, q, old):
    return min(7.5, max(-7.5, 22*(r-q) - 80*(q-old)))


def reference_force(v):
    drag = (.28+.08*abs(v))*v
    contact = (.25+.55/(1+25*v*v))*v/hypot(v,.04)
    return drag + contact


def physics(q, v, force):
    # Independent forward integration of the public development law only.
    def acceleration(x, speed):
        return force - 8*x - reference_force(speed)
    h = .02/8
    for _ in range(8):
        a = acceleration(q, v)
        b = acceleration(q+h*v/2, v+h*a/2)
        c = acceleration(q+h*(v+h*a/2)/2, v+h*b/2)
        d = acceleration(q+h*(v+h*b/2), v+h*c)
        q, v = q+h*v+h*h*(a+b+c)/6, v+h*(a+2*b+2*c+d)/6
    return q, v


def propagate(force, y0, u0, schedule, closed):
    prev, q = y0[-2:]
    last = y0[-1]
    prior, u = u0[-2:]
    out, applied = [], []
    for j in range(len(schedule)+1):
        # Solve the force balance directly in the *next position*.
        lo, hi = -1.5, 1.5
        for _ in range(58):
            x = (lo+hi)/2
            g = 2500*(x-2*q+prev) + 8*q + force(25*(x-prev)) - (prior+u)/2
            if g > 0:
                hi = x
            else:
                lo = x
        assert abs(g) < 1e-9 and abs(x) < 1.5
        out.append(x)
        applied.append(u)
        if j < len(schedule):
            prior, u = u, control(schedule[j], x, last) if closed else schedule[j]
            last = x
        prev, q = q, x
    return out, applied


def mse(x, y):
    assert len(x) == len(y) > 0
    return fsum((a-b)**2 for a, b in zip(x,y))/len(x)


def verify():
    train_sha, train = read(A/"training.tsv")
    model_sha, params = read(B/"laws.tsv")
    assert train[0] == ["servo-training-v1", "index", "position_m", "applied_N"]
    assert params[0] == ["servo-laws-v1", train_sha]
    assert [row[0] for row in params[1:]] == list(METHODS)
    assert [len(row)-1 for row in params[1:]] == [1,3,5,8,8]
    curves = {row[0]: friction(row[0], list(map(float, row[1:]))) for row in params[1:]}
    stats = {name: [] for name in METHODS}
    max_q = max_u = 0.
    cursor = 1
    checked = 0
    initialization = []
    worst_training = 0.
    for i, (n, q0, v0, a, w, phase) in enumerate(FIXED, 1):
        key = f"train{i}"
        plan_sha, plan = read(A/(key+".plan.tsv"))
        _, issued = read(B/(key+".issued.tsv"))
        assert issued[0] == ["servo-issue-v1", key, model_sha, plan_sha]
        assert plan[0] == ["servo-plan-v1", key, "22.0", "1.6", str(n-7)]
        assert len(plan) == n
        d = train[cursor:cursor+n]
        cursor += n
        assert all(row[:2] == [key,str(k)] for k,row in enumerate(d,1))
        assert d[-1][3] == "NA"
        y = [float(row[2]) for row in d]
        u = [float(row[3]) for row in d[:-1]]
        assert all(plan[k] == ["prefix",*d[k-1][1:]] for k in range(1,8))
        r = []
        trajectory = [q0]
        q, v = q0, v0
        for j in range(n-1):
            t = j/50
            ref = a*(sin(w*t+phase)+.42*sin(1.71*w*t-.4*phase)+.23*sin(.46*w*t+.7*phase))
            assert abs(control(ref, y[j], y[max(j-1,0)])-u[j]) < 1e-11
            q, v = physics(q, v, u[j])
            trajectory.append(q)
            if j >= 7:
                assert plan[j+1][:2] == ["reference", str(j+1)]
                assert abs(float(plan[j+1][2])-ref)<1e-13
                r.append(ref)
        for j, q in enumerate(trajectory):
            t = j/50
            measured = q + .00016*(sin(41*t+phase)+.42*cos(83*t-.7*phase))
            worst_training = max(worst_training, abs(y[j]-measured))
        prev, pos = y[5:7]
        speed = 50*(trajectory[6]-trajectory[5])
        initialization.append((pos-trajectory[6], 50*(pos-prev)-speed))
        ix = 1
        for name in METHODS:
            assert issued[ix] == ["status", name, "ok", "0"]
            ix += 1
            q, act = propagate(curves[name], y[:7], u[:7], r, True)
            offline, _ = propagate(curves[name], y[:7], u[:7], u[7:], False)
            stats[name].append((mse(q, y[7:]), mse(offline, y[7:])))
            for k, (z, f) in enumerate(zip(q,act), 8):
                kind, index, position, command = issued[ix]
                assert (kind,index) == (name,str(k))
                assert isfinite(float(position)) and isfinite(float(command))
                max_q = max(max_q, abs(float(position)-z))
                max_u = max(max_u, abs(float(command)-f))
                ix += 1
                checked += 1
        assert ix == len(issued)
    assert cursor == len(train) and checked == 5*954
    assert worst_training < 1e-10
    print("max training position error (m) from measured forces", worst_training)
    print("origin RMS (m, m/s interval)",
          *[sqrt(fsum(z*z for z in col)/len(col)) for col in zip(*initialization)])
    print("training only", checked, "pairs, max absolute m and N errors", max_q, max_u)
    assert max_q < 1e-10 and max_u < 1e-8
    for method, records in stats.items():
        def curve_error(grid):
            return sqrt(mse([curves[method](v) for v in grid], [reference_force(v) for v in grid]))
        print(method, "closed and logged RMSE (m)", *[sqrt(fsum(x)/4) for x in zip(*records)],
              "force RMSE (N)", curve_error([i/25 for i in range(1,31)]),
              curve_error([i/10 for i in range(14,25)]))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        raise SystemExit("use without -O or arguments")
    verify()
