"""Independent servo-v1 fitter and wire verifier. No acquisition or target scoring."""
from __future__ import annotations

import os
THREAD_ENV = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS",
                            "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
                            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                            "VECLIB_MAXIMUM_THREADS"), "1")
os.environ.update(THREAD_ENV)  # before importing either numerical package

import argparse
from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
from math import copysign, exp, isfinite, sqrt, tanh
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg import solve_banded
from scipy.optimize import least_squares


H, K, ALPHA, LIMIT, SAT = .020, 8., .010, 1.5, 7.5
LENGTHS = (211, 253, 237, 281)
SPEEDS = (.045, .115, .22, .38, .66, 1.05, 1.55, 2.35)
SMOOTH = .020
EPS = np.finfo(float).eps
NO_MODEL = ("singular", "no_convergence")
TABLE_STARTS = (
    tuple(.35*tanh(x/.045) + .4*x for x in SPEEDS),
    tuple((.32 + .36*exp(-(x/.22)**2))*tanh(x/.045) + .23*x + .08*x*x
          for x in SPEEDS))
# Parameter order, inclusive boxes, then deterministic starts.
SPECS = {
    "viscous": ((0.,), (3.,), ((.8,),)),
    "dry": ((0.,)*3, (2., 1.5, .5), ((.45,.35,.08), (.15,.60,.15))),
    "weakening": ((0.,0.,0.,0.,.08), (2.,1.5,.5,1.2,.65),
                  ((.45,.25,.06,.36,.18), (.15,.38,.12,.25,.42))),
    "table": ((0.,)*8, (2.4,)*8, TABLE_STARTS),
    "signed": ((-2.4,)*8, (2.4,)*8, TABLE_STARTS),
}
METHODS = tuple(SPECS)
TRAIN_HEADER = ("servo-training-v1", "index", "position_m", "applied_N")
DIGEST = re.compile(r"[0-9a-f]{64}")
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,48}")
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")
SHA = lambda b: hashlib.sha256(b).hexdigest()


class Blocked(ValueError):
    """The input, staging or computation is unsuitable for comparison."""


def require(cond, reason):
    if not cond:
        raise Blocked(reason)


def verify(buf, expected):
    require(isinstance(buf, bytes) and isinstance(expected, str) and
            DIGEST.fullmatch(expected) and SHA(buf) == expected, "digest mismatch")
    return buf


def rows(buf, expected):
    verify(buf, expected)
    # The complete TSV vocabulary, including identifiers, is ASCII within UTF-8.
    require(buf.isascii() and buf.endswith(b"\n") and b"\r" not in buf,
            "invalid wire encoding or line endings")
    return [tuple(line.split("\t")) for line in buf[:-1].decode("ascii").split("\n")]


def wire(records):
    return "".join("\t".join(map(str, row)) + "\n" for row in records).encode("ascii")


def number(token, bound=None):
    require(DECIMAL.fullmatch(token), "malformed decimal")
    value = float(token)
    if value == 0.:
        # A nonzero negative decimal must not underflow past a lower bound.
        mantissa = token.lower().partition("e")[0]
        require(not re.search("[1-9]", mantissa), "decimal underflow to zero")
    require(isfinite(value) and (bound is None or abs(value) <= bound),
            "numeric field outside contract")
    return value


def params(name, p):
    lo, hi, _ = SPECS[name]
    require(len(p) == len(lo) and all(l <= x <= h for l, x, h in zip(lo, p, hi)),
            "parameter count or box violation")
    return tuple(map(float, p))


@dataclass(frozen=True)
class Run:
    name: str
    y: tuple
    u: tuple  # actual forces, excludes the NA sentinel


@dataclass(frozen=True)
class Training:
    digest: str
    runs: tuple


@dataclass(frozen=True)
class Plan:
    digest: str
    name: str
    kp: float
    kd: float
    y: tuple
    u: tuple
    refs: tuple

    @property
    def horizon(self):
        return len(self.refs) + 1


@dataclass(frozen=True)
class Models:
    digest: str
    training: str
    laws: dict  # parameter tuples or literal failure reason, in method order


def parse_training(buf, digest):
    data = rows(buf, digest)
    require(len(data) == 1 + sum(LENGTHS) and data[0] == TRAIN_HEADER,
            "training header or length")
    runs, i = [], 1
    for n in LENGTHS:
        name = data[i][0]
        require(IDENTIFIER.fullmatch(name) and all(name != a.name for a in runs),
                "training run id")
        y, u = [], []
        for k in range(1, n+1):
            row = data[i]
            i += 1
            require(len(row) == 4 and row[:2] == (name, str(k)), "training row order")
            y.append(number(row[2], LIMIT))
            if k < n:
                u.append(number(row[3], SAT))
            else:
                require(row[3] == "NA", "missing final force sentinel")
        runs.append(Run(name, tuple(y), tuple(u)))
    return Training(digest, tuple(runs))


def parse_laws(buf, digest, training_digest):
    data = rows(buf, digest)
    require(DIGEST.fullmatch(training_digest) and len(data) == 6 and
            data[0] == ("servo-laws-v1", training_digest), "laws header or binding")
    laws = {}
    for name, row in zip(METHODS, data[1:]):
        require(len(row) >= 2 and row[0] == name, "laws order")
        if row[1] == "failed":
            require(len(row) == 3 and row[2] in NO_MODEL, "unknown model failure")
            laws[name] = row[2]
        else:
            laws[name] = params(name, tuple(map(number, row[1:])))
    return Models(digest, training_digest, laws)


def encode_laws(training_digest, laws):
    data = [("servo-laws-v1", training_digest)]
    require(tuple(laws) == METHODS, "missing or unordered methods")
    for name, law in laws.items():
        tail = ("failed", law) if isinstance(law, str) else params(name, law)
        data.append((name, *tail))
    buf = wire(data)
    parse_laws(buf, SHA(buf), training_digest)
    return buf


def parse_plan(buf, digest):
    data = rows(buf, digest)
    header = data[0]
    require(len(header) == 5 and header[0] == "servo-plan-v1" and
            IDENTIFIER.fullmatch(header[1]), "plan header")
    kp, kd = map(number, header[2:4])
    require(0 <= kp <= 100 and 0 <= kd <= 100, "controller gain")
    # Infer length from rows first, never allocate from an unverified header.
    require(len(data) >= 8 and header[4] == str(len(data)-7), "plan horizon")
    y, u, refs = [], [], []
    for k, row in enumerate(data[1:], 1):
        if k <= 7:
            require(len(row) == 4 and row[:2] == ("prefix", str(k)), "prefix row")
            y.append(number(row[2], LIMIT))
            u.append(number(row[3], SAT))
        else:
            require(len(row) == 3 and row[:2] == ("reference", str(k)), "reference row")
            refs.append(number(row[2]))
    return Plan(digest, header[1], kp, kd, tuple(y), tuple(u), tuple(refs))


# Implicit update, solved as the inverse of z = v + ALPHA*D(v).
def inverse(name, p):
    p = params(name, p)
    if name == "viscous":
        denom = 1. + ALPHA*p[0]
        return lambda z: z/denom
    if name in ("dry", "weakening"):
        b, c, d = p[:3]
        s, w = p[3:] if len(p) == 5 else (0., 1.)
        w2 = w*w

        def compact(z):
            # For positive speeds D >= 0. Keep a bracket throughout Newton.
            t = abs(z)
            if t == 0.:
                return z
            left, right = 0., t
            x = t
            for _ in range(72):
                g = tanh(x/.045)
                e = s*exp(-x*x/w2) if s else 0.
                f = (x-t) + ALPHA*((b+d*x)*x + (c+e)*g)
                if f == 0.:
                    return copysign(x, z)
                if f > 0.:
                    right = x
                else:
                    left = x
                slope = 1. + ALPHA*(b+2*d*x + (c+e)*(1.-g*g)/.045 - 2*x*e*g/w2)
                x1 = x - f/slope
                if x1 == x or right-left <= 4.5e-16*right:
                    return copysign(x, z)
                x = x1 if left < x1 < right else .5*(left+right)
            # The compact box guarantees a unique root. An exhausted numerical
            # solver is an implementation failure, not evidence against a law.
            raise Blocked("implicit solve did not converge")
        return compact

    # For x >= 0 no smoothing interval straddles two nonzero knots. At each
    # left endpoint tabulate (x, z, dz/dx, half second derivative). The
    # transformed endpoints are strictly ordered even in the signed box.
    knots, heights = (0., *SPEEDS), (0., *p)
    m = [(heights[i+1]-heights[i])/(knots[i+1]-knots[i]) for i in range(8)] + [0.]
    a = SMOOTH
    pieces = [(0., 0., 1.+ALPHA*m[0], 0.)]
    for i, t in enumerate(SPEEDS):
        l, r = m[i], m[i+1]
        pieces.append((t-a, t-a + ALPHA*(p[i]-a*l), 1.+ALPHA*l, ALPHA*(r-l)/(4*a)))
        pieces.append((t+a, t+a + ALPHA*(p[i]+a*r), 1.+ALPHA*r, 0.))
    ends = tuple(row[1] for row in pieces[1:])

    def tabulated(z):
        t = abs(z)
        start, base, b, c = pieces[bisect_right(ends, t)]
        y = t-base
        dx = (2.*y)/(b + sqrt(b*b+4.*c*y)) if c else y/b
        return copysign(start + dx, z)
    return tabulated


# Slopes of the polygon as a linear map of its eight heights.
_X = np.asarray(SPEEDS)
_M = np.diff(np.vstack((np.zeros(8), np.eye(8))), axis=0)/np.diff(np.r_[0., _X])[:, None]
_JUMPS = np.diff(np.vstack((_M, np.zeros(8))), axis=0)


def derivatives(name, p, v):
    """Return parameter basis/derivatives and D'(v). Independent of inverse()."""
    v = np.asarray(v, dtype=float)
    x = np.abs(v)
    if name == "viscous":
        return v[:, None], np.full(v.shape, p[0])
    if name in ("dry", "weakening"):
        b, c, d = p[:3]
        g = np.tanh(v/.045)
        columns = [v, g, x*v]
        dg = (1.-g*g)/.045
        slope = b+c*dg+2*d*x
        if name == "weakening":
            s, w = p[3:]
            e = np.exp(-(v/w)**2)
            columns.extend([e*g, s*e*g*2*(v/w)**2/w])
            slope += s*e*(dg - 2*v*g/(w*w))
        return np.column_stack(columns), slope

    # The box average of a positive-part hinge is a quadratic patch.
    a = SMOOTH
    y = np.minimum(x, SPEEDS[-1]+a)
    t = y[:, None]-_X
    clip = np.clip(t+a, 0., 2*a)
    area = np.maximum(0., t-a) + clip*clip/(4.*a)
    basis = (y[:, None]*_M[0] + area @ _JUMPS)*np.sign(v[:, None])
    slope = (clip/(2.*a)) @ (_JUMPS @ p) + _M[0] @ p
    plateau = x >= SPEEDS[-1]+a
    basis[plateau, :] = 0.
    basis[plateau, -1] = np.sign(v[plateau])
    slope[plateau] = 0.
    return basis, slope


def force(name, p, v):
    """Diagnostic curve; v is one-dimensional and finite."""
    v = np.asarray(v, dtype=float)
    if name in ("table", "signed"):
        return derivatives(name, p, v)[0] @ p
    result = p[0]*v
    if name != "viscous":
        result += p[1]*np.tanh(v/.045) + p[2]*np.abs(v)*v
    if name == "weakening":
        result += p[3]*np.exp(-(v/p[4])**2)*np.tanh(v/.045)
    return result


@dataclass(frozen=True)
class PathResult:
    status: str
    first_bad: int
    values: tuple = ()  # successful (position, preceding command) pairs only


def simulate(plan, name, law):
    if isinstance(law, str):
        require(law in NO_MODEL, "unknown failed method")
        return PathResult(law, 1)
    solve = inverse(name, law)
    last, q = plan.y[-2:]
    prev, u = plan.u[-2:]
    answer = []
    for j in range(1, plan.horizon+1):
        if j != 1:
            prev = u
            raw = plan.kp*(plan.refs[j-2]-q) - plan.kd*(q-last)/H
            u = min(SAT, max(-SAT, raw))
        z = (q-last)/H + ALPHA*(.5*(prev+u)-K*q)
        last, q = q, last + (2*H)*solve(z)
        if not isfinite(q) or abs(q) > LIMIT:
            return PathResult("diverged", j)
        answer.append((q, u))
    return PathResult("ok", 0, tuple(answer))


class Experiment:
    """Training only. Hold measured forces fixed; y after 7 appears only in errors."""
    def __init__(self, training):
        self.training = training
        # row i of each average pairs u_(k-1) and u_k, starting at k=7.
        self.inputs = [tuple(.5*(a+b) for a,b in zip(run.u[5:],run.u[6:]))
                       for run in training.runs]
        lengths = [len(v) for v in self.inputs]
        self.first = np.cumsum([0]+lengths[:-1])
        self.weight = np.repeat(1./np.sqrt(len(lengths)*np.array(lengths)), lengths)
        self.target = np.concatenate([run.y[7:] for run in training.runs])
        self.n = len(self.target)
        require(self.n == sum(lengths) and min(lengths) > 1, "training dimensions")

    def evaluate(self, name, p):
        solve = inverse(name, p)
        qhat, speeds = [], []
        for run, averages in zip(self.training.runs, self.inputs):
            last, q = run.y[5:7]
            for j, ubar in enumerate(averages, 1):
                v = solve((q-last)/H + ALPHA*(ubar-K*q))
                last, q = q, last+(2*H)*v
                if not isfinite(q) or abs(q) > LIMIT:
                    return None, None, {"run":run.name, "first_bad":j, "k":j+7}
                qhat.append(q)
                speeds.append(v)
        return (qhat-self.target)*self.weight, np.array(speeds), None

    def tangent(self, name, p, v):
        # Differentiate the implicit position equation on each run.
        # A lower-banded matrix simultaneously propagates all sensitivities.
        basis, dv = derivatives(name, p, v)
        band = np.zeros((3, self.n))
        band[0] = 1.+ALPHA*dv
        band[1, :-1] = K*H*H-2.
        band[2, :-2] = 1.-ALPHA*dv[2:]
        cuts = self.first[1:]
        band[1, cuts-1] = 0.
        band[2, cuts-2] = band[2, cuts-1] = 0.
        jac = solve_banded((2,0), band, -(H*H)*basis)
        require(np.isfinite(jac).all(), "nonfinite analytic sensitivity")
        return jac*self.weight[:, None]

    def by_run(self, residual):
        err = residual/self.weight
        return [float(np.mean(z*z)) for z in np.split(err, self.first[1:])]


def loss(residual):
    return float(residual @ residual) if residual is not None else "infinite"


def bounds(name):
    lo, hi, _ = SPECS[name]
    return np.array(lo), np.array(hi)


def sensitivity(experiment, name, p):
    """Contractual clipped, centered differences, independent of solver Jacobian."""
    lo, hi = bounds(name)
    p = np.array(p, dtype=float)
    width = hi-lo
    step = np.cbrt(EPS)*width
    unit = (p-lo)/width
    active = [{"parameter": j+1, "side": "lower" if z <= .5 else "upper"}
              for j, z in enumerate(unit) if z <= 1.e-6 or z >= 1.-1.e-6]
    cols, failures = [], []
    for j in range(len(p)):
        left, right = p.copy(), p.copy()
        left[j] = max(lo[j], p[j]-step[j])
        right[j] = min(hi[j], p[j]+step[j])
        r0, _, bad0 = experiment.evaluate(name, left)
        r1, _, bad1 = experiment.evaluate(name, right)
        for side, bad in (("lower", bad0), ("upper", bad1)):
            if bad:
                failures.append({"parameter":j+1, "perturbation":side, **bad})
        if not (bad0 or bad1):
            cols.append(((r1-r0)/(right[j]-left[j]))*width[j])
    diag = {"unit_coordinates":unit.tolist(), "near_bounds":active,
            "perturbation_failures":failures}
    if failures:
        return {**diag, "rank":None, "singular_values":None, "ratio":None}
    a = np.column_stack(cols)
    sv = np.linalg.svd(a, compute_uv=False)
    threshold = float(max(a.shape)*EPS*sv[0])
    return {**diag, "singular_values":sv.tolist(), "cutoff":threshold,
            "rank":int(np.count_nonzero(sv > threshold)),
            "ratio":float(sv[-1]/sv[0]) if sv[0] else None}


# Independent stopping conditions. nfev counts residual calls, not iterations.
OPTIONS = dict(method="trf", tr_solver="exact", loss="linear", max_nfev=120,
               ftol=1.e-12, xtol=1.e-12, gtol=1.e-14)


class Trial:
    def __init__(self, experiment, name):
        self.experiment, self.name = experiment, name
        self.last = self.speeds = self.residual = None
        self.calls, self.failures = 0, []

    def fun(self, p):
        if self.last is None or not np.array_equal(self.last, p):
            self.calls += 1
            r, v, bad = self.experiment.evaluate(self.name, p)
            if bad:
                self.failures.append({"call":self.calls, "parameters":p.tolist(), **bad})
                r = np.full(self.experiment.n, np.inf)
            self.last, self.residual, self.speeds = p.copy(), r, v
        return self.residual

    def jac(self, p):
        self.fun(p)
        require(self.speeds is not None, "tangent at an invalid trial")
        return self.experiment.tangent(self.name, p, self.speeds)


def fit_start(experiment, name, start, index):
    lo, hi = bounds(name)
    trial = Trial(experiment, name)
    initial = np.asarray(start, dtype=float)
    r = trial.fun(initial)
    report = {"start":index, "initial":list(start), "failed_trials":trial.failures}
    if trial.failures:
        return {**report, "converged":False, "termination":"invalid_initial",
                "initial_loss":"infinite", "loss":"infinite", "nfev":1, "njev":0,
                "parameters":list(start)}
    opt = least_squares(trial.fun, initial, jac=trial.jac, bounds=(lo,hi),
                        x_scale=hi-lo, **OPTIONS)
    require(np.isfinite(opt.fun).all() and np.isfinite(opt.x).all() and
            np.isfinite(opt.optimality), "nonfinite solver result")
    require(opt.status >= 0, "optimizer error")
    return {**report, "initial_loss":loss(r), "converged":bool(opt.success),
            "termination":str(opt.message), "scipy_status":int(opt.status),
            "nfev":int(opt.nfev), "njev":int(opt.njev), "evaluations":trial.calls,
            "optimality":float(opt.optimality), "solver_active":opt.active_mask.tolist(),
            "parameters":list(params(name, opt.x)), "loss":loss(opt.fun),
            "run_mse":experiment.by_run(opt.fun)}


def fit_method(experiment, name):
    runs = [fit_start(experiment, name, start, j)
            for j, start in enumerate(SPECS[name][2], 1)]
    good = [r for r in runs if r["converged"]]
    report = {"starts":runs}
    if not good:
        return {**report, "status":"no_convergence", "chosen":None}
    best = min(good, key=lambda a: a["loss"])  # stable on exact ties
    p = best["parameters"]
    d = sensitivity(experiment, name, p)
    if d["rank"] is None:
        status = "blocked"  # no rank can be asserted for a nonfinite difference
    else:
        status = "ok" if d["rank"] == len(p) else "singular"
    return {**report, "status":status, "chosen":best["start"],
            "parameters":p, "loss":best["loss"], "sensitivity":d}


def calibrate(training, timings=None):
    expmt = Experiment(training)
    models = {}
    for name in METHODS:
        t = perf_counter()
        models[name] = fit_method(expmt, name)
        if timings is not None:
            timings[name] = perf_counter()-t
    return models


def pack_selected(training_digest, results):
    require(tuple(results) == METHODS, "fit order")
    laws = {name:(r["parameters"] if r["status"] == "ok" else r["status"])
            for name, r in results.items()}
    return encode_laws(training_digest, laws)


def issue(models, plan):
    data = [("servo-issue-v1", plan.name, models.digest, plan.digest)]
    for name in METHODS:
        path = simulate(plan, name, models.laws[name])
        data.append(("status", name, path.status, path.first_bad))
        for j in range(plan.horizon):
            values = path.values[j] if path.status == "ok" else ("NA","NA")
            data.append((name, j+8, *values))
    out = wire(data)
    parse_issue(out, SHA(out), models.digest, plan)
    return out


def parse_issue(buf, digest, model_digest, plan):
    data = rows(buf, digest)
    require(len(data) == 1+5*(1+plan.horizon) and DIGEST.fullmatch(model_digest)
            and data[0] == ("servo-issue-v1", plan.name, model_digest, plan.digest),
            "receipt binding or length")
    paths, i = {}, 1
    for name in METHODS:
        row = data[i]
        i += 1
        require(len(row) == 4 and row[:2] == ("status", name), "receipt status row")
        status, bad = row[2:]
        if status == "ok":
            require(bad == "0", "success failure index")
        elif status == "diverged":
            require(len(bad) <= len(str(plan.horizon)) and
                    re.fullmatch(r"[1-9][0-9]*",bad) and int(bad) <= plan.horizon,
                    "invalid divergence index")
        else:
            require(status in NO_MODEL and bad == "1", "unknown failure or index")
        vals = []
        for j in range(plan.horizon):
            row = data[i]
            i += 1
            require(len(row) == 4 and row[:2] == (name, str(j+8)), "receipt order")
            if status == "ok":
                vals.append((number(row[2], LIMIT), number(row[3], SAT)))
            else:
                require(row[2:] == ("NA","NA"), "partial failed trajectory")
        paths[name] = PathResult(status, int(bad), tuple(vals))
    return paths


def json_bytes(record):
    return (json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",",":"))
            + "\n").encode("ascii")


def identity():
    return {"script_sha256":SHA(Path(__file__).read_bytes()), "python":sys.version.split()[0],
            "numpy":np.__version__, "scipy":scipy.__version__}


def read_report(buf, expected, stage):
    report = json.loads(verify(buf, expected))
    require(isinstance(report,dict) and report.get("stage") == stage
            and report.get("implementation") == identity() and json_bytes(report) == buf,
            "report, stage or implementation mismatch")
    return report


def fit_packet(training, timings=None):
    results = calibrate(training, timings)
    blocked = any(r["status"] == "blocked" for r in results.values())
    laws = None if blocked else pack_selected(training.digest, results)
    report = {"stage":"fit-v1", "implementation":identity(), "training":training.digest,
              "independent":SHA(laws) if laws else None, "blocked":blocked,
              "optimizer":OPTIONS, "methods":results}
    return json_bytes(report), laws


def check_packet(training, fit_bytes, fit_digest, primary_bytes, primary_digest):
    fit = read_report(fit_bytes, fit_digest, "fit-v1")
    require(not fit["blocked"] and fit["training"] == training.digest and
            SHA(pack_selected(training.digest, fit["methods"])) == fit["independent"],
            "uncommitted or inconsistent fit")
    fixed = parse_laws(primary_bytes, primary_digest, training.digest)
    problem = Experiment(training)
    # This grid is only for archiving the two fitted force curves.
    grid = np.unique(np.r_[np.linspace(0.,2.5,101), _X, _X-SMOOTH, _X+SMOOTH])
    grid = np.r_[-grid[:0:-1], grid]
    records, blocked = {}, False
    for name in METHODS:
        own = fit["methods"][name]
        law = fixed.laws[name]
        status = law if isinstance(law, str) else "ok"
        record = {"primary_status":status, "independent_status":own["status"],
                  "independent_loss":own.get("loss"), "primary_parameters":None,
                  "independent_parameters":own.get("parameters")}
        if "parameters" in own:
            record["independent_curve"] = force(name, own["parameters"], grid).tolist()
        if status == "ok":
            r, _, bad = problem.evaluate(name, law)
            record.update(primary_parameters=list(law), fixed_loss=loss(r),
                          failure=bad, primary_curve=force(name, law, grid).tolist())
            if bad is None:
                record.update(fixed_run_mse=problem.by_run(r),
                              fixed_sensitivity=sensitivity(problem, name, law))
            else:
                blocked = True
            if "parameters" in own:
                record["independent_minus_primary"] = (np.array(own["parameters"])-law).tolist()
        records[name] = record
    return json_bytes({"stage":"check-v1", "implementation":identity(),
                       "fit":fit_digest, "training":training.digest, "primary":primary_digest,
                       "independent":fit["independent"], "blocked":blocked,
                       "curve_speeds_m_per_s":grid.tolist(), "methods":records})


def issue_packet(check_bytes, check_digest, law_bytes, law_digest, plan_bytes, plan_digest,
                 role="primary"):
    report = read_report(check_bytes, check_digest, "check-v1")
    require(not report["blocked"] and role in ("primary","independent")
            and report[role] == law_digest, "issuance role or frozen model mismatch")
    law = parse_laws(law_bytes, law_digest, report["training"])
    plan = parse_plan(plan_bytes, plan_digest)
    receipt = issue(law, plan)
    meta = {"stage":"issue-v1", "implementation":identity(), "role":role,
            "check":check_digest, "model":law_digest, "plan":plan.digest, "receipt":SHA(receipt)}
    return json_bytes(meta), receipt


def compare_paths(left, right):
    """Compare two parsed full receipts in contract order, never just aggregates."""
    require(tuple(left) == tuple(right) == METHODS, "comparison methods")
    result = {}
    for name in METHODS:
        a, b = left[name], right[name]
        same = (a.status, a.first_bad, len(a.values)) == (b.status, b.first_bad, len(b.values))
        record = {"verifier":[a.status, a.first_bad], "primary":[b.status, b.first_bad],
                  "match":same}
        if same and a.status == "ok":
            diff = np.abs(np.asarray(a.values)-np.asarray(b.values))
            failures = np.flatnonzero(np.any(diff > (1.e-9,1.e-7), axis=1))
            record.update(max_abs_position=float(np.max(diff[:,0])),
                          max_abs_force=float(np.max(diff[:,1])),
                          first_mismatch=int(failures[0]+1) if failures.size else None,
                          match=bool(not failures.size))
        result[name] = record
    return result


def compare_losses(check, primary_losses):
    # The v1 TSV carries no objective field. Values must come separately from
    # the coordinator's frozen calibration, in METHODS order, NA for failures.
    require(len(primary_losses) == 5 and not check["blocked"], "primary loss list")
    result = {}
    for name, token in zip(METHODS, primary_losses):
        rec = check["methods"][name]
        a, b = rec["primary_status"], rec["independent_status"]
        outcome = {"availability_mismatch":(a=="ok") != (b=="ok"),
                   "status_difference":a != b, "fixed_match":True,
                   "better_independent":False, "fixed_rank_review":False}
        if a == "ok":
            primary = number(token)
            require(primary >= 0., "negative primary objective")
            fixed = rec["fixed_loss"]
            outcome.update(primary_loss=primary, fixed_loss=fixed,
                           fixed_match=abs(fixed-primary) <= 1.e-14+1.e-8*abs(primary),
                           fixed_rank_review=rec["fixed_sensitivity"]["rank"] != len(SPECS[name][0]))
            if b == "ok":
                gap = primary-rec["independent_loss"]
                outcome.update(primary_minus_independent=gap,
                               better_independent=gap > 1.e-12+1.e-4*primary)
        else:
            require(token == "NA", "unexpected loss for failed model")
        result[name] = outcome
    return result


def compare_packet(check_bytes, check_digest, meta_bytes, meta_digest, verifier_bytes,
                   primary_bytes, primary_digest, plan_bytes, plan_digest, primary_losses):
    check = read_report(check_bytes, check_digest, "check-v1")
    meta = read_report(meta_bytes, meta_digest, "issue-v1")
    require(meta["role"] == "primary" and meta["model"] == check["primary"]
            and meta["check"] == check_digest and meta["plan"] == plan_digest,
            "receipt commitment, plan or role mismatch")
    plan = parse_plan(plan_bytes, plan_digest)
    ours = parse_issue(verifier_bytes, meta["receipt"], check["primary"], plan)
    theirs = parse_issue(primary_bytes, primary_digest, check["primary"], plan)
    paths = compare_paths(ours, theirs)
    losses = compare_losses(check, primary_losses)
    blocked = any(not r["match"] for r in paths.values()) or any(
        not r["fixed_match"] for r in losses.values())
    review = any(r["availability_mismatch"] or r["better_independent"] or
                 r["fixed_rank_review"] or r["status_difference"] for r in losses.values())
    return json_bytes({"stage":"comparison-v1", "implementation":identity(), "check":check_digest,
                       "issuance":meta_digest, "primary_receipt":primary_digest,
                       "primary_loss_tokens":list(primary_losses), "paths":paths, "losses":losses,
                       "blocked":blocked, "review":review})


def load(pair):
    return verify(Path(pair[0]).read_bytes(), pair[1])


def publish(out, files):
    out.mkdir(mode=0o777 if sys.platform == "win32" else 0o700, exist_ok=False)
    for name, buf in files.items():
        with (out / name).open("xb") as f:
            require(f.write(buf) == len(buf), "short output")
        verify((out / name).read_bytes(), SHA(buf))
    print(json.dumps({name:SHA(b) for name,b in files.items()}))


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="action", required=True)
    for action, inputs in (("fit", ("training",)),
                           ("check", ("training","fit","laws")),
                           ("issue", ("check","laws","plan")),
                           ("compare", ("check","issued","plan","primary-receipt"))):
        item = stages.add_parser(action, allow_abbrev=False)
        item.add_argument("--out", type=Path, required=True, help="new directory")
        for field in inputs:
            path = "DIR" if field == "issued" else "FILE"
            item.add_argument("--"+field, nargs=2, metavar=(path,"SHA256"), required=True)
        if action == "issue":
            item.add_argument("--role", required=True, choices=("primary","independent"))
        if action == "compare":
            item.add_argument("--primary-losses", nargs=5, required=True, metavar="LOSS")
    arg = parser.parse_args(argv)
    require(not arg.out.exists(), "output exists")
    if arg.action in ("fit", "check"):
        training = parse_training(load(arg.training), arg.training[1])
    if arg.action == "fit":
        report, laws = fit_packet(training)
        publish(arg.out, {"fit.json":report} if laws is None else
                {"laws.tsv":laws, "fit.json":report})
        return 2 if laws is None else 0
    if arg.action == "check":
        fit = load(arg.fit)
        f = read_report(fit, arg.fit[1], "fit-v1")
        require(not f["blocked"] and f["training"] == training.digest, "fit binding")
        report = check_packet(training, fit, arg.fit[1], load(arg.laws), arg.laws[1])
        publish(arg.out, {"check.json":report})
        return 2 if json.loads(report)["blocked"] else 0
    check = load(arg.check)
    c = read_report(check, arg.check[1], "check-v1")
    require(not c["blocked"], "blocked model check")
    if arg.action == "issue":
        require(arg.laws[1] == c[arg.role], "wrong model for role")
        meta, receipt = issue_packet(check, arg.check[1], load(arg.laws), arg.laws[1],
                                     load(arg.plan), arg.plan[1], arg.role)
        publish(arg.out, {arg.role+".tsv":receipt, "issued.json":meta})
        return 0
    issued_dir = Path(arg.issued[0])
    meta = load((issued_dir/"issued.json", arg.issued[1]))
    m = read_report(meta, arg.issued[1], "issue-v1")
    require(m["role"] == "primary" and m["check"] == arg.check[1] and
            m["plan"] == arg.plan[1], "wrong receipt commitment")
    verifier = load((issued_dir/"primary.tsv", m["receipt"]))
    report = compare_packet(check, arg.check[1], meta, arg.issued[1], verifier,
                            load(arg.primary_receipt), arg.primary_receipt[1],
                            load(arg.plan), arg.plan[1], arg.primary_losses)
    publish(arg.out, {"comparison.json":report})
    verdict = json.loads(report)
    return 2 if verdict["blocked"] else 3 if verdict["review"] else 0


if __name__ == "__main__":
    try:
        sys.exit(cli())
    except Exception as exc:
        # Never echo supplied packet contents or raw OS messages.
        reason = str(exc) if isinstance(exc, Blocked) else type(exc).__name__
        print("BLOCKED", reason, file=sys.stderr)
        sys.exit(2)
