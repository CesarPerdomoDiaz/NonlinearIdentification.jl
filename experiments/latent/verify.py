"""Read-only, prospective hidden-actuator verifier. The sampler exists only in the CLI."""
import sys

sys.dont_write_bytecode = True
import argparse
import cmath
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
from collections import Counter

for _thread_setting in ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS",
                        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_setting] = "1"

import numpy as np

ARMS = ("saturation", "linear")
METHODS = ("linear", "package", "pem")
ENDPOINTS = ("free", "one_step")
DEVICES = tuple(range(1, 21))
TRAIN, HELD = 386 - 2, 258 - 2
ATOL = RTOL = 1e-8
FIRST, LIMIT = 3, 20.0
HEADERS = {
    "fits": "device arm method status t1 t2 t3 a c b radius attempts rank solves transitions observations cap iterations f_calls g_calls convergence seconds bytes gc_seconds",
    "scores": "device arm method endpoint status n nfinite first_failed rmse p95 bias",
    "traces": "device arm method endpoint tick value",
}
COUNTS = set("attempts rank solves transitions observations cap iterations f_calls g_calls bytes n nfinite first_failed".split())
OK = {"ok", "success", "complete"}
RANK = {"rank", "rank_deficient", "insufficient_rank", "rank_failure", "unsupported_rank"}
BUDGET = {"budget", "budget_exceeded", "cap_exceeded", "over_budget", "callback_limit"}
NO_CONV = {"not_converged", "nonconverged", "nonconvergence", "no_convergence"}
NO_FLAG = {"missing_convergence", "unknown_convergence", "missing_convergence_evidence"}
FIT_FAILED = {"fit_failed", "failed_fit"}
BAD_VALUE = {"nonfinite", "nonfinite_forecast", "nonfinite_prediction"}
TOO_LARGE = {"limit", "limit_exceeded", "output_limit", "threshold_exceeded", "above_limit"}
DIVERGED = {"diverged", "divergence", "trajectory_failed", "unstable"}
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
INTEGER = re.compile(r"0|[1-9][0-9]*")


class InputError(Exception):
    """Malformed inputs block comparison before any reconstruction."""


def parse_field(name, s):
    if name == "status":
        if not re.fullmatch(r"[a-z][a-z0-9_]*", s):
            raise ValueError
        return s
    if s == "NA" and name != "value":
        return None
    if name == "convergence":
        if s not in ("true", "false"):
            raise ValueError
        return s == "true"
    if name in COUNTS:
        if not INTEGER.fullmatch(s):
            raise ValueError
        return int(s)
    if s in ("Inf", "-Inf", "NaN"):
        return float(s)
    if not DECIMAL.fullmatch(s):
        raise ValueError
    v = float(s)
    if not math.isfinite(v):
        raise ValueError
    return v


def read_table(stream, kind, expected):
    """Validate positional schema and exact key set, allowing arbitrary row order."""
    fields = HEADERS[kind].split()
    if next(stream, "").rstrip("\r\n") != "\t".join(fields):
        raise InputError(f"{kind}.tsv header differs from the declared schema")
    width = {"fits": 3, "scores": 4, "traces": 5}[kind]
    rows = {}
    for lineno, line in enumerate(stream, 2):
        where = f"{kind}.tsv line {lineno}"
        items = line.rstrip("\r\n").split("\t")
        if len(items) != len(fields):
            raise InputError(f"{where} wrong number of columns")
        raw = items[:width]
        try:
            for j in ([0, 4] if width == 5 else [0]):
                if not INTEGER.fullmatch(raw[j]):
                    raise ValueError
                raw[j] = int(raw[j])
        except ValueError:
            raise InputError(f"{where} invalid device or tick") from None
        key = tuple(raw)
        if key not in expected:
            raise InputError(f"{where} unexpected key")
        if key in rows:
            raise InputError(f"{where} duplicate key {key}")
        row = {}
        for name, value in zip(fields[width:], items[width:]):
            try:
                row[name] = parse_field(name, value)
            except ValueError:
                raise InputError(f"{where} invalid {name}") from None
        rows[key] = row["value"] if kind == "traces" else row
    if len(rows) != len(expected):
        missing = expected.difference(rows)
        raise InputError(f"{kind}.tsv missing {len(missing)} keys, first {min(missing)}")
    return rows


def read_run(root):
    fit_keys = set(itertools.product(DEVICES, ARMS, METHODS))
    score_keys = {(*k, e) for k in fit_keys for e in ENDPOINTS}
    ticks = range(FIRST, FIRST + HELD)
    result = []
    for name, expected in (("fits", fit_keys), ("scores", score_keys),
                           ("traces", {(*k, t) for k in score_keys for t in ticks})):
        file = root / (name + ".tsv")
        if file.is_symlink() or not file.is_file():
            raise InputError(f"{name}.tsv must be a regular file")
        with file.open("r", encoding="utf-8", newline="") as stream:
            result.append(read_table(stream, name, expected))
    fits, scores, values = result
    traces = {k: np.array([values[k + (tick,)] for tick in ticks]) for k in score_keys}
    return fits, scores, traces


def finite(x):
    return x is not None and math.isfinite(x)


def close(x, ref):
    if x is None or ref is None:
        return x is ref
    if not finite(ref) or not finite(x):
        return x == ref or (math.isnan(x) and math.isnan(ref))
    return abs(x - ref) <= ATOL + RTOL * abs(ref)


def feature(method, u):
    return math.tanh(u) if method == "package" else u


def lag_fit(u, y, method):
    """Arrays start at tick 3. Padded rest supplies lags, never targets."""
    X = np.zeros((len(y), 3))
    X[1:, 0] = y[:-1]
    X[2:, 1] = y[:-2]
    X[2:, 2] = [feature(method, v) for v in u[:-2]]
    singular = np.linalg.svd(X, compute_uv=False)
    rank = int(np.count_nonzero(singular > 1e-10 * singular[0]))
    if rank != 3:
        return rank, None
    theta = np.linalg.lstsq(X, y, rcond=None)[0]
    return rank, tuple(float(v) for v in theta)


def pole_radius(theta):
    # Roots of z^2 - t1*z - t2, including complex pairs.
    p, q, _ = theta
    delta = cmath.sqrt(p * p + 4.0 * q)
    return 0.5 * max(abs(p + delta), abs(p - delta))


def stopped(value):
    return not math.isfinite(value) or abs(value) > LIMIT


def lag_forecast(theta, method, u, y, endpoint):
    t1, t2, t3 = theta
    out = np.full(len(u), np.nan)
    history = y if endpoint == "one_step" else out
    for j in range(len(u)):
        value = t1 * float(history[j - 1]) if j else 0.0
        if j >= 2:
            value += t2 * float(history[j - 2]) + t3 * feature(method, float(u[j - 2]))
        out[j] = value
        if stopped(value):
            break
    return out


def pem_forecast(params, u, y, endpoint):
    """Prior output, optional scalar observation update, then state propagation."""
    a, c, b = params
    x = s = pxx = pxs = pss = 0.0
    qx, qs, r = 0.012**2, 0.008**2, 0.045**2
    out = np.full(len(u), np.nan)
    for j in range(len(u)):
        out[j] = s
        if stopped(s) or j + 1 == len(u):
            break
        if endpoint == "one_step":
            innovation = float(y[j]) - s
            v = pss + r
            x += (pxs / v) * innovation
            s += (pss / v) * innovation
            # Posterior covariance. Writing terms with r/v avoids cancellation.
            xx, xs, ss = pxx - pxs * (pxs / v), pxs * (r / v), pss * (r / v)
            pxx = a * a * xx + qx
            pxs = a * (xx + c * xs)
            pss = xx + 2.0 * c * xs + c * c * ss + qs
        x, s = a * x + b * math.tanh(float(u[j])), x + c * s
    return out


def summarize(pred, y):
    """First failed tick is absolute. A failed prefix never earns a finite score."""
    n = len(pred)
    first = next((i for i, v in enumerate(pred) if stopped(v)), n)
    if first < n:
        return dict(n=n, nfinite=first, first_failed=FIRST + first,
                    rmse=math.inf, p95=math.inf, bias=None)
    errors = [float(p) - float(target) for p, target in zip(pred, y, strict=True)]
    return dict(n=n, nfinite=n, first_failed=None,
                rmse=math.sqrt(math.fsum(e * e for e in errors) / n),
                p95=sorted(map(abs, errors))[(95 * n + 99) // 100 - 1],
                bias=math.fsum(errors) / n)


def check_fit(row, method, support, ntrain, issues):
    """Return forecast parameters, the PEM theta encoding and the reproduction errors."""
    rank, ls_theta = support
    status, pem = row["status"], method == "pem"
    ok = status in OK
    theta = tuple(row[k] for k in ("t1", "t2", "t3"))
    abc = tuple(row[k] for k in ("a", "c", "b"))
    timing = [row[k] for k in ("seconds", "gc_seconds", "bytes")]
    calls = (row["transitions"], row["observations"])
    cap = 2500 * ntrain
    mode = delta = None

    def require(condition, issue):
        if not condition:
            issues.append(issue)

    if not ok:
        require(all(v is None for v in theta + (row["radius"],)), "failed fit must omit theta and radius")
    if not (pem and ok):
        require(all(v is None for v in abc), "a,c,b require successful PEM")
    if status == "not_run":
        issues.append("not_run blocks comparison and is not an estimator failure")
        require(all(row[k] in (None, 0) for k in
                    ("attempts", "solves", "transitions", "observations", "iterations", "f_calls", "g_calls")),
                "not_run shows execution")
        require(row["convergence"] is None, "not_run has convergence evidence")
        return None, mode, delta

    require(row["rank"] == rank, "support rank differs")
    require(row["attempts"] == 1 or (rank < 3 and row["attempts"] == 0),
            "expected one attempt or preflight rank rejection")
    if all(finite(v) and v >= 0 for v in timing):
        require(timing[1] <= timing[0] + ATOL, "GC seconds exceed elapsed seconds")
    else:
        issues.append("missing or invalid seconds, GC seconds or bytes")
    if rank < 3:
        require(status in RANK, "rank screen should reject")
        require(all(row[k] in (None, 0) for k in
                    ("solves", "transitions", "observations", "iterations", "f_calls", "g_calls")),
                "work after failed rank screen")
        require(row["convergence"] is not True, "rank rejection cannot converge")
        return None, mode, delta

    if pem:
        require(row["solves"] in (None, 0, 1), "multiple reported PEM solves")
        require(row["cap"] == cap, "wrong aggregate PEM cap")
        if None in calls:
            issues.append("missing PEM callback counters")
        else:
            total = sum(calls)
            if status in BUDGET:
                require(total >= cap, "budget status below cap")
            else:
                require(total <= cap, "overrun without budget rejection")
            if ok:
                require(calls[0] >= ntrain - 1 and calls[1] >= ntrain,
                        "callbacks cannot account for one scalar training traversal")
            elif status in NO_CONV | NO_FLAG:
                require(min(calls) > 0, "convergence rejection without both callback types")
        if status in NO_CONV:
            require(row["convergence"] is False, "nonconvergence needs false evidence")
        elif status in NO_FLAG:
            require(row["convergence"] is None, "claimed missing convergence is present")
        elif status in BUDGET:
            require(row["convergence"] is not True, "budget rejection marked converged")
        elif ok:
            require(row["convergence"] is True, "PEM success without true convergence")
        else:
            issues.append("unresolved PEM failure status or cause")
        if not ok:
            return None, mode, delta
        if not all(map(finite, abc)):
            issues.append("PEM parameters unavailable or nonfinite")
            return None, mode, delta
        a, c, b = abc
        eliminated = (a + c, -a * c, b)
        modes = [name for name, vec in (("eliminated", eliminated), ("direct", abc))
                 if all(finite(x) and finite(t) and close(x, t) for x, t in zip(theta, vec))]
        require(bool(modes), "PEM theta inconsistent with a,c,b")
        mode = "+".join(modes) or None
        radius, params = max(abs(a), abs(c)), abc
    else:
        require(ok, "full-rank least-squares fit not reported successful")
        require(row["solves"] == 1, "expected exactly one least-squares solve")
        require(all(row[k] in (None, 0) for k in
                    ("transitions", "observations", "iterations", "f_calls", "g_calls")),
                "unexpected optimizer work on least-squares route")
        require(row["cap"] in (None, 0, cap), "unrecognized least-squares cap")
        require(row["convergence"] is not False, "least-squares fit marked nonconverged")
        if ok:
            if all(map(finite, theta)):
                delta = [x - t for x, t in zip(theta, ls_theta)]
                for i, (x, t) in enumerate(zip(theta, ls_theta), 1):
                    require(close(x, t), f"independent t{i} differs")
                require(close(row["radius"], pole_radius(theta)), "pole radius differs from logged theta")
            else:
                issues.append("successful least-squares theta unavailable or nonfinite")
        radius, params = pole_radius(ls_theta), ls_theta
    if ok:
        require(finite(row["radius"]) and row["radius"] >= 0 and close(row["radius"], radius),
                "pole radius differs")
    return params, mode, delta


def trace_differences(trace, prediction, stop):
    mismatches = []
    max_abs = encoding = None
    for j, (v, ref) in enumerate(zip(trace, prediction, strict=True)):
        if j == stop:
            encoding = "NaN" if math.isnan(v) else "retained"
            if math.isnan(v):
                continue
        if not close(v, ref):
            mismatches.append(j + FIRST)
        if finite(v) and finite(ref):
            max_abs = max(max_abs or 0.0, abs(float(v) - float(ref)))
    return mismatches, max_abs, encoding


def check_path(score, trace, prediction, y, fit_status, issues, replay=None):
    """Check all ticks including the failure sentinel and every post-failure NaN."""
    n = len(y)
    status = score["status"]
    fit_failed = fit_status not in OK
    observed = summarize(trace, y)
    expected = summarize(prediction, y) if prediction is not None else None
    logged = summarize(replay, y) if replay is not None else None
    if fit_failed:
        allowed = {fit_status} if fit_status == "not_run" else {fit_status} | FIT_FAILED
        if status not in allowed:
            issues.append("endpoint status inconsistent with failed fit")
        if not np.isnan(trace).all():
            issues.append("failed fit must have only NaN trace entries")
        if score["first_failed"] not in (None, FIRST):
            issues.append("first failure of unissued fit must be NA or tick 3")
    elif expected is None:
        issues.append("successful fit cannot be replayed")
    elif expected["nfinite"] == n:
        if status not in OK:
            issues.append("expected complete endpoint")
    else:
        bad = prediction[expected["nfinite"]]
        allowed = DIVERGED | (TOO_LARGE if finite(bad) else BAD_VALUE)
        if status not in allowed:
            issues.append("endpoint status does not identify simulated failure")

    for label, stats in (("trace", observed), ("independent", expected), ("logged theta", logged)):
        if stats is None:
            continue
        for field, value in stats.items():
            if field == "first_failed" and fit_failed:
                continue
            got = score[field]
            if field in COUNTS:
                match = got == value
            else:
                match = close(got, value)
            if not match:
                issues.append(f"{field} differs from {label} score")
    if status in OK and any(not finite(score[f]) or score[f] < 0 for f in ("rmse", "p95")):
        issues.append("invalid successful loss")
    if status not in OK and (score["rmse"] != math.inf or score["p95"] != math.inf
                             or score["bias"] is not None):
        issues.append("failed endpoint requires Inf losses and NA bias")
    if observed["nfinite"] < n and not np.isnan(trace[observed["nfinite"] + 1:]).all():
        issues.append("post-failure trace is not NaN padded")

    max_abs = failed_encoding = replay_delta = None
    if expected is not None:
        mismatch, max_abs, failed_encoding = trace_differences(trace, prediction, expected["nfinite"])
        if mismatch:
            issues.append(f"{len(mismatch)} trace mismatches, first tick {mismatch[0]}")
        if observed["nfinite"] != expected["nfinite"]:
            issues.append("observed and independently predicted stop dates differ")
    if logged is not None:
        mismatch, replay_delta, _ = trace_differences(trace, replay, logged["nfinite"])
        if mismatch:
            issues.append(f"{len(mismatch)} logged theta trace mismatches, first tick {mismatch[0]}")
    recorded_ok = (not fit_failed and status in OK and score["n"] == score["nfinite"] == n
                   and score["first_failed"] is None and finite(score["rmse"]) and score["rmse"] >= 0)
    losses = (score["rmse"] if recorded_ok else None,
              observed["rmse"] if not fit_failed and observed["nfinite"] == n else None,
              expected["rmse"] if expected and expected["nfinite"] == n else None)
    detail = dict(status=status, recorded=score, independent=expected, trace=observed,
                  max_abs_trace_delta=max_abs, max_abs_logged_theta_delta=replay_delta,
                  failure_encoding=failed_encoding, issues=issues)
    return losses, detail


def decision(left, right):
    if left is None or right is None:
        return "incomplete"
    if left == right:
        return "tie"
    return "win" if left < right else "loss"


def compare(losses, devices):
    """No numerical tolerance enters a decision. Pair methods only within a device."""
    contrasts, problems = [], []
    sources = ("reported", "trace", "independent")
    pairs = (("package", "linear"), ("pem", "linear"), ("pem", "package"))
    for arm, endpoint, (left, right) in itertools.product(ARMS, ENDPOINTS, pairs):
        groups = {src: {k: [] for k in ("win", "tie", "loss", "incomplete")} for src in sources}
        discordant = []
        for device in devices:
            a = losses[device, arm, left, endpoint]
            b = losses[device, arm, right, endpoint]
            labels = [decision(x, y) for x, y in zip(a, b, strict=True)]
            for src, label in zip(sources, labels, strict=True):
                groups[src][label].append(device)
            if len(set(labels)) != 1:
                discordant.append(device)
        key = (arm, endpoint, left, right)
        if discordant:
            problems.append(dict(key=key, discordant_devices=discordant))
        counts = {src: {k: len(v) for k, v in g.items()} for src, g in groups.items()}
        contrasts.append(dict(key=key, counts=counts, by_device=groups, discordant=discordant))
    primary = next(v for v in contrasts if v["key"] == ("saturation", "free", "package", "linear"))
    headline = dict(key=primary["key"], denominator=len(devices),
                    wins={src: primary["counts"][src]["win"] for src in sources})
    return headline, contrasts, problems


class Audit:
    def __init__(self, fits, scores, traces):
        self.fits, self.scores, self.traces = fits, scores, traces
        self.routes, self.losses = [], {}

    def arm(self, device, arm, ntrain, support, u, y):
        for method in METHODS:
            key = device, arm, method
            fit = self.fits[key]
            design = support["package" if method == "pem" else method]
            issues = []
            params, mode, delta = check_fit(fit, method, design, ntrain, issues)
            item = dict(key=key, status=fit["status"], rank=design[0], issues=issues,
                        pem_theta_encoding=mode, theta_minus_independent=delta, paths={})
            for endpoint in ENDPOINTS:
                path = key + (endpoint,)
                pred = replay = None
                if params is not None:
                    if method == "pem":
                        pred = pem_forecast(params, u, y, endpoint)
                    else:
                        pred = lag_forecast(params, method, u, y, endpoint)
                        if delta is not None:
                            logged = tuple(fit[f"t{i}"] for i in (1, 2, 3))
                            replay = lag_forecast(logged, method, u, y, endpoint)
                self.losses[path], item["paths"][endpoint] = check_path(
                    self.scores[path], self.traces[path], pred, y, fit["status"], [], replay)
            self.routes.append(item)

    def report(self, devices):
        headline, contrasts, discordant = compare(self.losses, devices)
        errors = []
        modes = Counter()
        for route in self.routes:
            if route["issues"]:
                errors.append(dict(key=route["key"], issues=route["issues"]))
            if route["pem_theta_encoding"]:
                modes[route["pem_theta_encoding"]] += 1
            for endpoint, path in route["paths"].items():
                if path["issues"]:
                    errors.append(dict(key=route["key"] + (endpoint,), issues=path["issues"]))
        if modes["direct"] and modes["eliminated"]:
            errors.append(dict(key=["pem"], issues=["inconsistent PEM theta encoding"]))
        counts = dict(fits=len(self.fits), scores=len(self.scores), traces=sum(map(len, self.traces.values())))
        cost = {}
        for method in METHODS:
            rows = [r for key, r in self.fits.items() if key[-1] == method]
            cost[method] = {}
            for name in "attempts solves transitions observations cap iterations f_calls g_calls seconds bytes gc_seconds".split():
                values = [r[name] for r in rows if finite(r[name])]
                cost[method][name] = dict(available=len(values), missing=len(rows) - len(values),
                                          minimum=min(values, default=None), maximum=max(values, default=None))
        return dict(verdict="unresolved" if errors or discordant else "consistent",
                    scope="LS refits and PEM replay conditional on recorded a,c,b. No PEM optimization audit.",
                    keys=counts, atol=ATOL, rtol=RTOL, primary=headline,
                    fit_statuses=Counter(r["status"] for r in self.fits.values()),
                    endpoint_statuses=Counter(r["status"] for r in self.scores.values()),
                    pem_theta_encodings=modes, cost_fields=cost, issues=errors,
                    decision_disagreements=discordant, contrasts=contrasts, routes=self.routes)


def json_safe(obj):
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if finite(obj) else ("NaN" if math.isnan(obj) else ("Inf" if obj > 0 else "-Inf"))
    return obj


if __name__ == "__main__":
    # No sampler or seed-taking API exists on import. Parse the complete run before drawing.
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise InputError("expected --seed 64lowercasehex --run PATH, once each")


    def main():
        parser = Parser(description=__doc__, allow_abbrev=False)
        parser.add_argument("--seed", action="append", required=True, metavar="64lowercasehex")
        parser.add_argument("--run", action="append", type=Path, required=True, metavar="PATH")
        args = parser.parse_args()
        if len(args.seed) != 1 or len(args.run) != 1 or not re.fullmatch(r"[a-f0-9]{64}", args.seed[0]):
            parser.error("")
        seed = args.seed[0]
        audit = Audit(*read_run(args.run[0]))

        def uniform(device, label, index):
            key = f"{seed}/{device}/{label}/{index}".encode("ascii")
            word = int.from_bytes(hashlib.sha256(key).digest()[:6], "big")
            return (word + 0.5) / (1 << 48)

        def stimulus(device, stage, n, bins):
            phase = [uniform(device, stage + "-phase", i) for i in range(3)]
            label = stage + "-shock"
            amplitude = (1.25, 0.90, 0.60)
            u = np.empty(n)
            noise = np.empty((n, 3))
            for j in range(n):  # j = k - 3
                u[j] = sum(amplitude[h] * math.sin(math.tau * (bins[h] * j / 64 + phase[h]))
                           for h in range(3))
                for h in range(3):  # h = channel - 1
                    index = 2 * (3 * j + h)
                    u1 = uniform(device, label, index)
                    u2 = uniform(device, label, index + 1)
                    noise[j, h] = math.sqrt(-2.0 * math.log(u1)) * math.cos(math.tau * u2)
            return u, noise

        def measure(arm, plant, u, noise):
            a, c, b = plant
            x = s = 0.0
            y = np.empty(len(u))
            for j in range(len(u)):
                y[j] = s + 0.045 * noise[j, 2]
                if j + 1 < len(u):
                    drive = math.tanh(u[j]) if arm == "saturation" else u[j]
                    x, s = (a * x + b * drive + 0.012 * noise[j, 0],
                            x + c * s + 0.008 * noise[j, 1])
            return y

        for device in DEVICES:
            plant = tuple(lo + (hi - lo) * uniform(device, "plant", i)
                          for i, (lo, hi) in enumerate(((0.64, 0.86), (0.18, 0.48), (0.10, 0.24))))
            u, noise = stimulus(device, "train", TRAIN, (1, 5, 11))
            designs = {}
            for arm in ARMS:
                train_y = measure(arm, plant, u, noise)
                designs[arm] = {m: lag_fit(u, train_y, m) for m in ("linear", "package")}
            u, noise = stimulus(device, "changed", HELD, (2, 7, 15))
            for arm in ARMS:
                audit.arm(device, arm, TRAIN, designs[arm], u, measure(arm, plant, u, noise))
        return audit.report(DEVICES)


    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = main()
        exit_code = 0 if result["verdict"] == "consistent" else 1
    except InputError as exc:
        result, exit_code = {"verdict": "blocked", "reason": str(exc)}, 2
    except (OSError, UnicodeError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        result, exit_code = {"verdict": "blocked", "reason": type(exc).__name__}, 2
    print(json.dumps(json_safe(result), allow_nan=False, sort_keys=True, indent=2))
    sys.exit(exit_code)
