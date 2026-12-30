"""Recompute a finished physical study without the package.

    python examples/physical_rescore.py PLAN

Needs Python 3.11 and nothing else. Compares the plan and every recording with
the lock. Evaluates the saved equation on the calibration recordings to obtain the
band, with a margin from the development recordings, then derives every score, count and coverage interval of the assessment from
the recordings. The last line names what it does not check. See
docs/physical_study.md.
"""

import csv
import hashlib
import math
import sys
import tomllib
from fractions import Fraction
from itertools import combinations_with_replacement
from pathlib import Path


# Two correct programs differ by rounding. How far they can differ follows from
# the numbers that enter each result, so nothing here is a chosen tolerance.
# Every computed value carries a range (low, high) that contains the value of any
# correct double precision program. One operation errs by at most UNIT, relatively.
UNIT = 2.0**-53
# The runner widens each half width and the limit by the first share, and the half
# width by the second share of a large reading of that output, so that rounding does
# not decide about equal errors or about a forecast at the limit.
MARGIN, ROUNDING = 1e-9, 1e-12


def within(x, bounds):
    return bounds[0] <= x <= bounds[1]


def around(value, slack):
    return (value - slack, value + slack) if math.isfinite(value) else (value, value)


def close(a, b, tolerance=1e-8):
    """For probabilities, which are at most one."""
    return abs(a - b) <= tolerance


def rmse(e):
    try:
        return math.sqrt(math.fsum(x * x for x in e) / len(e))
    except OverflowError:
        return math.inf


def rmse_range(errors, slacks):
    # The RMS value moves by at most the RMS value of the changes. The square of a change
    # can overflow although the errors are small, so divide by the largest one first.
    value, top = rmse(errors), max(slacks) or 1.0
    return around(value, top * rmse([s / top for s in slacks]) + 2 * (len(errors) + 4) * UNIT * value)


def tail(e):
    # The smallest error that at least 99% of the errors do not exceed.
    return sorted(abs(x) for x in e)[math.ceil(Fraction(99, 100) * len(e)) - 1]


def tail_range(errors, slacks):
    return (tail([max(abs(e) - s, 0.0) for e, s in zip(errors, slacks)]),
            tail([abs(e) + s for e, s in zip(errors, slacks)]))


def standardized(readings, center, scale):
    """Whether these are the mean and the standard deviation of the readings, up to rounding."""
    low, high = min(readings), max(readings)
    top = max(abs(low), abs(high)) or 1.0
    # The package treats a spread that rounding could have made as constant.
    if high / top - low / top <= 4096 * 2 * UNIT and low <= center <= high and scale == 1:
        return True
    mean = math.fsum(v / top for v in readings) / len(readings)
    spread = math.sqrt(math.fsum((v / top - mean) ** 2 for v in readings) / len(readings))
    return abs(center / top - mean) <= ROUNDING and abs(scale / top - spread) <= MARGIN * spread + ROUNDING


def table(path, header):
    if not path.is_file():
        raise SystemExit(f"DIFFERENT: {path.name} is missing")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != header.split(",") or any(len(r) != len(rows[0]) for r in rows):
        raise SystemExit(f"DIFFERENT: {path.name} does not have the columns that the runner writes")
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def recording(path, plan):
    """Outputs and inputs of one visit, or None if the plan cannot use the file."""
    try:
        rows = [r for r in (line.split(",") for line in path.read_text(encoding="utf-8-sig").split("\n")) if any(c.strip() for c in r)]
        header = [c.strip() for c in rows[0]]
        columns = {c: [float(r[header.index(c)]) for r in rows[1:]]
                   for c in [plan["time"], *plan["outputs"], *plan["inputs"]]}
    except (ValueError, IndexError):
        return None
    t, period = [x - columns[plan["time"]][0] for x in columns[plan["time"]]], plan["period_s"]
    if (len(set(header)) != len(header) or any(len(r) != len(header) for r in rows)
            or len(t) != plan["samples"] or not all(math.isfinite(x) for c in columns.values() for x in c)
            # The package allows the tolerance, or the rounding of a time stamp if that is larger.
            or any(abs(x - i * period) > max(plan["time_tolerance_s"], 8 * math.ulp(max(abs(x), period))) for i, x in enumerate(t))):
        return None
    return [columns[c] for c in plan["outputs"]], [columns[c] for c in plan["inputs"]]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, needed=()):
    """A TOML file with at least these entries."""
    try:
        found = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"DIFFERENT: {path.name} is missing") from None
    except ValueError:
        found = {}
    if not found or set(needed) - set(found):
        raise SystemExit(f"DIFFERENT: {path.name} is damaged or incomplete")
    return found


def signals(t, h):
    """The factors of a term as (kind, channel, samples before the origin)."""
    if set(t) != TERMS.get(t["kind"]):
        raise SystemExit(f"DIFFERENT: model.toml has a term that the runner does not write: {t}")
    if t["kind"] == "one":
        return ()
    if t["kind"] == "mul":
        return tuple(sorted(s for a in t["args"] for s in signals(a, h)))
    return ((t["kind"], t["channel"], t["lag"] - h),)


def products(plan, candidate):
    """Every product of up to `degree` signals that the plan gives a candidate."""
    single = sorted({(kind, c + 1, back) for kind, channels, listed in (
        ("y", plan["outputs"], candidate["outputs_back"]), ("u", plan["inputs"], candidate["inputs_back"]))
        for c in range(len(channels)) for back in listed})
    return sorted(c for d in range(candidate["degree"] + 1) for c in combinations_with_replacement(single, d))


def forecasts(model, y, u):
    """Forecast of every output for 1-based target k, in physical units, and how
    far another correct program can be from it.

    The equation is a sum of p products of up to d scaled values (v - a) / b. Each
    product takes at most 3d operations, the sum p, and undoing the scaling 2. The
    error is at most that many units of the sum of the absolute terms. Both
    programs round, which doubles it.
    """
    s, equations = model["scaling"], model["model"]["equations"]
    scaled = lambda x, c, d: [[(v - a) / b for v in ch] for ch, a, b in zip(x, c, d)]
    z = {"y": scaled(y, s["ycenter"], s["yscale"]), "u": scaled(u, s["ucenter"], s["uscale"])}
    factors = [[signals(t, 0) for t in e["terms"]] for e in equations]
    degree = max((len(t) for terms in factors for t in terms), default=0)

    def at(k):
        values = []
        for e, terms, a, b in zip(equations, factors, s["ycenter"], s["yscale"]):
            parts = [c * math.prod(z[kind][channel - 1][k - 1 - lag] for kind, channel, lag in t)
                     for c, t in zip(e["coefficients"], terms)]
            size = abs(a) + abs(b) * sum(map(abs, parts))
            value = a + b * math.fsum(parts) if math.isfinite(size) else math.nan
            values.append((value, 2 * (3 * degree + len(parts) + 3) * UNIT * size))
        return values

    return at


def binomial_interval(k, n, alpha=0.05):
    # Logarithms, because a binomial coefficient can be larger than any double.
    ways = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(n + 1)]

    def below(k, q):
        return math.fsum(math.exp(ways[i] + i * math.log(q) + (n - i) * math.log1p(-q)) for i in range(k + 1))

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return lo

    return (0.0 if k == 0 else solve(lambda q: 1 - below(k - 1, q) < alpha / 2),
            1.0 if k == n else solve(lambda q: below(k, q) > alpha / 2))


def covered_range(n, m, level):
    # j covered units among m new ones: count the orderings of n+m exchangeable errors.
    a = math.ceil((n + 1) * level)
    weights = [math.comb(j + a - 1, j) * math.comb(m - j + n - a, m - j) for j in range(m + 1)]
    total, running, cumulative = math.comb(n + m, m), 0, []
    assert sum(weights) == total
    for w in weights:
        running += w
        cumulative.append(Fraction(running, total))
    edge = Fraction(1, 40)
    return (next(j for j, c in enumerate(cumulative) if c > edge),
            next(j for j, c in enumerate(cumulative) if c >= 1 - edge))


NOT_CHECKED = ("Not checked: the fit (coefficients, rank, warnings, condition, stop and path in model.toml) and the "
               "choice among the candidates, whether package and runner match the lock, the interval of the RMSE difference, markers "
               "other than the one next to the plan, and how the recordings were made.")
SUMMARY = {"name", "chosen", "level", "half_widths", "planned", "judged", "covered_if_alike_95", "inside_that_range",
           "conditions", "units_in_rmse_comparison"}
FROZEN = {"chosen", "calibration_error", "rank", "calibration_units", "half_widths", "units", "lock"}
SCALING = {"ycenter", "yscale", "ucenter", "uscale", "yunits", "uunits"}
TERMS = {"one": {"kind"}, "mul": {"kind", "args"}, "y": {"kind", "channel", "lag"}, "u": {"kind", "channel", "lag"}}
EQUATION = {"terms", "coefficients", "selected", "rank", "condition", "stop", "path"}
# The package writes schema 2 if a design was weak. It adds two entries to each equation.
SCHEMAS = {1: EQUATION, 2: EQUATION | {"rank_range", "warnings"}}
HEADERS = {
    "forecasts": "unit,visit,condition,file,origin,target,output,forecast,measured,last_value",
    "visits": "unit,visit,condition,file,sha256,status,output,offset,targets,model_rmse,last_value_rmse,model_p99,last_value_p99",
    "units": "unit,status,covered,score,output,unit_of_output,model_rmse,last_value_rmse,model_p99,last_value_p99",
}


def rescore(plan_path):
    """Print the comparison. Return 0 if everything agrees, 1 if something differs and 2
    if rounding leaves the band or the coverage of a unit open."""
    plan_path = Path(plan_path)
    out = plan_path.with_name(plan_path.stem + "-results")
    lock_path = plan_path.with_name(plan_path.stem + ".lock.toml")
    plan, lock = load(plan_path), load(lock_path, ("plan", "files", "unusable_calibration_units"))
    frozen, model, stored = (load(out / f"{name}.toml", needed) for name, needed in (
        ("frozen", FROZEN), ("model", ("model", "scaling", "horizon")), ("summary", SUMMARY)))
    problems = []

    def expect(ok, what):
        if not ok:
            problems.append(what)

    def by_role(role):
        found = {}
        for r in sorted((r for r in plan["records"] if r["role"] == role), key=lambda r: r["visit"]):
            found.setdefault(r["unit"], []).append(r)
        return {u: found[u] for u in dict.fromkeys(r["unit"] for r in plan["records"] if r["role"] == role)}

    def place(name):
        """A plan written on Windows may separate folders with a backslash."""
        path = plan_path.parent / name
        return path if path.exists() else plan_path.parent / name.replace("\\", "/")

    # The plan and the recordings are those of the lock.
    expect(sha(plan_path) == lock["plan"], "the plan differs from the lock")
    expect(sha(lock_path) == frozen["lock"], "the lock differs from the run")
    digests, late, emptied = {}, 0, 0
    for r in plan["records"]:
        name, path = r["file"], place(r["file"])
        digests[name] = sha(path) if path.is_file() else None
        expect(digests[name] is not None, f"{name} is missing")
        locked, judged = lock["files"].get(name), r["role"] == "assessment"
        given_up = judged and path.is_file() and path.stat().st_size == 0
        expect(locked == digests[name] or given_up or (judged and locked == "not recorded yet"), f"{name} differs from the lock")
        late += judged and locked == "not recorded yet"
        emptied += given_up and locked not in ("not recorded yet", digests[name])
    data = {r["file"]: recording(place(r["file"]), plan) for r in plan["records"] if digests[r["file"]]}
    # The marker names the recordings as they were when the assessment was opened.
    marker_path = plan_path.with_name(plan_path.stem + ".opened")
    marker = load(marker_path, ("plan", "files", "fitted")) if marker_path.is_file() else {}
    expect(marker, f"{marker_path.name} is missing next to the plan")
    if marker:
        filled = lambda judged: {r["file"]: digests[r["file"]] for r in plan["records"] if (r["role"] == "assessment") == judged
                                 and digests[r["file"]] and place(r["file"]).stat().st_size}
        expect(marker["plan"] == lock["plan"] and marker["files"] == filled(True) and marker["fitted"] == filled(False),
               "the recordings are not those of the opening, or have other names")

    h, channels, scales = model["horizon"], plan["outputs"], plan["scales"]
    limit = min(plan["limit"] * (1 + MARGIN), sys.float_info.max)
    expect(h == plan["horizon"], "the model has another horizon")
    # The equation is the named candidate and reads only what had arrived.
    named = [c for c in plan["candidates"] if c["name"] == frozen["chosen"]]
    delay = {"y": plan["output_delay"], "u": plan["input_delay"]}
    expect(len(model["model"]["equations"]) == len(channels), "the saved equation has other outputs")
    schema = model["model"]["schema_version"]
    for c, e in zip(channels, model["model"]["equations"]):
        used = [signals(t, h) for t in e["terms"]]
        whole = set(e) == SCHEMAS.get(schema) and e["selected"] == list(range(1, len(used) + 1)) and len(e["coefficients"]) == len(used)
        expect(whole and any(sorted(used) == products(plan, x) for x in named),
               f"the saved equation for {c} is not the candidate {frozen['chosen']} of the plan")
        expect(all(back >= delay[kind] for t in used for kind, _, back in t),
               f"the saved equation for {c} uses values that had not arrived at the origin")
    inner, outer = ({k: v for k, v in x.items() if k not in ("equations", "warmup", "model", "horizon", "scaling")}
                    for x in (model["model"], model))
    units = {"yunits": plan["output_units"], "uunits": plan["input_units"]}
    expect(outer == {"format": "NonlinearIdentification.Direct", "schema_version": 2}
           and inner == {"format": "NonlinearIdentification", "schema_version": schema, "numeric_type": "Float64",
                         "transform": "identity", "Ts": plan["period_s"], "ynames": channels, "unames": plan["inputs"],
                         "availability": ["measured"] * len(plan["inputs"]), "contemporaneous": [],
                         **{k: [f"standardized({x})" for x in v] for k, v in units.items()}}
           and set(model["scaling"]) == SCALING and all(model["scaling"][k] == v for k, v in units.items()),
           "model.toml describes other channels, units or sampling than the plan")
    # All candidates forecast from the same origins. The first is the earliest one
    # for which every signal of every candidate exists.
    first = 1 + max((back for c in plan["candidates"] for back in (*c["outputs_back"], *c["inputs_back"])), default=0)
    expect(model["model"]["warmup"] - h + 1 == first, f"the first forecast starts at another sample than {first}")
    origins = range(first, plan["samples"] - h + 1)

    def evaluate(name):
        """Forecasts of every output from every origin, whether the runner has none there (None
        if rounding decides that), the range of the largest scaled error of the others, and
        the range of the largest error of each output."""
        y, u = data[name]
        at = forecasts(model, y, u)
        values = [at(o + h) for o in origins]
        failed = [not all(abs(v) - slack <= limit for v, slack in row)
                  or (None if any(abs(v) + slack > limit for v, slack in row) else False) for row in values]
        sides = []
        for j in range(len(channels)):
            errors = [(abs(row[j][0] - y[j][o + h - 1]), row[j][1]) for o, row in zip(origins, values)]
            high = math.inf if True in failed else max(e + slack for e, slack in errors)
            sides.append((max(0.0, *(e - slack for e, slack in errors)) if math.isfinite(high) else math.inf, high))
        low, high = largest([(low / x, high / x) for (low, high), x in zip(sides, scales)])
        rounded = lambda low, high: (low * (1 - 4 * UNIT), high * (1 + 4 * UNIT))
        return y, values, failed, rounded(low, high) if math.isfinite(high) else (math.inf, math.inf), [rounded(*x) for x in sides]

    def largest(ranges):
        return max(low for low, _ in ranges), max(high for _, high in ranges)

    # The band: the k-th smallest error among the planned calibration units.
    level, calibration, assessment = Fraction(plan["level"]), by_role("calibration"), by_role("assessment")
    rank = math.ceil((len(calibration) + 1) * level)
    lost = [u for u, records in calibration.items() if any(data.get(r["file"]) is None for r in records)]
    expect(lost == lock["unusable_calibration_units"], "the lock lists other unusable calibration units")
    errors = []
    for u, records in calibration.items():
        found = [evaluate(r["file"])[2:4] for r in records] if u not in lost else [((), (math.inf, math.inf))]
        low, high = largest([peak for _, peak in found])
        # The error is infinite if a forecast at the limit failed.
        errors.append((low, high, math.inf if any(None in failed for failed, _ in found) else high))
    low, high, top = (sorted(side)[rank - 1] for side in zip(*errors))
    # Then two radii are possible.
    open_band = top != high
    widths, error = frozen["half_widths"], frozen["calibration_error"]
    if not (math.isfinite(error) and low <= error <= top and any(within(error, e) for e in errors)):
        problems.append(f"the calibration files give the error {high}")
        error = high
    fitted = [data[r["file"]] for records in by_role("development").values() for r in records]
    readings = [[[v for d in fitted for v in d[side][j]] for j in range(len(fitted[0][side]))] for side in (0, 1)]
    for side, center, scale in ((0, "ycenter", "yscale"), (1, "ucenter", "uscale")):
        given = model["scaling"][center], model["scaling"][scale]
        expect(all(len(x) == len(readings[side]) for x in given) and all(map(standardized, readings[side], *given)),
               f"{center} or {scale} does not follow from the development files")
    needed = [error * x * (1 + MARGIN) + ROUNDING * tail(v) for x, v in zip(scales, readings[0])]
    if not (len(widths) == len(needed) and all(abs(a - b) <= 8 * UNIT * b for a, b in zip(widths, needed))):
        problems.append(f"the half widths are {needed}")
        widths = needed
    expect(stored["half_widths"] == frozen["half_widths"], "the summary has other half widths")
    expect((frozen["rank"], frozen["calibration_units"]) == (rank, len(calibration)), "the band has another rank")
    expect(frozen["chosen"] == stored["chosen"] and named, "the summary names another equation")
    expect((stored["name"], stored["level"], frozen["units"]) == (plan["name"], plan["level"], plan["output_units"]),
           "the results belong to another plan")
    expect(set(frozen) == FROZEN, "frozen.toml has other entries than the runner writes")

    def inside_band(failed, sides):
        """True, False, or None if rounding decides."""
        if any(low > w for (low, _), w in zip(sides, widths)):
            return False
        return None if None in failed or any(high > w for (_, high), w in zip(sides, widths)) else True

    points, visits, units = (table(out / f"{name}.csv", header) for name, header in HEADERS.items())
    grouped = {}
    for p in points:
        grouped.setdefault((p["unit"], p["file"], p["output"]), []).append(p)
    score_names = ("model_rmse", "last_value_rmse", "model_p99", "last_value_p99")
    expected_points, expected_visits, expected_units = set(), [], []
    covered, usable, coarse, undecided, inside, differences = 0, 0, 0, [], {}, {c: [] for c in channels}

    def scores(errors, slacks, last_errors):
        """The range of each score over the targets with a last value."""
        kept = [x for x in zip(errors, slacks, last_errors) if x[2] is not None]
        if not kept:
            return None
        e, s, last = zip(*kept)
        none = [0.0] * len(kept)
        return rmse_range(e, s), rmse_range(last, none), tail_range(e, s), tail_range(last, none)

    def compare(row, ranges, what):
        expect(all(row[n] == "" if ranges is None else row[n] != "" and within(float(row[n]), x)
                   for n, x in zip(score_names, ranges or [None] * 4)), f"{what}: other scores")

    empty = {(p["file"], p["origin"]) for p in points if p["forecast"] == "NaN"}
    unit_rows = {(u["unit"], u["output"]): u for u in units}
    visit_rows = {(v["unit"], v["file"], v["output"], v["offset"]): v for v in visits}
    for unit, records in assessment.items():
        bad = any(data.get(r["file"]) is None for r in records)
        rows = [unit_rows.get((unit, c)) for c in channels]
        expected_units += [(unit, c) for c in channels]
        if None in rows:
            continue
        status = rows[0]["status"]
        expect(all(u["status"] == status and u["unit_of_output"] == x for u, x in zip(rows, plan["output_units"])),
               f"{unit}: other status or unit of output")
        expect(status.startswith("unusable") == bad, f"{unit} is {'not ' if bad else ''}readable, status {status}")
        for r in records:
            inside.setdefault(r["condition"], [0, 0, 0])[2] += 1
        if bad:
            missing = next(r["file"] for r in records if data.get(r["file"]) is None)
            expect(status == f"unusable: {missing} is empty" and all((u["covered"], u["score"]) == ("false", "NaN") for u in rows),
                   f"{unit} is unusable and has another entry")
            keys = [(unit, r["file"], c, "all") for r in records for c in channels]
            expected_visits += keys
            for row in rows + [visit_rows[k] for k in keys if k in visit_rows]:
                compare(row, None, unit)
                expect(row.get("targets", "0") == "0", f"{unit} is unusable and has targets")
            continue
        usable += 1
        found = [(r, *evaluate(r["file"])) for r in records]
        verdicts = [inside_band(failed, sides) for *_, failed, _, sides in found]
        hit = False if False in verdicts else None if None in verdicts else True
        # At the limit the table says whether the runner had a forecast.
        gaps = [[(r["file"], str(o)) in empty if x is None else x for o, x in zip(origins, failed)] for r, _, _, failed, *_ in found]
        worst = (math.inf, math.inf) if any(map(any, gaps)) else largest([peak for *_, peak, _ in found])
        failed = any(map(any, gaps))
        if hit is None:
            hit = rows[0]["covered"] == "true"
            undecided.append(hit)
        covered += hit
        expect(all(u["covered"] == ("true" if hit else "false") for u in rows),
               f"{unit}: covered is {hit} here")
        expect(status == ("forecast failed" if failed else "scored"), f"{unit}: status {status}")
        expect(all(within(float(u["score"]), worst) for u in rows), f"{unit}: another score")
        joined = {c: ([], [], []) for c in channels}
        for (r, y, values, *_), missing, verdict in zip(found, gaps, verdicts):
            inside[r["condition"]][0] += verdict is True
            inside[r["condition"]][1] += verdict is not False
            for j, c in enumerate(channels):
                key = (unit, r["file"], c)
                expected_points.add(key)
                q = grouped.get(key, [])
                expect([p["origin"] for p in q] == [str(o) for o in origins], f"{r['file']} skips a forecast of {c}")
                e = [row[j][0] - y[j][o + h - 1] for o, row in zip(origins, values)]
                slack = [row[j][1] + 2 * UNIT * abs(x) for row, x in zip(values, e)]
                coarse += sum(s > 0.01 * widths[j] for s in slack)
                newest = [o - plan["output_delay"] for o in origins]
                last = [y[j][n - 1] if n > 0 else None for n in newest]
                hold = [None if a is None else a - y[j][o + h - 1] for a, o in zip(last, origins)]
                for p, o, row, a, gone in zip(q, origins, values, last, missing):
                    listed, given = float(p["last_value"]) if p["last_value"] else None, float(p["forecast"])
                    expect(math.isnan(given) if gone else within(given, around(*row[j])), f"{r['file']} origin {o}: another forecast")
                    expect(int(p["target"]) == o + h and y[j][o + h - 1] == float(p["measured"]) and a == listed,
                           f"{r['file']} origin {o}: another measurement")
                    expect((int(p["visit"]), p["condition"]) == (r["visit"], r["condition"]), f"{r['file']}: another visit")
                for total, part in zip(joined[c], (e, slack, hold)):
                    total.extend(part)
                for offset in ("all", *map(str, range(h))):
                    keep = [i for i, o in enumerate(origins) if offset in ("all", str(o % h)) and hold[i] is not None]
                    if not keep:
                        continue
                    expected_visits.append((*key, offset))
                    v = visit_rows.get((*key, offset))
                    if v is not None:
                        expect(int(v["targets"]) == len(keep), f"{r['file']} offset {offset}: other targets")
                        # A missing forecast empties the scores of its own offset, for every output.
                        compare(v, None if any(missing[i] for i in keep) else scores(*([x[i] for i in keep] for x in (e, slack, hold))),
                                f"{r['file']} offset {offset}")
        ranges = [None if any(map(any, gaps)) else scores(*joined[c]) for c in channels]
        for u, x in zip(rows, ranges):
            compare(u, x, unit)
        # A unit without a finite RMSE cannot be compared.
        if not failed and all(math.isfinite(high) for x in ranges for _, high in x[:2]):
            for c, x in zip(channels, ranges):
                differences[c].append(x[:2])

    # Nothing is missing from a table and nothing was added.
    expect([(u["unit"], u["output"]) for u in units] == expected_units, "units.csv does not list the planned units")
    expect(set(grouped) == expected_points, "forecasts.csv does not list the usable visits")
    expect([(v["unit"], v["file"], v["output"], v["offset"]) for v in visits] == expected_visits,
           "visits.csv does not list the planned visits")
    planned = {r["file"]: r for r in plan["records"]}
    for v in visits:
        r = planned.get(v["file"], {})
        expect((v["unit"], v["visit"], v["condition"]) == (r.get("unit"), str(r.get("visit")), r.get("condition"))
               and v["sha256"] == digests.get(v["file"]), f"visits.csv describes another {v['file']}")
        expect((v["unit"], v["output"]) in unit_rows and v["status"] == unit_rows[v["unit"], v["output"]]["status"],
               f"{v['file']}: another status")

    for key, n in (("planned", len(assessment)), ("judged", usable)):
        expect((stored[key]["covered"], stored[key]["units"]) == (covered, n), f"the summary has other {key} counts")
        expect(set(stored[key]) == {"covered", "units"} | ({"interval_95"} if n else set()), f"{key} has other entries than the runner writes")
        if n:
            expect(len(stored[key]["interval_95"]) == 2 and all(map(close, binomial_interval(covered, n), stored[key]["interval_95"])),
                   f"the summary has another interval for {key}")
    alike = list(covered_range(len(calibration), len(assessment), level))
    expect(alike == stored["covered_if_alike_95"] and stored["inside_that_range"] == (alike[0] <= covered <= alike[1]),
           "another expected range")
    expect(set(stored["conditions"]) == set(inside) and all(
        set(x) == {"inside_band", "visits"} and inside[c][0] <= x["inside_band"] <= inside[c][1] and x["visits"] == inside[c][2]
        for c, x in stored["conditions"].items() if c in inside),
        f"visits inside the band per condition are {({c: x[1:] for c, x in inside.items()})} here")
    expect(stored["units_in_rmse_comparison"] == len(differences[channels[0]]), "another number of units in the RMSE comparison")
    unknown = set(stored) - SUMMARY - {f"rmse_difference_{c}" for c in channels}
    expect(not unknown, f"the summary has entries that the runner does not write: {', '.join(sorted(unknown))}")
    for c, d in differences.items():
        listed = stored.get(f"rmse_difference_{c}")
        whole = isinstance(listed, list) and len(listed) == 3 and all(isinstance(x, float) for x in listed)
        expect(whole if len(d) >= 2 else listed is None, f"{c}: RMSE difference")
        if whole and len(d) >= 2:
            n, slack = len(d), 2 * (len(d) + 4) * UNIT * sum(a[1] + b[1] for a, b in d) / len(d)
            expect(not math.isfinite(slack) or within(listed[0], (sum(a[0] - b[1] for a, b in d) / n - slack,
                                                                  sum(a[1] - b[0] for a, b in d) / n + slack)),
                   f"{c}: another mean RMSE difference")
    lo, hi = binomial_interval(covered, len(assessment))
    print(f"{covered} of {len(assessment)} planned units covered [{100 * lo:.1f}, {100 * hi:.1f}], "
          f"{len(differences[channels[0]])} in the RMSE comparison, {len(points)} forecasts evaluated again")
    print(f"Lock {sha(lock_path)}\n  Compare it with the value that was committed or sent before the run.")
    print(f"{late} of {sum(map(len, assessment.values()))} assessment files were recorded after the lock, {emptied} were emptied after it.")
    if late or emptied:
        print("  The lock says nothing about their content. Compare them with the acquisition log.")
    unchecked = []
    if open_band:
        unchecked.append("the band")
        print("A calibration forecast lies so close to the limit that rounding decides whether it failed. With and "
              f"without it the calibration error is {top} and {high}.")
    if undecided:
        unchecked.append(f"the coverage of {len(undecided)} units")
        least = covered - sum(undecided)
        print(f"{len(undecided)} units lie so close to the edge of the band or to the limit that rounding decides. "
              f"Counted either way, {least} to {least + len(undecided)} of {len(assessment)} planned units are covered.")
    if coarse:
        print(f"In {coarse} of {len(points)} forecasts rounding could hide a change of more than 1% of the half width.")
    for p in problems[:20]:
        print("DIFFERENT:", p)
    print(f"{len(problems)} differences" if problems else "Everything checked agrees" +
          (f", but {' and '.join(unchecked)} could not be checked" if unchecked else ""))
    print(NOT_CHECKED)
    return 1 if problems else 2 if unchecked else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    # A name from the plan may not exist in the code page of a redirected output.
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.stderr.reconfigure(errors="backslashreplace")
    try:
        raise SystemExit(rescore(sys.argv[1]))
    except (LookupError, TypeError, ValueError) as e:
        raise SystemExit(f"DIFFERENT: a file is damaged or has other entries than the runner writes ({type(e).__name__}: {e})") from None
