"""Small independent reader for the two model_handoff.jl exports (Python 3.11+)."""
import math
import sys
import tomllib
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


@dataclass(frozen=True)
class Reading:
    value: float
    unit: str
    acquired_ns: int
    ready_ns: int


@dataclass(frozen=True)
class Sample:
    run: str
    time_ns: int
    readings: dict[str, Reading]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(table, keys):
    require(type(table) is dict and table.keys() == set(keys.split()),
            f"expected exactly these fields: {keys}")


def number(x):
    require(type(x) in (float, int, Decimal), "expected a real number")
    v = float(x)
    require(math.isfinite(v) and (v != 0 or x == 0), "nonfinite or underflowed number")
    return v


def factors(term, channels, first_lag, warmup):
    """Normalize a monomial to (channel name, target-relative lag) pairs."""
    require(type(term) is dict, "expected a term")
    if term.get("kind") == "one":
        fields(term, "kind")
        return ()
    if term.get("kind") == "mul":
        fields(term, "kind args")
        args = term["args"]
        require(type(args) is list and 2 <= len(args) <= 1024, "invalid product")
    else:
        args = [term]
    result = []
    for arg in args:
        fields(arg, "kind channel lag")
        kind, ch, lag = arg["kind"], arg["channel"], arg["lag"]
        require(kind in ("y", "u"), "only output and input factors are supported")
        require(type(ch) is int and 1 <= ch <= len(channels[kind]), "invalid channel")
        require(type(lag) is int and first_lag <= lag <= warmup, "unsafe lag")
        result.append((channels[kind][ch-1], lag))
    return tuple(result)


def equation(eq, channels, first_lag, warmup):
    fields(eq, "terms coefficients rank selected condition stop path")
    terms, weights, selected = eq["terms"], eq["coefficients"], eq["selected"]
    require(all(type(v) is list for v in (terms, weights, selected)), "expected arrays")
    n = len(terms)
    require(n > 0 and n == len(weights) == len(selected), "equation length mismatch")
    require(all(type(i) is int and i == j for j, i in enumerate(selected, 1))
            and eq["path"] == [], "selection traces are unsupported")
    rank, cond = eq["rank"], eq["condition"]
    require(type(rank) is int, "invalid rank")
    if eq["stop"] == "specified":
        require(rank == -1 and type(cond) is Decimal and cond.is_nan(), "invalid manual fit")
    else:
        require(eq["stop"] == "fixed" and rank == n and number(cond) >= 0,
                "expected full-rank least squares or specified coefficients")
    products = [factors(t, channels, first_lag, warmup) for t in terms]
    require(len({tuple(sorted(p)) for p in products}) == n, "duplicate term")
    return list(zip(map(number, weights), products))


def read_model(path, inputs, outputs, period_ns, history, horizon):
    with open(path, "rb") as stream:
        raw = stream.read(64 * 1024**2 + 1)
    require(len(raw) <= 64 * 1024**2, "model exceeds 64 MiB")
    model = tomllib.loads(raw.decode("utf-8"), parse_float=Decimal)
    scaling = {}
    if horizon is not None:
        fields(model, "format schema_version horizon model scaling")
        require(model["format"] == "NonlinearIdentification.Direct"
                and type(model["schema_version"]) is int and model["schema_version"] == 2,
                "expected scaled direct schema 2")
        require(type(horizon) is int and horizon > 0 and type(model["horizon"]) is int
                and horizon == model["horizon"], "wrong horizon")
        scale, model = model["scaling"], model["model"]
        fields(scale, "yunits uunits ycenter ucenter yscale uscale")

    fields(model, "format schema_version numeric_type transform Ts warmup ynames unames "
                  "yunits uunits availability contemporaneous equations")
    require(model["format"] == "NonlinearIdentification"
            and type(model["schema_version"]) is int and model["schema_version"] == 1
            and model["numeric_type"] == "Float64" and model["transform"] == "identity",
            "expected Float64 identity schema 1")
    period = number(model["Ts"])
    require(type(period_ns) is int and 0 < period_ns < 2**53
            and period == period_ns / 1_000_000_000
            and round(period * 1_000_000_000) == period_ns, "wrong sample clock")
    require(type(history) is int and history > 0, "expected positive history length")
    warmup = history + (horizon or 1) - 1
    require(type(model["warmup"]) is int and model["warmup"] == warmup, "wrong history")
    require(model["availability"] == ["measured"] * len(inputs)
            and model["contemporaneous"] == [], "expected measured, strictly lagged inputs")
    require(outputs and inputs.keys().isdisjoint(outputs), "ambiguous channels")
    channels = {}
    for kind, layout in (("u", inputs), ("y", outputs)):
        names, units = list(layout), list(layout.values())
        require(model[kind+"names"] == names and all(type(n) is str and n.strip() for n in names),
                "wrong channel names or order")
        require(all(type(u) is str and not u.startswith("standardized(") for u in units),
                "expected physical units")
        channels[kind] = names
        if horizon is not None:
            centers, scales = scale[kind+"center"], scale[kind+"scale"]
            require(scale[kind+"units"] == units, "wrong physical units")
            require(type(centers) is list and type(scales) is list
                    and len(names) == len(centers) == len(scales), "wrong scaling dimensions")
            for name, center, width in zip(names, centers, scales):
                width = number(width)
                require(width > 0, "nonpositive scale")
                scaling[name] = (number(center), width)
            units = [f"standardized({u})" for u in units]
        require(model[kind+"units"] == units, "wrong equation units")
    eqs = model["equations"]
    require(type(eqs) is list and len(eqs) == len(outputs), "wrong output count")
    return [equation(eq, channels, horizon or 1, warmup) for eq in eqs], scaling


def consume(path, samples, *, inputs, outputs, run, now_ns, period_ns, history,
            horizon=None, max_age_ns=0):
    """One fresh run per call. Return (one-based target, target ns, physical outputs)."""
    equations, scaling = read_model(path, inputs, outputs, period_ns, history, horizon)
    require(type(now_ns) is int and type(max_age_ns) is int and max_age_ns >= 0,
            "use integer nanoseconds and a nonnegative input age limit")
    require(type(run) is str and run.strip(), "missing run ID")
    n = len(samples)
    required = history + 1 if horizon is None else history
    require(n >= required, "insufficient samples")
    start = now_ns - (n-1)*period_ns
    rows = []
    for i, frame in enumerate(samples):
        t = start + i*period_ns
        require(isinstance(frame, Sample) and type(frame.readings) is dict, "missing sample")
        require(frame.run == run, "run changed, start a new history")
        require(type(frame.time_ns) is int and frame.time_ns == t, "stale or irregular clock")
        layout = inputs | outputs if horizon is not None or i < history else inputs
        require(frame.readings.keys() == layout.keys(), "missing or unexpected reading")
        row = {}
        for name, unit in layout.items():
            r = frame.readings[name]
            require(isinstance(r, Reading), f"missing reading for {name}")
            require(r.unit == unit, f"wrong units for {name}")
            age = max_age_ns if name in inputs else 0
            require(type(r.acquired_ns) is int and type(r.ready_ns) is int
                    and max(start, t-age) <= r.acquired_ns <= r.ready_ns <= t,
                    f"stale or unavailable {name} at sample {i+1}")
            row[name] = number(r.value)
        rows.append(row)

    def signal(name, index):
        x = rows[index][name]
        if not scaling:
            return x
        center, width = scaling[name]
        delta = x - center
        return delta / width if math.isfinite(delta) else x / width - center / width

    # Stored lags already include the direct horizon shift. Commit coupled
    # outputs together. A direct prediction never feeds back into the history.
    targets = range(history, n) if horizon is None else [n - 1 + horizon]
    results = []
    for k in targets:
        values = {}
        for name, terms in zip(outputs, equations):
            total = 0.0
            for coefficient, product in terms:
                value = 1.0
                for channel, lag in product:
                    value *= signal(channel, k-lag)
                total += coefficient * value
            if scaling:
                center, width = scaling[name]
                total = total * width + center
            values[name] = number(total)
        if horizon is None:
            rows[k].update(values)
        results.append((k+1, start + k*period_ns, values))
    return results


def stand(directory):
    """Independent application layout and readings for model_handoff.jl."""
    inputs = {"drive": "V", "feed": "L/min"}
    outputs = {"pressure": "kPa", "flow": "L/min"}
    expected = [(8, 2), (6, 3), (6, 2.5), (7, 4.25), (9, 5.625),
                (11.5, 4.0625), (14.5, 5.90625), (7.75, 3.515625)]
    dt = 250_000_000
    layout = dict(inputs=inputs, outputs=outputs, run="stand-0", period_ns=dt)

    def frames(count, measured):
        rows = []
        for i in range(count):
            t = i * dt
            data = {"drive": Reading(1+i%5, "V", t, t),
                    "feed": Reading(4+(3*i)%7, "L/min", t, t)}
            if i < measured:
                for (name, unit), x in zip(outputs.items(), expected[i]):
                    data[name] = Reading(x, unit, t, t)
            rows.append(Sample("stand-0", t, data))
        return rows

    run = consume(directory / "recursive.toml", frames(8, 2), history=2, now_ns=7*dt, **layout)
    require([tuple(y.values()) for _, _, y in run] == expected[2:], "wrong simulation")
    point, = consume(directory / "direct.toml", frames(6, 6), history=1, horizon=2,
                     now_ns=5*dt, **layout)
    k, t, values = point
    require((k, t) == (8, 7*dt) and all(abs(x-y) < 1e-10
            for x, y in zip(values.values(), expected[-1])), "wrong direct forecast")
    print("Conditional simulation matches rows 3 through 8.")
    for name, value in values.items():
        print(f"Row 6 to {k}, {name} = {value:.10g} {outputs[name]}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python portable_model.py EXPORT_DIRECTORY")
    try:
        stand(Path(sys.argv[1]))
    except (ValueError, OSError, ArithmeticError, RecursionError) as error:
        sys.exit(f"Rejected handoff: {error}")
