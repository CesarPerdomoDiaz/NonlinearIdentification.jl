"""Array-based independent scoring for the fixed Oxford comparison."""
import csv
from math import inf, isclose

import numpy as np


def blocks(record, paths, failures):
    k = np.arange(10, len(record.time))  # zero-based target index
    for (h, method), prediction in paths.items():
        origin = k - (h or 1)
        pulse = record.pulse[k]
        phase = np.where(~pulse, "drive", np.where(record.pulse[origin], "sustained", "transition"))
        stop = None if h else failures[method]
        stopped = k+1 > (stop or len(record.time))
        finite = np.isfinite(prediction)
        outside = finite & ((prediction <= 0) | (prediction >= 6))
        values = np.column_stack((prediction-record.voltage[k], ~finite & ~stopped,
                                  outside & ~stopped, stopped, (k+1)/5-record.time[k],
                                  record.time[k]-record.time[origin]))
        for name in ("drive", "transition", "sustained", "pulse", "all"):
            mask = {"pulse": pulse, "all": k >= 0}.get(name, phase == name)
            yield (h, method, name, -1), values[mask]
            for offset in range(h):
                yield (h, method, name, offset), values[mask & ((origin-5) % h == offset)]


def stats(h, data):
    error, nonfinite, outside, stopped, age, lead = data.T
    valid = error[nonfinite+outside+stopped == 0]
    n, m = len(error), len(valid)
    absolute = np.abs(valid)
    penalty = inf if n else None
    good = n == m and n > 0
    return dict(n=n, valid=m, failed=n-m, nonfinite=int(nonfinite.sum()),
                outside=int(outside.sum()), stopped=int(stopped.sum()),
                rmse=np.linalg.norm(valid)/np.sqrt(n) if good else penalty,
                bias=valid.mean() if good else None,
                p99=np.quantile(absolute, .99, method="linear") if good else penalty,
                maxabs=absolute.max() if good else penalty,
                valid_min=valid.min() if m else None, valid_max=valid.max() if m else None,
                valid_minabs=absolute.min() if m else None, valid_maxabs=absolute.max() if m else None,
                age_min=age.min() if n else None, age_max=age.max() if n else None,
                lead_min=lead.min() if n and h else None, lead_max=lead.max() if n and h else None)


def evaluate(records):
    if set(records) != {(c, j) for c in (3, 4, 5) for j in range(1, 6)}:
        raise ValueError("roster")
    bins = {}
    for (cell, run), (record, paths, failures) in records.items():
        if record.label != f"ID{cell}_{run}" or record.training:
            raise ValueError("identity")
        names = {"hold", "profile", "affine", "quadratic"}
        expected = {(h, m) for h in (1, 5) for m in names | {"secant"}} | {(0, m) for m in names}
        if set(paths) != expected or set(failures) != names:
            raise ValueError("methods")
        for (h, name), y in paths.items():
            if y.shape != (len(record.time)-10,):
                raise ValueError("target count")
            if not h:
                stop = failures[name]
                if stop is not None and (name == "hold" or not 7 <= stop <= len(record.time)):
                    raise ValueError("illegal stop")
                valid = np.arange(11, len(record.time)+1) < (stop or len(record.time)+1)
                if not np.array_equal(valid, (y > 0) & (y < 6)):
                    raise ValueError("replay mask")
                if stop and not np.isnan(y[max(0, stop-10):]).all():
                    raise ValueError("replay resumed")
        for key, data in blocks(record, paths, failures):
            for pair in ((cell, run), (cell, 0), (0, 0)):
                bins.setdefault(pair+key, []).append(data)
    if len(bins) != 4180:
        raise ValueError("incomplete panel")
    return {key: stats(key[2], np.concatenate(parts)) for key, parts in bins.items()}


def gate(table):
    for (cell, run, h, method, phase, offset), a in table.items():
        if h and a["failed"]:
            return False
    for c in (3, 4, 5):
        q = table[c, 0, 5, "quadratic", "pulse", -1]
        for name in ("hold", "secant", "profile", "affine"):
            b = table[c, 0, 5, name, "pulse", -1]
            if not (q["n"] == b["n"] > 0 and q["rmse"] < b["rmse"] and q["p99"] <= b["p99"]):
                return False
    return True


def verify_flags(row, key, table, decisions, misses):
    cell, run, h, method, phase, offset = key
    expected = {"panel_pass": int(all(decisions.values())), "panel_missed": sum(misses.values())}
    if run:
        if row["id"] != f"ID{cell}_{run}":
            raise ValueError("wrong label")
    elif cell:
        expected.update(cell_missed=misses[cell], cell_pass=int(decisions[cell]))
        if h == 5 and phase == "pulse" and offset == -1 and method != "quadratic":
            q = table[cell, 0, 5, "quadratic", "pulse", -1]
            b = table[key]
            complete = q["n"] == b["n"] > 0 and not (q["failed"] or b["failed"])
            win = complete and q["rmse"] < b["rmse"]
            tail = complete and q["p99"] <= b["p99"]
            expected.update(comparison_complete=int(complete), rmse_win=int(win),
                            tail_ok=int(tail), win=int(win and tail))
    if any(int(row[k]) != value for k, value in expected.items()):
        raise ValueError((key, "decision"))


def compare(path, table):
    pending = table.copy()
    misses, decisions = {}, {}
    for c in (3, 4, 5):
        misses[c] = sum(v["failed"] for (cell, run, h, _, phase, offset), v in table.items()
                        if cell == c and not run and h and phase == "all" and offset == -1)
        q = table[c, 0, 5, "quadratic", "pulse", -1]
        decisions[c] = not misses[c] and all(
            q["rmse"] < b["rmse"] and q["p99"] <= b["p99"]
            for name in ("hold", "secant", "profile", "affine")
            for b in [table[c, 0, 5, name, "pulse", -1]])
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            cell, run, h = (int(row[k]) for k in ("cell", "run", "h"))
            key = cell, run, h, row["method"], row["phase"], int(row["offset"])
            verify_flags(row, key, table, decisions, misses)
            for name, value in pending.pop(key).items():
                actual = row[name]
                if value is None:
                    ok = actual == ""
                elif isinstance(value, int):
                    ok = int(actual) == value
                else:
                    ok = isclose(float(actual), value, abs_tol=1e-8 if h else 1e-6, rel_tol=0)
                if not ok:
                    raise ValueError((key, name))
    if pending:
        raise ValueError("missing score rows")
