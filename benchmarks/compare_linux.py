"""Gate a seven-model Julia refit against the archived Linux RMSEs.

Run verify.py first to independently rescore the actual prediction vectors.
This second check requires only the standard library and summary artifacts.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import tomllib

REFERENCE = Path(__file__).with_name("reference") / "linux"
ABS_TOL = 1e-10
REL_TOL = 1e-9
# Separate refits on the original Linux and Windows hosts differ most here.
REFIT_TOL = {("tanks", "fir12"): 1e-6,
             ("emps", "arx"): 1e-7, ("emps", "polynomial"): 1e-7,
             ("emps", "selected_prediction"): 1e-7,
             ("emps", "selected_simulation"): 1e-7}
COMMON = ("system", "amplitude", "model")
KEYS = {"scores": COMMON + ("trial", "output"), "summary": COMMON + ("test",)}
EXACT = {"scores": ("split", "unit", "dataset_sha256", "n_init", "scored", "terms",
                    "finite", "first_invalid", "status"),
         "summary": ("unit",)}
COUNTS = {"scores": 420, "summary": 63}


def read_table(path, kind, study=None):
    """Match by identifiers even if rows have been reordered in a different run."""
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src, strict=True)
        fields = reader.fieldnames or []
        required = set(KEYS[kind] + EXACT[kind] + ("rmse",))
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"{path}: missing or duplicate column")
        for r in reader:
            if None in r or None in r.values():
                raise ValueError(f"{path}:{reader.line_num}: malformed row")
            if study and (r["system"], r["amplitude"]) != study:
                raise ValueError(f"{path}: foreign study")
            yield r


def index(records, kind):
    table = {}
    for r in records:
        key = tuple(r[name] for name in KEYS[kind])
        if key in table or not all(key):
            raise ValueError(f"{kind}: duplicate or empty key {key}")
        table[key] = r
    return table


def compare(kind, expected, actual):
    """Keep the one failed trajectory visible and test finite RMSEs separately."""
    if actual.keys() != expected.keys():
        raise ValueError(f"{kind}: missing {sorted(expected.keys() - actual.keys())}, "
                         f"extra {sorted(actual.keys() - expected.keys())}")
    failed, changes = [], []
    finite = 0
    for key, ref in expected.items():
        row = actual[key]
        for field in EXACT[kind]:
            if row[field] != ref[field]:
                raise ValueError(f"{key}: {field} {row[field]!r}, expected {ref[field]!r}")
        model = key[0], key[2]
        baseline, value = float(ref["rmse"]), float(row["rmse"])
        if model == ("emps", "domain"):
            if not (baseline == value == math.inf):
                raise ValueError(f"{key}: expected positive infinite cubic EMPS RMSE")
            if kind == "scores" and (row["status"], row["first_invalid"], row["finite"]) != (
                    "diverged", "2207", "2186"):
                raise ValueError(f"{key}: wrong cubic EMPS failure signature")
            failed.append("/".join(key))
            continue
        if not all(math.isfinite(v) and v >= 0 for v in (baseline, value)):
            raise ValueError(f"{key}: unexpected negative or nonfinite RMSE")
        finite += 1
        delta = abs(value - baseline)
        if delta > ABS_TOL:
            bound = ABS_TOL + REFIT_TOL.get(model, REL_TOL) * baseline
            changes.append(dict(key="/".join(key), unit=row["unit"], reference=baseline,
                                actual=value, abs_delta=delta, limit=bound, passed=delta <= bound))
    return dict(total=len(actual), failed_models=failed, finite=finite,
                within_abs_tol=finite - len(changes), changes=changes,
                passed=all(d["passed"] for d in changes))


def check_run(run):
    meta = tomllib.loads((run / "run.toml").read_text(encoding="utf-8"))
    report = {"abs_tol": ABS_TOL, "default_refit_rtol": REL_TOL,
              "refit_exceptions": {"/".join(k): v for k, v in REFIT_TOL.items()},
              "julia": meta["julia"], "os": meta["os"], "git": meta["git"]}
    for kind in KEYS:
        file = f"{kind}.csv"
        reference = index(read_table(REFERENCE / file, kind), kind)
        if len(reference) != COUNTS[kind]:
            raise ValueError(f"Incomplete Linux {kind} table")
        studies = sorted(set(k[:2] for k in reference))
        if meta["compressed"] or sorted(meta["systems"]) != sorted({s for s, _ in studies}):
            raise ValueError("Expected the five-system, seven-model run")
        if any(run.glob("*/*/FAILED.txt")):
            raise ValueError("Study failure marker present")
        if {path.parts[-3:-1] for path in run.glob("*/*/" + file)} != set(studies):
            raise ValueError(f"Missing or unexpected study in {file}")
        rows = (row for study in studies
                for row in read_table(run.joinpath(*study, file), kind, study))
        report[kind] = compare(kind, reference, index(rows, kind))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--json", type=Path, help="Write a new machine-readable report")
    args = parser.parse_args()
    try:
        result = check_run(args.run)
        if args.json:
            with args.json.open("x", encoding="utf-8") as file:
                json.dump(result, file, indent=2, allow_nan=False)
                file.write("\n")
    except (OSError, KeyError, ValueError, csv.Error) as err:
        parser.error(str(err))
    for kind in KEYS:
        group = result[kind]
        print(f"{kind}: {group['total']} rows, {group['within_abs_tol']}/{group['finite']} "
              f"finite RMSEs within {ABS_TOL:g} absolute. Failed model: {group['failed_models']}")
        for d in group["changes"]:
            label = "within" if d["passed"] else "EXCEEDS"
            print(f"  {d['key']}: |delta| {d['abs_delta']:.8g} {d['unit']} "
                  f"{label} {d['limit']:.8g}")
    if not all(result[k]["passed"] for k in KEYS):
        raise SystemExit("Refit drift exceeds the recorded tolerance")
    print("Refit regression passed. The cubic EMPS simulation failed at sample 2207.")


if __name__ == "__main__":
    main()
