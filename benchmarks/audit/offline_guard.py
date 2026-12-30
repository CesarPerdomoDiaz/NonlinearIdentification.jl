"""Read-only, standard-library checks of five-system programs and score tables."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import stat
import sys
import tomllib

HERE = Path(__file__).absolute().parent
CONTROLS = ("mean", "arx", "fir12")
SELECTED = ("selected_prediction", "selected_simulation")
MODELS = (*CONTROLS, "polynomial", *SELECTED, "domain")
DRIVERS = ("models.jl", "run.jl", "loaders.jl", "readers.jl", "compressed.jl")
PROGRAMS = (*DRIVERS, "sources.jl", "sources.toml", "verify.py", "compare_linux.py",
            "runtests.jl", "requirements-verifier.txt", "source_forward.jl",
            "sysidentpy_check.py", "requirements-sysidentpy.txt")
PREFIX = {"linux": "linux/", "windows": "julia-", "controls": "", "kernel": "kernel-"}
RULES = {
    "silverbox": ("mV", 1000, 50, "ARX(2,2) and cubic feedback y[k-1]^3",
                  {"multisine":21638, "arrow_full":40425, "arrow_no_extrapolation":31950}),
    "tanks": ("V", 1, 50, "ARX(2,6) with quadratic level and level-input interaction", {"test":974}),
    "wiener_hammerstein": ("mV", 1000, 50, "FIR(32) with intercept", {"test":78750}),
    "emps": ("mm", 1000, 20, "ARX(2,2) and cubic products of the two lagged positions", {"test":24821}),
    "mirror": ("micrometre", 1000000, 100, "MIMO FIR(24) with intercept",
               {f"test_r{i}_p{j}":8092 for i in (1,2,3) for j in (1,2)}),
}
STUDIES = tuple((s, a) for s in RULES for a in
                (("100mV", "200mV", "300mV") if s == "mirror" else ("single",)))
RTOL = {("tanks", "fir12"):1e-6,
        **{("emps", m):1e-7 for m in ("arx", "polynomial", *SELECTED)}}
SCORES = ("system amplitude split model trial output unit n_init scored finite first_invalid status "
          "rmse mae bias p95 fit_percent terms fit_seconds fit_bytes simulation_seconds "
          "simulation_bytes dataset_sha256 config_sha256 prediction_sha256")
PY_SCORES = ("system amplitude model trial output n_init scored unit rmse first_invalid "
             "fit_seconds simulation_seconds coefficient_sha prediction_sha")
SUMMARY = "system amplitude model test unit rmse"
VALIDATION = "budget prediction_rmse simulation_rmse fit_seconds fit_bytes"
HEX = re.compile("[0-9a-f]{64}")
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plain(path, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & 1024),
            f"link or special file: {path.name}")
    return path


def root(path):
    require(path.is_absolute() and ".." not in path.parts
            and not path.anchor.startswith(("\\\\", "//")), "use an absolute local path")
    return plain(path, True)


def read(path):
    return plain(path).read_bytes()


def toml(data):
    return tomllib.loads(data.decode("utf-8"))


def preflight(source):
    """Finite allowlist. No source imports, cache paths or recursive discovery."""
    src = plain(root(source)/"src", True)
    bench = plain(source/"benchmarks", True)
    plain(bench/"reference", True)
    plain(bench/"reference"/"linux", True)
    pins = {}
    for line in read(HERE/"protocol.sha256").decode("ascii").splitlines():
        digest, name = line.split("  ")
        require(HEX.fullmatch(digest) and name not in pins, "malformed protocol pins")
        pins[name] = digest
    expected = {"reference/"+p+f for p in PREFIX.values() for f in ("scores.csv","summary.csv")}
    expected.update("reference/"+(p+"run.toml" if p else "protocol.json") for p in PREFIX.values())
    require(set(pins) == expected.union(PROGRAMS), "incomplete or unexpected pin inventory")
    files = {}
    for name in sorted(pins):
        data = read(bench/name)
        require(sha(data) == pins[name], f"program or reference drift: {name}")
        files[name] = data
    protocol = json.loads(files["reference/protocol.json"])
    require(protocol["source_manifest_sha256"] == pins["sources.toml"]
            and protocol["systems"] == list(RULES), "control protocol mismatch")
    kernel = toml(files["reference/kernel-run.toml"])
    require(kernel["reference_run_sha256"] == pins["reference/julia-run.toml"],
            "wrong kernel baseline")
    code = {}
    includes = set()
    for path in src.iterdir():
        if path.name.endswith(".jl"):
            buf = read(path)
            code[path.name] = sha(buf)
            includes.update(re.findall(r'(?m)^\s*include\("([^"]+)"\)', buf.decode("utf-8")))
    require("NonlinearIdentification.jl" in code and includes.issubset(code),
            "missing or nonlocal Julia source include")
    index = {"Project.toml":sha(read(source/"Project.toml")), "src":code, "benchmarks":pins,
             "checker":sha(read(Path(__file__)))}
    pin = sha(json.dumps(index, sort_keys=True, separators=(",",":")).encode())
    ledgers = {}
    for program, prefix in PREFIX.items():
        tables = {}, {}
        add(tables, *(files["reference/"+prefix+n+".csv"] for n in ("scores","summary")),
            program=program)
        validate(tables, program)
        ledgers[program] = tables
    return pin, code, pins, ledgers


def rows(data, schema):
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    require(sorted(header) == sorted(schema.split()), "missing, duplicate or extra column")
    for row in reader:
        require(len(row) == len(header), f"ragged CSV row {reader.line_num}")
        yield dict(zip(header, row))


def number(token, *, signed=False, failure=False):
    if failure and token == "Inf":
        return math.inf
    require(DECIMAL.fullmatch(token), "malformed decimal")
    value = float(token)
    require(math.isfinite(value) and (signed or value >= 0)
            and (value != 0 or not re.search("[1-9]", token.lower().split("e")[0])),
            "nonfinite, out-of-range or underflowed decimal")
    return value


def add(tables, scores, summaries, *, program="current", study=None):
    schema = PY_SCORES if program == "controls" else SCORES
    for dst, data, fields, tail in ((tables[0], scores, schema, ("trial","output")),
                                    (tables[1], summaries, SUMMARY, ("test",))):
        for r in rows(data, fields):
            name = r["model"]
            if program == "kernel":
                require(name == "compressed_kernel", "unknown kernel label")
                name = "selected_simulation"
            key = (r["system"], r["amplitude"], name, *(r[t] for t in tail))
            require(key not in dst and (study is None or key[:2] == study),
                    f"duplicate or misplaced {key}")
            dst[key] = r


def consistent(index, key, digest):
    require(HEX.fullmatch(digest) and index.setdefault(key, digest) == digest,
            f"inconsistent digest for {key}")


def validate(tables, program="current"):
    """Derive identifiers from the study design, independently of reference row order."""
    components, summaries = tables
    controls = program == "controls"
    models = CONTROLS if controls else ("selected_simulation",) if program == "kernel" else MODELS
    keys = {(s,a,m,t,str(j)) for s,a in STUDIES for m in models for t in RULES[s][4]
            for j in ((1,2,3) if s == "mirror" else (1,))}
    require(keys == components.keys(), f"{program}: missing or extra component")
    groups, vectors, configs, datasets, coefficients = {}, {}, {}, {}, {}
    for key, r in components.items():
        s, a, m, trial, channel = key
        unit, _, warm, _, lengths = RULES[s]
        failed = (s,m) == ("emps","domain")
        require((r["unit"], r["n_init"], r["scored"], r["first_invalid"]) ==
                (unit, str(warm), str(lengths[trial]), "2207" if failed else ""),
                f"wrong mask or units: {key}")
        rmse = number(r["rmse"], failure=failed)
        number(r["fit_seconds"])
        number(r["simulation_seconds"])
        if controls:
            consistent(coefficients, key[:3], r["coefficient_sha"])
            consistent(vectors, key[:4], r["prediction_sha"])
        else:
            require(r["split"] == "test" and re.fullmatch("[1-9][0-9]*", r["terms"]),
                    f"wrong split or terms: {key}")
            consistent(configs, (s,a), r["config_sha256"])
            consistent(datasets, s, r["dataset_sha256"])
            consistent(vectors, key[:4], r["prediction_sha256"])
            if failed:
                require((r["status"],r["finite"],r["rmse"],r["mae"],r["bias"],r["p95"],
                         r["fit_percent"]) == ("diverged","2186","Inf","Inf","NaN","Inf",""),
                        "wrong EMPS failure signature")
            else:
                require(r["status"] == "ok" and r["finite"] == r["scored"], f"failure: {key}")
                number(r["mae"])
                number(r["p95"])
                number(r["bias"], signed=True)
                number(r["fit_percent"], signed=True)
        groups.setdefault((s,a,m,"all" if s=="mirror" else trial), []).append(rmse)
    require(groups.keys() == summaries.keys(), f"{program}: missing or extra summary")
    for key, values in groups.items():
        row = summaries[key]
        mean = math.fsum(values)/len(values)
        got = number(row["rmse"], failure=math.isinf(mean))
        require(row["unit"] == RULES[key[0]][0] and len(values) == (18 if key[0]=="mirror" else 1)
                and (got == mean or (math.isfinite(mean) and abs(got-mean) <= 1e-10+1e-9*mean)),
                f"wrong pooling or unit: {key}")
    if models == MODELS:
        for s,a in STUDIES:
            if s != "emps":  # same budget and deterministic refit, within this run only
                for t in RULES[s][4]:
                    require(vectors[s,a,SELECTED[0],t] == vectors[s,a,SELECTED[1],t],
                            f"same-budget prediction digests disagree: {s}/{a}/{t}")


def compare(reference, candidate, program):
    """Linux alone gates refits. Other programs have descriptive deltas only."""
    result = {}
    for level, baseline, actual in zip(("components","summaries"), reference, candidate):
        fields = ["unit"]
        if level == "components":
            fields += ["n_init","scored","first_invalid"]
            if program != "controls":
                fields += ["split","dataset_sha256","terms","finite","status"]
        differences = []
        failures = []
        for key in sorted(baseline):
            left, right = baseline[key], actual[key]
            for field in fields:
                require(left[field] == right[field], f"{program}: {field} differs at {key}")
            x, y = float(right["rmse"]), float(left["rmse"])
            if not math.isfinite(y):
                require(x == y == math.inf, f"changed failure: {key}")
                failures.append("/".join(key))
                continue
            delta = abs(x-y)
            if delta > 1e-10:
                entry = dict(key="/".join(key), unit=left["unit"], delta=x-y)
                if program == "linux":
                    limit = 1e-10 + RTOL.get((key[0],key[2]),1e-9)*abs(y)
                    entry.update(limit=limit, passed=delta <= limit)
                differences.append(entry)
        n = len(baseline)-len(failures)
        result[level] = dict(finite=n, within_absolute=n-len(differences),
                             failures=failures, differences=differences)
    return result


def check_study(folder, study, pins, tables):
    s, amp = study
    unit, factor, n, domain, _ = RULES[s]
    data = read(folder/"frozen.toml")
    cfg = toml(data)
    fold = "fit realizations 1:3, validate 4:6" if s=="mirror" else "chronological 80/20"
    expected = dict(system=s, amplitude=amp, models=list(MODELS), domain=domain, n_init=n,
                    unit=unit, factor=factor, limit=1e12, fold=fold, randomness="none",
                    weighting="pooled rows after independent warm-up", files={p:pins[p] for p in DRIVERS})
    require(all(cfg[k] == v for k,v in expected.items()) and type(cfg["n_init"]) is int
            and type(cfg["factor"]) in (int,float), f"changed configuration: {study}")
    sweep = list(rows(read(folder/"validation.csv"), VALIDATION))
    require([r["budget"] for r in sweep] == ["4","8"], f"validation grid: {study}")
    budgets = {}
    for mode in ("prediction","simulation"):
        lo, hi = [number(r[mode+"_rmse"], failure=True) for r in sweep]
        require(cfg[mode+"_sweep_failed"] is (min(lo,hi) == math.inf), "incorrect sweep flag")
        budgets["selected_"+mode] = 4 if lo <= hi else 8
    require(cfg["budgets"] == budgets and all(type(b) is int for b in cfg["budgets"].values()),
            f"selection disagrees with training validation: {study}")
    add(tables, read(folder/"scores.csv"), read(folder/"summary.csv"), study=study)
    digest = sha(data)
    for key, row in tables[0].items():
        if key[:2] == study:
            require(row["config_sha256"] == digest and row["dataset_sha256"] == cfg["source_sha256"]
                    and (key[2] not in budgets or row["terms"] == str(budgets[key[2]])),
                    f"score not bound to configuration or selection: {key}")
    return [mode for mode in ("prediction","simulation") if cfg[mode+"_sweep_failed"]]


def study_dirs(path, expected):
    found = set()
    for p in path.iterdir():
        require(p.name.lower() != "failed.txt", "study failure marker")
        if p.name in expected:
            plain(p, True)
            found.add(p.name)
        else:
            plain(p)  # Reject unexpected directories and links without traversing them.
    require(found == expected, "missing or unexpected study directory")


def candidate(run, code, pins, revision):
    study_dirs(root(run), set(RULES))
    env = toml(read(run/"run.toml"))
    require((revision == "unavailable" or re.fullmatch("[a-f0-9]{40}",revision))
            and env["git"] == revision and env["code"] == code, "source or revision mismatch")
    require(env["compressed"] is False and sorted(env["systems"]) == sorted(RULES)
            and all(type(env[k]) is int and env[k] == 1 for k in ("threads","blas_threads")),
            "expected complete single-thread standard run")
    host = {k:env[k] for k in ("julia","os","arch","blas","utc")}
    require(all(isinstance(x,str) and x.strip() for x in host.values()), "missing runtime metadata")
    for s in RULES:
        study_dirs(run/s, {a for sysname,a in STUDIES if sysname == s})
    tables, failed_sweeps = ({},{}), []
    for s,a in STUDIES:
        folder = run/s/a
        study_dirs(folder, set())
        failed_sweeps.extend(f"{s}/{a}/{mode}" for mode in check_study(folder,(s,a),pins,tables))
    validate(tables)
    return tables, host, failed_sweeps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("preflight","compare"):
        part = sub.add_parser(action, allow_abbrev=False)
        part.add_argument("source", type=Path)
        if action == "compare":
            part.add_argument("run", type=Path)
            part.add_argument("--pin", required=True)
            part.add_argument("--revision", required=True)
    args = parser.parse_args(argv)
    pin, code, pins, ledgers = preflight(args.source)
    report = dict(pin=pin, src_files=len(code), scope="programs and score metadata only")
    if args.action == "preflight":
        actual = ledgers["windows"]
        report["subject"] = "archived Windows"
    else:
        require(pin == args.pin, "reviewed preflight identity changed")
        actual, host, flags = candidate(args.run, code, pins, args.revision)
        report.update(subject="candidate", host=host, revision=args.revision, failed_sweeps=flags)
    comparisons = {name:compare(table, actual, name) for name,table in ledgers.items()
                   if table is not actual}
    ok = all(item["passed"] for group in comparisons["linux"].values() for item in group["differences"])
    report.update(comparisons=comparisons, linux_within_refit=ok)
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError, KeyError, csv.Error, OverflowError) as exc:
        sys.exit(f"STOP: {exc}")
