"""Two blind servo returns. The coordinator supplies each upstream digest separately."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import stat
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # isolated Python (-I), local implementation only
import servo_verify as s

SHA, require, wire = s.SHA, s.require, s.wire
WRITER = "implementation.tsv"
MANIFEST = "manifest.tsv"
REASONS = {0: "evaluation_limit", 1: "gtol", 2: "ftol", 3: "xtol", 4: "ftol_xtol"}


def snapshot():
    """Only these two source files are executed by the batch writer."""
    names = ("blind_writer.py", "servo_verify.py")
    code = wire([("file", "sha256"), *((n, SHA((HERE/n).read_bytes())) for n in names)])
    require(sys.float_info.mant_dig == 53 and sys.float_info.max_exp == 1024,
            "binary64 required")
    env = s.json_bytes({"runtime": sys.implementation.name, "version": sys.version,
                        "platform": sys.platform, "word_bits": sys.maxsize.bit_length()+1,
                        "byteorder": sys.byteorder, "numpy": s.np.__version__,
                        "scipy": s.scipy.__version__, "thread_settings": s.THREAD_ENV})
    return {"source.tsv": code, "environment.json": env,
            WRITER: wire([("servo-writer-v1", SHA(code), SHA(env))])}


def implementation(pin):
    return s.verify(snapshot()[WRITER], pin)


def local(path):
    path = Path(path)
    require(path.is_absolute() and ".." not in path.parts
            and not path.anchor.startswith(("\\\\", "//")), "expected absolute local path")
    return path


def regular(path, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(info.st_mode) and not (getattr(info, "st_file_attributes", 0)
                                        & stat.FILE_ATTRIBUTE_REPARSE_POINT),
            "links or special files in packet")
    return path


def create(path):
    path = local(path)
    # Windows 3.13 treats an explicit 0700 specially. Inherit the private
    # workspace ACL there so the same restricted caller can open its outputs.
    path.mkdir(mode=0o777 if sys.platform == "win32" else 0o700, exist_ok=False)
    return path


def output_root(out, *inputs):
    root = local(out)
    require(not any(root.is_relative_to(local(folder)) for folder in inputs),
            "output would modify a frozen input")
    return create(root)


def save(path, data):
    with path.open("xb") as stream:
        require(stream.write(data) == len(data), "short write")
    digest = SHA(data)
    s.verify(path.read_bytes(), digest)
    return digest


def freeze(out):
    files = snapshot()
    root = create(out)
    return {name: save(root/name, data) for name, data in files.items()}


def manifest(tag, parent, files):
    require(s.DIGEST.fullmatch(parent) and MANIFEST not in files, "manifest inputs")
    return wire([("servo-pack-v1", tag, parent),
                 *((name, SHA(files[name])) for name in sorted(files))])


def identifiers(names, suffix):
    result = tuple(name[:-len(suffix)] for name in names if name.endswith(suffix))
    require(result and all(s.IDENTIFIER.fullmatch(x) for x in result), "packet identifier")
    return result


def receive(folder, pin, tag, parent=None, units=()):
    """Check all names against the stage before opening any payload files."""
    root = regular(local(folder), directory=True)
    entries = {item.name: regular(item) for item in root.iterdir()}
    require(MANIFEST in entries and len(entries) == len({n.lower() for n in entries}),
            "missing manifest or ambiguous filenames")
    buf = entries.pop(MANIFEST).read_bytes()
    data = s.rows(buf, pin)
    header = data[0]
    require(len(header) == 3 and header[:2] == ("servo-pack-v1", tag)
            and s.DIGEST.fullmatch(header[2]) and (tag == "train" or header[2] == parent),
            "manifest tag or parent")
    require(len(data) == len(entries)+1 and entries, "packet inventory")
    hashes = {}
    for row, name in zip(data[1:], sorted(entries)):
        require(len(row) == 2 and row[0] == name and s.DIGEST.fullmatch(row[1]),
                "manifest order, filename or hash")
        hashes[name] = row[1]
    if tag == "train":
        expected = {u+".training.tsv" for u in identifiers(hashes, ".training.tsv")}
    elif tag == "pyfit":
        expected = {WRITER} | {u+suffix for u in units for suffix in (".laws.tsv", ".opt.tsv")}
    elif tag == "fixed":
        plans = identifiers(hashes, ".plan.tsv")
        require(len(plans) == 4*len(units), "plan count")
        expected = {"links.tsv"} | {u+".laws.tsv" for u in units} | {p+".plan.tsv" for p in plans}
    else:
        raise s.Blocked("unsupported inbound tag")
    require(expected == set(entries), "unexpected packet contents")
    return {n: s.verify(entries[n].read_bytes(), digest) for n, digest in hashes.items()}


def training_set(folder, pin):
    files = receive(folder, pin, "train")
    return {name.partition(".")[0]: s.parse_training(buf, SHA(buf))
            for name, buf in files.items()}


def fixed_set(folder, pin, pyfit_pin, training):
    files = receive(folder, pin, "fixed", pyfit_pin, training)
    links = s.rows(files["links.tsv"], SHA(files["links.tsv"]))
    require(links[0] == ("unit", "plan") and len(links) == 1+4*len(training),
            "links header or length")
    groups = {u: [] for u in training}
    used = set()
    for row in links[1:]:
        require(len(row) == 2 and row[0] in groups and row[1] not in used
                and row[1]+".plan.tsv" in files, "unbound or repeated link")
        used.add(row[1])
        groups[row[0]].append(row[1])
    require(all(len(ids) == 4 for ids in groups.values()), "four plans per unit required")
    # Validate the entire input before the first numerical evaluation.
    models, plans = {}, {}
    for unit, tr in training.items():
        b = files[unit+".laws.tsv"]
        models[unit] = s.parse_laws(b, SHA(b), tr.digest)
        plans[unit] = []
        for key in groups[unit]:
            b = files[key+".plan.tsv"]
            plan = s.parse_plan(b, SHA(b))
            require(plan.name == key, "plan name mismatch")
            plans[unit].append(plan)
    return files, models, plans


def vector(seq):
    return ",".join(map(str, seq))


def objective(x):
    require(type(x) in (float, int) and math.isfinite(x) and x >= 0., "invalid loss")
    return x


def opt_bytes(report, laws):
    """Encode all starts. Independently check the stable pick and diagnostic fields."""
    digest = report["training"]
    model = s.parse_laws(laws, report["independent"], digest)
    require(not report["blocked"] and tuple(report["methods"]) == s.METHODS, "fit status")
    rows = [("servo-opt-v1", digest, model.digest)]
    for name, method in report["methods"].items():
        starts = s.SPECS[name][2]
        require(len(method["starts"]) == len(starts), "missing start")
        eligible = []
        for i, (start, trial) in enumerate(zip(starts, method["starts"]), 1):
            require(trial["start"] == i and tuple(trial["initial"]) == start, "start order")
            if trial["termination"] == "invalid_initial":
                require(not trial["converged"] and trial["loss"] == "infinite"
                        and trial["failed_trials"], "invalid initial status")
                reason, loss, params = "invalid_initial", "NA", "NA"
            else:
                status = trial["scipy_status"]
                require(status in REASONS and trial["converged"] == (status > 0),
                        "inconsistent solver exit")
                reason = REASONS[status]
                loss = objective(trial["loss"])
                params = vector(s.params(name, trial["parameters"]))
            if trial["converged"]:
                eligible.append(trial)
            rows.append(("start", name, i, int(trial["converged"]), reason, loss, params))
        status = method["status"]
        if not eligible:
            require(status == model.laws[name] == "no_convergence"
                    and method["chosen"] is None, "invalid no_convergence")
            rows.append(("pick", name, status, 0, "NA", "NA", "NA"))
            continue
        best = min(eligible, key=lambda x: x["loss"])
        p = tuple(best["parameters"])
        require(method["chosen"] == best["start"] and tuple(method["parameters"]) == p
                and best["loss"] == method["loss"], "fit selection mismatch")
        diag = method["sensitivity"]
        sv = diag["singular_values"]
        require(sv and len(sv) == len(p) and sv == sorted(sv, reverse=True)
                and all(math.isfinite(x) and x >= 0. for x in sv), "invalid singular values")
        rank = sum(x > diag["cutoff"] for x in sv)
        require(diag["rank"] == rank and status == ("ok" if rank == len(p) else "singular")
                and model.laws[name] == (p if status == "ok" else status), "pick binding")
        active = {item["parameter"] for item in diag["near_bounds"]}
        flags = [int(j in active) for j in range(1, len(p)+1)]
        rows.append(("pick", name, status, best["start"], rank, vector(sv), vector(flags)))
    return wire(rows)


def fixed_bytes(report, model):
    require(report["training"] == model.training
            and report["primary"] == model.digest and tuple(report["methods"]) == s.METHODS,
            "fixed evaluation binding")
    if report["blocked"]:
        for name, record in report["methods"].items():
            if record.get("failure"):
                k = record["failure"]["k"]
                raise s.Blocked(f"fixed {name} failed at sample {k}; retain private log")
        raise s.Blocked("fixed evaluation unavailable; retain private log")
    rows = [("servo-fixed-v1", model.training, model.digest)]
    for name, law in model.laws.items():
        record = report["methods"][name]
        failed = isinstance(law, str)
        require(record["primary_status"] == (law if failed else "ok"), "fixed method status")
        rows.append((name, "NA" if failed else objective(record["fixed_loss"])))
    return wire(rows)


def finish(root, tag, parent, writer_pin, files, logs):
    require(files[WRITER] == implementation(writer_pin), "implementation changed")
    data = manifest(tag, parent, files)
    index = s.json_bytes({"stage": tag, "parent": parent, "writer": writer_pin,
                          "manifest": SHA(data), "logs": logs})
    index_pin = save(root/"private"/"index.json", index)
    folder = create(root/tag)
    for name, buf in files.items():
        save(folder/name, buf)
    # An interrupted output never has a valid published manifest.
    return {tag: save(folder/MANIFEST, data), "private_index": index_pin}


def pyfit(train, writer_pin, out):
    files = {WRITER: implementation(writer_pin)}
    training = training_set(*train)
    root = output_root(out, train[0])
    private = create(root/"private")
    logs = {}
    for unit, tr in training.items():
        report, laws = s.fit_packet(tr)
        logs[unit] = save(private/(unit+".fit.json"), report)
        require(laws is not None, "blocked calibration; retain private log")
        files[unit+".laws.tsv"] = laws
        files[unit+".opt.tsv"] = opt_bytes(json.loads(report), laws)
    return finish(root, "pyfit", train[1], writer_pin, files, logs)


def committed(first, writer_pin, train_pin, training):
    folder, pyfit_pin, index_pin = first
    root = regular(local(folder), directory=True)
    files = receive(root/"pyfit", pyfit_pin, "pyfit", train_pin, training)
    require(files[WRITER] == implementation(writer_pin), "writer changed")
    private = regular(root/"private", directory=True)
    buf = regular(private/"index.json").read_bytes()
    index = json.loads(s.verify(buf, index_pin))
    require(index["stage"] == "pyfit" and index["writer"] == writer_pin
            and index["parent"] == train_pin and index["manifest"] == pyfit_pin
            and set(index["logs"]) == set(training), "wrong private index")
    logs = {}
    for unit, tr in training.items():
        buf = regular(private/(unit+".fit.json")).read_bytes()
        report = s.read_report(buf, index["logs"][unit], "fit-v1")
        require(report["training"] == tr.digest and not report["blocked"], "wrong fit report")
        require(opt_bytes(report, files[unit+".laws.tsv"]) == files[unit+".opt.tsv"],
                "optimization return disagrees with log")
        logs[unit] = buf
    return logs


def pyissue(train, first, fixed, writer_pin, out):
    files = {WRITER: implementation(writer_pin)}
    training = training_set(*train)
    fits = committed(first, writer_pin, train[1], training)
    # The first access to fixed inputs happens only after the fit commitment checks.
    inputs, models, plans = fixed_set(*fixed, first[1], training)
    root = output_root(out, train[0], first[0], fixed[0])
    private = create(root/"private")
    logs = {}
    for unit, tr in training.items():
        model = models[unit]
        report = s.check_packet(tr, fits[unit], SHA(fits[unit]),
                                inputs[unit+".laws.tsv"], model.digest)
        logs[unit] = save(private/(unit+".check.json"), report)
        files[unit+".fixed.tsv"] = fixed_bytes(json.loads(report), model)
        for plan in plans[unit]:
            files[plan.name+".issued.tsv"] = s.issue(model, plan)
    return finish(root, "pyissue", fixed[1], writer_pin, files, logs)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="action", required=True)
    for action in ("freeze", "pyfit", "pyissue"):
        sub = stages.add_parser(action, allow_abbrev=False)
        sub.add_argument("--out", type=Path, required=True, help="new absolute directory")
        if action != "freeze":
            sub.add_argument("--train", nargs=2, metavar=("DIR", "SHA"), required=True)
            sub.add_argument("--writer", metavar="IMPLEMENTATION_SHA", required=True)
        if action == "pyissue":
            sub.add_argument("--first", nargs=3, metavar=("FIRST_OUT", "PYFIT_SHA", "INDEX_SHA"),
                             required=True)
            sub.add_argument("--fixed", nargs=2, metavar=("DIR", "SHA"), required=True)
    args = parser.parse_args(argv)
    if args.action == "freeze":
        result = freeze(args.out)
    elif args.action == "pyfit":
        result = pyfit(args.train, args.writer, args.out)
    else:
        result = pyissue(args.train, args.first, args.fixed, args.writer, args.out)
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        cli()
    except Exception as exc:
        print("BLOCKED", str(exc) if isinstance(exc, s.Blocked) else type(exc).__name__,
              file=sys.stderr)
        sys.exit(2)
