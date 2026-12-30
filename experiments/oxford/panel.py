"""Two independent numerical paths. The caller must enforce the exposure gate."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import os
import subprocess

import numpy as np
from scipy.io import loadmat

import metrics
from oxreader import read_columns
from reference import sample, train, issue

HERE = Path(__file__).resolve().parent
TRAIN = tuple(f"ID{i}_{j}" for i in (1, 2) for j in range(1, 6))
HELD = tuple(f"ID{i}_{j}" for i in (3, 4, 5) for j in range(1, 6))


def scipy_columns(payload, training):
    obj = loadmat(BytesIO(payload), verify_compressed_data_integrity=True)
    data = obj["data"]
    if data.shape != (1, 1) or not data.dtype.names:
        raise ValueError("data struct")
    t, i, v, s = (data[key][0, 0] for key in ("time", "current", "voltage", "step_index"))
    if any(x.ndim != 2 or x.shape != (len(t), 1) or x.dtype.kind not in "iuf"
           for x in (t, i, v, s)):
        raise ValueError("column schema")
    if training:
        cut = np.flatnonzero(s[:, 0] == 17)
        if not len(cut):
            raise ValueError("pulse missing")
        v = v[:cut[0]]
    return tuple(x[:, 0].astype(float, copy=True) for x in (t, i, v, s))


def ingest(label, a, b, training, out):
    if label not in (TRAIN if training else HELD):
        raise ValueError("partition")
    x = scipy_columns(a, training)
    parsed = read_columns(b, label, training=training)
    y = tuple(np.asarray(z, dtype=float) for z in
              (parsed.time, parsed.current, parsed.voltage, parsed.step))
    if any(not np.array_equal(u, v) for u, v in zip(x, y, strict=True)):
        raise ValueError("parser disagreement")
    record = sample(label, *y, training=training)
    with (out / (label+".tsv")).open("x") as f:
        for column in x:
            print(*column.tolist(), sep="\t", file=f)
    return record


def worker(train_dir, out, training):
    args = [os.environ["JULIA"], "--startup-file=no", "--threads=1", "-O1",
            "--project="+str(HERE.parents[1]), str(HERE/"panel.jl"), str(train_dir), str(out)]
    if not training:
        args.append(str(out))
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def verify_fit(root, fitted):
    _, profile, beta = fitted
    lines = (root/"fit.tsv").read_text().splitlines()
    ref = np.fromstring(lines[0], sep="\t")
    if ref.shape != profile.shape or not np.allclose(ref, profile, rtol=0, atol=1e-12):
        raise ValueError("profile disagreement")
    pending = beta.copy()
    for line in lines[1:]:
        h, name, rank, *values = line.split()
        expected = pending.pop((int(h), {"affine": False, "quadratic": True}[name]))
        if (len(expected) != int(rank) or len(values) != len(expected)
                or not np.allclose(expected, np.array(values, float), rtol=1e-8, atol=1e-8)):
            raise ValueError("rank or coefficients disagree")
    if pending:
        raise ValueError("incomplete fit")
    return sha256(profile.tobytes()+b"".join(beta[k].tobytes() for k in sorted(beta))).hexdigest()


def verify_trace(root, r, result):
    paths, failures, causes = result
    pending = paths.copy()
    count = 0
    for line in (root/(r.label+".paths")).read_text().splitlines():
        h, method, stop, cause, *values = line.split()
        if cause != (causes[method] if h == "0" else "rolling"):
            raise ValueError("replay cause")
        expected = pending.pop((int(h), method))
        if int(stop) != (failures.get(method) or 0 if h == "0" else 0):
            raise ValueError("replay stop")
        actual = np.asarray(values, float)
        if (actual.shape != expected.shape or
                not np.allclose(actual, expected, rtol=0, equal_nan=True,
                                atol=1e-6 if h == "0" else 1e-8)
                or not np.array_equal((actual > 0) & (actual < 6),
                                      (expected > 0) & (expected < 6))):
            raise ValueError("forecast disagreement")
        count += len(expected)
    if pending:
        raise ValueError("missing path")
    return count


def process(out, fetch, development=None):
    training = development is None
    train_dir = out if training else development
    records = {}
    for label in TRAIN if training else HELD:
        try:
            records[label] = ingest(label, *fetch(label), training, out)
        except Exception as exc:
            rule = getattr(exc, "rule", None)
            if rule is None:
                rule = str(exc) if str(exc) in {"data struct", "column schema", "pulse missing",
                    "parser disagreement", "source age", "timestamps", "current",
                    "pulse duration", "step order", "voltage or training boundary"} else "ingestion"
            raise ValueError(f"{label} eligibility: {rule}") from None
    if training:
        drives = list(records.values())
        with (out/"drives.npz").open("xb") as file:
            np.savez(file, **{r.label: np.vstack([r.time, r.current, r.voltage, r.source])
                              for r in drives})
    else:
        from reference import Record
        with np.load(train_dir/"drives.npz", allow_pickle=False) as archive:
            drives = [Record(k, a[0], a[1], a[2], np.zeros(len(a[0]), bool),
                             a[3].astype(int), True) for k in TRAIN for a in [archive[k]]]
    frozen = train(drives)
    worker(train_dir, out, training)
    digest = verify_fit(train_dir, frozen)
    if training:
        (out/"reference.sha256").write_text(digest)
    elif digest != (train_dir/"reference.sha256").read_text():
        raise ValueError("changed reference fit")
    for r in drives + ([] if training else list(records.values())):
        if not np.array_equal(r.source, np.loadtxt(out/(r.label+".index"), dtype=int)):
            raise ValueError("alignment disagreement")
    total = 0
    if training:
        for group, other in ((drives[:5], drives[5:]), (drives[5:], drives[:5])):
            fit = train(other)
            for r in group:
                result = issue(fit, replace(r, training=False), detail=True)
                total += verify_trace(out, r, result)
    else:
        entries = {}
        for label, r in records.items():
            result = issue(frozen, r, detail=True)
            total += verify_trace(out, r, result)
            entries[int(label[2]), int(label[4])] = r, *result[:2]
        table = metrics.evaluate(entries)
        metrics.compare(out/"scores.tsv", table)
        if (out/"pass.txt").read_text() != str(metrics.gate(table)).lower():
            raise ValueError("decision disagreement")
        print(len(table), "strata verified, gate", metrics.gate(table))
    print(len(records), "records,", total, "path values checked")
