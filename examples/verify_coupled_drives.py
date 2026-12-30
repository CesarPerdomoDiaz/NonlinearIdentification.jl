"""Independent replay of the prespecified coupled-drive rolling forecasts."""
import argparse
import csv
import hashlib
from itertools import combinations_with_replacement
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

# Wigren & Schoukens (2017), DATAUNIF.MAT. See docs/COUPLED_DRIVES.md.
MIRROR = ("https://raw.githubusercontent.com/Agnibha-31/AURA-Membership-Function-Neuro-Fuzzy-Process-Control-Automation/"
          "91e4b5c5cbe959199ed3718a9b545bbab0c18de4/Coupled%20Eletric%20Drives%20Datasets/DATAUNIF.MAT")
DIGEST = "102c8d8012d6e850d50c13227b8c2280fe69f8bc4a845177f8bc3d761d152c89"
NAMES = ["linear", "sparse", "quadratic"]


def check(raw):
    if len(raw) != 16096 or hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("expected pinned DATAUNIF.MAT")


def fetch(dest):
    with urlopen(MIRROR, timeout=40) as response:
        if not response.url.startswith("https://"):
            raise ValueError("insecure redirect")
        raw = response.read(16097)
    check(raw)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as fp:
        fp.write(raw)


def forecast(kind, train, held):
    # Standardize within each fold. Choose each sparse term by directly
    # refitting every possible extension and comparing residual norms.
    pooled = np.vstack(train)
    center, scale = pooled.mean(axis=0), pooled.std(axis=0)

    def design(d):
        y, u = ((d - center)/scale).T
        start = np.arange(5, len(y)-5)
        lag = [y[start-i] for i in range(3)] + [u[start-i] for i in range(5)]
        columns = [np.ones(len(start))] + lag
        if kind != "linear":
            columns += [x*z for x, z in combinations_with_replacement(lag, 2)]
        return np.column_stack(columns), y[start+5]

    designs = [design(d) for d in train]
    x = np.vstack([d[0] for d in designs])
    y = np.concatenate([d[1] for d in designs])

    def solve(ids):
        return np.linalg.lstsq(x[:, ids], y, rcond=None)[0]

    keep = list(range(x.shape[1]))
    if kind == "sparse":
        keep = [0]
        for _ in range(5):
            def loss(j):
                trial = keep + [j]
                return np.linalg.norm(y - x[:, trial] @ solve(trial))
            keep.append(min((j for j in range(x.shape[1]) if j not in keep), key=loss))
    return center[0] + scale[0] * (design(held)[0][:, keep] @ solve(keep))


def scores(yhat, truth):
    e = yhat - truth
    return np.sqrt(np.mean(e**2)), np.mean(abs(e)), np.mean(e)


def audit_rank(train):
    # Post-assessment diagnostic on the saved development split. No refitting
    # of candidates or changes to the forecast protocol.
    np.testing.assert_allclose(train[1][:, 1]-train[0][:, 1], 0.5, atol=1e-14, rtol=0)
    origins = np.arange(5, 395)
    designs = []
    for d in train:
        u = d[:, 1]
        vectors = [u[origins-i] for i in range(5)]
        differences = np.diff(vectors, axis=0)
        for j in range(4):
            for k in range(j+1, 4):
                nonzero = np.flatnonzero(differences[j] * differences[k])
                expected = [351+j] if k == j+1 else []
                np.testing.assert_array_equal(origins[nonzero]+1, expected)
        # Pooled scaling is needed for the two designs to share coordinates.
        pooled = np.vstack(train)
        y, u = ((d-pooled.mean(axis=0))/pooled.std(axis=0)).T
        x = [y[origins-i] for i in range(3)] + [u[origins-i] for i in range(5)]
        designs.append(np.column_stack([np.ones(len(origins))] + x +
                                        [a*b for a, b in combinations_with_replacement(x, 2)]))

    def rank(X):
        unit = X / np.linalg.norm(X, axis=0)
        singular = np.linalg.svd(unit, compute_uv=False)
        return np.count_nonzero(singular > singular[0]*1e-10)

    all_rows = np.vstack(designs)
    without = all_rows[~np.isin(np.tile(origins+1, 2), [351, 352, 353])]
    np.testing.assert_array_equal([rank(all_rows), rank(without)], [42, 39])
    print("Development ranks confirmed at 42 and 39 without the six rare rows")


def verify(source, out):
    check(source.read_bytes())
    mat = loadmat(source)
    arrays = [np.column_stack([mat["z"+k][:, 0], mat["u"+k][:, 0]]) for k in ("11", "12")]
    train = [a[:400] for a in arrays]
    audit_rank(train)

    def read(name):
        with (out / (name+".csv")).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    selection = read("selection")
    if [s["name"] for s in selection] != NAMES:
        raise ValueError("unexpected candidate order")
    losses = []
    for name, row in zip(NAMES, selection):
        errors = [scores(forecast(name, [train[1-i]], d), d[10:, 0])[0]
                  for i, d in enumerate(train)]
        losses.append(np.mean(errors))
        np.testing.assert_allclose(losses[-1], float(row["cv_rmse"]), rtol=0, atol=1e-8)
        print(name, "fold RMSE", errors)
    chosen = NAMES[int(np.argmin(losses))]
    if [s["name"] for s in selection if s["selected"] == "1"] != [chosen]:
        raise ValueError("selection mismatch")
    rows, summary = read("forecasts"), read("scores")
    if len(rows) != 180 or len(summary) != 4:
        raise ValueError("unexpected number of forecasts or scores")
    for label, raw in zip(("low", "high"), arrays):
        test = raw[400:]
        held = [r for r in rows if r["run"] == label]
        np.testing.assert_array_equal([int(r["target"]) for r in held], np.arange(411, 501))
        np.testing.assert_array_equal([int(r["origin"]) for r in held], np.arange(406, 496))
        exported = np.array([float(r["prediction"]) for r in held])
        prediction = forecast(chosen, train, test)
        np.testing.assert_allclose(exported, prediction, rtol=0, atol=1e-8, equal_nan=False)
        print(label, "max forecast difference", np.max(np.abs(prediction-exported)))
        for kind, pred in [("model", prediction), ("baseline", test[5:95, 0])]:
            row, = [r for r in summary if r["run"] == label and r["model"] == kind]
            if row["status"] != "ok":
                raise ValueError("failed forecast")
            np.testing.assert_allclose(scores(pred, test[10:, 0]),
                                       [float(row[k]) for k in ("rmse", "mae", "bias")],
                                       rtol=0, atol=1e-8, equal_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.source)
    if args.results is not None:
        verify(args.source, args.results)
    elif not args.fetch:
        parser.error("use --fetch or --results")
