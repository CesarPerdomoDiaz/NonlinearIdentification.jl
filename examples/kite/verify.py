"""Independent NumPy replay of the supplied 7 fixed equations, never a Julia fit.

    python examples/kite/verify.py <new-output> [--raw <56-65>] [--julia <run>]

No fetching, no model selection and no access to the final segment.
"""
import argparse
import csv
import hashlib
import io
import pathlib
import shutil
import sys
import tomllib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TARGET = tomllib.loads((HERE / "targets.toml").read_text())
FIELDS = "time kite_heading kite_actual_steering airspeed_apparent_windspeed".split()
HORIZONS = [1, 5, 10, 20, 0]


def rows(raw):
    if raw is None:
        data = (HERE / "reelout_01_55.csv").read_bytes()
        assert hashlib.sha256(data).hexdigest() == TARGET["sha256_csv"]
        grouped = {i: [] for i in range(41, 56)}
        for r in csv.DictReader(io.StringIO(data.decode("utf8"))):
            if int(r["cycle"]) in grouped:
                grouped[int(r["cycle"])].append(r)
        for c, group in grouped.items():
            yield c, group, np.nan, np.nan
    else:
        ids = dict(csv.reader((HERE / "validation_blobs.csv").read_text().splitlines()))
        names = (HERE / "source_fields.txt").read_text().strip().split(",")
        for c in range(56, 66):
            b = (raw / f"20191008_{c:04d}.csv").read_bytes()
            assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest() == ids[str(c)]
            source = csv.DictReader(io.StringIO(b.decode("utf-8-sig")))
            assert source.fieldnames == names
            source = list(source)
            group = [r for r in source if r["flight_phase"] == "pp-ro"]
            east, north, z, p, yaw, h = np.asarray([
                [r[k] for k in ("kite_pos_east", "kite_pos_north", "kite_height",
                                "kite_0_pitch", "kite_0_yaw", "kite_heading")]
                for r in group], dtype=float).T
            a, b = np.arctan2(east, north), np.arctan2(z, np.hypot(north, east))
            p, yaw = np.deg2rad(p), np.deg2rad(yaw)
            side = np.cos(p)*np.sin(a-yaw)
            up = np.cos(b)*np.sin(p) - np.sin(b)*np.cos(p)*np.cos(a-yaw)
            err = np.angle(np.exp(1j*(np.arctan2(side, up)-h)))
            yield c, group, len(source)-len(group), float(np.sqrt(np.mean(err**2)))


def replay(x, a, b, observed, horizon):
    if not horizon:
        y0, y1 = observed[8:10]
        answer = np.empty_like(x)
        for i, forcing in enumerate(x):
            y0, y1 = y1, forcing + a*y1 + b*y0
            answer[i] = y1
        return answer
    # Vectorized across rolling origins. At each origin only the last two
    # measured outputs are used and are then replaced by predictions.
    n = len(x) - horizon + 1
    y0, y1 = observed[8:8+n], observed[9:9+n]
    for j in range(horizon):
        y0, y1 = y1, x[j:j+n] + a*y1 + b*y0
    return np.r_[np.full(horizon-1, np.nan), y1]


def calculate(group, spec):
    t, h, s, v = np.asarray([[r[k] for k in FIELDS] for r in group], dtype=float).T
    assert np.isfinite([t, h, s, v]).all() and max(abs(np.diff(t)-.1)) < 1e-5
    assert all(r["flight_phase"] == "pp-ro" for r in group)
    observed = np.r_[np.nan, 10*np.diff(np.unwrap(h))]
    v = v[10:]
    s = s/100
    columns = {"1": np.ones_like(v), "v": v, "v-18": v-18}
    for d in range(1, 11):
        u = s[10-d:-d]
        columns[f"s{d}"] = u
        columns[f"v*s{d}"] = v*u
        columns[f"v*s{d}*abs(s{d})"] = v*u*np.abs(u)
        if spec.get("delay_samples") == d:
            columns.update({"s": u, "v*s": v*u, "v*s*abs(s)": v*u*np.abs(u)})
    coef = dict(zip(spec["features"], spec["coef"], strict=True))
    a, b = coef.pop("y1", 0), coef.pop("y2", 0)
    x = sum(c*columns[k] for k, c in coef.items())
    predictions = np.column_stack([replay(x, a, b, observed, horizon) for horizon in HORIZONS])
    assert np.array_equal(predictions[:, -1], replay(x, a, b, observed[:10], 0))
    return np.column_stack((t[10:], observed[10:], predictions))


def run(args):
    out = args.output
    groups = list(rows(args.raw))
    scores = []
    traces = {}
    julia_checks = 0
    for name, spec in TARGET["models"].items():
        matrices = []
        for i, (cycle, group, excluded, geom) in enumerate(groups):
            values = calculate(group, spec)
            matrices.append(np.column_stack((np.full(len(values), cycle),
                                             np.arange(11, len(values)+11), values)))
            means = []
            for j, horizon in enumerate(HORIZONS):
                e = (values[:, 2+j] - values[:, 1])[max(0, horizon-1):]
                assert np.isfinite(e).all()
                means.append(float(np.sqrt(np.mean(e**2))))
            if not args.raw:
                np.testing.assert_allclose(means[-1],spec["dev_by_cycle"][i],rtol=0,atol=1e-10)
            scores.append([name, cycle, len(values), *means, int(not np.isfinite(means).all()), excluded, geom])
        traces[name] = np.vstack(matrices)
        if args.julia:
            actual = np.loadtxt(args.julia/"predictions"/f"{name}.csv", delimiter=",", skiprows=1)
            assert np.all(actual[:, 1] == 1)
            np.testing.assert_allclose(np.delete(actual, 1, axis=1), traces[name],
                                       rtol=0, atol=1e-8, equal_nan=True)
            julia_checks += int(np.isfinite(traces[name][:, -5:]).sum())
        part = np.array([s[3:8] for s in scores if s[0] == name])
        if not args.raw:
            np.testing.assert_allclose(np.mean(part[:, 0]),spec["dev_one_step_rmse"],rtol=0,atol=1e-10)
        print(f"{name:20s}", " ".join(f"{x:.8f}" for x in part.mean(axis=0)))
    print("Julia prediction values checked:", julia_checks)
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(HERE / "ATTRIBUTION.md",out / "ATTRIBUTION.md")
    with (out / "numpy_cycles.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow("family,cycle,sim_n,step1,step5,step10,step20,simulation,failed,nontraction,geometry_rmse_rad".split(","))
        writer.writerows(scores)
    with (out / "numpy_summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow("family,step1,step5,step10,step20,simulation".split(","))
        for name in traces:
            writer.writerow([name,*np.mean([s[3:8] for s in scores if s[0]==name],axis=0)])
    # Keep one archival array for each fixed equation. No refitting or Julia dependency.
    np.savez_compressed(out/"numpy_predictions.npz", **traces)
    (out/"README.md").write_text(
        f"# Independent replay\n\nPython {sys.version.split()[0]}, NumPy {np.__version__}. "
        f"Replayed seven fixed reference equations on cycles {groups[0][0]} to {groups[-1][0]}. "
        f"The Julia cross-check compared {julia_checks} finite predictions. "
        "Zero means no Julia comparison was requested. This is a fixed-equation check only.\n\n"
        "Each array in the compressed archive has columns cycle, raw index (one-based), Unix seconds, "
        "measured rate, one-, five-, ten- and twenty-step predicted rates, then simulated rate. "
        "Rates are in rad/s. Rolling predictions use measured inputs and leave their unscored prefix "
        "as NaN. Geometry and non-traction counts are unavailable for the seven-column extract. "
        "See [attribution](ATTRIBUTION.md) for reuse conditions.\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=pathlib.Path)
    parser.add_argument("--raw",type=pathlib.Path)
    parser.add_argument("--julia",type=pathlib.Path)
    run(parser.parse_args())
