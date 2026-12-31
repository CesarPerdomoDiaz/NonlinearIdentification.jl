"""Simulate and score the frozen equations a second time, without the package and without its saved simulations.

    python -I verify.py FOLDER_OF_THE_ARCHIVE FOLDER_OF_THE_TOOLBOX

SciPy reads the recordings, this file runs the equations, and the error comes from `error_metrics.py` of the official
toolbox (github.com/MaartenSchoukens/nonlinear_benchmarks, commit f9fb388). It also writes `description.csv`: the errors
by frequency band, the force, and how well the vibration repeats itself. Needs Python 3.11, NumPy and SciPy.
"""
import csv
import hashlib
import io
import pathlib
import sys
import tomllib
import types
import zipfile

import numpy as np
from scipy.io import loadmat

HERE = pathlib.Path(__file__).resolve().parent
METRICS = "479caaaf63c1785aa5ff4cdec140abbc6d4e95e68b5ac426755da6e8251348fd"
START, STEP, PERIOD, LIMIT = 50, 8, 16384, 1e3
BANDS = ((0, 15), (15, 60), (60, 200.1))


def official_rmse(folder):
    source = (pathlib.Path(folder) / "error_metrics.py").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != METRICS:
        raise SystemExit(f"error_metrics.py has another content: {digest}")
    # The file imports one class of the toolbox, only to recognize it.
    package, utilities = types.ModuleType("nonlinear_benchmarks"), types.ModuleType("nonlinear_benchmarks.utilities")
    utilities.Input_output_data = type("Input_output_data", (), {})
    sys.modules.update({"nonlinear_benchmarks": package, "nonlinear_benchmarks.utilities": utilities})
    module = {"__name__": "error_metrics"}
    exec(compile(source, "error_metrics.py", "exec"), module)
    return module["RMSE"]


def equation(name):
    """The terms as (coefficient, factors), where a factor is a signal and its lag in blocks of STEP readings."""
    saved = tomllib.loads((HERE.parent / "models" / f"{name}.toml").read_text(encoding="utf-8"))
    (eq,) = saved["equations"]
    out = []
    for c, t in zip(eq["coefficients"], eq["terms"], strict=True):
        factors = t["args"] if t["kind"] == "mul" else [t]
        if any(f["kind"] not in ("y", "u") or f["lag"] % STEP for f in factors):
            raise SystemExit(f"{name}: a term that this program does not know")
        out.append((c, [(f["kind"], f["lag"] // STEP) for f in factors]))
    return out


def simulate(terms, y, u):
    """All lags are multiples of STEP, so STEP readings can be calculated at once. Everything is zero before the recording."""
    past = 1 + max(lag for _, factors in terms for _, lag in factors)
    blocks = -(-len(y) // STEP)
    signal = {k: np.zeros((past + blocks, STEP)) for k in "yu"}
    signal["u"][past:].flat[: len(u)] = u
    signal["y"][past:].flat[:START] = y[:START]
    known = np.arange(blocks * STEP).reshape(blocks, STEP) < START
    for b in range(blocks):
        new = np.zeros(STEP)
        for c, factors in terms:
            product = np.full(STEP, c)
            for k, lag in factors:
                product = product * signal[k][past + b - lag]
            new += product
        row = signal["y"][past + b]
        row[~known[b]] = new[~known[b]]
        if not np.all(np.abs(row) <= LIMIT):
            return np.full(len(y), np.nan)
    return signal["y"][past:].reshape(-1)[: len(y)].copy()


def by_band(x):
    """Root mean square of a signal over whole periods, for each band. The squares add up to the total."""
    power = np.abs(np.fft.rfft(x)) ** 2 / len(x) ** 2
    power[1:-1] *= 2
    f = np.fft.rfftfreq(len(x), 1 / 400)
    return [float(np.sqrt(power[(f >= a) & (f < b)].sum())) for a, b in BANDS]


def main(archive, toolbox):
    rmse = official_rmse(toolbox)
    with open(HERE / "scores.csv", newline="") as f:
        scores = {(r["test"], r["window"], r["model"]): r for r in csv.DictReader(f)}
    tests = list(dict.fromkeys(k[0] for k in scores))
    worst, checked, table = 0.0, 0, [["test", "signal", "rms", *(f"{a}_to_{int(b)}_Hz" for a, b in BANDS)]]
    with zipfile.ZipFile(pathlib.Path(archive) / "F16GVT_Files.zip") as z:
        for test in tests:
            raw = loadmat(io.BytesIO(z.read(f"F16GVT_Files/BenchmarkData/F16Data_{test}.mat")))
            u, y = raw["Force"].reshape(-1), raw["Acceleration"].reshape(3, -1)[0]
            forecasts = {"zero": np.zeros_like(y), "last_value": np.full_like(y, y[START - 1])}
            forecasts |= {m: simulate(equation(m), y, u) for m in ("chosen", "best_linear")}
            steady = slice(PERIOD, None)

            def describe(name, x):
                table.append([test, name, *(repr(float(v)) for v in (np.sqrt(np.mean(x**2)), *by_band(x)))])

            describe("force", u[steady])
            describe("acceleration", y[steady])
            describe("change from period 2 to 3", y[2 * PERIOD :] - y[PERIOD : 2 * PERIOD])
            for model, forecast in forecasts.items():
                for window, n in (("all", START), ("steady", PERIOD)):
                    row = scores.pop((test, window, model))
                    failed = not np.all(np.isfinite(forecast))
                    if failed != (row["failed"] == "true"):
                        raise SystemExit(f"{test} {model}: one program says that the run failed, the other does not")
                    checked += 1
                    if not failed:
                        again = float(rmse(y, forecast, n_init=n))
                        worst = max(worst, abs(again - float(row["rmse"])) / again)
                if model in ("chosen", "best_linear") and not failed:
                    describe(f"error of {model}", (forecast - y)[steady])
    if scores:
        raise SystemExit(f"rows that were not checked: {list(scores)}")
    print(f"{checked} errors calculated again, largest relative difference {worst:.1e}")
    if worst > 1e-9:
        raise SystemExit("the two programs differ")
    with open(HERE / "description.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(table)


main(*sys.argv[1:])
