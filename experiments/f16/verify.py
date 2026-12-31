"""Score the saved forecasts a second time, without the package.

    python -I verify.py FOLDER_OF_THE_ARCHIVE FOLDER_OF_THE_TOOLBOX

The recordings are read with SciPy, and the error comes from `error_metrics.py` of the official toolbox
(github.com/MaartenSchoukens/nonlinear_benchmarks, commit f9fb388). Needs NumPy and SciPy.
"""
import csv
import hashlib
import io
import pathlib
import sys
import types
import zipfile

import numpy as np
from scipy.io import loadmat

HERE = pathlib.Path(__file__).resolve().parent
METRICS = "479caaaf63c1785aa5ff4cdec140abbc6d4e95e68b5ac426755da6e8251348fd"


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


def main(archive, toolbox):
    rmse = official_rmse(toolbox)
    worst, checked = 0.0, 0
    with zipfile.ZipFile(pathlib.Path(archive) / "F16GVT_Files.zip") as z, open(HERE / "scores.csv", newline="") as f:
        measured = {}
        for row in csv.DictReader(f):
            if row["source"] == "published":
                continue
            test = row["test"]
            if test not in measured:
                raw = z.read(f"F16GVT_Files/BenchmarkData/F16Data_{test}.mat")
                measured[test] = loadmat(io.BytesIO(raw))["Acceleration"][0]
            y = measured[test]
            if row["model"] == "zero":
                forecast = np.zeros_like(y)
            elif row["model"] == "last_value":
                forecast = np.full_like(y, y[49])
            else:
                forecast = np.fromfile(HERE / "predictions" / f"{test}__{row['model']}.f64", "<f8")
            again, first = rmse(y, forecast, n_init=50), float(row["rmse"])
            failed = not np.isfinite(again)
            if failed != (row["failed"] == "true"):
                raise SystemExit(f"{test} {row['model']}: one program says that the run failed, the other does not")
            if not failed:
                worst = max(worst, abs(again - first) / again)
            checked += 1
    print(f"{checked} errors calculated again, largest relative difference {worst:.1e}")
    if worst > 1e-9:
        raise SystemExit("the two programs differ")


main(*sys.argv[1:])
