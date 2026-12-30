"""Build a self-contained viewer of the archived table, without flight recordings."""
import argparse
import base64
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {
    "selected_nfir": "Nonlinear FIR · 8 terms",
    "speed_fir10": "Speed-scaled FIR · 10 lags",
    "tuned_nfir": "Nonlinear FIR · 10 terms",
    "nonlinear_arx2": "Nonlinear ARX",
    "arx2": "Linear ARX",
    "bilinear8": "Bilinear · 8 terms",
    "sim_narx": "Simulation-refined nonlinear ARX",
    "speed_steering": "Speed and delayed steering",
    "steering": "Steering only",
    "fir10": "Linear FIR · 10 lags",
    "persistence": "Persistence",
}
HORIZONS = [1, 5, 10, 20, 0]
CYCLES = range(66, 88)


def read_scores(path):
    records = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["family"], int(row["horizon"]), int(row["cycle"])
            value = float(row["rmse"])
            if (key in records or row["failed"] != "false" or not math.isfinite(value)
                    or value <= 0 or int(row["n"]) <= 0):
                raise ValueError(f"Unexpected archived row {key}")
            records[key] = value
    expected = set(itertools.product(LABELS, HORIZONS, CYCLES))
    if set(records) != expected:
        raise ValueError("Incomplete or unexpected cycle, horizon or equation")
    return {f: {h: [records[f, h, c] for c in CYCLES] for h in HORIZONS} for f in LABELS}


def build(destination):
    source = HERE / "final-cycle-scores.csv"
    scores = read_scores(source)
    logo = (HERE / "../../docs/src/assets/logo.svg").read_bytes()
    html = (HERE / "explore.template.html").read_text(encoding="utf-8")
    page = (html.replace("@@LOGO@@", base64.b64encode(logo).decode("ascii"))
            .replace("@@DIGEST@@", hashlib.sha256(source.read_bytes()).hexdigest())
            .replace("@@LABELS@@", json.dumps(LABELS, ensure_ascii=False))
            .replace("@@SCORES@@", json.dumps(scores, allow_nan=False)))
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("x", encoding="utf-8", newline="\n") as out:
        out.write(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New HTML file")
    build(parser.parse_args().destination)
