"""Compare the archived free-run errors with published reference results.

Usage: python -I -B benchmarks/compare_published.py
Reads two tables in benchmarks/reference and needs only the standard library.
It opens no recording and fits nothing.
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent / "reference"
SELECTED = ("selected_prediction", "selected_simulation")


def table(name):
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ours = {}
    for r in table("julia-summary.csv"):
        key = r["system"], r["amplitude"], r["test"]
        ours.setdefault(key, {})[r["model"]] = float(r["rmse"])
        ours[key]["unit"] = r["unit"]
    rows, worse_best, worse_selected, worse_narx = [], 0, 0, 0
    for p in table("published.csv"):
        key = p["system"], p["amplitude"], p["test"]
        models = ours.pop(key)
        if models.pop("unit") != p["unit"]:
            raise SystemExit(f"unit mismatch for {key}")
        best = min(models, key=models.get)
        selected = min(models[m] for m in SELECTED)
        linear = min(float(p[c]) for c in ("lti_ss", "arx") if p[c])
        worse_best += models[best] > linear
        worse_selected += selected > linear
        worse_narx += bool(p["polynomial_narx"]) and models[best] > float(p["polynomial_narx"])
        rows.append((" ".join(key), p["unit"], f"{models[best]:.4g}", best, f"{selected:.4g}",
                     p["lti_ss"], p["arx"] or "-", p["polynomial_narx"] or "-",
                     f"{models[best]/linear:.2f}", f"{selected/linear:.2f}"))
    if ours:
        raise SystemExit(f"tests without a published row: {sorted(ours)}")
    head = ("test", "unit", "best here", "model", "selected here", "LTI state space", "ARX",
            "polynomial NARX", "best/linear", "selected/linear")
    for r in (head, *rows):
        print(" | ".join(r))
    print(f"best model here worse than the better published linear model: {worse_best} of {len(rows)}")
    print(f"FROLS-selected model here worse than it: {worse_selected} of {len(rows)}")
    print(f"best model here worse than the published polynomial NARX: {worse_narx} of 6")


if __name__ == "__main__":
    main()
