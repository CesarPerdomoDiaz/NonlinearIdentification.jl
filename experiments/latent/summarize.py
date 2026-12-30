"""Summarize only the frozen, complete panel. Never generate trajectories."""
import csv
import hashlib
import itertools
from pathlib import Path
from statistics import median


def ledger(name, digest, count):
    data = (Path(__file__).parent / "results" / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} differs from the frozen ledger")
    rows = list(csv.DictReader(data.decode("ascii").splitlines(), delimiter="\t"))
    if len(rows) != count or any(r["status"] != "ok" for r in rows):
        raise ValueError("This summary requires the complete registered panel")
    return rows


def main():
    fits = ledger("fits.tsv", "af47fc83c047699d80a2620cb884961a9398e3be3581ea0c94e79dd8bcb5afdf", 120)
    scores = ledger("scores.tsv", "dd710cf71c79993aa95ef1a2819dccb8c854df7819016e4cc247a3522ce32ba4", 240)
    methods = ("linear", "package", "pem")
    endpoints = ("free", "one_step")
    print("method max_radius median_ms median_bytes max_callbacks")
    for method in methods:
        block = [f for f in fits if f["method"] == method]
        print(method, max(float(f["radius"]) for f in block),
              median(float(f["seconds"]) for f in block) * 1000,
              median(int(f["bytes"]) for f in block),
              max(int(f["transitions"]) + int(f["observations"]) for f in block))
    for arm in ("saturation", "linear"):
        rows = {(r["method"], r["endpoint"], int(r["device"])): r
                for r in scores if r["arm"] == arm}
        print(arm, "free RMSE/p95, one-step RMSE/p95")
        devices = range(1, 21)
        for method in methods:
            for endpoint in endpoints:
                for d in devices:
                    row = rows[method, endpoint, d]
                    if row["n"] != "256" or row["nfinite"] != row["n"]:
                        raise ValueError("Incomplete trajectory")
            print(method, *(f"{median(float(rows[method, e, d][k]) for d in devices):.5f}"
                            for e in endpoints for k in ("rmse", "p95")))
        for right, left in itertools.combinations(methods, 2):
            for e in endpoints:
                delta = [float(rows[left, e, d]["rmse"]) - float(rows[right, e, d]["rmse"])
                         for d in devices]
                print(left, "vs", right, e, "W/T/L", sum(x < 0 for x in delta),
                      delta.count(0), sum(x > 0 for x in delta))


if __name__ == "__main__":
    main()
