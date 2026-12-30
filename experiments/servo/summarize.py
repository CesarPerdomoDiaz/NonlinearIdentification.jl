"""Descriptive summaries of the registered, already-scored synthetic panel."""
from csv import DictReader
from pathlib import Path
from statistics import median
import sys

from verify_scored import audit, METHOD


def summarize(vault):
    audit(vault)

    def rows(name):
        with (vault/"results"/(name+".tsv")).open(encoding="ascii") as f:
            return list(DictReader(f, delimiter="\t"))

    def col(data, name):
        return [float(r[name]) for r in data]

    runs, pairs, laws = map(rows, ("runs", "pairs", "laws"))
    assert len(runs) == 320 and len(pairs) == 160 and len(laws) == 80
    assert all(r["status"] == r["logged_status"] == "ok" for r in runs)
    print("Medians in mm for A B C D, paired changes B-A D-C and B logged replay")
    for m in METHOD:
        group = [r for r in runs if r["method"] == m]
        values = [median(col([r for r in group if r["arm"] == a], "measured_rmse"))
                  for a in "ABCD"]
        values.extend(median(col([r for r in pairs if r["method"] == m and r["contrast"] == c],
                                 "measured_rmse")) for c in ("B-A", "D-C"))
        values.append(median(col([r for r in group if r["arm"] == "B"], "logged_rmse")))
        print(m, *(round(x*1000, 4) for x in values))
    print("Median main RMSE, near-zero maximum and tail RMSE in N, active fits, smallest SV ratio")
    for m in METHOD:
        group = [r for r in laws if r["method"] == m]
        fits = [r for r in rows("fit") if r["method"] == m]
        active = sum("1" in r["active"].split(",") for r in fits)
        print(m, *(round(median(col(group,k)), 6) for k in ("main_rmse","low_max","tail_rmse")),
              active, min(col(fits,"ratio")))
    origins, power = rows("origin"), rows("power")
    print("Negative grid points", sum(col(laws,"main_negative"))+sum(col(laws,"tail_negative")))
    print("Negative steps",sum(col(power,"negative_steps")),
          "maximum imbalance",max(col(power,"max_abs_balance_J")))
    print("Speeds outside",sum(col(origins,"outside")), "of",sum(col(origins,"targets")))
    print("Clipped commands",sum(col(origins,"observed_sat_count")), "of",sum(col(origins,"new_commands")),
          "issued",sum(col(runs,"issued_sat_count")), "of",sum(col(runs,"n_force")))
    print("Maximum initial position and speed errors",
          max(map(abs,col(origins,"position_error"))), max(map(abs,col(origins,"mean_velocity_error"))))
    support = rows("support")
    print("Support extrema",min(col(support,"V_device")),max(col(support,"V_device")))
    print("Occupancy", *(int(sum(col(support,"bin"+str(i)))) for i in range(1,10)))
    print("Arm B weakening lower RMSE than passive table",
          sum(float(r["Qg"]) < float(r["Qt"]) for r in rows("devices")))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("use -B summarize.py VAULT without -O")
    summarize(Path(sys.argv[1]).resolve())
