"""Cut the visits a second time, by other means, and compare every sample with the files of extract.py.

    python second_extraction.py DOWNLOADS VISITS ROLE TEMPERATURE

Written by the reviewer of the protocol and adapted to read the ZIP files. It finds the start of a pulse by another
threshold and takes the planned current from the current logged 10 samples later. It prints counts, never a voltage.
It ends with exit code 1 if a sample differs or a cell could not be compared.
"""
import csv, io, sys
from bisect import bisect
from pathlib import Path
from extract import cells, member

SIGN = {5012: (-1, 1), 5011: (1, 1), 5022: (-1, 2), 5021: (1, 2), 5032: (-1, 3), 5031: (1, 3)}


def clock(t):
    value = 0.0
    for part in t.split(":"):
        value = 60 * value + float(part)
    return value


def pulse_part(stream):
    """Rows from the first label at 50 % charge to the next state of charge."""
    on, part = False, []
    for raw in csv.DictReader(stream, skipinitialspace=True):
        x = {name.strip(): value for name, value in raw.items() if name}
        mark = x["step_type"]
        label = int(float(mark)) if mark not in ("", "nan") else 0
        on = on or label == 5012
        if on and label > 5500:
            break
        if on:
            try:
                part.append((clock(x["run_time"]), float(x["c_cur"]), x["c_vol"].strip(), label))
            except ValueError:
                pass
    return part


def compare(part, folder, name, temperature):
    """Samples compared, samples that differ, and visits that were given up."""
    done = different = empty = 0
    labels = [r[3] for r in part]
    for label, (sign, thirds) in SIGN.items():
        text = (folder / f"{name}_T{temperature}_{label}.csv").read_text(encoding="utf-8")
        if not text:
            empty += 1
            continue
        a = labels.index(label)
        while abs(part[a][1]) < 1.0:
            a += 1
        near = [r for r in part[a:a + 20000] if r[0] < part[a][0] + 102]
        times, picked = [r[0] for r in near], []
        for k in range(100):
            goal = part[a][0] + 0.9 + k
            middle = bisect(times, goal)
            picked.append(min(near[max(0, middle - 50):middle + 50], key=lambda r: abs(r[0] - goal)))
        size = round(abs(picked[10][1]) / (4.9 / 3)) == thirds
        for k, x in enumerate(csv.DictReader(io.StringIO(text))):
            time, current, volts, _ = picked[k]
            plan = round(picked[k + 10][1] / (4.9 / 3)) * 4.9 / 3 if k + 10 < 90 else 0.0
            right = (abs(float(x["time_s"]) - (time - part[a][0] - 0.9)) < 1e-3 and x["voltage_V"] == volts
                     and abs(float(x["current_A"]) - current) < 1e-6 and abs(float(x["planned_A"]) - plan) < 1e-5
                     and (k >= 30 or current * sign > 0) and size)
            done, different = done + 1, different + (not right)
    return done, different, empty


if __name__ == "__main__":
    downloads, folder, role, temperature = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    total, missed = [0, 0, 0], 0
    for c in cells(role):
        name = f"S{c['stage']}_{c['cell']}"
        try:
            found = compare(pulse_part(member(downloads, c, temperature)), folder, name, temperature)
        except (ValueError, KeyError, IndexError) as error:
            missed += 1
            print(f"{name}: not compared ({type(error).__name__})")
            continue
        total = [a + b for a, b in zip(total, found)]
        if found[1]:
            print(f"{name}: {found[1]} samples differ")
    print(f"{role} at {temperature} degrees: {total[0]} samples compared, {total[1]} differ, {total[2]} visits were empty, {missed} cells not compared")
    sys.exit(total[1] > 0 or missed > 0)
