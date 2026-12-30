"""Cut the pulse visits of one role out of the archive.

    python extract.py DOWNLOADS TARGET ROLE TEMPERATURE

DOWNLOADS holds the ZIP files as S<stage>_<cell>.zip in one folder per role. For every cell of ROLE the
program opens one member, the first test at TEMPERATURE (10, 23 or 45), and writes six files with 90 samples each.
It prints names, defects and clock values, never a voltage. A visit that cannot be cut out becomes an empty file.

A visit is a pulse of 30 s, a rest of about 30.5 s and the pulse in the other direction. Sample k is the
recorded row nearest to 0.9 + k seconds after the current starts. Nothing is averaged or interpolated,
and the voltage is copied as written. `planned_A` is the current that the test programme sets 10 s later.
"""
import csv, hashlib, io, re, sys, zipfile
from bisect import bisect_left
from pathlib import Path

RATED = 4.9                                   # A, one hour rate
PULSES = {5012: -1, 5011: 1, 5022: -2, 5021: 2, 5032: -3, 5031: 3}      # label: thirds of the rated current
SAMPLES, HORIZON, OFFSET, TOLERANCE = 90, 10, 0.9, 0.12
FLOWING, STEADY, SWITCHED = 0.5, 0.1, 0.6     # A, limits for the logged current
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
ALLOWED = {("development", 23), ("calibration", 23), ("assessment", 23),
           ("transfer", 10), ("transfer", 23), ("transfer", 45)}


def seconds(text):
    """Seconds from H:MM:SS.sss or from a plain number."""
    parts = text.split(":")
    return 3600 * int(parts[0]) + 60 * int(parts[1]) + float(parts[2]) if len(parts) == 3 else float(text)


def programme(k):
    """Sign of the current at sample k: pulse, rest, counter-pulse, rest."""
    return 1 if k < 30 else 0 if k < 60 else -1 if k < 90 else 0


def rows(stream):
    """Label, time, current and the voltage as text. Rows long before the first pulse are skipped, and so are
    rows without a readable time or current. Such a row inside a visit leaves a gap, which `cut` judges."""
    table = csv.reader(stream, skipinitialspace=True)
    header = [c.strip() for c in next(table)]
    label_, time_, current_, voltage_ = (header.index(c) for c in ("step_type", "run_time", "c_cur", "c_vol"))
    before, began = [], False
    for cells in table:
        if not cells:
            continue
        try:
            label = int(float(cells[label_]))
        except ValueError:
            label = 0
        if label >= 5500:                     # the next state of charge
            return
        try:
            row = label, seconds(cells[time_]), float(cells[current_]), cells[voltage_].strip()
        except ValueError:
            continue
        if not began:
            before = before[-500:] + [row]    # a label may come later than its current
            began = label in PULSES
            if began:
                yield from before
        else:
            yield row


def visits(table):
    """For each label the text of its visit, the reason why it cannot be used, and a clock value."""
    return {label: cut(table, label, thirds * RATED / 3) for label, thirds in PULSES.items()}


def cut(table, label, level):
    start = next((i for i, r in enumerate(table) if r[0] == label), None)
    if start is None:
        return None, "label is missing", None
    start = next((i for i in range(start, len(table)) if abs(table[i][2]) > FLOWING), None)
    if start is None:
        return None, "no current flows", None
    # The current may start up to a second before its label.
    first = start
    while start > 0 and table[start - 1][2] * level > FLOWING * abs(level) and 0 <= table[first][1] - table[start - 1][1] <= 1:
        start -= 1
    began, window = table[start][1], []
    for r in table[start:]:
        if window and r[1] < window[-1][1] - 0.02:
            return None, "the clock runs backwards", None
        window.append(r)
        if r[1] > began + SAMPLES + 2:
            break
    window.sort(key=lambda r: r[1])
    times, origin, lines = [r[1] for r in window], began + OFFSET, ["time_s,voltage_V,current_A,planned_A"]
    for k in range(SAMPLES):
        i = bisect_left(times, origin + k)
        i = min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - origin - k))
        i = bisect_left(times, times[i])      # the first of several rows with one time
        _, time, current, voltage = window[i]
        if abs(time - origin - k) > TOLERANCE:
            return None, f"no row within {TOLERANCE} s of sample {k}", None
        # The logged current of one tester still settles just after a switch.
        if abs(current - level * programme(k)) > (STEADY if k % 30 else SWITCHED):
            return None, f"current differs from the programme at sample {k}", None
        if not NUMBER.fullmatch(voltage):
            return None, f"no voltage at sample {k}", None
        lines.append(f"{time - origin:.3f},{voltage},{current:.6f},{level * programme(k + HORIZON) + 0.0:.6f}")
    counter = next(r[1] for r in window if r[1] > origin + 40 and abs(r[2]) > FLOWING)
    return "\n".join(lines) + "\n", None, origin + 60 - counter


def cells(role):
    with open(Path(__file__).with_name("cells.csv"), encoding="utf-8") as f:
        return [c for c in csv.DictReader(f) if c["role"] == role]


def member(downloads, cell, temperature):
    """The one permitted member of a ZIP file whose content matches the archive, as text."""
    path = downloads / cell["role"] / f"S{cell['stage']}_{cell['cell']}.zip"
    data = path.read_bytes() if path.is_file() else b""
    if len(data) != int(cell["bytes"]) or hashlib.md5(data).hexdigest() != cell["md5"]:
        raise SystemExit(f"{path.name}: download it again, the file is missing or differs from the archive")
    archive = zipfile.ZipFile(io.BytesIO(data))
    names = [m for m in archive.namelist() if m.endswith(f"_ET_T{temperature}.csv")]
    if len(names) != 1:
        raise ValueError(f"{len(names)} files of the first test")
    return io.TextIOWrapper(archive.open(names[0]), encoding="utf-8-sig", errors="replace", newline="")


def extract(downloads, target, role, temperature):
    if (role, temperature) not in ALLOWED:
        raise SystemExit(f"{role} cells at {temperature} degrees stay closed")
    target.mkdir(parents=True, exist_ok=True)
    good, after, all_cells = 0, {}, cells(role)
    for c in all_cells:
        name = f"S{c['stage']}_{c['cell']}"
        try:
            found = visits(list(rows(member(downloads, c, temperature))))
        except (ValueError, IndexError, StopIteration, csv.Error) as error:
            found = {label: (None, f"the table cannot be read ({type(error).__name__})", None) for label in PULSES}
        for label, (text, why, margin) in found.items():
            (target / f"{name}_T{temperature}_{label}.csv").write_text(text or "", encoding="utf-8", newline="\n")
            if why:
                print(f"{c['lab']} {name} T{temperature} {label}: {why}")
            else:
                good += 1
                after.setdefault(c["lab"], []).append(margin)
    print(f"{role} at {temperature} degrees: {len(all_cells)} cells, {good} of {6 * len(all_cells)} visits usable")
    for lab, s in sorted(after.items()):
        print(f"  {lab}: sample 60 comes {min(s):.3f} to {max(s):.3f} s after the counter-pulse starts")


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
