"""Rehearse the whole study with invented cells and check that the extraction notices planted faults.

    python rehearse.py FOLDER JULIA        FOLDER must not exist

The invented cells follow a circuit of two resistances and a capacitor whose values differ from cell to cell, with
a small part that grows with the square of the current. Each temperature has its own voltage level as a mark.
At 45 degrees two cells lack a pulse and one was logged in mV, so that its forecasts fail.
At 10 and 45 degrees the resistances are 2 and 0.7 times as large, so the band must fail there.
"""
import csv, hashlib, io, math, random, shutil, subprocess, sys, tomllib, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


LEVELS = {10: 3.6, 23: 3.7, 45: 3.8}
WARMTH = {10: 2, 23: 1, 45: .7}
SHORT, MILLIVOLT = ("S1_TP_k01_01", "S1_TP_k01_02"), "S1_TP_k01_03"


def member(rng, temperature, fault=None, scale=1):
    """CSV text of a first test in the layout of the archive."""
    warmth = WARMTH[temperature]
    ohm, slow, tau = 0.02 * warmth * rng.gauss(1, .05), 0.012 * warmth * rng.gauss(1, .08), 12 * rng.gauss(1, .05)
    clock, out = 5000.0, ["run_time,c_vol,c_cur,c_surf_temp,amb_temp,step_type"]
    level, charge = LEVELS[temperature], 0.0
    for label, thirds in ((5012, -1), (5011, 1), (5022, -2), (5021, 2), (5032, -3), (5031, 3)):
        if fault == "missing" and label == 5022:
            continue
        for sign, length, mark, step in ((0, .24, label, .12), (1, 30, label, .1), (0, 30.5, label + 2, .1), (-1, 30, 0, .1), (0, 40, 0, 10)):
            current = sign * thirds * 4.9 / 3 * (1.2 if fault == "current" and label == 5011 else 1)
            for _ in range(round(length / step)):
                clock += step
                if fault == "gap" and label == 5021 and sign == 0 and length > 30:
                    continue
                charge += (current * slow - charge) * (1 - math.exp(-step / tau))
                stamp = clock - (500 if fault == "clock" and label == 5031 and sign < 0 or fault == "restart" and label == 5031 else 0)
                h, rest = divmod(stamp, 3600)
                volts = level + current * ohm + 4e-4 * current * current + charge + rng.gauss(0, 2e-4)
                volts = "" if fault == "voltage" and label == 5032 and sign == 0 else repr(scale * volts)
                out.append(f"{int(h)}:{int(rest // 60):02d}:{rest % 60:06.3f},{volts},{current:.6f},23.1,23.0,{mark or ''}")
    out.append(f"{int(clock // 3600)}:{int(clock % 3600 // 60):02d}:{clock % 60:06.3f},3.8,0.0,23.1,23.0,6012")
    return "\n".join(out) + "\n"


def archive(texts):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in texts.items():
            z.writestr(name, text)
    return data.getvalue()


def invent(folder):
    """The archive with invented cells, and the scripts with a matching list of cells."""
    scripts = folder / "scripts"
    shutil.copytree(HERE, scripts)
    with open(HERE / "cells.csv", encoding="utf-8") as f:
        cells = list(csv.DictReader(f))
    rng = random.Random(105_900_001)
    for c in cells:
        name = f"S{c['stage']}_{c['cell']}"
        texts = {f"{c['cell']}/{c['cell']}_01_ET_T{t}.csv":
                 member(rng, t, "missing" if t == 45 and name in SHORT else None, 1000 if t == 45 and name == MILLIVOLT else 1)
                 for t in (10, 23, 45) if t == 23 or c["role"] == "transfer"}
        texts[f"{c['cell']}/{c['cell']}_02_CU.csv"] = "closed"
        data = archive(texts)
        c["bytes"], c["md5"] = len(data), hashlib.md5(data).hexdigest()
        path = folder / "archive" / c["role"] / f"S{c['stage']}_{c['cell']}.zip"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with open(scripts / "cells.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, cells[0], lineterminator="\n")
        w.writeheader()
        w.writerows(cells)
    return scripts


def faults():
    """Every planted fault makes its visit unusable and no other one. Harmless formats change nothing."""
    sys.path.insert(0, str(HERE))
    import extract
    def cut(text):
        return {k: v[0] for k, v in extract.visits(list(extract.rows(io.StringIO(text)))).items()}

    expected = {None: set(), "missing": {5022}, "current": {5011}, "gap": {5021}, "clock": {5031}, "restart": set(), "voltage": {5032}}
    plain = member(random.Random(105_900_002), 23)
    for fault, bad in expected.items():
        found = cut(member(random.Random(105_900_002), 23, fault))
        assert {k for k, text in found.items() if not text} == bad, fault
    volts = {}
    for line in plain.splitlines()[1:]:
        cells = line.split(",")
        volts[cells[1]] = extract.seconds(cells[0]), float(cells[2])
    for label, text in cut(plain).items():
        lines = [line.split(",") for line in text.splitlines()[1:]]
        began = volts[lines[0][1]][0]
        assert len(lines) == 90
        for k, (time, volt, current, planned) in enumerate(lines):
            # The voltage was logged at second k, and the current of sample k + 10 is the planned one.
            assert abs(volts[volt][0] - began - k) < .11 and abs(float(time) - k) < .11 and abs(volts[volt][1] - float(current)) < 1e-5
            later = float(lines[k + 10][2]) if k < 80 else 0
            assert abs(float(planned) - later) < .1, (label, k)
    header, *body = plain.splitlines()
    shifted = [line.split(",") for line in body]
    for i in range(len(shifted) - 1, 2, -1):            # labels three rows late
        shifted[i][5] = shifted[i - 3][5] if shifted[i][5] != "6012" else "6012"
    for other in ("\n".join([header.replace(",", ", "), *body]), "\n".join([header + ",time_to_sec", *(b + ",1" for b in body)]),
                  "\n".join([header, *(",".join(f'"{c}"' for c in b.split(",")) for b in body)]),
                  "\n".join([header, *(f"{extract.seconds(b.split(',')[0]):.3f},{b.split(',', 1)[1]}" for b in body)]),
                  "\n".join([header, *map(",".join, shifted)])):
        assert cut(other) == cut(plain)
    pauses = [i for i, b in enumerate(body) if b.split(",")[2:] == ["0.000000", "23.1", "23.0", ""]]
    ragged = [b.replace(",0.000000,", ",-,") if i in pauses[::9] else b for i, b in enumerate(body)]
    assert ragged != body and all(cut("\n".join([header, *ragged])).values())
    try:
        extract.extract(Path("."), Path("."), "calibration", 45)
    except SystemExit:
        return
    raise AssertionError("a closed part was opened")


def main(folder, julia):
    faults()
    folder.mkdir(parents=True)
    scripts, study = invent(folder), folder / "study"

    def call(*command):
        done = subprocess.run([str(x) for x in command], text=True, capture_output=True, encoding="utf-8")
        assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
        return done.stdout

    for role, t in (("development", 23), ("calibration", 23), ("assessment", 23), ("transfer", 10), ("transfer", 23), ("transfer", 45)):
        print(call(sys.executable, scripts / "extract.py", folder / "archive", study / "visits", role, t).strip())
        assert f" 0 differ, {2 if t == 45 else 0} visits were empty, 0 cells" in call(sys.executable, scripts / "second_extraction.py", folder / "archive", study / "visits", role, t)
        for visit in (study / "visits").glob(f"*_T{t}_*.csv"):
            if visit.stat().st_size == 0 or t == 45 and visit.name.startswith(MILLIVOLT):
                continue
            assert abs(float(visit.read_text(encoding="utf-8").splitlines()[-1].split(",")[1]) - LEVELS[t]) < 2e-4 * 9 + .049 * WARMTH[t] * 4, visit
    call(sys.executable, scripts / "plans.py", study)
    def rehearsal(name):
        plan = study / f"{name}.toml"
        for command in ("lock", "run"):
            said = call(julia, "--startup-file=no", f"--project={ROOT}", ROOT / "examples/physical_study.jl", command, plan)
        call(julia, "--startup-file=no", f"--project={ROOT}", HERE / "compare.jl", plan)
        assert " 0 differ" in call(sys.executable, HERE / "recheck.py", plan)
        rescored = call(sys.executable, ROOT / "examples/physical_rescore.py", plan)
        assert "Everything checked agrees" in rescored
        out = study / f"{name}-results"
        summary, other = (tomllib.loads((out / f).read_text(encoding="utf-8")) for f in ("summary.toml", "comparison.toml"))
        print(name, summary["chosen"], summary["planned"], other["covered_by_laboratory"], "resistance", [round(x, 3) for x in other["resistance"]["difference_mV"]])
        assert summary["chosen"] == "quadratic_5s"
        counts = [other[f"cells_{k}"] for k in ("compared", "unusable", "forecast_failed")]
        assert counts == ([51, 2, 1] if name == "transfer_45" else [summary["planned"]["units"], 0, 0]), counts
        assert name != "transfer_45" or not other["last_voltage"]["equation_better"]
        if name.endswith("23"):
            assert summary["inside_that_range"]
        else:
            assert summary["planned"]["covered"] == 0
        assert abs(other["resistance_ohm"] - 0.02) < 0.01

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(rehearsal, ("coverage_23", "transfer_23", "transfer_10", "transfer_45")))
    print("Rehearsal passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
