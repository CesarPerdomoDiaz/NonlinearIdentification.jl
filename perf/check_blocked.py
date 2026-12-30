"""Pair each blocked case with its dense counterpart. Do not mask failures."""
import csv
import hashlib
import struct
from fractions import Fraction
from pathlib import Path
import sys


def cases(root, stem):
    with (root / (stem + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def stored_delta(r):
    value = float(r["delta"])
    if r["precision"] == "Float32":
        value = struct.unpack("!f",struct.pack("!f",value))[0]
    return value


def inspect(root):
    print(root)
    src = Path(__file__).resolve().parents[1] / "src"
    for line in (root / "versions.txt").read_text().splitlines():
        if line.endswith(".jl"):
            key, name = line.split()
            assert hashlib.sha256((src / name).read_bytes()).hexdigest() == key, name

    grid = cases(root, "threshold")
    key = lambda row: tuple(row[x] for x in ("precision", "n", "delay", "level"))
    dense = {key(r): r for r in grid if r["block"] == "0"}
    assert len(dense) == 96
    assert len({(key(r), r["block"]) for r in grid}) == len(grid) == 288
    assert {r["block"] for r in grid} == {"0", "16", "256"}
    assert all(r["truth"] == dense[key(r)]["truth"] for r in grid)
    for r in grid:
        # Equal-norm disjoint supports make the singular ratio exactly
        # delta. Restore its stored precision before the strict comparison.
        digits = {"Float32": 24, "Float64": 53}[r["precision"]]
        cutoff = Fraction(1,2**(digits-2))
        assert int(r["truth"]) == 1 + (Fraction(stored_delta(r)) > cutoff)
    for fmt in ("Float32", "Float64"):
        blocked = [r for r in grid if r["block"] != "0" and r["precision"] == fmt]
        for late in ("0", "512"):
            for near in (False, True):
                group = [r for r in blocked if r["delay"] == late and
                         (r["level"] in ("1.0", "below", "above")) == near]
                for field in ("rank", "report_rank"):
                    disagreement = sum(r[field] != dense[key(r)][field] for r in group)
                    wrong = sum(r[field] != r["truth"] for r in group)
                    print(fmt, "delay", late, "near", near, field, "cases", len(group),
                          "vs dense", disagreement, "vs analytic", wrong)
        for field in ("condition", "report_condition"):
            ratios = [abs(float(r[field])*stored_delta(r)-1)
                      for r in blocked if r["level"] == "weak"]
            print(fmt, field, "relative error vs 1/delta at sqrt(eps)/4", max(ratios))

    aliases = cases(root, "aliases")
    akey = lambda r: tuple(r[x] for x in ("precision", "n", "offset", "slope"))
    base = {akey(r): r for r in aliases if r["block"] == "0"}
    assert len(base) == 24 and len(aliases) == 96
    compressed = [r for r in aliases if 0 < int(r["block"]) < int(r["n"])-4]
    assert len(compressed) == 64
    for field in ("rank", "report_rank"):
        bad = sum(r[field] != base[akey(r)][field] for r in compressed)
        print("affine", field, "vs dense", bad, "of", len(compressed))


    # Keep ties and adjacent values descriptive. Outside those bins the
    # expected rank for the disjoint design can be verified analytically.
    ordinary = [r for r in grid if r["level"] not in ("1.0", "below", "above")]
    assert len(ordinary) == 216
    assert all(r["rank"] == r["report_rank"] == r["truth"] for r in ordinary)
    assert all(r["rank"] == r["report_rank"] == "2" for r in aliases)
    scales = cases(root, "range")
    assert len(scales) == 54
    for r in scales:
        assert r["kind"] == "ok" and r["rank"] == r["report_rank"] == "1"
        tol = 128 * 2.0**(-23 if r["precision"] == "Float32" else -52)
        assert all(abs(float(r[k])-0.5) <= tol for k in ("gain1","gain2"))
    print("All 438 rows retained, including the 72 threshold or adjacent cases.")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) < 2:
        raise SystemExit("use an ordinary Python process with a survey output directory")
    for dirname in sys.argv[1:]:
        inspect(Path(dirname))
