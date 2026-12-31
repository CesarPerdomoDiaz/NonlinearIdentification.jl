"""Run in a new Python process after test/python/export.jl."""
import math
import sys
import tempfile
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "python_reader"))
from portable_model import Reading, Sample, consume

DT = 125_000_000
T0 = 10**18  # adjacent nanoseconds would alias as Float64 seconds
INPUTS = {"motor": "V", "load": "N"}
OUTPUTS = {"position": "mm", "speed": "mm/s"}


def frames(case, n, direct):
    result = []
    for i in range(n):
        t = T0 + i*DT
        # Arrival order differs from model order. Route by channel name.
        motor, load = case["u"][i]
        readings = {"load": Reading(load, "N", t, t),
                    "motor": Reading(motor, "V", t - (2 if i else 0), t)}
        if direct or i < 4:
            for (name, unit), x in zip(OUTPUTS.items(), case["y"][i]):
                readings[name] = Reading(x, unit, t, t)
        result.append(Sample(case["id"], t, readings))
    return result


def run(rows, direct=True, path=None, **changes):
    options = dict(inputs=INPUTS, outputs=OUTPUTS, run=rows[0].run, period_ns=DT,
                   now_ns=T0+(len(rows)-1)*DT, max_age_ns=2,
                   history=4, horizon=3 if direct else None)
    model = path or ROOT / ("scaled.toml" if direct else "coupled.toml")
    return consume(model, rows, **(options | changes))


class PortableTests(unittest.TestCase):
    def check_target(self, point, target, reference):
        k, t, values = point
        self.assertEqual((k, t), (target, T0+(target-1)*DT))
        self.assertEqual(list(values), list(OUTPUTS))
        for got, expected in zip(values.values(), reference):
            self.assertTrue(math.isclose(got, expected, rel_tol=1e-13, abs_tol=1e-15),
                            (k, got, expected))

    def test_coupled_simulation_and_fresh_runs(self):
        for case in CASES:
            rows = frames(case, len(case["u"]), False)
            points = run(rows, False)
            self.assertEqual(len(points), len(rows)-4)
            for k, (p, ref) in enumerate(zip(points, case["simulated"], strict=True), 5):
                self.check_target(p, k, ref)
            self.assertEqual(set(rows[-1].readings), set(INPUTS))

    def test_direct_prefixes_including_unobserved_targets(self):
        for case in CASES:
            for origin, ref in enumerate(case["forecasts"], 4):
                point, = run(frames(case, origin, True))
                self.check_target(point, origin+3, ref)

    def test_clocks_layout_and_freshness(self):
        rows = frames(CASES[0], 5, True)
        t = rows[-1].time_ns
        for changes in (dict(period_ns=DT+1), dict(now_ns=t+1), dict(history=3),
                        dict(horizon=2), dict(max_age_ns=1), dict(inputs={"load":"N","motor":"V"}),
                        dict(outputs={"position":"cm","speed":"mm/s"})):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                run(rows, **changes)
        for bad in (replace(rows[2], run="new"), replace(rows[2], time_ns=T0),
                    replace(rows[2], time_ns=T0+2*DT+1), replace(rows[2], readings={}),
                    replace(rows[2], readings=rows[2].readings | {"load": None}), None):
            with self.assertRaises(ValueError):
                run(rows[:2] + [bad] + rows[3:])
        # A recently acquired value from before the reset cannot seed this run.
        first = rows[0].readings
        old = first | {"load": replace(first["load"], acquired_ns=T0-1)}
        with self.assertRaises(ValueError):
            run([replace(rows[0], readings=old)] + rows[1:])
        for name, changes in (("load", dict(ready_ns=t+1)), ("load", dict(acquired_ns=t-3)),
                              ("speed", dict(acquired_ns=t-1)), ("motor", dict(unit="mV")),
                              ("load", dict(value=math.nan)), ("position", dict(value=True))):
            readings = rows[-1].readings
            changed = readings | {name: replace(readings[name], **changes)}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                run(rows[:-1] + [replace(rows[-1], readings=changed)])
        with self.assertRaises(ValueError):  # measured feedback after initialization
            run(rows, False)
        with self.assertRaises(ValueError):
            run(rows[:3])
        explosive = frames(CASES[0], 6, False)
        explosive[1].readings["load"] = replace(explosive[1].readings["load"], value=1e308)
        with self.assertRaises(ValueError):
            run(explosive, False)

    def test_reject_unsupported_or_corrupt_toml(self):
        source = (ROOT / "scaled.toml").read_text(encoding="utf-8")
        widths = next(line for line in source.splitlines() if line.startswith("uscale ="))
        rows = frames(CASES[0], 4, True)
        # Close the handle before reopening the same file on Windows.
        with tempfile.NamedTemporaryFile(dir=ROOT, suffix=".toml", delete=False) as f:
            path = Path(f.name)
            f.write(b"[[truncated")
        try:
            with self.assertRaises(tomllib.TOMLDecodeError):
                run(rows, path=path)
            for old, new in (("schema_version = 2", "schema_version = 9"),
                             ("schema_version = 1", "schema_version = true"),
                             ("[model]", "[model]\nnew_feature = true"),
                             ("Float64", "Float32"), ("identity", "log"),
                             ("channel = 2", "channel = 0"), ("channel = 2", "channel = true"),
                             ("lag = 3", "lag = 2"), ("lag = 5", "lag = 7"),
                             ("lag = 4", "lag = 1"), ("lag = 4", "lag = true"),
                             ('kind = "u"', 'kind = "e"'), ('kind = "u"', 'kind = "basis"'),
                             ('stop = "fixed"', 'stop = "numerical_failure"'),
                             ("path = []", "path = [1]"), ("standardized(V)", "V"),
                             (widths, "uscale = [0.0, 1.0]"), (widths, "uscale = [nan, 1.0]"),
                             (widths, "uscale = [1e-500, 1.0]")):
                with self.subTest(change=new):
                    self.assertIn(old, source)
                    path.write_text(source.replace(old, new, 1), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        run(rows, path=path)
        finally:
            path.unlink()


if __name__ == "__main__":
    ROOT = Path(sys.argv.pop(1))
    with (ROOT / "references.toml").open("rb") as f:
        CASES = tomllib.load(f)["cases"]
    unittest.main()
