"""Compute the numbers of compare.jl again, from the visits, the plan and the stored forecasts.

    python recheck.py STUDY/coverage_23.toml

physical_rescore.py checks the forecasts themselves. This program shares no code with either.
"""
import csv, math, sys, tomllib
from pathlib import Path


def t_quantile(p, n):
    """Quantile of Student's t with n degrees of freedom, by Simpson's rule and bisection."""
    c = math.exp(math.lgamma((n + 1) / 2) - math.lgamma(n / 2)) / math.sqrt(n * math.pi)

    def below(x, steps=2000):
        f = [c * (1 + (x * i / steps) ** 2 / n) ** (-(n + 1) / 2) for i in range(steps + 1)]
        return 0.5 + x / steps / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))

    low, high = 0.0, 50.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if below(middle) < p else (low, middle)
    return low


def table(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def recheck(path):
    plan = tomllib.loads(path.read_text(encoding="utf-8"))
    out, h = path.with_name(path.stem + "-results"), plan["horizon"]
    said = tomllib.loads((out / "comparison.toml").read_text(encoding="utf-8"))
    signal = {r["file"]: [[float(x[c]) for c in ("voltage_V", "current_A", "planned_A")] for x in table(path.parent / r["file"])]
              for r in plan["records"] if r["role"] != "calibration"}
    pairs = [(x[k][2] - x[k][1], x[k + h][0] - x[k][0]) for r in plan["records"] if r["role"] == "development"
             for x in [signal[r["file"]]] for k in range(len(x) - h)]
    ohm = math.fsum(a * b for a, b in pairs) / math.fsum(a * a for a, _ in pairs)
    where = {(r["unit"], str(r["visit"])): r["file"] for r in plan["records"] if r["role"] == "assessment"}
    planned = list(dict.fromkeys(u for u, _ in where))
    groups = {}
    for r in table(out / "forecasts.csv"):
        x, k = signal[where[r["unit"], r["visit"]]], int(r["origin"]) - 1
        volts, now, later = x[k]
        assert float(r["measured"]) == x[k + h][0]
        e = [1000 * (f - x[k + h][0]) for f in (float(r["forecast"]), volts, volts + ohm * (later - now))]
        groups.setdefault((r["unit"],), []).append(e)
        groups.setdefault((r["unit"], r["visit"], str((k + 1) % h)), []).append(e)
    score = {g: [math.sqrt(math.fsum(e[j] ** 2 for e in es) / len(es)) for j in range(3)] for g, es in groups.items()}
    same = lambda a, b: math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7) or math.isnan(a) and math.isnan(b)
    close = lambda a, b: same(float(a), b)
    names = [f"{n}_rmse_mV" for n in ("equation", "last_voltage", "resistance")]
    wrong = [] if close(said["resistance_ohm"], ohm) else ["resistance"]
    listed = table(out / "comparison_visits.csv")
    wrong += [f"visit {r}" for r in listed if not all(close(r[n], s) for n, s in zip(names, score[r["unit"], r["visit"], r["offset"]]))]
    wrong += ["number of visits"] if len(listed) != sum(len(g) == 3 for g in groups) else []
    whole = table(out / "comparison_cells.csv")
    wrong += [f"cell {r}" for r in whole if r["status"] != "unusable" and not all(close(r[n], s) for n, s in zip(names, score[r["unit"],]))]
    wrong += ["list of cells"] if [r["unit"] for r in whole] != planned else []
    used = [u for u in planned if (u,) in score and all(math.isfinite(e[0]) for e in groups[u,])]
    failed = sum((u,) in score for u in planned) - len(used)
    counts = (len(planned), len(used), len(planned) - len(used) - failed, failed)
    wrong += ["counts"] if counts != tuple(said[f"cells_{k}"] for k in ("planned", "compared", "unusable", "forecast_failed")) else []
    covered = {r["unit"]: r["covered"] for r in table(out / "units.csv")}
    wrong += ["covered"] if any(r["covered"] != covered[r["unit"]] for r in whole) else []
    for lab, (hits, n) in said["covered_by_laboratory"].items():
        mine = [r["covered"] == "true" for r in whole if r["laboratory"] == lab]
        wrong += [f"laboratory {lab}"] if (sum(mine), len(mine)) != (hits, n) else []
    q = t_quantile(1 - 0.05 / 6, len(used) - 1)
    for j, name in ((1, "last_voltage"), (2, "resistance")):
        d = [score[u,][0] - score[u,][j] for u in used]
        mean = math.fsum(d) / len(d)
        half = q * math.sqrt(math.fsum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))
        mine = mean, mean - half, mean + half
        wrong += [f"interval {name}"] if not all(close(a, b) for a, b in zip(said[name]["difference_mV"], mine)) else []
        wrong += [f"decision {name}"] if said[name]["equation_better"] != (failed == 0 and mean + half < 0) else []
    print(*wrong[:10], f"{path.stem}: {len(listed)} visits by offset, {len(whole)} cells and 2 intervals computed again, {len(wrong)} differ", sep="\n")
    return not wrong


if __name__ == "__main__":
    sys.exit(not recheck(Path(sys.argv[1])))
