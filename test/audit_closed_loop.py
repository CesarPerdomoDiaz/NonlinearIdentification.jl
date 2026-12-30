"""Verify every count, marginal interval and documented paired comparison.

Run after the three replays. Only summary tables and paired decisions enter
this script. No random generation, tuning, or experiment code is imported.
"""
from pathlib import Path
import csv
import re
from statistics import NormalDist
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
LOG = ROOT / "outputs" / "closed_loop"
RATES, PAIRS = [], []
Z = NormalDist().inv_cdf(.975)


def interval(k, n):
    # Invert the binomial score inequality, then check against SciPy.
    p, zz = k/n, Z**2
    centre = (k + zz/2)/(n+zz)
    half = Z*np.sqrt(k*(1-p)+zz/4)/(n+zz)
    ci = (0. if k == 0 else centre-half), (1. if k == n else centre+half)
    other = binomtest(int(k), n).proportion_ci(.95, method="wilson")
    assert_allclose(ci, other, atol=2e-15, rtol=0)
    return 100*np.array(ci)


def rate(seed, cell, method, case, hits, gate="descriptive"):
    n = 256 if seed in (20270202, 20270211) else 512
    a, b = interval(hits, n)
    result = {"descriptive": "", "null": .02 <= hits/n <= .08, "power": hits/n >= .8}[gate]
    case = {"+0.1 linear": "linear +0.1", "+.2": "quadratic +0.2"}.get(case, case)
    RATES.append([seed, cell, method, case, hits, n, 100*hits/n, a, b, gate, result])


def pair(seed, cell, label, left, right, discord=None):
    v = left.astype(int) - right
    wins, losses = int(sum(v > 0)), int(sum(v < 0))
    n = len(v)
    if discord is not None:
        assert wins + losses == discord, (seed, cell, label, wins, losses, discord)
    se = v.std(ddof=1)/np.sqrt(n)
    assert_allclose(se, np.sqrt(((wins+losses)/n-v.mean()**2)/(n-1)), atol=1e-14)
    PAIRS.append([seed, cell, label, n, wins, losses, 100*v.mean(), 100*se])
    return wins, losses, 100*v.mean(), 100*se


def printed(seed, cell, label, change, se):
    # The original scripts print rates and SEs, sometimes to just eight
    # places. Recover integer discordances and require exact feasibility.
    n = 512
    delta = round(n*change)
    count = round(n*((n-1)*se**2 + (delta/n)**2))
    assert abs(delta) <= count <= n and (count+delta) % 2 == 0
    exact = np.sqrt((count/n-(delta/n)**2)/(n-1))
    assert_allclose([change, se], [delta/n, exact], atol=5.1e-9, rtol=0)
    PAIRS.append([seed, cell, label, n, (count+delta)//2, (count-delta)//2,
                  100*delta/n, 100*exact])


def file(study):
    return (LOG / ("feedback_"+study+".py.txt")).read_text(encoding="utf-8")


def numbers(s):
    return np.array([float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", s)])


def arrays(s):
    return [numbers(m) for m in re.findall(r"\[[\d\[\]\s.e+-]+\]", s)]


def table(doc, columns, pattern):
    lines = (DOC / (doc+".md")).read_text(encoding="utf-8").splitlines()
    rows = [[x.strip() for x in line.strip("|").split("|")] for line in lines
            if line.startswith("| ") and re.match(pattern, line[2:])]
    return [r for r in rows if len(r) == columns]


def archive(seed):
    with np.load(LOG / f"{seed}.npz", allow_pickle=False) as data:
        return dict(data)


def reference():
    # Earlier fixed-vector controls use a +.1 input coefficient shift
    # (timing uses truth only). They are separate from the quadratic study.
    native = list(csv.reader((LOG/"reference_native.csv").read_text().splitlines()))
    assert len(native) == 12
    oracle = arrays(file("noise_oracle"))
    timing = numbers(file("noise_timing").split("\n", 1)[1]).reshape(3, 9)
    global_shift = arrays(file("reference_test"))
    blocked = arrays(file("blocks"))
    for i, row in enumerate(native):
        values = np.array(row[1:], float)
        if i < 5:
            fail, median, counts, se, _ = oracle[5*i:5*i+5]
            assert_array_equal(fail, [0,0])
            assert_array_equal(counts, values[:4])
            assert_allclose(median, values[4:], rtol=0, atol=5.1e-9)
            assert_allclose(se, np.sqrt(counts/512*(1-counts/512)/512), rtol=0, atol=5.1e-9)
            cell = ("strong-4","strong-1","weak-4","weak-1","contaminated")[i]
            for j, k in enumerate(counts):
                rate(20270105, cell, ("whitened","white")[j//2], ("truth","+0.1 linear")[j%2], int(k))
        elif i == 5:
            counts, change, se = timing
            assert_array_equal(counts, values[:9])
            assert_allclose(np.r_[change,se], values[9:], rtol=0, atol=5.1e-9)
            for k, n in enumerate(counts):
                cell = ("clean","current","next")[k//3]
                method = ("rho.7","rho.8","rho.9")[k%3]
                rate(20270106, cell, method, "truth", int(n))
                printed(20270106, cell, method+" minus clean .8", change[k], se[k])
        else:
            local = i >= 9
            idx = (i-6) % 3
            if local:
                seed = 20270108
                cell = ("constant","reference-only","both")[idx]
                counts, change, se, _ = blocked[idx*4:idx*4+4]
                methods = ("global","blocked")
                label = "blocked minus global "
            else:
                seed = 20270107
                cell = ("strong","weak","contaminated")[idx]
                counts, change, se = global_shift[idx*3:idx*3+3]
                methods = ("global","oracle")
                label = "global minus oracle "
            assert_array_equal(counts, values[:4])
            assert_allclose(np.r_[change,se], values[4:], rtol=0, atol=5.1e-9)
            for j, k in enumerate(counts):
                case = ("truth","+0.1 linear")[j%2]
                gate = ("null","power")[j%2] if local and j >= 2 else "descriptive"
                rate(seed, cell, methods[j//2], case, int(k), gate)
                if j < 2:
                    printed(seed, cell, label+case, change[j], se[j])
    assert len(RATES) == 53


def early():
    # The native replay asserts the frozen tables internally, this comparison
    # uses the actual current Python and Julia reports independently.
    native = list(csv.reader((LOG/"actuator_native.csv").read_text().splitlines()))
    assert len(native) == 12
    scores = ["clip1", "clip.5", "filtered", "std-max"]
    names = (["raw", "raw+1", "clip1", "clip1+1", "clip.5", "clip.5+1"],
             ["clip1", "clip.5", "max", "sum", "std-max"], scores)
    for k, study in enumerate(("saturation", "aggregate", "memory")):
        seed = 20270120 + k
        methods = names[k]
        chunks = re.split(r"^(?:0\.35|1\.0) (?:shared|stationary sensor)$" if k != 2
                          else r"^(?:shared|stationary) (?:0\.0|0\.75)$", file(study), flags=re.M)[1:]
        assert len(chunks) == 4
        for i, chunk in enumerate(chunks):
            row = native[4*k+i]
            assert row[:2] == [("clip", "aggregate", "memory")[k], str(i+1)]
            values, diffs, *extra = arrays(chunk)
            assert_array_equal(values, np.array(row[3:3+len(values)], int))
            changes, ses = np.concatenate([a.reshape(2, -1) for a in [diffs, *extra]], axis=1)
            assert_allclose(np.r_[changes, ses], np.array(row[3+len(values):], float), rtol=0, atol=5.1e-9)
            if k == 2:
                assert row[2] == "512" and "pilot lag 0 512 " in chunk
                cell = ("shared", "stationary")[i//2] + ("-p0", "-p.75")[i%2]
            else:
                cell = ("shared", "stationary")[i%2] + ("-sd.35", "-sd1")[i//2]
            counts = values.astype(int).reshape(-1, len(methods))
            for j, line in enumerate(counts):
                for method, count in zip(methods, line):
                    case = ["truth", "+.2", "request-truth", "request-+.2"][j]
                    gate = ("null", "power")[j%2] if j < 2 else "descriptive"
                    rate(seed, cell, method, case, count, gate)
            for j, (change, se) in enumerate(zip(changes, ses)):
                if j >= len(methods):
                    label = methods[j-len(methods)]+" request minus applied at truth"
                else:
                    label = methods[j]+" minus "+methods[j%2 if k == 0 else 0]
                printed(seed, cell, label, change, se)

    # Native reference matrices from DwellControl.validate (88 counts).
    match = [[27,22,23,25, 412,469,48,360, 27,22,23,25, 33,26,35,39, 249,214,392,389],
             [25,20,27,26, 492,425,37,452, 25,20,27,26, 34,30,58,54, 261,179,466,464]]
    dwell = [[28,18,28,26,33,21,33,34], [26,15,29,30,60,49,62,69], [27,21,27,29,103,76,101,112],
             [35,26,23,23,37,28,54,53], [30,26,28,28,71,52,94,104], [21,27,22,22,139,85,134,141]]
    a = file("effect_size").split("pilot ratio ")[1:]
    assert len(a) == 2
    for i, block in enumerate(a):
        cell = ("shared", "stationary")[i]
        rms, counts, *effects = arrays(block)
        summary = numbers(block.splitlines()[0])
        assert_allclose(summary, ([6.93483,.05285,.00770,.05342,1.01088],
                                  [6.31186,.05382,.00860,.05431,1.00905])[i], rtol=0, atol=5.01e-6)
        assert abs(rms[2]/rms[0]-1) <= .05
        assert_array_equal(counts, match[i])
        for j, line in enumerate(counts.astype(int).reshape(5, 4)):
            for method, count in zip(scores, line):
                case = ("p0-truth", "p0-+.2", "p.75-truth", "p.75-+.2", "p.75-matched")[j]
                rate(20270124, cell, method, case, count, ("null","power","null","power","descriptive")[j])
        for k, (change, se) in enumerate(zip(effects[::2], effects[1::2])):
            for m, diff, err in zip(scores, change, se):
                printed(20270124, cell, m+" matched minus "+("p0", "p.75")[k], diff, err)
    for i, block in enumerate(file("dwell").split(" RMS ")[:-1]):
        counts = arrays(block)[0]
        assert_array_equal(counts, dwell[i])
        cell = ("shared", "stationary")[i//3] + ("-1", "-3", "-12/15")[i%3]
        for j, line in enumerate(counts.astype(int).reshape(2, 4)):
            for method, count in zip(scores, line):
                rate(20270125, cell, method, ("truth","+.2")[j], count, ("null","power")[j])
        rms, sat, diff, se = numbers(file("dwell").split(" RMS ")[i+1].splitlines()[0])
        assert_allclose(rms, [.00756,.01472,.02383,.00847,.01528,.02420][i], rtol=0, atol=5.01e-6)
        assert_allclose(sat*100, [5.07,4.54,2.45,5.07,4.55,2.46][i], rtol=0, atol=.00501)
        printed(20270125, cell, "filtered minus iid", diff, se)
    assert len(RATES) == 293

def ranges(doc, cols):
    rows = table(doc, cols, r"\d+ \| \d+\.\d+–")
    seen = set()
    for row in rows:
        for i in range(0, cols, 2):
            k = int(row[i])
            seen.add(k)
            assert_allclose(interval(k, 512), numbers(row[i+1]), rtol=0, atol=.005001)
    return seen


def budgets():
    for seed, expected in (
        (20270126, np.repeat([[25,53],[28,131],[27,175],[30,371]], 2, axis=0)),
        (20270127, np.array([[28,26,29,26],[28,26,29,26],[23,21,24,22],[23,21,25,22],
                             [32,26,67,21],[32,26,67,21],[29,28,40,27],[28,28,40,27]]))):
        data = archive(seed)
        bits = data["bits"]
        counts = bits.sum(axis=0)
        assert_array_equal(counts, expected)
        slow = seed == 20270127
        names = ["S", "M"] if slow else ["F"]
        if slow:
            assert set(counts.ravel()) == ranges("feedback_budget", 4)
            printed = table("feedback_budget", 7, "(Shared|Stationary)")
            assert len(printed) == 4
            for c, row in enumerate(printed):
                pairs = [[int(v) for v in cell.split("/")] for cell in row[2:6]]
                assert_array_equal(pairs, counts[2*c:2*c+2, [0, 2, 1, 3]].T)
            assert_allclose(data["edge_rms"][:, 0],
                            [[.009170,.000957],[.042622,.002435],[.026820,.001526],[.049014,.002704]],
                            atol=5.01e-7, rtol=0)
        else:
            assert_allclose(data["rms"].ravel(), [.007655471258118801,.007655471258118587,
                .008551408178224775,.008551408178224572,.02373238944660232,.023732389446562377,
                .024100361585378472,.024100361585339132], atol=1e-15, rtol=0)
            assert_array_equal(data["saturated"].ravel(),
                np.repeat([.05101366635769774,.05101366635769774,.024116817840748588,.024143714689265537],2))
            intervals = table("feedback_budget", 4, "(Shared|Stationary)")
            assert len(intervals) == 4
            for row, values in zip(intervals, counts[::2]):
                for text, value in zip(row[2:], values):
                    assert_allclose(interval(value, 512), numbers(text), rtol=0, atol=.005001)
        for c, line in enumerate(counts):
            for j, k in enumerate(line):
                name = names[j%len(names)]
                dep = int(j >= len(names))
                rate(seed, c+1, name, ("truth","+.2")[dep], k,
                     "descriptive" if name == "M" else ("null","power")[dep])
                if c % 2 == 0:
                    expected_diff = int(slow and ((c, j) in ((2, 2), (6, 0))))
                    pair(seed, f"{c+1}-{c+2}", name+(" truth"," +.2")[dep],
                         bits[:, c, j], bits[:, c+1, j], expected_diff)
        print(seed, "boundary RMS at 1 and 84", data["edge_rms"][:, 0].tolist(),
              "lag zero per cell", data["lag_zero"].ravel().tolist())

    data = archive(20270129)
    bits = data["bits"]
    counts = bits.sum(axis=0)
    expected = table("feedback_pilot", 9, r"\d+ \| \d+ \| \d+ \|")
    assert_array_equal(counts, np.array([row[1:] for row in expected], int))
    assert set(counts.ravel()) == ranges("feedback_pilot", 6)
    calibration = table("feedback_pilot", 9, r"\d+ \| (1|12/15) \| (Shared|Stationary)")
    multiplier = data["multiplier"]
    assert_array_equal(archive(20270128)["multiplier"], multiplier)
    matched = multiplier*data["rms"][:, 1]
    ratio = matched/data["rms"][:, 0]
    assert np.all(abs(ratio-1) <= .05)
    obs = np.column_stack((multiplier, data["rms"], matched, ratio))
    target = np.array([row[4:] for row in calibration], float)
    for j in range(5):
        assert_allclose(obs[:, j], target[:, j], rtol=0, atol=5.01e-6 if j in (0,4) else 5.01e-8)
    paired = table("feedback_pilot", 6, r"\d+ \| -?\d+\.\d+ \(")
    assert len(paired) == 8
    for c, line in enumerate(counts):
        names = ("F","S","M","F","S","M","S*","M*")
        for j, (name, k) in enumerate(zip(names, line)):
            case = "truth" if j < 3 else "+.2" if j < 6 else "matched"
            gate = ("null" if j < 3 else "power") if name in ("F", "S") else "descriptive"
            rate(20270129, c+1, name, case, k, gate)
        for text, (a, b) in zip(paired[c][1:], ((4,3),(6,4),(4,5),(6,7),(6,3))):
            delta, se, count = numbers(text)
            calculated = pair(20270129, c+1, names[a]+" minus "+names[b],
                              bits[:, c, a], bits[:, c, b], count)
            assert_allclose(calculated[2:], [delta, se], rtol=0, atol=.005001)
    print("20270129 achieved S*/F", ratio.tolist())


def projections():
    data = archive(20270131)
    bits = data["bits"]
    rows = table("weighted_pilot", 6, r"\d+ \| [FSM] \|")
    scalar = (ROOT / "test" / "weighted_cosines.txt").read_text(encoding="utf-8").splitlines()
    assert len(rows) == len(scalar) == 24
    for i, row in enumerate(rows):
        c, k = divmod(i, 3)
        assert row[:2] == [str(c+1), "FSM"[k]]
        source = scalar[i].split()
        assert row[:2] == source[:2]
        assert_array_equal(bits[:, c, k].sum(axis=0), np.array(source[2:5], int))
        assert_allclose(data["cosine"][c, k], float(source[5]), atol=1e-8, rtol=0)
        assert_allclose(data["cosine"][c, k], float(row[2]), atol=5.01e-6, rtol=0)
        for j, text in enumerate(row[3:]):
            n = bits[:, c, k, j].sum()
            value, lo, hi = numbers(text)
            assert value == n
            assert_allclose(interval(n, 512), [lo, hi], atol=.005001, rtol=0)
            gate = ("null","power","descriptive")[j] if k != 2 else "descriptive"
            rate(20270131, c+1, row[1], ("truth","+.2","direct")[j], n, gate)
        if c % 2 == 0:
            pair(20270131, f"{c+1}-{c+2}", row[1], bits[:, c, k, 1], bits[:, c+1, k, 1], 0)
    print("20270131 max cosine delta vs scalar reference",
          abs(data["cosine"].ravel()-np.array([float(x.split()[5]) for x in scalar])).max())
    bits = archive(20270201)["bits"]
    rows = table("paired_studies", 5, r"\d+ \| [FS] \|")
    assert len(rows) == 16
    for i, row in enumerate(rows):
        c, k = divmod(i, 2)
        assert row[:2] == [str(c+1), "FS"[k]]
        matrix = bits[:, c, k]
        assert_array_equal(matrix.sum(axis=0), numbers(" ".join(row[2:4])))
        names = ["SK", "QK", "SR", "QR"]
        for j, n in enumerate(matrix.sum(axis=0)):
            rate(20270201, c+1, row[1]+"-"+names[j%4], ("truth","+.2")[j//4], n, ("null","power")[j//4])
            if c % 2 == 0 and j >= 4:
                pair(20270201, f"{c+1}-{c+2}", row[1]+"-"+names[j-4], matrix[:, j],
                     bits[:, c+1, k, j], int(c==6 and k==1 and j in (4,5)))
        for (a, b), d in zip(((0,1),(2,3),(2,0),(3,1)), numbers(row[4])):
            pair(20270201, c+1, row[1]+" "+names[a]+" minus "+names[b],
                 matrix[:, a+4], matrix[:, b+4], d)
    for k, endpoints in ((126, [21.08,28.52]), (484,[92.21,96.19]), (278,[49.97,58.56])):
        assert_allclose(interval(k, 512), endpoints, rtol=0, atol=.005001)


def stress():
    bits = archive(20270202)["bits"]
    rows = table("sensor_boundary", 5, r"(Changing \(5\)|Stationary \(7\)) \|")
    assert len(rows) == 10
    for i, row in enumerate(rows):
        c, j = divmod(i, 5)
        for alt in (0, 1):
            n = bits[:, c, j+5*alt].sum()
            value, lo, hi = numbers(row[alt+2])
            assert n == value
            assert_allclose(interval(n, 256), [lo, hi], atol=.005001, rtol=0)
            rate(20270202, 5+2*c, row[1], ("truth","+.2")[alt], n, ("null","power")[alt])
    for c in (0, 1):
        for j, (a, b) in enumerate(((7,6),(8,6),(9,6),(9,5))):
            result = pair(20270202, 5+2*c, ("B-R","C-R","BC-R","BC-K")[j],
                          bits[:, c, a], bits[:, c, b])
            expected = [[108,1,41.80,3.14],[4,0,1.56,.78],[109,1,42.19,3.14],[0,0,0,0]]
            assert_allclose(result, expected[j] if c == 0 else np.zeros(4), atol=.005001, rtol=0)

    assert_allclose(archive(20270130)["beta"][6, 0],
                    [.002167717516033558,.004302071371243642,.18830827236439035], atol=1e-12, rtol=0)
    data = archive(20270211)
    bits = data["bits"]
    rows = table("assignment_results", 6, r"(Clean|Negative|Positive)")
    assert len(rows) == 45
    for i, row in enumerate(rows[:20]):
        n = bits[:, i].sum()
        assert n == int(row[2])
        assert_allclose(interval(n, 256), numbers(row[4]), atol=.005001, rtol=0)
        rate(20270211, 7, row[1], row[0], n, "null" if i < 6 else "power" if i >= 18 else "descriptive")
    moments = table("assignment_results", 5, r"(Clean|Negative|Positive) \|")
    assert len(moments) == 12
    for i, row in enumerate(moments):
        mean, se = data["moments"].flat[i], data["se"].flat[i]
        assert_allclose([mean, se], np.array(row[2:4], float), rtol=0, atol=5.01e-7)
        arm, method = divmod(i, 4)
        if method:
            target = (0., 1., -1.)[arm]*.6*(2/np.pi)**1.5 if method == 1 else 0.
            assert abs(mean-target) <= 4*se
    pairs = [(off+a,off+b) for off in (0,6,12) for a,b in ((1,0),(3,2),(3,4),(3,5))]
    pairs += [(off+i,i) for off in (6,12) for i in range(6)] + [(19,18)]
    for row, (a,b) in zip(rows[20:], pairs):
        computed = pair(20270211, 7, row[0]+" "+row[1], bits[:, a], bits[:, b])
        assert_allclose(computed, np.array(row[2:], float), rtol=0, atol=.005001)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O")
    reference()
    early()
    budgets()
    projections()
    stress()
    assert len(RATES) == 645
    assert len(PAIRS) == 324
    assert len({tuple(row[:4]) for row in RATES}) == len(RATES)
    assert len({tuple(row[:3]) for row in PAIRS}) == len(PAIRS)
    # Count distinct method-setting screens, not independent samples.
    expected = {20270108: (3,3), 20270120: (24,8), 20270121: (20,8), 20270122: (16,4),
                20270124: (16,5), 20270125: (24,0), 20270126: (8,0), 20270127: (8,0),
                20270129: (16,0), 20270131: (16,4), 20270201: (64,12),
                20270202: (10,8), 20270211: (6,2)}
    for seed in sorted(set(row[0] for row in RATES)):
        rows = [r for r in RATES if r[0] == seed]
        totals = []
        for gate in ("null", "power"):
            flags = [r[-1] for r in rows if r[-2] == gate]
            assert sum(flags) == expected.get(seed, (0,0))[gate == "power"]
            totals.append(f"{gate} {sum(flags)}/{len(flags)}")
        print(seed, len(rows), "rates", *totals, sum(p[0] == seed for p in PAIRS), "contrasts")
    for name, header, data in (
        ("closed_loop_rates", "seed,cell,method,candidate,hits,panels,rate_pct,lo95_pct,hi95_pct,gate,pass", RATES),
        ("closed_loop_pairs", "seed,cell,contrast,panels,gains,losses,change_pp,se_pp", PAIRS)):
        path = LOG / (name+".csv")
        with path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file, lineterminator="\n").writerows([header.split(","), *data])
        with (DOC / path.name).open(newline="", encoding="utf-8") as src:
            expected_rows = list(csv.reader(src))
        with path.open(newline="", encoding="utf-8") as src:
            rows = list(csv.reader(src))
        assert rows[0] == expected_rows[0]
        # Counts, labels and decisions must match literally. Only derived
        # percentages and their sampling errors admit last-bit variation.
        float_fields = {6, 7, 8} if name == "closed_loop_rates" else {6, 7}
        for actual, expected_row in zip(rows[1:], expected_rows[1:], strict=True):
            for j, (a, b) in enumerate(zip(actual, expected_row, strict=True)):
                if j in float_fields:
                    assert_allclose(float(a), float(b), rtol=0, atol=1e-12)
                else:
                    assert a == b, (name, j, a, b)
    print("Verified", len(RATES), "marginal rates and Wilson intervals,", len(PAIRS), "paired contrasts")
