"""Independent arithmetic for the two published, complete hidden-actuator tables only."""
import hashlib
from decimal import Decimal as D, localcontext, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
DEV = range(1, 21)
ARMS = ("saturation", "linear")
METHODS = ("linear", "package", "pem")
ENDS = ("free", "one_step")

# Transcribed from the tables in results.md. In each pair
# cell the first count is wins. The second is losses. Ties/incomplete must be zero.
ERRORS = {
    ("saturation","linear"):  "0.08282 0.16433 0.06829 0.13620",
    ("saturation","package"): "0.06276 0.12676 0.06346 0.12341",
    ("saturation","pem"):     "0.05235 0.10276 0.05053 0.09996",
    ("linear","linear"):      "0.06361 0.12559 0.06629 0.12945",
    ("linear","package"):     "0.10656 0.21045 0.07965 0.15829",
    ("linear","pem"):         "0.11159 0.21420 0.09071 0.17376",
}
PAIRS = {
    ("package","linear"): ((20,0),(20,0),(0,20),(0,20)),
    ("pem","linear"):     ((20,0),(20,0),(0,20),(0,20)),
    ("pem","package"):    ((20,0),(20,0),(9,11),(2,18)),
}
COST = {"linear":"0.86814 0.0706 84646", "package":"0.86968 0.1914 138345",
        "pem":"0.84071 9.14085 3205713"}
HEAD = {
    "fits": "device arm method status t1 t2 t3 a c b radius attempts rank solves transitions observations cap iterations f_calls g_calls convergence seconds bytes gc_seconds",
    "scores": "device arm method endpoint status n nfinite first_failed rmse p95 bias",
}
# Raw file digests from summarize.py. Neither that script nor any
# fit, generator or trajectory code is imported or executed.
HASH = {"fits":"af47fc83c047699d80a2620cb884961a9398e3be3581ea0c94e79dd8bcb5afdf",
        "scores":"dd710cf71c79993aa95ef1a2819dccb8c854df7819016e4cc247a3522ce32ba4"}


def require(test, info):
    if not test:
        raise ValueError(info)


def read(kind, keys):
    path = ROOT / (kind + ".tsv")
    require(not path.is_symlink() and path.is_file(), kind)
    data = path.read_bytes()
    raw = hashlib.sha256(data).hexdigest()
    canonical = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
    print(kind, "raw SHA-256", raw, "matches published", raw == HASH[kind])
    require(raw == HASH[kind] or canonical == HASH[kind], f"{kind} payload changed")
    header, *lines = data.decode("ascii").splitlines()
    fields = HEAD[kind].split()
    require(header.split("\t") == fields, (kind, "header"))
    rows = {}
    for i, line in enumerate(lines, 2):
        r = dict(zip(fields, line.split("\t"), strict=True))
        key = (int(r["device"]), r["arm"], r["method"])
        if kind == "scores":
            key += (r["endpoint"],)
        require(key not in rows and key in keys, (kind, i, "duplicate/unexpected key", key))
        require(r["status"] == "ok", (kind, key, r["status"]))
        rows[key] = r
    require(set(rows) == set(keys), (kind, "missing keys"))
    print(kind, len(rows), "distinct complete keys. Expected order", list(rows) == keys)
    return rows, raw == HASH[kind]


def median(values):
    seq = sorted(values)
    require(len(seq) in (20, 40), "wrong median denominator")
    n = len(seq) // 2
    return (seq[n-1] + seq[n]) / D(2)


def main():
    fk = [(d,a,m) for d in DEV for a in ARMS for m in METHODS]
    sk = [k+(e,) for k in fk for e in ENDS]
    fits, fh = read("fits", fk)
    scores, sh = read("scores", sk)
    problems = []
    midpoints = []
    if not (fh and sh):
        problems.append("Published digest matches only after newline normalization")
    diffs = []
    budget = 2500 * (386 - 2)
    for k,r in fits.items():
        require((r["attempts"],r["rank"],int(r["cap"])) == ("1","3",budget), (k,"work"))
        require(0 <= D(r["gc_seconds"]) <= D(r["seconds"]) and int(r["bytes"]) >= 0, (k,"cost"))
        t,v,w,z = (D(r[c]) for c in ("t1","t2","t3","radius"))
        require(all(q.is_finite() for q in (t,v,w,z)) and z >= 0, (k,"fit"))
        disc = t*t + 4*v
        radius = (abs(t)+disc.sqrt())/2 if disc >= 0 else (-v).sqrt()
        diffs.append(abs(radius-z))
        steps, obs = int(r["transitions"]), int(r["observations"])
        if k[2] == "pem":
            a,c,b = (D(r[q]) for q in ("a","c","b"))
            require(max(abs(a+c-t),abs(a*c+v),abs(b-w),abs(max(abs(a),abs(c))-z))
                    <= D("1e-10"), (k,"state translation"))
            require(r["solves"] == "NA" and r["convergence"] == "true", (k,"PEM status"))
            require(min(steps,obs) > 0 and steps+obs <= budget, (k,"callbacks"))
            for field in ("iterations","f_calls","g_calls"):
                require(r[field] == "NA" or int(r[field]) >= 0, (k,field))
        else:
            require((r["solves"],steps,obs) == ("1",0,0), (k,"LS work"))
            require(all(r[q]=="NA" for q in ("a","c","b","iterations","f_calls","g_calls","convergence")),
                    (k,"LS metadata"))
    require(max(diffs) < D("1e-10"), "pole radius inconsistency")
    print("Maximum pole discrepancy", f"{max(diffs):.3E}")
    for k,r in scores.items():
        require((r["n"],r["nfinite"],r["first_failed"]) == ("256","256","NA"), (k,"mask"))
        loss, q, bias = (D(r[c]) for c in ("rmse","p95","bias"))
        require(all(x.is_finite() for x in (loss,q,bias)) and loss >= abs(bias) and q >= 0, (k,"metrics"))
        # Rank 244 of 256 leaves at least 13 absolute errors at or above q.
        require(256*loss*loss >= 13*q*q, (k,"impossible nearest-rank p95"))
    print("Complete forecast slots implied by counts", sum(int(r["nfinite"]) for r in scores.values()))

    def check_cells(name, computed, target):
        print(name, *(str(x) for x in computed))
        for value,text in zip(computed,target.split(),strict=True):
            even = value.quantize(D(text),rounding=ROUND_HALF_EVEN)
            up = value.quantize(D(text),rounding=ROUND_HALF_UP)
            if even != up:
                midpoints.append((name,str(value),"ties-to-even",str(even),"half-up",str(up)))
            if D(text) not in (even,up):
                problems.append((name,str(value),"printed",text))

    for (arm,method),expected in ERRORS.items():
        values = [median(D(scores[d,arm,method,e][field]) for d in DEV)
                  for e in ENDS for field in ("rmse","p95")]
        check_cells((arm,method), values, expected)
    for (left,right),expected in PAIRS.items():
        decisions, gaps = [], []
        for arm in ARMS:
            for e in ENDS:
                errors = [D(scores[d,arm,left,e]["rmse"]) - D(scores[d,arm,right,e]["rmse"]) for d in DEV]
                decisions.append((sum(x<0 for x in errors),sum(x>0 for x in errors)))
                gaps.append(min(map(abs,errors)))
        print(left, "vs", right, "W/L", decisions, "min absolute gaps", *gaps)
        if tuple(decisions) != expected:
            problems.append((left,right,decisions))
    for method in METHODS:
        rows = [r for k,r in fits.items() if k[2]==method]
        cost = [max(D(r["radius"]) for r in rows), median(1000*D(r["seconds"]) for r in rows),
                median(D(r["bytes"]) for r in rows)]
        check_cells(method, cost, COST[method])
    peak = max(int(r["transitions"])+int(r["observations"]) for k,r in fits.items() if k[2]=="pem")
    print("Maximum PEM callback count", peak, "cap", budget)
    if peak != 249601:
        problems.append(("peak",peak))
    for item in midpoints:
        print("DISPLAY ONLY",item)
    for item in problems:
        print("CHECK",item)
    print("Discrepancies",len(problems))
    return int(bool(problems))


if __name__ == "__main__":
    with localcontext() as context:
        context.prec = 60
        raise SystemExit(main())
