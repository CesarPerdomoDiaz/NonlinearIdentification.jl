"""Independent arithmetic checks on the two fabricated aliases only."""
from bisect import bisect_right
from csv import DictReader
from math import ceil, exp, fsum, hypot, isclose, sqrt, tanh
from pathlib import Path
import re
import sys
from blind_pack import digest, receive, manifest

ROOT = digest(b"servo development fixture only")
METHOD = ("viscous", "dry", "weakening", "table", "signed")
KNOTS = (.045, .115, .22, .38, .66, 1.05, 1.55, 2.35)
STAGES = ("prepare", "fit", "commit", "release", "issue", "compare", "score")
CHECKS = 0


def near(x, y):
    global CHECKS
    assert isclose(float(x), float(y), abs_tol=2e-10, rel_tol=1e-10), (x, y)
    CHECKS += 1


def table(data):
    return [s.split("\t") for s in data.decode("ascii").splitlines()]


def handoff(path):
    previous, pins = ROOT, {}
    for i, stage in enumerate(STAGES, 1):
        content = (path/f"{i}-{stage}.tsv").read_bytes()
        header, *pairs = table(content)
        assert header == ["servo-stage-v1", stage, ROOT, previous]
        pins.update(pairs)
        previous = digest(content)
    for tag in ("train", "fixed"):
        parent = ROOT if tag == "train" else pins["pyfit"]
        receive(path/tag, tag, pins[tag], parent)
        try:
            receive(path/tag, tag, pins[tag], pins["results"])
        except ValueError:
            pass
        else:
            raise AssertionError("incorrect parent accepted")
    for tag, parent in (("pyfit", "train"), ("pyissue", "fixed")):
        files = {f.name: f.read_bytes() for f in (path/tag).iterdir() if f.name != "manifest.tsv"}
        assert digest(manifest(tag, pins[parent], files)) == pins[tag]
    for tag, pin in pins.items():
        doc = (path/tag/"manifest.tsv").read_bytes()
        assert digest(doc) == pin
        header, *rows = table(doc)
        assert header[:2] == ["servo-pack-v1", tag]
        for name, h in rows:
            assert re.fullmatch(r"[a-zA-Z0-9_.-]+\.tsv", name)
            assert digest((path/tag/name).read_bytes()) == h
    return previous


def law(name, p):
    if name == "viscous":
        return lambda v: p[0]*v
    if name in ("dry", "weakening"):
        def force(v):
            shoulder = p[3]*exp(-(v/p[4])**2) if name == "weakening" else 0
            return v*(p[0]+abs(v)*p[2])+(p[1]+shoulder)*tanh(v/.045)
        return force
    # Analytic box integral via truncated linear basis on positive speeds.
    x = (0.,)+KNOTS
    y = (0.,)+p
    slopes = [(b-a)/(d-c) for a,b,c,d in zip(y,y[1:],x,x[1:])]+[0.]
    jumps = [b-a for a,b in zip(slopes,slopes[1:])]
    def averaged(v):
        if v < 0:
            return -averaged(-v)
        value = slopes[0]*v
        for knot, jump in zip(KNOTS,jumps):
            if knot >= v+.02:
                break
            value += jump*((v-knot) if v-knot >= .02 else (v+.02-knot)**2/.08)
        return value
    return averaged


def replay(force, y, u):
    q = list(y[:2])
    for prior, act in zip(u,u[1:]):
        old, now = q[-2:]
        lo, hi = -1.5, 1.5
        for _ in range(55):
            mid = (lo+hi)/2
            g = 2500*(mid-2*now+old) + 8*now + force(25*(mid-old)) - (prior+act)/2
            if g > 0:
                hi = mid
            else:
                lo = mid
        q.append(mid)
    return q[2:]


def stats(row, prefix, predicted, actual):
    assert len(predicted) == len(actual)
    errors = [a-b for a,b in zip(predicted, actual)]
    n = len(errors)
    ordered = sorted(map(abs,errors))
    rms = sqrt(fsum(e*e for e in errors)/n)
    for name,value in zip(("rmse","bias","peak","p95"),
                          (rms,fsum(errors)/n,ordered[-1],ordered[ceil(.95*n)-1])):
        near(row[prefix+"_"+name], value)
    return rms


def audit(name):
    assert re.fullmatch(r"check-[1-9][0-9]*", name)
    folder = Path(__file__).resolve().parent/name
    path = folder/"fabricated"
    assert not folder.is_symlink() and not path.is_symlink()
    pin = handoff(path)
    def results(label):
        with (path/"results"/(label+".tsv")).open(encoding="ascii", newline="") as f:
            return list(DictReader(f, delimiter="\t"))
    def packet(tag, stem):
        return table((path/tag/(stem+".tsv")).read_bytes())
    panel, = results("panel")
    assert panel["scope"]=="fabricated" and panel["criterion"]=="no_verdict"
    assert panel["devices"]=="2"
    scores = {(r["unit"],r["arm"],r["method"]):r for r in results("runs")}
    assert len(scores)==40
    successes, checked = 0, 0
    for unit in ("dev1","dev2"):
        laws = {r[0]:law(r[0], tuple(map(float,r[1:]))) for r in packet("fit",unit+".laws")[1:]}
        states = packet("secret",unit+".states")[1:]
        speeds = [float(r[4]) for r in states]
        speeds.extend(float(v) for r in states if r[5]!="NA" for v in r[5].split(","))
        assert len(speeds)==982+978*8
        vmax = max(map(abs,speeds))
        train = packet("train",unit+".training")[1:]
        for row in results("support"):
            if row["unit"]!=unit:
                continue
            near(row["V_device"],vmax)
            y = [float(r[2]) for r in train if r[0]==row["run"]]
            bins = [0]*9
            for old,nxt in zip(y[5:-2],y[7:]):
                bins[bisect_right(KNOTS,abs((nxt-old)/.04))] += 1
            assert bins==[int(row[f"bin{k}"]) for k in range(1,10)]
        f_errors = {}
        for method in METHOD:
            main = []
            for r in results("grid"):
                if (r["unit"],r["method"])!=(unit,method):
                    continue
                i = int(r["index"])
                v = i/25 if r["grid"]=="main" else vmax*(1+i/10)
                true = (.28+.08*v)*v+(.25+.55/(1+25*v*v))*v/hypot(v,.040)
                val = laws[method](v)
                near(r["speed"],v)
                near(r["force_N"],val)
                near(r["truth_N"],true)
                near(r["power_W"],v*val)
                if r["grid"]=="main":
                    main.append((val-true)**2)
            assert len(main)==30
            f_errors[method]=sqrt(fsum(main)/30)
        q_errors = {}
        for j,arm in enumerate("ABCD",1):
            ident = f"{unit}p{j}"
            rows = packet("secret",ident+".target")[1:]
            q,v,y = [[float(r[i]) for r in rows] for i in (1,2,3)]
            u = [float(r[4]) for r in rows[:-1]]
            issued = packet("issued",ident+".issued")[1:]
            for method in METHOD:
                row=scores[unit,arm,method]
                values=[r for r in issued if r[0]==method]
                assert [int(r[1]) for r in values]==list(range(8,len(y)+6))
                z = [float(r[2]) for r in values]
                a = [float(r[3]) for r in values]
                checked += len(z)
                assert a[0]==u[1]
                err=stats(row,"measured",z,y[2:])
                stats(row,"latent",z,q[2:])
                stats(row,"force",a[1:],u[2:])
                off = replay(laws[method],y,u)
                offline = stats(row,"logged",off,y[2:])
                stats(row,"logged_latent",off,q[2:])
                near(row["closed_minus_logged_rmse"],err-offline)
                near(row["closed_logged_distance"],sqrt(fsum((s-t)**2 for s,t in zip(z,off))/len(z)))
                for item,signal in (("issued_sat",a[1:]),("observed_sat",u[2:])):
                    near(row[item],sum(abs(f)==7.5 for f in signal)/len(signal))
                if arm=="B":
                    q_errors[method]=err
            origin, = (r for r in results("origin") if r["plan"]==ident)
            near(origin["position_error"],y[1]-q[1])
            near(origin["mean_velocity_error"],50*((y[1]-q[1])-(y[0]-q[0])))
            assert int(origin["outside"])==sum(abs(x)>vmax for x in v[2:])
        fd,fg = f_errors["dry"],f_errors["weakening"]
        qd,qg,qt,qf = (q_errors[m] for m in METHOD[1:])
        m = (.8*fd-fg,fd-fg-.020,.8*qd-qg,qd-qg-.00050,min(qt,qf)+.00050-qg)
        row, = (r for r in results("devices") if r["unit"]==unit)
        for label,value in zip(("force_fraction","force_absolute","position_fraction",
                                "position_absolute","table_allowance"),m):
            near(row[label],value)
        assert (row["success"]=="true")==all(v>=0 for v in m)
        successes += all(v>=0 for v in m)
    assert int(panel["successes"])==successes and checked==9540
    print(name, "fabricated pairs", checked, "scalar metric checks",CHECKS,"receipt",pin)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit("use -B check_fabricated.py check-N without -O")
    audit(sys.argv[1])
