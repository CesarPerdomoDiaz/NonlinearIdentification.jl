"""Read-only post-score verification of the committed synthetic panel."""
from bisect import bisect_right
from csv import DictReader
from math import comb, fsum, hypot, sqrt
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"servo_batch"))
import check_fabricated as ref
from check_fabricated import METHOD, KNOTS, digest, law, near, replay, stats, table


def audit(path):
    # A vault is admissible only after scoring and the recorded receipt.
    receipt = "8ad8895db9dd0bce89f228d0b67f17e44bafe45ea2ddf1ba5ff8677872f3c379"
    assert digest((path/"7-score.tsv").read_bytes()) == receipt
    reg = digest((HERE/"registration.tsv").read_bytes())
    commit = "768c6ae321da5bff0e51b6f7bc2f57846839bd37"
    ref.ROOT = digest(f"servo-run-v1\t{commit}\t{reg}\n".encode("ascii"))
    pin = ref.handoff(path)
    assert pin == receipt
    def results(label):
        with (path/"results"/(label+".tsv")).open(encoding="ascii", newline="") as f:
            return list(DictReader(f, delimiter="\t"))
    def packet(tag, stem):
        return table((path/tag/(stem+".tsv")).read_bytes())
    panel, = results("panel")
    assert panel["scope"]=="registered"
    assert panel["devices"]=="16"
    scores = {(r["unit"],r["arm"],r["method"]):r for r in results("runs")}
    assert len(scores)==320
    successes, checked = 0, 0
    for number in range(1,17):
        unit = f"u{number:02d}"
        b,d,c,s,w,scale,n = map(float, packet("secret",unit+".parameters")[1][2:9])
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
                true = (b+d*v)*v+(c+s/(1+(v/w)**n))*v/hypot(v,scale)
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
    assert int(panel["successes"]) == successes and checked == 76800
    assert (panel["criterion"] == "criterion_met") == (successes >= 12)
    numerator = sum(comb(16, i) for i in range(successes,17))
    assert int(panel["exact_numerator"]) == numerator
    assert int(panel["exact_denominator"]) == 65536
    near(panel["one_sided_p"], numerator/65536)
    print("issued pairs", checked, "scalar checks", ref.CHECKS, "successes", successes)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("use -I -B verify_scored.py VAULT without -O")
    audit(Path(sys.argv[1]).resolve())
