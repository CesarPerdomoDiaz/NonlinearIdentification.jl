"""Independent verification of lag selection on development data only.

Reduce [X y] to R by orthogonal transformations. Refit every possible next
support in those 32 rows, including the transformed residual coordinate.
This checks greedy choices without implementing a second incremental FROLS.
"""
from pathlib import Path
import csv
import hashlib
import tomllib
import sys
from contextlib import nullcontext

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = tomllib.loads((HERE / "targets.toml").read_text())


def load():
    path = HERE / "reelout_01_55.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == REFERENCE["sha256_csv"]
    by_cycle = {c: [] for c in range(1,56)}
    with path.open() as f:
        for r in csv.DictReader(f):
            by_cycle[int(r["cycle"])].append([r["kite_actual_steering"],
                r["airspeed_apparent_windspeed"],r["kite_heading"]])
    return [np.asarray(rows,dtype=float).T for rows in by_cycle.values()]


def frame(record,guard=10,variant="raw",lag=0,ablate=False):
    s,v,psi = record
    shift = int(variant=="delayed_steering")
    assert guard >= 10+shift
    v = v[guard-lag:len(v)-lag]
    columns = {"v": v}
    for d in range(1,11):
        u = s[guard-d-shift:len(s)-d-shift]/100
        columns[f"v*s{d}"] = v*u
        if not ablate:
            columns[f"v*s{d}*abs(s{d})"] = v*u*np.abs(u)
        columns[f"s{d}"] = u
    y = np.diff(np.unwrap(psi))*10
    if variant=="smooth":
        y = (y[:-1]+y[1:])/2
        y = y[guard-2:]
    else:
        y = y[guard-1:]
    return list(columns),np.column_stack([*columns.values(),y])


def reference(data,guard=10,variant="raw",lag=0,ablate=False,end=40,budget=8):
    frames = [frame(x,guard,variant,lag,ablate) for x in data]
    labels = frames[0][0]
    train = np.vstack([x for _,x in frames[:end]])
    reduced = np.linalg.qr(train,mode="r")
    X,y = reduced[:,:-1],reduced[:,-1]
    def solve(idx):
        b = np.linalg.lstsq(X[:,idx],y,rcond=None)[0]
        return np.linalg.norm(y-X[:,idx]@b)**2,b
    support = [0,1]
    ssq,coef = solve(support)
    reductions = []
    for _ in range(budget-2):
        candidates = [(j,solve(support+[j])) for j in range(len(labels)) if j not in support]
        j,(residual,beta) = min(candidates,key=lambda item: (item[1][0],item[0]))
        reductions.append((ssq-residual)/(y@y))
        support.append(j)
        ssq,coef = residual,beta
    per = [np.sqrt(np.mean((x[:,support]@coef-x[:,-1])**2))
           for _,x in frames[end:end+(15 if end==40 else 10)]]
    return [labels[i] for i in support],coef,per,reductions


def main():
    data = load()
    names,b,errors,err = reference(data)
    expected = REFERENCE["models"]["selected_nfir"]
    assert names == expected["features"]
    for a,key in [(b,"coef"),(errors,"dev_by_cycle"),(err,"err")]:
        np.testing.assert_allclose(a,expected[key],atol=1e-8,rtol=0)
    print("Selected structure, coefficients, six incremental reductions and cycle errors verified.")
    out = Path(sys.argv[1]).open("x",newline="") if len(sys.argv)>1 else nullcontext(sys.stdout)
    checks = [
        ("raw",0,10,False,40,8),("raw",0,10,True,40,8),
        ("raw",0,11,False,40,8),("raw",1,11,False,40,8),
        ("delayed_steering",0,11,False,40,8),("smooth",0,11,False,40,8),
        *(("raw",0,10,False,n,k) for n in (20,30) for k in (6,8,10))]
    with out as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("variant,speed_lag,guard,ablate,train_end,dev_end,budget,rmse,support".split(","))
        for variant,lag,guard,ablate,end,budget in checks:
            labels,_,rmse,_ = reference(data,guard,variant,lag,ablate,end,budget)
            writer.writerow([variant,lag,guard,ablate,end,end+len(rmse),budget,np.mean(rmse),"|".join(labels)])
    X=np.vstack([np.column_stack([s[10-j:-j]/100 for j in range(1,11)]) for s,_,_ in data[:40]])
    rho=np.diag(np.corrcoef(X.T),1)
    print(f"Adjacent steering correlations {rho.min():.7f} to {rho.max():.7f}, condition {np.linalg.cond(X):.3f}")


if __name__=="__main__":
    main()
