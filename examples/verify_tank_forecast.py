"""Replay of a rolling forecast, distinct from free simulation."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import numpy as np

BLOB = "f89393f50cac473c850972923e57d2956178f928"
URL = ("https://raw.githubusercontent.com/forgi86/sysid-neural-continuous/"
       "956aa7ecd73061b0321c6f6098d74c9e4a7ce67a/examples/CTS/data/dataBenchmark.csv")


def read(path, validation=False):
    data = Path(path).read_bytes()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
    if blob != BLOB:
        raise ValueError(f"unrecognized data blob {blob}")
    reader = csv.DictReader(io.StringIO(data.decode("utf8")))
    fields = ("yVal","uVal") if validation else ("yEst","uEst")
    rows = list(reader)
    values = np.array([[float(row[k]) for k in fields] for row in rows])
    ts = float(rows[0]["Ts"])
    assert np.isfinite(values).all() and np.isfinite(ts) and ts>0
    return values, ts


def design(d, degree):
    idx = np.arange(3,len(d)-5)[:,None]-np.arange(4)
    h = d[idx].reshape(len(idx),8)
    a = np.column_stack((np.ones(len(h)),h))
    if degree==2:
        i,j = np.triu_indices(8)
        a = np.column_stack((a,h[:,i]*h[:,j]))
    return a


def forecast(train, test, degree):
    mean, std = train.mean(axis=0),train.std(axis=0)
    assert np.all(std>0)
    z = (train-mean)/std
    a = design(z,degree)
    b,_,rank,_ = np.linalg.lstsq(a,z[8:,0],rcond=None)
    if rank != a.shape[1] or not np.isfinite(b).all():
        raise ValueError("unidentified fit")
    return (design((test-mean)/std,degree)@b)*std[0]+mean[0]


def metrics(pred,truth):
    err = pred-truth
    if not np.isfinite(err).all():
        raise ValueError("invalid forecast")
    return np.array([np.sqrt(np.mean(err**2)),np.abs(err).mean(),err.mean()])


def select(d):
    ends = [len(d)*i//5 for i in range(2,6)]
    scores = np.full((2,3), np.inf)
    for k in (1,2):
        for j,(a,b) in enumerate(zip(ends,ends[1:])):
            try:
                scores[k-1,j] = metrics(forecast(d[:a],d[a:b],k),d[a+8:b,0])[0]
            except (ValueError,np.linalg.LinAlgError) as failure:
                print("failed",k,j,failure)
    avg = scores.mean(axis=1)
    if not np.isfinite(avg).any():
        raise ValueError("both candidates failed")
    return 1 if avg[0]<=1.01*avg.min() else 2, scores


def linear_check(train,test):
    # Independent row construction, channel-major features, unscaled response.
    moments = []
    for channel in train.T:
        center = math.fsum(channel)/len(channel)
        spread = math.sqrt(math.fsum((x-center)**2 for x in channel)/len(channel))
        moments.append((center,spread))

    def row(record,origin):
        return [1.]+[(record[origin-lag,j]-mu)/sd
                     for j,(mu,sd) in enumerate(moments) for lag in range(4)]

    x = np.array([row(train,k-5) for k in range(8,len(train))])
    q,r = np.linalg.qr(x,mode="reduced")
    b = np.linalg.solve(r,q.T@train[8:,0])
    return np.array([math.fsum(t*c for t,c in zip(row(test,k-5),b))
                     for k in range(8,len(test))])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--assess",type=int,choices=(1,2))
    p.add_argument("--julia",help="one forecast per line from tank_forecast.jl")
    args = p.parse_args()
    if args.julia and not args.assess:
        p.error("--julia requires --assess")
    train,ts = read(args.path)
    degree,scores = select(train)
    print("estimation samples, Ts, selected degree",len(train),ts,degree)
    print("fold RMSE",scores,"means",scores.mean(axis=1))
    if args.assess is not None:
        if degree != args.assess:
            raise ValueError("selection does not match frozen value")
        test,dt = read(args.path,True)
        assert dt == ts
        pred = forecast(train,test,degree)
        assert degree == 1
        check = linear_check(train,test)
        np.testing.assert_allclose(pred,check,rtol=0,atol=1e-8)
        print("maximum QR discrepancy",np.max(abs(pred-check)))
        if args.julia:
            replay = np.loadtxt(args.julia)
            np.testing.assert_allclose(replay,pred,rtol=0,atol=1e-8)
            print("maximum Julia discrepancy",np.max(abs(replay-pred)))
        print("validation targets",len(pred))
        print("persistence",metrics(test[3:-5,0],test[8:,0]))
        print("selected",metrics(pred,test[8:,0]))
