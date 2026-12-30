"""Chronological motor position forecasts. Keep the pulse data sealed until selection."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat

BLOBS = ("7391595baf334643d60e24db16a8ca2ea2bf86d2",
         "d09babe102db6f51407c8b0e44171fc01b6cf32e")
NAMES = ("affine","direction","quadratic")


def read(path, validation=False):
    data = Path(path).read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() != BLOBS[int(validation)]:
        raise ValueError("unexpected EMPS record")
    raw = loadmat(path,variable_names=("t","qm","vir"))
    t,q,u = [np.asarray(raw[k],dtype=float).ravel() for k in ("t","qm","vir")]
    if len(q)!=len(t) or len(u)!=len(t) or not np.isfinite(np.stack((t,q,u))).all():
        raise ValueError("malformed acquisition")
    dt = (t[-1]-t[0])/(len(t)-1)
    np.testing.assert_allclose(np.diff(t),.001,rtol=0,atol=1e-7)
    deviation = np.max(abs(t-t[0]-np.arange(len(t))*.001))
    print("max timestamp deviation",deviation)
    if deviation > 1e-6:
        raise ValueError("outside nominal grid tolerance")
    np.testing.assert_allclose(dt,.001,rtol=1e-4,atol=0)
    print("sample interval in seconds",dt)
    return np.column_stack((q,u))


def channels(d):
    direction = np.r_[np.zeros(5),np.sign(d[5:,0]-d[:-5,0])]
    return np.column_stack((d,direction))


def matrix(z,name):
    k = np.arange(10,len(z)-20)
    signals = z[k[:,None]-np.array([0,5,10])].reshape(len(k),3,3)
    x = signals[:,:,:2].reshape(len(k),6)
    a = np.column_stack((np.ones(len(k)),x))
    if name=="direction":
        return np.column_stack((a,z[k,2]))
    if name=="quadratic":
        i,j = np.triu_indices(6)
        return np.column_stack((a,x[:,i]*x[:,j]))
    return a


def fit(train,name):
    d = channels(train)
    center,scale = d.mean(axis=0),d.std(axis=0)
    scale[scale==0] = 1.
    z = (d-center)/scale
    a = matrix(z,name)
    b,_,rank,_ = np.linalg.lstsq(a,z[30:,0],rcond=None)
    if rank!=a.shape[1] or not np.isfinite(b).all():
        raise ValueError("unidentified model")

    def predict(test):
        result = center[0]+scale[0]*(matrix((channels(test)-center)/scale,name)@b)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite forecast")
        return result
    return predict


def select(d):
    cuts = [i*len(d)//5 for i in range(2,6)]
    scores = np.full((3,3),np.inf)
    for i,name in enumerate(NAMES):
        for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
            try:
                pred = fit(d[:a],name)(d[a:b])
                scores[i,j] = np.mean((pred-d[a+30:b,0])**2)**.5
            except (ValueError,np.linalg.LinAlgError) as err:
                print("failed",name,j,err)
    avg = scores.mean(axis=1)
    if not np.isfinite(avg).any():
        raise ValueError("all fits failed")
    print("length and cuts",len(d),cuts,"fold RMSE",scores,"means",avg)
    return NAMES[np.flatnonzero(avg<=1.01*avg.min())[0]]


def assess(predict,d):
    forecasts = predict(d)
    for i in (0,len(forecasts)//3,len(forecasts)//2,len(forecasts)-1):
        changed = d.copy()
        changed[i+11:] = 100.
        np.testing.assert_allclose(predict(changed)[:i+1],forecasts[:i+1],rtol=0,atol=1e-12)
    persistence = d[10:-20,0]
    velocity = persistence+2*(persistence-d[:-30,0])
    err = np.column_stack((persistence,velocity,forecasts))-d[30:,0,None]
    print("targets",len(err),"persistence, velocity, selected")
    print("RMSE",np.mean(err**2,axis=0)**.5)
    print("MAE",np.mean(abs(err),axis=0),"bias",err.mean(axis=0))
    print("quarters",np.stack([np.mean(q*q,axis=0)**.5 for q in np.array_split(err,4)]))
    return forecasts


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train")
    p.add_argument("--pulse")
    p.add_argument("--frozen",choices=NAMES)
    p.add_argument("--export",help="new scratch directory for the Julia replay")
    p.add_argument("--julia")
    args = p.parse_args()
    train = read(args.train)
    choice = select(train)
    print("selected",choice)
    if args.pulse:
        if choice!=args.frozen:
            raise ValueError("need matching frozen selection")
        predict = fit(train,choice)
        test = read(args.pulse,True)
        pred = assess(predict,test)
        if args.export:
            out = Path(args.export)
            out.mkdir()
            for name,d in (("train",train),("pulse",test)):
                np.savetxt(out/(name+".txt"),d,fmt="%.17g")
        if args.julia:
            actual = np.loadtxt(args.julia)
            np.testing.assert_allclose(actual,pred,rtol=0,atol=1e-8)
            print("maximum Julia discrepancy",np.max(abs(pred-actual)))
