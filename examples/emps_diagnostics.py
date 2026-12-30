"""Descriptive pulse replay only. Never use these losses for model selection."""
import sys
import numpy as np
from verify_emps import read, fit


def diagnostics(train,test):
    q = test[:,0]
    y = q[30:]
    persistence = q[10:-20]
    velocity = persistence+2*(persistence-q[:-30])
    selected = fit(train,"affine")(test)
    err = np.column_stack((persistence,velocity,selected))-y[:,None]
    loss = err*err
    print("relative RMSE reductions",1-np.linalg.norm(err[:,2])/np.linalg.norm(err[:,:2],axis=0))
    print("absolute error quantiles",np.quantile(abs(err),[.5,.95,.99,.999,1.],axis=0))
    advantage = loss[:,1]-loss[:,2]
    print("lag-one squared-loss contrast correlation",np.corrcoef(advantage[1:],advantage[:-1])[0,1])
    print("fraction with smaller absolute error",np.mean(advantage>0))
    print("RMSE by origin phase mod 20, min and max")
    phase = np.array([loss[i::20].mean(axis=0)**.5 for i in range(20)])
    print(phase.min(axis=0),phase.max(axis=0))
    print("phases beating velocity", np.count_nonzero(phase[:,2] < phase[:,1]),"out of", len(phase))
    print("relative phase improvements",1-phase[:,2]/phase[:,1])
    sums = np.vstack((np.zeros(3),np.cumsum(loss,axis=0)))
    for n in (20,100,1000):
        removed = sums[n:]-sums[:-n]
        remaining = sums[-1]-removed
        print(n,"maximum single window share", (removed/sums[-1]).max(axis=0),
              "minimum remaining RMSE reduction vs velocity",
              1-np.sqrt(remaining[:,2]/remaining[:,1]).max())


if __name__=="__main__":
    diagnostics(read(sys.argv[1]),read(sys.argv[2],True))
