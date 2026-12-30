"""Descriptive sensitivity after assessment. No selection, no independent-row claim."""
import sys
import numpy as np
from verify_tank_forecast import read, forecast, linear_check


def run(path):
    train, _ = read(path)
    test, _ = read(path,True)
    p = forecast(train,test,1)
    np.testing.assert_allclose(p,linear_check(train,test),atol=1e-8,rtol=0)
    # Check no future input or target can affect these origins.
    for i in (0, 100, 507, 1015):
        suffix = test.copy()
        suffix[i+4:] = 1.e3
        np.testing.assert_array_equal(forecast(train,suffix,1)[:i+1],p[:i+1])
    truth = test[8:,0]
    baseline = test[3:-5,0]
    err = np.column_stack((baseline,p))-truth[:,None]
    loss = err[:,0]**2-err[:,1]**2
    print("relative RMSE reduction",1-np.linalg.norm(err[:,1])/np.linalg.norm(err[:,0]))
    print("absolute error quantiles at .5, .95, .99 and 1",np.quantile(abs(err),[.5,.95,.99,1],axis=0))
    print("lag-one correlation of squared-loss contrast",np.corrcoef(loss[:-1],loss[1:])[0,1])
    print("quarter RMSE (persistence, model)",np.sqrt(np.mean(err.reshape(4,-1,2)**2,axis=1)))
    for n in (25,100,254):
        sums = np.r_[0.,np.cumsum(loss)]
        removed = sums[n:]-sums[:-n]
        print("drop",n,"min remaining mean advantage",(loss.sum()-removed.max())/(len(loss)-n))


if __name__ == "__main__":
    run(sys.argv[1])
