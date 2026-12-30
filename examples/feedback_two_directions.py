"""Centered second reference direction with known assignment variance."""
import numpy as np
from feedback_specificity import sample, SCHEDULE, block


if __name__ == "__main__":
    r,e = sample(512,20270118)
    for scale in (.35,1.):
        for name,noise in (("shared",e*SCHEDULE),("stationary sensor",e)):
            x = r*scale*SCHEDULE
            m = np.vstack([block(x[i:i+32], noise[i:i+32],i==0,assigned_sd=scale)
                           for i in range(0,len(r),32)])
            d = m[:,:,2].astype(float)-m[:,:,0]
            print(scale,name,"full, linear, pair",m.sum(axis=0))
            print("pair minus full",d.mean(axis=0),d.std(axis=0,ddof=1)/np.sqrt(len(d)))
