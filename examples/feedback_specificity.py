"""Prespecified full and single-direction tests on identical assignments."""
import numpy as np
from feedback_residual_weights import scales
from feedback_delay_split import sample, SCHEDULE, design, project, select, shift, reject


def scores(ref,delay,residual,assigned_sd=None):
    sigma = scales(residual)
    times = np.arange(23,1439)[None,:]-delay[:,None]
    rows = np.arange(len(ref))[:,None]
    result = np.empty((20,len(ref),3,2 if assigned_sd is None else 3))
    if assigned_sd is not None:
        if assigned_sd <= 0 or not np.isfinite(assigned_sd):
            raise ValueError("invalid design SD")
        # times are zero-based positions in the reference suffix, not targets.
        variance = (assigned_sd*SCHEDULE[60:][times])**2
    for j in range(20):
        log = shift(ref,j,60)
        z,p,q = (log[rows,times-k] for k in range(3))
        iv = np.stack((z,p,q,z*z,np.ones_like(z)),axis=2)
        for k in range(3):
            w = np.concatenate((iv,residual[:,:,k:k+1]),axis=2)/sigma[:,:,k:k+1]
            coords = project(w)[:,:,0]
            result[j,:,k,0] = (coords*coords).sum(axis=1)
            norm2 = (w[:,:,0]**2).sum(axis=1)
            if np.any(norm2<=0):
                raise ValueError("no excitation")
            one = (w[:,:,0]*w[:,:,-1]).sum(axis=1)**2/norm2
            np.testing.assert_allclose(coords[:,0]**2,one,atol=1e-10,rtol=1e-10)
            result[j,:,k,1] = one
            if assigned_sd is not None:
                pair = np.stack((z,z*z-variance),axis=2)/sigma[:,:,k:k+1]
                Q,R = np.linalg.qr(pair,mode="reduced")
                if np.any(np.linalg.matrix_rank(R) != 2):
                    raise ValueError("rank deficient assigned pair")
                coords2 = Q.transpose(0,2,1) @ w[:,:,-1:]
                result[j,:,k,2] = (coords2[:,:,0]**2).sum(axis=1)
    return result


def block(r,e,audit,assigned_sd=None):
    v,_ = design(r,e,1,0)
    u = np.pad(v[:,:,6],((0,0),(2,1)))
    delay = select(r,u)
    err = v[:,81:,8]-v[:,81:,5:8] @ np.array([.65,.7,.08])
    np.testing.assert_allclose(err,e[:,84:]-.65*e[:,83:-1],atol=2e-15,rtol=0)
    x = u[:,83:-1]
    residual = np.stack((err,err-.1*x,err-.2*x*x),axis=2)
    s = scores(r,delay,residual,assigned_sd)
    if audit:
        assert not reject(scores(r[:1],delay[:1],np.zeros_like(residual[:1]),assigned_sd)).any()
        assert np.all(sum(reject(np.roll(s[:,:1],j,axis=0)) for j in range(20)) == 1)
    return reject(s)


if __name__ == "__main__":
    r,e = sample(512,20270117)
    for scale in (.35,1.):
        for name,noise in (("shared",e*SCHEDULE),("stationary sensor",e)):
            x = r*scale*SCHEDULE
            m = np.vstack([block(x[i:i+32], noise[i:i+32],i==0) for i in range(0,len(r),32)])
            d = m[:,:,1].astype(float)-m[:,:,0]
            print(scale,name,"full, linear only",m.sum(axis=0))
            print("single minus full",d.mean(axis=0),d.std(axis=0,ddof=1)/np.sqrt(len(d)))
