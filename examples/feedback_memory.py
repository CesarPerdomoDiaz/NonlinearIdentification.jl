"""Assignment-only filtering and the distinction between requested and applied inputs."""
import numpy as np
from feedback_aggregate import aggregate
from feedback_saturation import scores as legacy, record, sample, SCHEDULE, reject
from feedback_delay_split import shift, select
from feedback_residual_weights import scales


def simulate(r,e,pole):
    if not 0 <= pole < 1:
        raise ValueError("invalid actuator pole")
    x = np.zeros(len(r))
    y,u,v = (np.zeros_like(r) for _ in range(3))
    for t in range(r.shape[1]):
        y[:,t] = x+e[:,t]
        v[:,t] = np.clip(r[:,t]-.55*y[:,t],-1.,1.)
        u[:,t] = pole*(u[:,t-1] if t else 0.)+(1-pole)*v[:,t]
        x = .65*x+.7*u[:,t]+.08*u[:,t]**2
    return y,u,v


def filtered(z,pole):
    # Vectorize across records and assignments. Do not reset between blocks.
    out = np.empty_like(z)
    out[...,0] = (1-pole)*z[...,0]
    for t in range(1,z.shape[-1]):
        out[...,t] = pole*out[...,t-1]+(1-pole)*z[...,t]
    return out


def instruments(r,delay):
    shifted = np.stack([np.column_stack((r[:,:60],shift(r,j,60))) for j in range(20)])
    z = np.clip(shifted,-1.,1.)
    times = np.arange(83,1499)[None,:]-delay[:,None]
    rows = np.arange(len(r))[:,None]
    observed = z[:,rows,times]
    memory = filtered(z,.75)[:,rows,times]
    return np.stack((observed**2,np.clip(observed,-.5,.5)**2,memory**2),axis=-1)


def energy(x,residual):
    sigma = scales(residual)
    result = []
    for k in range(residual.shape[-1]):
        w = sigma[:,:,k]**-2
        norm2 = np.einsum("abtc,abtc,bt->abc",x,x,w)
        if np.any(norm2<=0):
            raise ValueError("unexcited assignment")
        moment = np.einsum("abtc,bt->abc",x,w*residual[:,:,k])
        raw = moment**2/norm2
        joint = aggregate(raw[..., [0,2]])[..., -1:]
        result.append(np.concatenate((raw,joint),axis=-1))
    return np.stack(result,axis=2)


def errors(y,u):
    x = u[:,83:-1]
    err = y[:,84:]-.65*y[:,83:-1]-.7*x-.08*x*x
    return np.stack((err,err-.2*x*x),axis=2)


def block(r,e,pole,audit):
    y,u,v = simulate(r,e,pole)
    delay = select(r[:,:60],v[:,:60])
    x = instruments(r,delay)
    actual = errors(y,u)
    np.testing.assert_allclose(actual[:,:,0],e[:,84:]-.65*e[:,83:-1],atol=2e-15,rtol=0)
    scores = energy(x,np.concatenate((actual,errors(y,v)),axis=2))
    if pole == 0:
        np.testing.assert_array_equal(scores[:,:,:2],scores[:,:,2:])
    if audit:
        if pole == 0:
            baseline = legacy(r[:1],delay[:1],actual[:1])[:,:,:,1:,0]
            np.testing.assert_allclose(scores[:,:1,:2,:2],baseline,atol=1e-10)
        for j in range(20):
            changed = np.column_stack((r[:1,:60],shift(r[:1],j,60)))
            moved = instruments(changed,delay[:1])
            np.testing.assert_array_equal(moved,np.roll(x[:,:1],-j,axis=0))
        assert np.all(sum(reject(np.roll(scores[:,:1],j,axis=0)) for j in range(20)) == 1)
        assert not reject(energy(x[:,:1],np.zeros_like(actual[:1]))).any()
    return reject(scores),delay


def study(r,e,pole):
    rows = [block(r[i:i+32],e[i:i+32],pole,i==0) for i in range(0,len(r),32)]
    tests,lag = (np.concatenate(v) for v in zip(*rows))
    delta = tests.astype(float)-tests[:,:,:1]
    print("pilot lag 0", (lag==0).sum(), "applied then command, true then shifted",tests.sum(axis=0))
    print("applied power vs unit clip",delta[:,1].mean(axis=0),delta[:,1].std(axis=0,ddof=1)/np.sqrt(len(r)))
    mismatch = tests[:,2].astype(float)-tests[:,0]
    print("command minus applied null",mismatch.mean(axis=0),mismatch.std(axis=0,ddof=1)/np.sqrt(len(r)))


def fixtures():
    for seed in (20270120,20270121):
        r,e = sample(32,seed)
        for scale in (.35,1.):
            for noise in (e*SCHEDULE,e):
                ref = scale*r*SCHEDULE
                delay,err,u = record(ref,noise,0,0)
                data = legacy(ref,delay,np.stack((err,err-.2*u*u),axis=2))
                values = (data.reshape(20,len(r),2,6) if seed==20270120 else
                          aggregate(data[:,:,:,1:,0]))
                ranks = (values >= values[0]).sum(axis=0)
                for k,row in zip(delay,ranks):
                    print(k,*row.ravel())


    r,e = sample(32,20270122)
    ref = r*SCHEDULE
    for noise in (e*SCHEDULE,e):
        y,u,v = simulate(ref,noise,.75)
        pilot = select(ref[:,:60],v[:,:60])
        x = instruments(ref,pilot)
        values = energy(x,np.concatenate((errors(y,u),errors(y,v)),axis=2))
        ranks = (values >= values[0]).sum(axis=0)
        for k,row in zip(pilot,ranks):
            print(k,*row.ravel())


if __name__ == "__main__":
    import sys
    if "--fixtures" in sys.argv:
        fixtures()
    else:
        r,e = sample(512,20270122)
        for name,noise in (("shared",e*SCHEDULE),("stationary",e)):
            for pole in (0.,.75):
                print(name,pole)
                study(r*SCHEDULE,noise,pole)
