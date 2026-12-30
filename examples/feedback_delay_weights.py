"""Known schedule and an assignment-aware choice of weights."""
import numpy as np
from feedback_delay_split import sample, SCHEDULE, design, project, select, shift, reject


def normalized(projected, energy):
    return np.divide(projected, energy, out=np.zeros_like(projected), where=energy>0)


def choose_weight(scores):
    index = scores[0].argmax(axis=-1)
    frozen = np.take_along_axis(scores, index[None,...,None], axis=-1)[...,0]
    return reject(np.stack((scores[...,0],scores[...,1],scores.max(axis=-1),frozen),axis=-1)), index


def block(r,e,audit):
    v,_ = design(r,e,1,0)
    u = np.pad(v[:,:,6],((0,0),(2,1)))
    delay = select(r,u)
    err = v[:,81:,8]-v[:,81:,5:8] @ np.array([.65,.7,.08])
    np.testing.assert_allclose(err,e[:,84:]-.65*e[:,83:-1],atol=2e-15,rtol=0)
    residual = np.stack((err,err-.1*u[:,83:-1]),axis=2)
    times = np.arange(23,1439)[None,:]-delay[:,None]
    rows = np.arange(len(r))[:,None]
    weights = (np.ones((1,1416,1)), 1./SCHEDULE[None,84:,None])
    scores = np.empty((20,len(r),2,2))
    for j in range(20):
        log = shift(r,j,60)
        z,p,q = (log[rows,times-k] for k in range(3))
        data = np.concatenate((np.stack((z,p,q,z*z,np.ones_like(z)),axis=2),residual),axis=2)
        for k,w in enumerate(weights):
            weighted = data*w
            energy = (weighted[:,:,5:]**2).sum(axis=1)
            scores[j,:,:,k] = normalized((project(weighted)**2).sum(axis=1), energy)
    if audit:
        counts = sum(choose_weight(np.roll(scores[:,:1], j, axis=0))[0] for j in range(20))
        assert np.all(counts[...,:3] == 1)
        assert not choose_weight(normalized(np.zeros_like(scores),0.))[0].any()
        assert np.max(scores) <= 1.+1e-12
    return (*choose_weight(scores), delay)


def study(r,e):
    results = [block(r[i:i+32],e[i:i+32],i==0) for i in range(0,len(r),32)]
    tests,choice,delay = (np.concatenate(x) for x in zip(*results))
    diff = tests.astype(float)-tests[:,:,:1]
    print("correct", (delay==0).sum(), "chose weights", choice.sum(axis=0))
    print("plain, weighted, max, frozen", tests.sum(axis=0))
    print("difference",diff.mean(axis=0),"SE",diff.std(axis=0,ddof=1)/np.sqrt(len(diff)))


if __name__ == "__main__":
    r,e = sample(512,20270115)
    for scale in (.35,1.):
        for name,noise in (("shared",e*SCHEDULE),("stationary sensor",e)):
            print(scale,name)
            study(r*scale*SCHEDULE,noise)
