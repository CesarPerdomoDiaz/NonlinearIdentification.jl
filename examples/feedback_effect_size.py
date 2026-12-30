"""Diagnostic matched RMS of quadratic perturbations on independent records."""
import numpy as np
from feedback_memory import simulate, sample, select, SCHEDULE, instruments, energy, errors


def multiplier(r,e):
    def rms(pole):
        u = simulate(r,e,pole)[1][:,83:-1]
        return np.sqrt(np.mean(u**4))
    return rms(0.)/rms(.75)


def block(r,e,ratio):
    rows, sizes = [], []
    for pole in (0.,.75):
        y,u,v = simulate(r,e,pole)
        delay = select(r[:,:60],v[:,:60])
        x = instruments(r,delay)
        residual = errors(y,u)
        np.testing.assert_allclose(residual[:,:,0],e[:,84:]-.65*e[:,83:-1],atol=2e-15,rtol=0)
        effect = .2*u[:,83:-1]**2
        sizes.append(np.mean(effect**2,axis=1))
        if pole:
            residual = np.concatenate((residual,(residual[:,:,0]-ratio*effect)[:,:,None]),axis=2)
            sizes.append(np.mean((ratio*effect)**2,axis=1))
        values = energy(x,residual)
        rows.append((values[0]>values[1:]).all(axis=0))
    return np.concatenate(rows,axis=1),np.column_stack(sizes)


def report(r,e,ratio):
    rows = [block(r[i:i+32],e[i:i+32],ratio) for i in range(0,len(r),32)]
    tests,sizes = (np.concatenate(x) for x in zip(*rows))
    rms = np.sqrt(sizes.mean(axis=0))
    print("pilot ratio",ratio,"perturbation RMS",rms,"matched vs original",rms[2]/rms[0])
    print("zero true, zero shifted, .75 true, .75 shifted, .75 matched", tests.sum(axis=0))
    for j in (1,3):
        d = tests[:,4].astype(float)-tests[:,j]
        print("matched minus",j,d.mean(axis=0),"SE",d.std(axis=0,ddof=1)/np.sqrt(len(d)))


if __name__ == "__main__":
    ref,noise = sample(64,20270123)
    pilots = [(name,multiplier(ref*SCHEDULE,noise*s),s)
              for name,s in (("shared",SCHEDULE),("stationary",1.))]
    r,e = sample(512,20270124)
    for name,ratio,s in pilots:
        print(name)
        report(r*SCHEDULE,e*s,ratio)
