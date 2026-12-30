"""Independent numerical reference on arrays. No archive access."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Record:
    label: str
    time: np.ndarray
    current: np.ndarray
    voltage: np.ndarray
    pulse: np.ndarray
    source: np.ndarray
    training: bool


def sample(label, time, current, voltage, step, *, training):
    if any(x.ndim != 1 for x in (time, current, voltage, step)):
        raise ValueError("expected vectors")
    n = len(time)
    if n < 2 or not (n == len(current) == len(step)):
        raise ValueError("length mismatch")
    if not (np.all(np.isfinite(time)) and abs(time[0]) <= 1e-6
            and np.all((np.diff(time) > 0) & (np.diff(time) <= .2))):
        raise ValueError("timestamps")
    start = np.count_nonzero(step == 16)
    if not (0 < start < n and np.all(step[:start] == 16) and np.all(step[start:] == 17)):
        raise ValueError("step order")
    if not (45 <= time[start] <= 65 and 29 <= time[-1]-time[start] <= 31):
        raise ValueError("pulse duration")
    if not (np.all(abs(current) <= 120) and np.all(abs(current[start:]+68) <= 2)):
        raise ValueError("current")
    if len(voltage) != (start if training else n) or not np.all((voltage > 0) & (voltage < 6)):
        raise ValueError("voltage or training boundary")
    ticks = np.arange(1, int(np.ceil(5*time[-1]))+1)/5.
    ticks = ticks[ticks <= time[-1]]
    if training:
        ticks = ticks[ticks < time[start]]
    ix = np.searchsorted(time, ticks, side="right")-1
    if np.any(ix < 0) or np.any(ticks-time[ix] > .2) or np.any(ix >= len(voltage)):
        raise ValueError("source age")
    return Record(label, time[ix], current[ix], voltage[ix], step[ix] == 17, ix+1, training)


def design(v, i, o, nonlinear):
    terms = [np.ones_like(v[o]), v[o], v[o-1], v[o-5], i[o], i[o-1], i[o-5]]
    if nonlinear:
        terms.extend((i[o]**2, i[o]*v[o], i[o]*i[o-1]))
    return np.column_stack(terms)


def train(records):
    if not records or any(not r.training or r.pulse.any() for r in records):
        raise ValueError("training drives only")
    labels = frozenset(r.label for r in records)
    if len(labels) != len(records):
        raise ValueError("duplicate training ID")
    beta = {}
    for h in (1, 5):
        for nonlinear in (False, True):
            X = np.vstack([design(r.voltage, r.current, np.arange(5,len(r.time)-h), nonlinear)
                           for r in records])
            y = np.concatenate([r.voltage[5+h:] for r in records])
            u, s, vt = np.linalg.svd(X, full_matrices=False)
            if s.size != X.shape[1] or s[-1] <= len(s)*np.finfo(float).eps*s[0]:
                raise ValueError("rank loss")
            beta[h, nonlinear] = vt.T @ ((u.T @ y)/s)
    n = min(len(r.time) for r in records)
    return labels, np.mean([r.voltage[:n] for r in records], axis=0), beta


def issue(frozen, r, *, report=False, detail=False):
    labels, profile, beta = frozen
    if r.training or r.label in labels:
        raise ValueError("reused record")
    v, i = r.voltage, r.current
    k = np.arange(10, len(v))
    ref = np.pad(profile, (0,max(0,len(v)-len(profile))),mode="edge")
    anchor = v[5]+(ref[6:len(v)]-ref[5])
    failures = {"hold": None, "profile": None}
    causes = {"hold": "none", "profile": "none"}
    invalid = np.flatnonzero(~((anchor > 0) & (anchor < 6)))
    if invalid.size:
        failures["profile"] = int(invalid[0])+7
        causes["profile"] = "outside" if np.isfinite(anchor[invalid[0]]) else "nonfinite"
        anchor[invalid[0]+1:] = np.nan
    result = {(0,"hold"): np.full(len(k),v[5]), (0,"profile"): anchor[4:]}
    for h in (1,5):
        o = k-h
        result[h,"hold"] = v[o]
        result[h,"secant"] = v[o]+(v[o]-v[o-5])*h/5
        result[h,"profile"] = v[o]+(ref[k]-ref[o])
        for nonlinear, name in enumerate(("affine","quadratic")):
            result[h,name] = design(v,i,o,nonlinear) @ beta[h,nonlinear]
    for nonlinear, name in enumerate(("affine","quadratic")):
        failures[name] = None
        causes[name] = "none"
        path = np.full(len(v),np.nan)
        path[:6] = v[:6]
        for j in range(6,len(v)):
            z = (design(path,i,np.array([j-1]),nonlinear) @ beta[1,nonlinear]).item()
            path[j] = z if np.isfinite(z) else np.nan
            if not 0 < z < 6:
                failures[name] = j+1
                causes[name] = "outside" if np.isfinite(z) else "nonfinite"
                break
        result[0,name] = path[10:]
    if detail:
        return result, failures, causes
    return (result, failures) if report else result
