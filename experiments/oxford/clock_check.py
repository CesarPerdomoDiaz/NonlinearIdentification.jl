"""Audit one development clock and command convention, without voltage statistics."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import sys
import tomllib
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

MEMBER = "Experiment-I/ANOVA_ID1_1.mat"


def timing(t, current, step):
    if t.ndim != 1 or t.shape != current.shape or t.shape != step.shape or len(t) < 2:
        raise ValueError("inconsistent time, current and step vectors")
    if not all(np.isfinite(a).all() for a in (t, current, step)):
        raise ValueError("invalid input or clock")
    dt = np.diff(t)
    change = np.flatnonzero(np.diff(step) != 0) + 1
    cuts = np.r_[0, change, len(t)]
    if len(cuts) > 101:
        raise ValueError("ambiguous steps")
    blocks = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        x = current[lo:hi]
        blocks.append(dict(step=int(step[lo]), first=int(lo+1), last=int(hi),
                           start=float(t[lo]), stop=float(t[hi-1]),
                           near_minus68=int(np.sum(abs(x+68) <= 2)),
                           near_plus68=int(np.sum(abs(x-68) <= 2))))
    return dict(count=len(t), steps=blocks, nonpositive=int(np.sum(dt <= 0)),
                min_dt=float(dt.min()), median_dt=float(np.median(dt)),
                max_dt=float(dt.max()), grid_error=float(np.max(abs(t-t[0]-0.1*np.arange(len(t))))))


def main(root):
    lock = tomllib.loads(Path(__file__).resolve().parents[1].joinpath("oxford_gate.toml").read_text())
    if lock["stage"] != "clock" or root.name != lock["run"] or lock["member"] != MEMBER:
        raise ValueError("stage closed")
    if (root/"schema.attempt").read_text().strip() != MEMBER:
        raise ValueError("schema stage missing")
    raw = (root/"python.zip").read_bytes()
    if sha256(raw).hexdigest() != lock["archive"]:
        raise ValueError("wrong archive")
    with (root/"clock.attempt").open("x") as f:
        f.write(MEMBER + "\n")
    with ZipFile(BytesIO(raw)) as z:
        a = loadmat(BytesIO(z.read(MEMBER)))["data"][0,0]
    print(json.dumps(timing(*(a[name][:,0] for name in ("time","current","step_index"))),
                     allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
