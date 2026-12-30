"""Cross-language developer fixture only. No panel seed or study draw."""
import sys
from pathlib import Path
from unittest.mock import patch
import math
import verify as v
import numpy as np


def signals(train, arm):
    t = np.arange(64)
    phases = (.10, .31, .64) if train else (.23, .06, .48)
    bins = (1, 5, 11) if train else (2, 7, 15)
    u = sum(a * np.sin(2 * np.pi * (k*t/64 + p))
            for a,k,p in zip((1.25, .90, .60), bins, phases))
    noise = [math.sqrt(2)*np.sin(np.pi*(math.sqrt(i+1.5) *
             (t+1+(0 if train else .37))**2 + i/7)) for i in (1,2,3)]
    y = np.empty(64)
    x = s = 0.
    for j in range(64):
        y[j] = s + .045*noise[2][j]
        action = math.tanh(u[j]) if arm == "saturation" else u[j]
        x, s = (.76*x + .18*action + .012*noise[0][j],
                x + .31*s + .008*noise[1][j])
    return u, y


def check(path):
    with patch.multiple(v, DEVICES=(1,), HELD=64, TRAIN=64):
        audit = v.Audit(*v.read_run(path))
        for arm in v.ARMS:
            u, y = signals(True, arm)
            support = {m: v.lag_fit(u, y, m) for m in ("linear", "package")}
            audit.arm(1, arm, 64, support, *signals(False, arm))
        result = audit.report((1,))
        if result["verdict"] != "consistent":
            raise ValueError(result)
    print("Both developer arms verified, 6 fits, 12 endpoints, 768 forecast slots")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Pass the --fixture output directory")
    check(Path(sys.argv[1]))
