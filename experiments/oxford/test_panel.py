"""Entirely artificial fixtures. No download or experimental input."""
from io import BytesIO
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.io import savemat

from panel import TRAIN, process


def generate(label):
    cell, repeat = int(label[2]), int(label[4])
    t = np.arange(840+cell+repeat)/10.
    t[1::2] += .003
    j = np.arange(len(t))
    pulse = j >= 540+cell
    i = np.where(pulse, -68., 12*np.cos(.17*j+cell)+16*np.sin(.07*j*j+repeat))
    v = 3.8-.001*t+.002*i+.014*np.sin(.09*j+repeat)+.003*np.cos(.021*j*j+cell)
    if label == "ID5_4":
        # A low anchor and a large recent change exercise range vetoes.
        v[11:13] = .00001
        v[200] = 5.99999
    if label in TRAIN:
        v[pulse] = np.nan  # excluded even from numerical checks
    fields = dict(time=t, current=i, voltage=v, DCIR=dict(data=1., temp_avg=0.),
                  step_index=np.where(pulse, 17, 16).astype(np.uint16))
    raw = BytesIO()
    savemat(raw, {"data": fields}, oned_as="column", do_compression=repeat % 2 == 1)
    return raw.getvalue(), raw.getvalue()


def exercise(root):
    root.mkdir()
    dev, test = root/"dev", root/"test"
    dev.mkdir()
    test.mkdir()
    process(dev, generate)
    process(test, generate, dev)


if __name__ == "__main__":
    try:
        exercise(Path(sys.argv[1]))
    except subprocess.CalledProcessError as e:
        print(e.stderr.decode(errors="replace"))
        raise
