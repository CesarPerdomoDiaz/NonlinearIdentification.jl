"""Look at the saved simulations after the score, to see where and when they went wrong. No recording is opened.

    python -I afterwards.py

It also calculates how strongly the linear equation answers a force at one frequency. Needs Python 3.11 and NumPy.
"""
import pathlib
import tomllib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
START, PERIOD = 50, 16384

for level in (1, 2, 3):
    x = np.fromfile(HERE / "predictions" / f"SpecialOddMSine_Level{level}_Validation__chosen.f64", "<f8")
    bad = START + np.flatnonzero(~np.isfinite(x[START:]))    # the given readings are not saved
    if len(bad):
        print(f"level {level}, cubic: left the bound of 1000 after {bad[0] / 400:.2f} s")
    else:
        print(f"level {level}, cubic: stayed bounded, largest value {np.abs(x[START:]).max():.2f}")

f = np.fft.rfftfreq(2 * PERIOD, 1 / 400)
for level in (1, 2, 3):
    x = np.fromfile(HERE / "predictions" / f"SpecialOddMSine_Level{level}_Validation__best_linear.f64", "<f8")
    power = np.abs(np.fft.rfft(x[PERIOD:])) ** 2
    share = {f"{a} to {b} Hz": power[(f >= a) & (f < b)].sum() / power.sum() for a, b in ((0, 15), (15, 20), (20, 30), (30, 35), (35, 48), (48, 61))}
    print(f"level {level}, linear, where its simulated vibration lies:", ", ".join(f"{k} {100 * v:.1f} %" for k, v in share.items()))

(eq,) = tomllib.loads((HERE.parent / "models" / "best_linear.toml").read_text(encoding="utf-8"))["equations"]
grid = np.arange(1, 60.01, 0.01)
z = np.exp(-2j * np.pi * grid / 400)
sums = {"y": np.zeros_like(z), "u": np.zeros_like(z)}
for c, t in zip(eq["coefficients"], eq["terms"], strict=True):
    sums[t["kind"]] += c * z ** t["lag"]
gain = np.abs(sums["u"] / (1 - sums["y"]))
for a, b in ((2, 15), (15, 25), (25, 35), (35, 48)):
    k = np.flatnonzero((grid >= a) & (grid <= b))
    top = k[np.argmax(gain[k])]
    print(f"linear equation, strongest answer from {a} to {b} Hz: {gain[top]:.4f} per N at {grid[top]:.2f} Hz")
