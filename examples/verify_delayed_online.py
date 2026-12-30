"""Direct weighted batch reconstruction of delayed_online.jl (short replay)."""
import sys
import numpy as np


def data(n=4096):
    z = np.arange(1, 4*n + 1, dtype=np.uint64)
    z = z * np.uint64(0x9E3779B97F4A7C15) + np.uint64(20261221)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    draws = ((z ^ (z >> 31)) >> 11).astype(float).reshape(2, n, 2) / 2**52 - 1
    u, e = draws[:, :, 0], 0.03 * draws[:, :, 1]
    for k in range(1, n):
        e[:, k] += 0.8 * e[:, k-1]
    b = np.full((2, n), 0.65)
    b[1, n//2:] = -0.45
    y = e.copy()
    y[:, 5:] += (0.1 + b[:, 5:]*u[:, 2:-3] - 0.2*u[:, 1:-4] + 0.3*u[:, :-5]**2)
    design = np.stack((np.ones_like(u[:, 2:-3]), u[:, 2:-3],
                       u[:, 1:-4], u[:, :-5]**2), axis=-1)
    return design.reshape(-1, 4), y[:, 5:].ravel()


def replay(x, y, block, decay):
    n = len(y)//2 + 5
    errors = [[], [], []]
    rows = []
    for record in (0, 1):
        offset = record * (n - 5)
        for t in range(129, n - 2, 8):
            end = offset + t//block * block - 5
            target = t + 3
            i = offset + target - 6
            assert end <= i
            w = decay ** (np.arange(end-1, -1, -1) / 2)
            coef = np.linalg.lstsq(x[:end] * w[:, None], y[:end] * w, rcond=None)[0]
            pred = x[i] @ coef
            phase = 0 if record == 0 or target <= n//2 else 1 + (target > n//2 + 128)
            errors[phase].append(pred - y[i])
            rows.append((block, decay, record + 1, target, end, pred))
    return rows, [np.sqrt(np.mean(np.square(v))) for v in errors]


if __name__ == "__main__":
    x, y = data()
    expected = []
    for block in (1, 32):
        for decay in (1., 0.98):
            rows, rmse = replay(x, y, block, decay)
            expected.extend(rows)
            checksum = 0
            for _, _, record, target, end, pred in rows:
                for value in (record, target, end, round(pred * 1e7)):
                    checksum = (checksum * 131 + value) % 2**64
            print(block, decay, len(rows), hex(checksum), *(f"{v:.14g}" for v in rmse))
    if len(sys.argv) > 1:
        actual = np.loadtxt(sys.argv[1], delimiter=",")
        ref = np.asarray(expected)
        np.testing.assert_array_equal(actual[:, :5], ref[:, :5])
        np.testing.assert_allclose(actual[:, 5], ref[:, 5], atol=1e-10, rtol=0)
        print("max absolute difference", abs(actual[:, 5] - ref[:, 5]).max())
