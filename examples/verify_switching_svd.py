"""Numerical cross-check of the rational switching experiment. Requires NumPy."""
from itertools import product

import numpy as np

from verify_switching import changes, eligible, row


def verify(levels):
    grid = list(product(levels, repeat=5))
    for stage in range(4):
        train = [h for h in grid if eligible(h, stage)]
        # Standardize each fold from all ten samples of the training runs.
        samples = np.pad(np.array(train, dtype=float), ((0, 0), (0, 5)), mode="edge")
        center, scale = samples.mean(), samples.std()

        def design(histories):
            return np.array([row(x) for x in (np.array(histories) - center) / scale])

        a = design(train)
        sizes = np.linalg.norm(a, axis=0)
        _, s, vt = np.linalg.svd(a / sizes, full_matrices=False)
        v = vt[s > s[0] * 1e-10]
        p = design(grid) / sizes
        residual = np.linalg.norm(p - p @ v.T @ v, axis=1) / np.linalg.norm(p, axis=1)
        outside = np.array([any(j - i > stage for i in changes(h) for j in changes(h))
                            for h in grid])
        np.testing.assert_array_equal(outside, residual > 1e-9)
        print(len(levels), stage, len(v), outside.sum(), residual[~outside].max(),
              residual[outside].min() if outside.any() else "NA")


if __name__ == "__main__":
    print("levels stage rank outside max_inside min_outside")
    verify((-1, 0, 1))
    verify((-1, 1))
