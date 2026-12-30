"""Verify the invented Julia fixture in a new directory, without archive access."""
from pathlib import Path
import sys
import numpy as np
from reference import sample, train, issue


def check(root):
    records = []
    for j in range(1,5):
        t,i,s,v = np.loadtxt(root/f"input{j}.tsv").T
        r = sample(f"rig{j}",t,i,v[s==16] if j<=3 else v,s,training=j<=3)
        np.testing.assert_array_equal(r.source,np.loadtxt(root/f"index{j}.tsv"))
        records.append(r)
    estimates = issue(train(records[:3]), records[-1])
    modified = train(records[:3])
    modified[1][6] = 9.
    modified[2][1, False][0] += 10.
    censored, stops = issue(modified, records[-1], report=True)
    for name in ("profile", "affine"):
        if stops[name] != 7 or not np.isnan(censored[0,name]).all():
            raise AssertionError("an early failure must remain visible")
    errors = []
    for line in (root/"predictions.tsv").read_text().splitlines():
        h,name,*values = line.split()
        ref = estimates.pop((int(h),name))
        actual = np.array(values,dtype=float)
        np.testing.assert_array_equal(np.isfinite(ref),np.isfinite(actual))
        np.testing.assert_allclose(actual,ref,rtol=0,atol=1e-6 if h=="0" else 1e-8)
        errors.extend(np.abs(actual-ref))
    if estimates or len(errors) != 14*415:
        raise AssertionError("incomplete replay")
    print(len(errors),"comparisons, max finite error",np.nanmax(errors),
          "nonfinite pairs",np.count_nonzero(~np.isfinite(errors)))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
