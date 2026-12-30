"""Optional independent SISO fits. Run only after the Julia configurations exist."""
import argparse
import json
from pathlib import Path
import tomllib

import numpy as np
import sysidentpy
from sysidentpy.basis_function import Polynomial
from sysidentpy.model_structure_selection import FROLS
from sysidentpy.parameter_estimation import LeastSquares

from verify import TASKS, LIMIT, datasets, digest, upstream, validate, write_table, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("julia_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    validate(sysidentpy.__version__ == "0.9.1", "Unexpected SysIdentPy version")
    args.output.mkdir(parents=True, exist_ok=False)
    bench,metric = upstream(args.cache/"verifier")
    rows = []
    for system,amp,train,test in datasets(args.cache,bench,[s for s in TASKS if s!="mirror"]):
        config = (args.julia_run/system/amp/"frozen.toml").read_bytes()
        frozen = tomllib.loads(config.decode())
        _,n,unit,factor,_ = TASKS[system]
        validate(frozen["n_init"]==n and frozen["factor"]==factor,"Configuration mismatch")
        budget = frozen["budgets"]["selected_simulation"]
        model = FROLS(ylag=2, xlag=2, order_selection=False, n_terms=budget,
                      estimator=LeastSquares(), basis_function=Polynomial(degree=2))
        _,u,y,_ = train[0]
        # Upstream excludes two rows internally. Exclude only the other n-2.
        model.fit(X=u[n-2:],y=y[n-2:]*factor)
        info = dict(version=sysidentpy.__version__,config_sha256=digest(config),
                    regressor_codes=model.final_model.tolist(),theta=model.theta.tolist(),
                    budget=budget,unit=unit)
        (args.output/f"{system}.json").write_text(json.dumps(info,indent=2)+"\n")
        for name,u,y,_ in test:
            # No test output after the allowed prefix is passed to the predictor.
            with np.errstate(over="ignore", invalid="ignore"):
                p = model.predict(X=u[n-2:],y=y[n-2:n]*factor,steps_ahead=None)[2:]
            validate(p.shape==y[n:].shape,"Unexpected free-run length")
            bad = np.flatnonzero(~np.isfinite(p).all(axis=1)|(np.max(np.abs(p),axis=1)>LIMIT))
            if len(bad):
                p[bad[0]:]=np.nan
                value = np.inf
            else:
                value = score(y,p,n,factor,metric).item()
            p.astype("<f8").tofile(args.output/f"{system}__{name}.f64")
            rows.append(dict(system=system,test=name,model="sysidentpy",unit=unit,
                             rmse=value,n_init=n,scored=len(p),budget=budget,
                             first_invalid=n+bad[0]+1 if len(bad) else ""))
    write_table(args.output/"summary.csv",rows)


if __name__=="__main__":
    main()

