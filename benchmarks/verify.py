"""Independent, offline replay of the upstream splits and error metric.

fetch-code is a separate opt-in HTTPS download. The verifier never uses the
upstream network helper. No Python modules are imported by the Julia code.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import io
import sys
import tomllib
import types
import time
from unittest.mock import patch
from contextlib import contextmanager
import urllib.request

import numpy as np
import scipy
import scipy.io  # initialize compiled modules before temporarily patching sys.modules

REV = "f9fb3883086870a27b31917ccde1f78c95d53cb2"
PINS = {
    "benchmarks.py": "cf6749f3e1c34df5686ee4a1e2ec0909ad5c04fd8efefd64c18674cc2f61ee0b",
    "error_metrics.py": "479caaaf63c1785aa5ff4cdec140abbc6d4e95e68b5ac426755da6e8251348fd",
    "utilities.py": "3fba253aa6be5f02642706e8dc13696fdcc82e62ea8c67ca8052460dd050b3ff",
    "LICENSE": "927bcb1361d5d381676cf11a0666923cd9cedf69a65d38e1517ef71dd21d31b2",
}
SOURCES = tomllib.loads(Path(__file__).with_name("sources.toml").read_text())
TASKS = {
    "silverbox": ("Silverbox", 50, "mV", 1000, [21638, 40425, 31950]),
    "tanks": ("Cascaded_Tanks", 50, "V", 1, [974]),
    "wiener_hammerstein": ("WienerHammerBenchMark", 50, "mV", 1000, [78750]),
    "emps": ("EMPS", 20, "mm", 1000, [24821]),
    "mirror": ("FineSteeringMirror", 100, "micrometre", 1_000_000, [8092]*6),
}
MATS = {
    "silverbox": ["SilverboxFiles/SNLS80mV.mat"],
    "tanks": ["CascadedTanksFiles/dataBenchmark.mat"],
    "wiener_hammerstein": ["WienerHammerBenchMark.mat"],
    "emps": ["DATA_EMPS.mat", "DATA_EMPS_PULSES.mat"],
}
AMPS = ["100mV","200mV","300mV"]
LIMIT = 1e12

def digest(data):
    return hashlib.sha256(data).hexdigest()

def dataset_digest(system):
    """Reconstruct sources.jl's dataset digest from the pinned manifest."""
    names = (sorted(name for name in SOURCES if name.endswith(".npy"))
             if system == "mirror" else [Path(path).name for path in MATS[system]])
    return digest("\n".join(f"{name} {SOURCES[name]['sha256']}" for name in names).encode())

def validate(condition, message):
    if not condition:
        raise ValueError(message)

def fetch_code(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, sha in PINS.items():
        dest = folder/name
        if not dest.exists():
            path = name if name == "LICENSE" else "nonlinear_benchmarks/" + name
            url = f"https://raw.githubusercontent.com/MaartenSchoukens/nonlinear_benchmarks/{REV}/{path}"
            with urllib.request.urlopen(url, timeout=60) as reply:
                validate(reply.url.startswith("https://"), "Refusing insecure redirect")
                data = reply.read(100_000)
            validate(digest(data) == sha, f"Bad download hash for {name}")
            with dest.open("xb") as fp:
                fp.write(data)
        validate(digest(dest.read_bytes()) == sha, f"Bad source hash for {name}")
        print(name,sha)

def upstream(folder):
    for name, sha in PINS.items():
        validate(digest((folder/name).read_bytes()) == sha, "Missing or changed " + name)
    # The unmodified modules import two network-only dependencies. Stub those
    # names, and replace the download function *before* invoking any loader.
    package = "nonlinear_benchmarks"
    stubs = {name:types.ModuleType(name) for name in (package, "progressbar", "requests")}
    modules = {}
    with patch.dict(sys.modules,stubs):
        for name in ("utilities", "benchmarks", "error_metrics"):
            key = package + "." + name
            spec = importlib.util.spec_from_file_location(key, folder/(name+".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[key] = module
            spec.loader.exec_module(module)
            modules[name] = module
    return modules["benchmarks"], modules["error_metrics"].RMSE

def checked(root,path):
    name = Path(path).name
    candidates = {root/path,root/name}
    found = [p for p in candidates if p.is_file()]
    validate(len(found)==1, f"Expected exactly one {name}")
    file = found[0]
    validate(digest(file.read_bytes()) == SOURCES[name]["sha256"], f"Wrong SHA-256 for {name}")
    return file

@contextmanager
def staged_files(system,root,bench):
    if system != "mirror":
        by_path = {Path(path):checked(root,path) for path in MATS[system]}
        load = bench.loadmat
        with patch.object(bench,"loadmat",lambda name:load(by_path[Path(name)])):
            yield
        return
    target = io.BytesIO()
    if all((root/n).is_file() for n in SOURCES if n.endswith(".npy")):
        # Official keys and array payloads, different ZIP metadata.
        arrays = {Path(n).stem:np.load(checked(root,n),allow_pickle=False)
                  for n in SOURCES if n.endswith(".npy")}
        np.savez(target, **arrays)
    else:
        raw = (root/"combined_data.npz").read_bytes()
        validate(len(raw) == 19532226 and
                 hashlib.sha1(b"blob 19532226\0" + raw).hexdigest()
                 == "1b0650c8cd5b89282eec130034c6c9f0d0971f30", "Bad mirror archive")
        target.write(raw)
    target.seek(0)
    load = np.load
    def from_memory(name):
        validate(Path(name).name == "combined_data.npz", "Unexpected path")
        return load(target,allow_pickle=False)
    with patch.object(bench.np, "load", from_memory):
        yield

def as_matrix(v):
    a = np.asarray(v,dtype="<f8")
    validate(a.ndim in (1,2) and np.isfinite(a).all(), "Bad trajectory")
    return np.ascontiguousarray(a.reshape(len(a),-1))

def datasets(root,bench,systems):
    for system in systems:
        func,n,unit,factor,counts = TASKS[system]
        with staged_files(system,root,bench):
            with patch.object(bench,"cashed_download",return_value="."):
                tr,ts = getattr(bench,func)()
        if system == "mirror":
            for amp,a,b in zip(AMPS,tr,ts,strict=True):
                validate(b.state_initialization_window_length == n,"Mirror prefix")
                def parts(obj,split,nr):
                    validate(obj.u.shape == obj.y.shape == (8192,3,nr,2),"Mirror shape")
                    return [(f"{split}_r{i+1}_p{j+1}",as_matrix(obj.u[:,:,i,j]),
                             as_matrix(obj.y[:,:,i,j]),obj.sampling_time)
                            for i in range(nr) for j in range(2)]
                yield system,amp,parts(a,"train",6),parts(b,"test",3)
        else:
            tests = list(ts) if system == "silverbox" else [ts]
            names = ["multisine","arrow_full","arrow_no_extrapolation"] if len(tests)>1 else ["test"]
            validate(all(t.state_initialization_window_length == n for t in tests),"Bad prefix")
            validate([len(t.y)-n for t in tests]==counts,"Bad test lengths")
            if system=="silverbox":
                for var in ("u","y"):
                    np.testing.assert_array_equal(getattr(tests[1],var)[:32000],getattr(tests[2],var))
            def pair(name,obj):
                return name,as_matrix(obj.u),as_matrix(obj.y),obj.sampling_time
            yield system,"single",[pair("train",tr)],[pair(name,obj) for name,obj in zip(names,tests,strict=True)]

def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def write_table(path,records):
    validate(len(records)>0,"Refusing to write an empty result")
    with path.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def score(y,p,n,factor,official):
    # y in native units. p is the full post-prefix output in reporting units.
    validate(p.shape==y[n:].shape,"Scored shape mismatch")
    full = np.vstack((y[:n],p/factor))
    return official(y,full,n_init=n)*factor

def prediction_file(path, samples, channels):
    """Only finite, in-range samples followed by an optional all-NaN suffix."""
    validate(path.stat().st_size == 8*samples*channels, "Bad prediction file length")
    p = np.fromfile(path,dtype="<f8").reshape(samples,channels)
    bad = np.flatnonzero(~np.isfinite(p).all(axis=1))
    count = int(bad[0]) if len(bad) else samples
    validate(np.isnan(p[count:]).all(), "Missing divergence marker")
    validate(np.all(np.abs(p[:count]) <= LIMIT), "Unmarked prediction above divergence limit")
    return p,count

def verify_emps_cubic(coefficients, u, history, pred, finite):
    """Reconstruct each cubic step from its own archived past, including the first bad step.

    Only the declared initialization is observed. Directly testing each local
    identity avoids accumulating platform roundoff over a sensitive trajectory.
    """
    b = np.asarray(coefficients, dtype=np.float64)
    validate(b.shape == (9,) and np.isfinite(b).all(), "Wrong EMPS cubic coefficients")
    n = len(history)
    validate(n >= 2 and len(u) == n + len(pred) and 0 <= finite <= len(pred),
             "Wrong EMPS recurrence lengths")
    y = np.concatenate((history, pred[:finite]))
    end = n + min(finite + 1, len(pred))
    y1, y2 = y[n-1:end-1], y[n-2:end-2]
    terms = np.stack((np.ones_like(y1), y1, y2, u[n-1:end-1], u[n-2:end-2],
                      y1*y1*y1, y1*y1*y2, y1*y2*y2, y2*y2*y2), axis=1)
    contributions = terms * b
    step = contributions.sum(axis=1)
    # Account for cancellation in the cubic differences, including fused multiply-add.
    rounding = 64 * np.finfo(float).eps * np.maximum(1., np.abs(contributions).sum(axis=1))
    validate(np.isfinite(step).all() and
             np.all(np.abs(pred[:finite] - step[:finite]) <= rounding[:finite]),
             "EMPS cubic recurrence mismatch")
    if finite < len(pred):
        validate(abs(step[finite]) > LIMIT, "EMPS cubic marked divergent before crossing limit")
        print(f"EMPS cubic: sample {end}, reconstructed {step[finite]:.8g} mm, limit {LIMIT:g} mm")

def verify_component(row, pred, observed, rmse, n, finite):
    """Cross-check the failure marker and the descriptive metrics in reporting units."""
    diverged = finite < len(pred)
    validate(row["status"] == ("diverged" if diverged else "ok"), "Incorrect failure status")
    validate(int(row["finite"]) == finite, "Wrong finite prefix")
    expected_index = str(n+finite+1) if diverged else ""
    validate(row["first_invalid"] == expected_index, "Bad divergence time")
    if diverged:
        mae,bias,p95,fit = np.inf,np.nan,np.inf,None
    else:
        errors = pred-observed
        absolute = np.abs(errors)
        mae,bias,p95 = np.mean(absolute),np.mean(errors),np.quantile(absolute,0.95)
        fit = (None if np.all(observed == observed[0])
               else 100*(1-rmse/np.std(observed)))
    claimed = [float(row[key]) for key in ("rmse","mae","bias","p95")]
    np.testing.assert_allclose(claimed,[rmse,mae,bias,p95],rtol=1e-9,atol=1e-10,
                               err_msg="Component RMSE, MAE, bias or p95 differs")
    if fit is None:
        validate(row["fit_percent"] == "", "Undefined fit must be blank")
    else:
        np.testing.assert_allclose(float(row["fit_percent"]),fit,rtol=1e-9,atol=1e-10,
                                   err_msg="Incorrect fit percentage")

def verify_julia(run,system,amp,train,test,official,*,baseline=None):
    n,unit,factor = TASKS[system][1:4]
    folder=run/system/amp
    signals = rows(folder/"signals.csv")
    source_rows = {r["trial"]:r for r in signals}
    validate(len(source_rows)==len(signals),"Duplicate signal trial")
    validate(set(source_rows)=={trial[0] for trial in train+test},"Wrong signal trials")
    for name,u,y,dt in train+test:
        rec=source_rows[name]
        validate(digest(u.tobytes())==rec["u_sha"] and digest(y.tobytes())==rec["y_sha"], "Signal mismatch: "+name)
        validate(float(rec["raw_Ts"])==dt and int(rec["samples"])==len(u),"Time base or length mismatch")
        model_dt = 0.001 if system=="emps" else dt
        jitter = float(rec["max_time_jitter"])
        validate(float(rec["model_Ts"])==model_dt and int(rec["dropped"])==0,
                 "Unexpected modeling grid or dropped observations")
        validate(0<=jitter<5e-8 if system=="emps" else jitter==0,"Invalid clock jitter")
    truth={k:y for k,_,y,_ in test}
    inputs={k:u for k,u,_,_ in test}
    table=rows(folder/"scores.csv")
    rollup=rows(folder/"summary.csv")
    expected=set()
    models={"mean","arx","fir12","polynomial","selected_prediction","selected_simulation","domain"}
    raw_config=(folder/"frozen.toml").read_bytes()
    config=tomllib.loads(raw_config.decode())
    config_sha=digest(raw_config)
    source_sha=dataset_digest(system)
    validate(config["system"]==system and config["amplitude"]==amp,"Wrong frozen study")
    validate(config["source_sha256"]==source_sha,"Wrong frozen dataset SHA")
    validate(config["limit"]==LIMIT,"Wrong divergence limit")
    validate(len(config["models"])==len(set(config["models"])),"Duplicate frozen model")
    if baseline is None:
        validate(set(config["models"]) in (models,models|{"compressed"}),"Unknown model suite")
    else:
        validate(config["models"]==["compressed_kernel"],"Expected only the tagged source comparator")
        original=(baseline/system/amp/"frozen.toml").read_bytes()
        validate(config["reference_sha256"]==digest(original),"Reference configuration mismatch")
        validate(tomllib.loads(original.decode())["budgets"]==config["budgets"],"Changed term budget")
        validate(config["kernel_blob"]=="b1d54613b020eebb89d43b2dd0fa778011450b13","Unexpected source revision")
    validate(config["unit"]==unit and config["factor"]==factor and config["n_init"]==n,"Wrong scoring contract")
    labels=["all"] if system=="mirror" else list(truth)
    keys={(model,label) for model in config["models"] for label in labels}
    validate(len(rollup)==len(keys) and {(r["model"],r["test"]) for r in rollup}==keys,
             "Missing or duplicate model summaries")
    for rec in rollup:
        validate((rec["system"],rec["amplitude"],rec["unit"])==(system,amp,unit),
                 "Wrong summary study or unit")
        model=rec["model"]
        label=rec["test"]
        keys=list(truth) if system=="mirror" else [label]
        components=[]
        for key in keys:
            y=truth[key]
            path=folder/f"{model}__{key}.f64"
            p,finite=prediction_file(path,len(y)-n,y.shape[1])
            if system=="emps" and model=="domain":
                saved=tomllib.loads((folder/"domain.toml").read_text(encoding="utf-8"))
                verify_emps_cubic(saved["equations"][0]["coefficients"], inputs[key][:,0],
                                  y[:n,0]*factor, p[:,0], finite)
            if finite<len(p):
                vals=np.full(y.shape[1],np.inf)
            else:
                vals=score(y,p,n,factor,official)
            for j,value in enumerate(vals,1):
                expected.add((model,key,j))
                matches=[r for r in table if (r["model"],r["trial"],int(r["output"])) == (model,key,j)]
                validate(len(matches)==1,"Missing or duplicate component")
                row=matches[0]
                validate((row["system"],row["amplitude"],row["split"])==(system,amp,"test"),
                         "Wrong component study or split")
                validate(row["dataset_sha256"]==source_sha,"Wrong component dataset SHA")
                validate(digest(p.tobytes())==row["prediction_sha256"],"Prediction SHA mismatch")
                validate(config_sha==row["config_sha256"],"Configuration SHA mismatch")
                validate(int(row["n_init"])==n and int(row["scored"])==len(p) and row["unit"]==unit,"Wrong units or prefix")
                verify_component(row,p[:,j-1],y[n:,j-1]*factor,value,n,finite)
                components.append(value)
        np.testing.assert_allclose(float(rec["rmse"]),np.mean(components),rtol=1e-9,atol=1e-10)
    validate(len(table)==len(expected),"Insufficient or duplicate components")
    print(f"{system}/{amp}: {len(table)} Julia scores, {len(rollup)} summaries passed")

def control_fit(trials,n,factor,kind):
    # Independent reference checks, no nonlinear solver or support selection.
    def design(u,y):
        cols=[np.ones((len(u)-n,1))]
        if kind=="arx":
            cols.extend(y[n-lenlag:len(y)-lenlag]*factor for lenlag in (1,2))
        if kind!="mean":
            cols.extend(u[n-lenlag:len(u)-lenlag] for lenlag in range(1,3 if kind=="arx" else 13))
        return np.hstack(cols)
    x=np.vstack([design(u,y) for _,u,y,_ in trials])
    target=np.vstack([y[n:]*factor for _,u,y,_ in trials])
    return np.linalg.lstsq(x,target,rcond=None)[0]

def control_sim(u,history,b,kind):
    n=len(history)
    pred=np.full((len(u),history.shape[1]),np.nan)
    pred[:n]=history
    if kind=="mean":
        pred[n:]=b[0]
    elif kind=="fir12":
        x=np.hstack([np.ones((len(u)-n,1))]+[u[n-k:len(u)-k] for k in range(1,13)])
        pred[n:]=x@b
    else:
        for i in range(n,len(u)):
            z=np.concatenate(([1.0],pred[i-1],pred[i-2],u[i-1],u[i-2]))@b
            if not np.isfinite(z).all() or np.max(np.abs(z))>LIMIT:
                break
            pred[i]=z
    return pred[n:]

def reference(root,run,bench,official,systems):
    run.mkdir(parents=True,exist_ok=False)
    config=dict(revision=REV,numpy=np.__version__,scipy=scipy.__version__,
                python=platform.python_version(),systems=systems,limit=LIMIT,
                mean="train rows after each prefix",
                arx="intercept, y1,y2 then u1,u2, all channels",fir12="intercept + 12 past inputs",
                source_manifest_sha256=digest(Path(__file__).with_name("sources.toml").read_bytes()))
    (run/"protocol.json").write_text(json.dumps(config,indent=2)+"\n")
    results,summary,signals,archive=[],[],[],{}
    for s,amp,train,test in datasets(root,bench,systems):
        n,unit,factor=TASKS[s][1:4]
        for name,u,y,dt in train+test:
            signals.append(dict(system=s,amplitude=amp,trial=name,samples=len(y),raw_Ts=dt,
                                u_sha=digest(u.tobytes()),y_sha=digest(y.tobytes())))
        for kind in ("mean","arx","fir12"):
            start=time.perf_counter()
            b=control_fit(train,n,factor,kind)
            fit_seconds=time.perf_counter()-start
            archive[f"{s}__{amp}__{kind}__coefficients"]=b
            all_scores=[]
            for name,u,y,_ in test:
                start=time.perf_counter()
                p=control_sim(u,y[:n]*factor,b,kind)
                simulation_seconds=time.perf_counter()-start
                archive[f"{s}__{amp}__{kind}__{name}"]=p
                poisoned=y.copy()
                poisoned[n:]=1e20
                np.testing.assert_array_equal(control_sim(u,poisoned[:n]*factor,b,kind),p)
                bad=np.flatnonzero(~np.isfinite(p).all(axis=1))
                if len(bad):
                    values=np.full(y.shape[1],np.inf)
                else:
                    values=score(y,p,n,factor,official)
                    np.testing.assert_allclose(values,np.sqrt(np.mean((p-y[n:]*factor)**2,axis=0)),
                                               rtol=1e-9,atol=1e-10)
                for j,v in enumerate(values,1):
                    results.append(dict(system=s,amplitude=amp,model=kind,trial=name,output=j,
                                        n_init=n,scored=len(y)-n,unit=unit,rmse=v,
                                        first_invalid=bad[0]+n+1 if len(bad) else "",
                                        fit_seconds=fit_seconds,simulation_seconds=simulation_seconds,
                                        coefficient_sha=digest(b.tobytes()),prediction_sha=digest(p.tobytes())))
                all_scores.append(values)
            for label,vals in ([("all",all_scores)] if s=="mirror" else
                               [(item[0],v) for item,v in zip(test,all_scores,strict=True)]):
                summary.append(dict(system=s,amplitude=amp,model=kind,test=label,
                                    unit=unit,rmse=np.mean(vals)))
        print(f"{s}/{amp}: official loader, metric and three controls verified")
    write_table(run/"signals.csv",signals)
    write_table(run/"scores.csv",results)
    write_table(run/"summary.csv",summary)
    np.savez_compressed(run/"controls.npz",**archive)
    with np.load(run/"controls.npz",allow_pickle=False) as stored:
        for key,data in archive.items():
            np.testing.assert_array_equal(stored[key],data)
    print(f"Verified {len(archive)} archived arrays from {len(signals)} records")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("fetch-code","reference","verify"))
    parser.add_argument("cache",type=Path)
    parser.add_argument("run",type=Path,nargs="?")
    parser.add_argument("--kernel-reference",type=Path,help="Use only for source_forward.jl runs")
    parser.add_argument("--systems",nargs="+",choices=list(TASKS),default=list(TASKS))
    args=parser.parse_args()
    folder=args.cache/"verifier"
    if args.action=="fetch-code":
        fetch_code(folder)
        return
    if args.run is None:
        parser.error("Provide the run directory")
    bench,metric=upstream(folder)
    if args.action=="reference":
        reference(args.cache,args.run,bench,metric,args.systems)
    else:
        for group in datasets(args.cache,bench,args.systems):
            verify_julia(args.run,*group,metric,baseline=args.kernel_reference)

if __name__=="__main__":
    main()

