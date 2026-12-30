"""Entirely invented programs, pins, configurations and score rows. No external inputs."""
import csv
import io
import json
import math
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import offline_guard as g


def table(rows, schema):
    fp = io.StringIO(newline="")
    writer = csv.DictWriter(fp, schema.split(), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return fp.getvalue().encode()


@contextmanager
def changed(path, data):
    original = path.read_bytes()
    if original == data:
        raise AssertionError("fixture mutation is a no-op")
    try:
        path.write_bytes(data)
        yield
    finally:
        path.write_bytes(original)


def study_files(folder, s, a, pins):
    folder.mkdir(parents=True)
    unit, factor, n, domain, sizes = g.RULES[s]
    pred = 4 if s == "emps" else 8
    fold = "fit realizations 1:3, validate 4:6" if s == "mirror" else "chronological 80/20"
    dataset = g.sha(s.encode())
    cfg = (f'system="{s}"\namplitude="{a}"\nmodels={json.dumps(g.MODELS)}\n'
           f'n_init={n}\nunit="{unit}"\nfactor={factor}\nsource_sha256="{dataset}"\n'
           f'domain="{domain}"\nfold="{fold}"\nrandomness="none"\nlimit=1e12\n'
           'weighting="pooled rows after independent warm-up"\nprediction_sweep_failed=false\n'
           'simulation_sweep_failed=false\n[budgets]\n'
           f'selected_prediction={pred}\nselected_simulation=8\n[files]\n'
           + "".join(f'"{p}"="{pins[p]}"\n' for p in g.DRIVERS)).encode()
    (folder/"frozen.toml").write_bytes(cfg)
    # Prediction ties on EMPS. The first budget wins only there.
    (folder/"validation.csv").write_bytes(
        (",".join(g.VALIDATION.split())+f"\n4,{1 if pred==4 else 2},2,0,1\n8,1,1,0,1\n").encode())
    scores, summaries = [], []
    for model in g.MODELS:
        bad = (s,model) == ("emps","domain")
        base = dict(system=s, amplitude=a, model=model, unit=unit)
        for t, count in sizes.items():
            vector = g.sha(f"{s}-{a}-{t}".encode())
            for j in range(1, 4 if s == "mirror" else 2):
                scores.append(dict(**base, split="test", trial=t, output=j, scored=count, n_init=n,
                    finite=2186 if bad else count, first_invalid="2207" if bad else "",
                    status="diverged" if bad else "ok", rmse="Inf" if bad else j,
                    mae="Inf" if bad else 1, p95="Inf" if bad else 1, bias="NaN" if bad else 0,
                    fit_percent="" if bad else 75, fit_seconds=0, simulation_seconds=0,
                    fit_bytes=1, simulation_bytes=1, dataset_sha256=dataset, config_sha256=g.sha(cfg),
                    terms=pred if model=="selected_prediction" else 8 if model=="selected_simulation" else 1,
                    prediction_sha256=vector, prediction_sha=vector, coefficient_sha=g.sha(model.encode())))
            if s != "mirror":
                summaries.append(dict(**base, test=t, rmse="Inf" if bad else 1))
        if s == "mirror":
            summaries.append(dict(**base, test="all", rmse=2))
    (folder/"scores.csv").write_bytes(table(reversed(scores), g.SCORES))
    (folder/"summary.csv").write_bytes(table(reversed(summaries), g.SUMMARY))
    return scores, summaries


def fixture(base):
    source, run = base/"source", base/"run"
    (source/"src").mkdir(parents=True)
    (source/"Project.toml").write_bytes(b'name="Invented"\n')
    (source/"src"/"NonlinearIdentification.jl").write_bytes(b'error("do not execute")\n')
    bench = source/"benchmarks"
    (bench/"reference"/"linux").mkdir(parents=True)
    files = {f:b'raise RuntimeError("do not import")\n' for f in g.PROGRAMS}
    files["reference/protocol.json"] = json.dumps(dict(systems=list(g.RULES),
        source_manifest_sha256=g.sha(files["sources.toml"]))).encode()
    files["reference/julia-run.toml"] = files["reference/linux/run.toml"] = b'host="fixture"\n'
    files["reference/kernel-run.toml"] = (
        f'reference_run_sha256="{g.sha(files["reference/julia-run.toml"])}"\n').encode()
    all_scores, all_summaries = [], []
    pins = {k:g.sha(v) for k,v in files.items()}
    for s,a in g.STUDIES:
        scores, summaries = study_files(run/s/a, s, a, pins)
        all_scores.extend(scores)
        all_summaries.extend(summaries)
    for prefix in ("linux/", "julia-", "", "kernel-"):
        def subset(rows):
            for r in rows:
                if prefix == "kernel-":
                    if r["model"] == "selected_simulation":
                        yield {**r, "model":"compressed_kernel"}
                elif prefix == "":
                    if r["model"] in ("mean","arx","fir12"):
                        # A large independent-control difference must never set the Linux verdict.
                        yield {**r, "rmse":7} if r["system"] == "tanks" else r
                else:
                    yield r
        files["reference/"+prefix+"scores.csv"] = table(subset(all_scores), g.SCORES if prefix else g.PY_SCORES)
        files["reference/"+prefix+"summary.csv"] = table(subset(all_summaries), g.SUMMARY)
    for name, buf in files.items():
        (bench/name).write_bytes(buf)
    (base/"protocol.sha256").write_bytes("".join(f"{g.sha(b)}  {k}\n" for k,b in files.items()).encode())
    code = g.sha((source/"src"/"NonlinearIdentification.jl").read_bytes())
    (run/"run.toml").write_bytes((f'git="unavailable"\nsystems={json.dumps(list(g.RULES))}\n'
        'threads=1\nblas_threads=1\ncompressed=false\nos="toy"\njulia="toy"\n'
        f'arch="toy"\nblas="toy"\nutc="test"\n[code]\n"NonlinearIdentification.jl"="{code}"\n').encode())
    return source, run


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = HERE/"invented_guard_test"
        cls.base.mkdir(exist_ok=False)
        if cls.base.resolve().parent != HERE:
            raise AssertionError("unsafe fixture root")
        cls.addClassCleanup(shutil.rmtree, cls.base)
        cls.source, cls.run_dir = fixture(cls.base)
        cls.enterClassContext(patch.object(g, "HERE", cls.base))
        cls.pin, cls.code, cls.pins, cls.books = g.preflight(cls.source)

    def compare_cli(self):
        text = io.StringIO()
        with redirect_stdout(text):
            rc = g.main(["compare",str(self.source),str(self.run_dir),
                         "--pin",self.pin,"--revision","unavailable"])
        return rc, json.loads(text.getvalue())

    def test_metadata_only_full_comparison(self):
        opened = []
        original = g.read
        def monitored(p):
            if self.run_dir in p.parents:
                opened.append(p)
            return original(p)
        with patch.object(g,"read",monitored):
            rc, report = self.compare_cli()
        self.assertEqual((rc, report["linux_within_refit"], report["failed_sweeps"]), (0,True,[]))
        self.assertEqual(set(opened), {self.run_dir/"run.toml"} |
            {self.run_dir/s/a/name for s,a in g.STUDIES
             for name in ("scores.csv","summary.csv","frozen.toml","validation.csv")})
        for name, counts in (("linux",(419,62)), ("windows",(419,62)),
                             ("controls",(180,27)), ("kernel",(60,9))):
            groups = report["comparisons"][name]
            self.assertEqual(tuple(groups[k]["finite"] for k in ("components","summaries")), counts)
        self.assertEqual(len(report["comparisons"]["controls"]["components"]["differences"]), 3)
        self.assertEqual(report["comparisons"]["linux"]["components"]["failures"],
                         ["emps/single/domain/test/1"])

    def test_drift_and_preflight_binding(self):
        program = self.source/"benchmarks"/"runtests.jl"
        with changed(program, b"changed"):
            self.assertRaisesRegex(ValueError, "program or reference drift", g.preflight, self.source)
        code = self.source/"src"/"NonlinearIdentification.jl"
        with changed(code, b"# modified"):
            self.assertRaisesRegex(ValueError, "preflight identity", self.compare_cli)
        with changed(code, b'include("../foreign.jl")\n'):
            self.assertRaisesRegex(ValueError, "include", g.preflight, self.source)
        env = self.run_dir/"run.toml"
        with changed(env, env.read_bytes().replace(b"threads=1",b"threads=2")):
            self.assertRaisesRegex(ValueError,"single-thread",g.candidate,
                                   self.run_dir,self.code,self.pins,"unavailable")

    def test_rehashed_configuration_and_sweep(self):
        folder = self.run_dir/"emps"/"single"
        cfg, scores, sweep = (folder/p for p in ("frozen.toml","scores.csv","validation.csv"))
        raw = cfg.read_bytes()
        for old,new in ((b"80/20",b"90/10"),(b"n_init=20",b'n_init="20"'),
                        (b"selected_prediction=4",b"selected_prediction=8"),
                        (b"prediction_sweep_failed=false",b"prediction_sweep_failed=true"),
                        (self.pins["run.jl"].encode(),b"1"*64)):
            altered = raw.replace(old,new)
            bound = scores.read_bytes().replace(g.sha(raw).encode(),g.sha(altered).encode())
            with changed(cfg,altered), changed(scores,bound):
                self.assertRaises(ValueError,g.check_study,folder,("emps","single"),self.pins,({},{}))
        for tok in (b"NaN",b"1e999",b"-Inf",b"1_0",b"-1e-999"):
            with changed(sweep,sweep.read_bytes().replace(b"4,1,2",b"4,"+tok+b",2")):
                self.assertRaises(ValueError,g.check_study,folder,("emps","single"),self.pins,({},{}))

    def test_limits_and_linux_exit(self):
        for model, gap, expected in (("mean",5e-8,False),("arx",5e-8,True),("arx",2e-7,False)):
            folder = self.run_dir/"emps"/"single"
            files = [folder/p for p in ("scores.csv","summary.csv")]
            def replace(path,schema):
                rows = list(g.rows(path.read_bytes(),schema))
                next(r for r in rows if r["model"]==model)["rmse"] = str(1+gap)
                return table(rows,schema)
            with changed(files[0],replace(files[0],g.SCORES)), changed(files[1],replace(files[1],g.SUMMARY)):
                rc, result = self.compare_cli()
                self.assertEqual((rc,result["linux_within_refit"]),(int(not expected),expected))

    def test_masks_pooling_and_same_budget_consistency(self):
        scores, summary = self.books["windows"]
        emps = scores["emps","single","domain","test","1"]
        mirror = summary["mirror","200mV","arx","all"]
        chosen = scores["tanks","single","selected_simulation","test","1"]
        for row, edit in ((emps,{"first_invalid":"2208"}),(emps,{"bias":"0"}),(emps,{"rmse":"1e999"}),
                          (mirror,{"rmse":str(math.sqrt(14/3))}),(chosen,{"prediction_sha256":"a"*64}),
                          (chosen,{"mae":"NaN"}),(chosen,{"scored":"975"})):
            with patch.dict(row,edit):
                self.assertRaises(ValueError,g.validate,(scores,summary))
        self.assertRaises(ValueError,g.validate,(dict(list(scores.items())[1:]),summary))
        for data in (b"a,a\nx,x\n",b"a,b\nx,x,\n",b"a,b\nx\n"):
            with self.assertRaises(ValueError):
                list(g.rows(data,"a b"))


if __name__ == "__main__":
    unittest.main()
