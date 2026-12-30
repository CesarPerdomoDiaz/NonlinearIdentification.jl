"""Local invented packets only. No package discovery, data directories or subprocesses."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blind_writer as w
import invented as toy
import servo_verify as s

PARENT = toy.digest(b"purely invented parent")


def command(*args):
    output = StringIO()
    with redirect_stdout(output):
        w.cli(list(map(str, args)))
    return json.loads(output.getvalue())


def envelope(tag, parent, files):
    lines = [f"servo-pack-v1\t{tag}\t{parent}\n"]
    lines.extend(f"{name}\t{toy.digest(files[name])}\n" for name in sorted(files))
    return "".join(lines).encode("ascii")


def packet(root, tag, parent, files, manifest=None):
    root.mkdir()
    for name, buf in files.items():
        (root/name).write_bytes(buf)
    if manifest is None:
        manifest = envelope(tag, parent, files)
    (root/"manifest.tsv").write_bytes(manifest)
    return root, toy.digest(manifest)


def inert(jump=False):
    lines = ["servo-training-v1\tindex\tposition_m\tapplied_N"]
    for run, n in enumerate((211, 253, 237, 281)):
        for k in range(1, n+1):
            y = {6: "-1.5", 7: "1.5"}.get(k, "0") if jump else "0"
            u = "NA" if k == n else "0"
            lines.append(f"r{run}\t{k}\t{y}\t{u}")
    return ("\n".join(lines)+"\n").encode("ascii")


def invented_fixed(inputs):
    files, links = {}, ["unit\tplan"]
    for unit, raw in inputs.items():
        digest = toy.digest(raw)
        if unit == "moving":
            # Keep all five supplied laws close to the invented linear fixture.
            speeds = (.045, .115, .22, .38, .66, 1.05, 1.55, 2.35)
            curve = "\t".join(str(.625*v) for v in speeds)
            laws = (f"servo-laws-v1\t{digest}\nviscous\t0.75\n"
                    "dry\t0.62\t0.001\t0.002\nweakening\t0.62\t0.001\t0.002\t0.01\t0.15\n"
                    f"table\t{curve}\nsigned\t{curve}\n").encode("ascii")
        else:
            status = "singular" if unit == "still" else "no_convergence"
            laws = ("servo-laws-v1\t"+digest+"\n"+"".join(
                f"{n}\tfailed\t{status}\n" for n in ("viscous","dry","weakening","table","signed")
            )).encode("ascii")
        files[unit+".laws.tsv"] = laws
        for j in range(4):
            key = unit+"_"+str(j)
            links.append(unit+"\t"+key)
            if j == 3:
                # All laws reach a valid q8 then cross the guard at q9.
                body = [f"servo-plan-v1\t{key}\t0\t0\t3"]
                body += [f"prefix\t{i}\t0\t0" for i in range(1,7)]
                body += ["prefix\t7\t0.71\t0", "reference\t8\t0", "reference\t9\t0"]
                b = ("\n".join(body)+"\n").encode("ascii")
            else:
                b = toy.plan((1, 2, 27)[j]).replace(b"toy", key.encode("ascii"))
            files[key+".plan.tsv"] = b
    files["links.tsv"] = ("\n".join(links)+"\n").encode("ascii")
    return files


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.root = HERE/("invented_"+self._testMethodName)
        self.root.mkdir(exist_ok=False)
        self.addCleanup(self.remove_fixture)

    def remove_fixture(self):
        self.assertEqual(self.root.resolve().parent, HERE)
        self.assertTrue(self.root.name.startswith("invented_test_"))
        shutil.rmtree(self.root)

    def check_pack(self, folder, tag, parent, expected, digest):
        self.assertEqual({p.name for p in folder.iterdir()}, expected | {"manifest.tsv"})
        payload = {name:(folder/name).read_bytes() for name in expected}
        manifest = (folder/"manifest.tsv").read_bytes()
        self.assertEqual(toy.digest(manifest), digest)
        self.assertEqual(manifest, envelope(tag, parent, payload))
        for data in payload.values():
            self.assertTrue(data.isascii() and data.endswith(b"\n") and b"\r" not in data)
        return payload

    def test_bad_envelope_or_payload(self):
        files = {"A.training.tsv":b"alpha\n", "a_.training.tsv":b"beta\n"}
        m = envelope("train", PARENT, files)
        head, a, b = m.splitlines(keepends=True)
        for i, bad in enumerate((head+b+a, head+a+a, head+a, m[:-1], m.replace(b"\n", b"\r\n"),
                                 m.replace(b"train\t", b"fixed\t"),
                                 m.replace(PARENT.encode(), b"ZZ"),
                                 m.replace(b"A.training", b"../A.training"),
                                 m.replace(toy.digest(b"alpha\n").encode(), b"0"*64))):
            pack = packet(self.root/str(i), "train", PARENT, files, bad)
            self.assertRaises(s.Blocked, w.receive, *pack, "train")
        pack = packet(self.root/"train", "train", PARENT, files)
        self.assertEqual(w.receive(*pack, "train"), files)
        self.assertRaises(s.Blocked, w.receive, pack[0], PARENT, "train")
        (pack[0]/"extra.tsv").write_bytes(b"extra\n")
        self.assertRaises(s.Blocked, w.receive, *pack, "train")
        for i, extra in enumerate(("unexpected.tsv", "x.bad.training.tsv", "other.plan.tsv")):
            pack = packet(self.root/("other"+str(i)), "train", PARENT, {**files, extra:b""})
            self.assertRaises(s.Blocked, w.receive, *pack, "train")
        self.assertRaises(s.Blocked, w.local, "relative")

    def test_reject_all_training_before_any_optimization(self):
        files = {"A.training.tsv":inert(), "B.training.tsv":inert()[:-1]}
        train = packet(self.root/"train", "train", PARENT, files)
        writer = toy.digest(w.snapshot()["implementation.tsv"])
        with patch.object(s, "fit_packet", side_effect=AssertionError("premature fit")):
            self.assertRaises(s.Blocked, w.pyfit, train, writer, self.root/"invalid")
            self.assertRaises(s.Blocked, w.pyfit, train, PARENT, self.root/"wrongwriter")
            valid = packet(self.root/"valid", "train", PARENT, {"A.training.tsv":inert()})
            self.assertRaises(s.Blocked, w.pyfit, valid, writer, valid[0]/"result")
            self.assertRaises(FileExistsError, w.pyfit, valid, writer, self.root)
            self.assertFalse((valid[0]/"result").exists())
            sibling = self.root/"sibling"
            self.assertEqual(w.output_root(sibling, valid[0], train[0]), sibling)
            self.assertTrue(sibling.is_dir())
        self.assertFalse((self.root/"invalid").exists())

    def test_ineligible_finite_start_bounds_and_pick_binding(self):
        # A smaller finite loss is ineligible when the solver did not converge.
        methods = {}
        for name, (_, _, starts) in s.SPECS.items():
            trials = [dict(initial=p, parameters=p, start=i, termination="limit",
                           scipy_status=0, converged=False, loss=.01)
                      for i, p in enumerate(starts, 1)]
            methods[name] = dict(status="no_convergence", starts=trials, chosen=None)
        p = [0., 1.5, .25]
        dry = methods["dry"]
        dry["starts"][1].update(converged=True, parameters=p, termination="success",
                                scipy_status=1, loss=.02)
        dry.update(status="ok", chosen=2, parameters=p, loss=.02,
                   sensitivity=dict(singular_values=[3., 2., 1.], cutoff=1.e-12, rank=3,
                                    near_bounds=[{"parameter":1}, {"parameter":2}]))
        laws = s.pack_selected(PARENT, methods)
        report = dict(training=PARENT, independent=toy.digest(laws), blocked=False, methods=methods)
        data = w.opt_bytes(report, laws)
        self.assertIn(b"start\tdry\t1\t0\tevaluation_limit\t0.01\t0.45,0.35,0.08\n", data)
        self.assertIn(b"pick\tdry\tok\t2\t3\t3.0,2.0,1.0\t1,1,0\n", data)
        dry["chosen"] = 1
        self.assertRaises(s.Blocked, w.opt_bytes, report, laws)

    def test_fixed_binding_and_four_distinct_links(self):
        inputs = {"still":inert(), "jump":inert(True)}
        training = {n:s.parse_training(b, toy.digest(b)) for n,b in inputs.items()}
        files = invented_fixed(inputs)
        links, plan = files["links.tsv"], files["still_0.plan.tsv"]
        cases = [
            {"links.tsv": links.replace(b"unit\tplan", b"plan\tunit")},
            {"links.tsv": links.replace(b"still_0", b"still_1")},
            {"links.tsv": links.replace(b"still_0", b"missing")},
            {"links.tsv": links.replace(b"still\tstill_0", b"jump\tstill_0")},
            {"still_0.plan.tsv": plan.replace(b"still_0", b"impostor")},
            {"still_0.plan.tsv": plan+b"force\t8\t0\n"},
            {"still.laws.tsv": files["jump.laws.tsv"]},
            {"spare.plan.tsv": plan}, {"other.laws.tsv": files["still.laws.tsv"]},
        ]
        for i, changes in enumerate(cases):
            pack = packet(self.root/str(i), "fixed", PARENT, {**files, **changes})
            self.assertRaises(s.Blocked, w.fixed_set, *pack, PARENT, training)
        pack = packet(self.root/"wrong", "fixed", PARENT, files)
        self.assertRaises(s.Blocked, w.fixed_set, *pack, "a"*64, training)

    def test_bad_successful_fixed_law_blocks_instead_of_na(self):
        raw = inert(True)
        tr = s.parse_training(raw, toy.digest(raw))
        bad = toy.frozen(tr.digest)
        model = s.parse_laws(bad, toy.digest(bad), tr.digest)
        # A fabricated previously frozen failure record, without optimization.
        methods = {n:{"status":"no_convergence"} for n in s.METHODS}
        fit = s.json_bytes({"stage":"fit-v1", "implementation":s.identity(),
                            "training":tr.digest, "methods":methods, "blocked":False,
                            "independent":toy.digest(s.pack_selected(tr.digest, methods))})
        report = json.loads(s.check_packet(tr, fit, toy.digest(fit), bad, model.digest))
        self.assertTrue(report["blocked"])
        with self.assertRaisesRegex(s.Blocked, "viscous failed at sample 8"):
            w.fixed_bytes(report, model)

    def test_invented_end_to_end_and_staging(self):
        freeze = self.root/"freeze"
        pins = command("freeze", "--out", freeze)
        for name, digest in pins.items():
            self.assertEqual(toy.digest((freeze/name).read_bytes()), digest)
        writer = pins["implementation.tsv"]
        implementation = (freeze/"implementation.tsv").read_bytes()
        self.assertEqual(implementation, ("servo-writer-v1\t"+pins["source.tsv"]+"\t"
                                          +pins["environment.json"]+"\n").encode("ascii"))
        # One fabricated linear law, one exact zero-sensitivity tie, one impossible start.
        inputs = {"moving":toy.training(52, "linear"), "still":inert(), "jump":inert(True)}
        train = packet(self.root/"train", "train", PARENT,
                       {n+".training.tsv":b for n,b in inputs.items()})
        first = self.root/"first"
        with patch.object(s, "fit_start", wraps=s.fit_start) as fitted:
            a = command("pyfit", "--train", *train, "--writer", writer, "--out", first)
            self.assertEqual(fitted.call_count, 3*9)
        names = {"implementation.tsv"} | {n+ext for n in inputs for ext in (".laws.tsv", ".opt.tsv")}
        fit = self.check_pack(first/"pyfit", "pyfit", train[1], names, a["pyfit"])
        self.assertEqual(fit["implementation.tsv"], implementation)
        fit_index = (first/"private"/"index.json").read_bytes()
        self.assertEqual(toy.digest(fit_index), a["private_index"])
        for unit, raw in inputs.items():
            laws = fit[unit+".laws.tsv"]
            lines = fit[unit+".opt.tsv"].decode("ascii").splitlines()
            self.assertEqual(lines[0].split("\t"), ["servo-opt-v1", toy.digest(raw), toy.digest(laws)])
            self.assertEqual(len(lines), 15)
            records = [line.split("\t") for line in lines[1:]]
            self.assertTrue(all(len(r)==7 for r in records))
            log = (first/"private"/(unit+".fit.json")).read_bytes()
            self.assertEqual(toy.digest(log), json.loads(fit_index)["logs"][unit])
            report = json.loads(log)
            if unit == "moving":
                self.assertEqual(records[1][:5], ["pick", "viscous", "ok", "1", "1"])
                self.assertAlmostEqual(float(records[0][-1]), .625, places=8)
                self.assertEqual(laws.splitlines()[1], b"viscous\t"+records[0][-1].encode("ascii"))
                self.assertLess(float(records[0][-2]), 1.e-20)
            elif unit == "still":
                for r in records:
                    if r[0] == "pick":
                        self.assertEqual(r[2:5], ["singular", "1", "0"])
                        self.assertTrue(all(float(v)==0. for v in r[5].split(",")))
                        self.assertEqual(len(r[5].split(",")), len(r[6].split(",")))
            else:
                for r in records:
                    if r[0] == "start":
                        self.assertEqual(r[3:], ["0", "invalid_initial", "NA", "NA"])
                    else:
                        self.assertEqual(r[2:], ["no_convergence", "0", "NA", "NA", "NA"])
                self.assertEqual(report["methods"]["dry"]["starts"][0]["failed_trials"][0]["k"], 8)

        binding = first, a["pyfit"], a["private_index"]
        with patch.object(w, "fixed_set", side_effect=AssertionError("premature fixed access")):
            for bad in ((first, PARENT, binding[2]), (first, binding[1], PARENT)):
                self.assertRaises(s.Blocked, w.pyissue, train, bad, None, writer, self.root/"invalid")
        files = invented_fixed(inputs)
        fixed = packet(self.root/"fixed", "fixed", a["pyfit"], files)
        second = self.root/"second"
        with patch.object(s, "fit_start", side_effect=AssertionError("unexpected optimizer call")):
            b = command("pyissue", "--train", *train, "--writer", writer, "--first", *binding,
                        "--fixed", *fixed, "--out", second)
        names = {"implementation.tsv"} | {u+".fixed.tsv" for u in inputs}
        names.update(u+"_"+str(i)+".issued.tsv" for u in inputs for i in range(4))
        issue = self.check_pack(second/"pyissue", "pyissue", fixed[1], names, b["pyissue"])
        self.assertEqual(issue["implementation.tsv"], implementation)
        for unit, raw in inputs.items():
            model_digest = toy.digest(files[unit+".laws.tsv"])
            lines = issue[unit+".fixed.tsv"].decode("ascii").splitlines()
            self.assertEqual(lines[0].split("\t"), ["servo-fixed-v1", toy.digest(raw), model_digest])
            self.assertEqual([x.split("\t")[0] for x in lines[1:]], list(s.METHODS))
            for row in lines[1:]:
                self.assertEqual(row.endswith("\tNA"), unit != "moving")
            for i, horizon in enumerate((1, 2, 27, 3)):
                key = unit+"_"+str(i)
                data = issue[key+".issued.tsv"].decode("ascii").splitlines()
                self.assertEqual(data[0].split("\t"), ["servo-issue-v1", key, model_digest,
                                                       toy.digest(files[key+".plan.tsv"])])
                self.assertEqual(len(data), 1+5*(horizon+1))
                for j, name in enumerate(s.METHODS):
                    start = 1+j*(horizon+1)
                    status = {"jump":"no_convergence", "still":"singular",
                              "moving":"diverged" if i==3 else "ok"}[unit]
                    bad = {"diverged":"2", "ok":"0"}.get(status, "1")
                    self.assertEqual(data[start].split("\t"), ["status", name, status, bad])
                    for k, row in enumerate(data[start+1:start+1+horizon], 8):
                        fields = row.split("\t")
                        self.assertEqual(fields[:2], [name, str(k)])
                        if status != "ok":
                            self.assertEqual(fields[2:], ["NA", "NA"])
                        elif k == 8:
                            self.assertEqual(float(fields[3]), -.375)
                            if name == "viscous":
                                z = (.021-.018)/.02 - .01*8.*.021
                                self.assertAlmostEqual(float(fields[2]), .018+.04*z/1.0075, places=15)
        # Private logs are also pinned. Changing one must stop before accessing fixed.
        path = first/"private"/"moving.fit.json"
        path.write_bytes(path.read_bytes()+b"\n")
        with patch.object(w, "fixed_set", side_effect=AssertionError("premature fixed access")):
            self.assertRaises(s.Blocked, w.pyissue, train, binding, None, writer, self.root/"invalid")


if __name__ == "__main__":
    unittest.main()
