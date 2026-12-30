"""Fast checks for the independent verifier. No recordings or network."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import os
import json
import numpy as np
from verify import (LIMIT, as_matrix, checked, control_fit, control_sim, dataset_digest,
                    digest, prediction_file, score, validate, verify_component, verify_julia,
                    verify_emps_cubic, write_table)


class ScratchCase(unittest.TestCase):
    def scratch(self):
        """Use a fresh private temp folder or keep fixtures for diagnosis on request."""
        base = os.environ.get("NID_TEST_ARTIFACTS")
        if base:
            path = Path(base) / f"{self._testMethodName}-{uuid4().hex}"
            path.mkdir(parents=True)
            return path
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name)


class CheckVerifier(ScratchCase):
    def test_scored_units_and_prefix(self):
        y=np.arange(20).reshape(10,2)
        p=1000*y[3:]+np.array([3.,4.])
        def reference(actual,pred,n_init):
            self.assertEqual(n_init,3)
            return np.sqrt(np.mean((actual[n_init:]-pred[n_init:])**2,axis=0))
        np.testing.assert_allclose(score(y,p,3,1000,reference),[3,4])
        with self.assertRaises(ValueError):
            score(y,p[:-1],3,1000,reference)
        self.assertNotEqual(np.mean([3,4]),np.sqrt(np.mean(np.array([3,4])**2)))

    def test_control_boundaries_and_poison(self):
        rng=np.random.default_rng(42)
        trials=[]
        for i in [1,2]:
            u=rng.normal(size=(120,1))
            y=np.zeros_like(u)
            y[0]=10*i
            for k in range(2,len(u)):
                y[k]=.4*y[k-1]+u[k-2]
            trials.append((str(i),u,y,1.0))
        b=control_fit(trials,12,1000,"arx")
        np.testing.assert_allclose(b[:,0],[0,.4,0,0,1000],atol=1e-10)
        before=control_sim(u,1000*y[:12],b,"arx")
        np.testing.assert_allclose(before,1000*y[12:],atol=1e-9)
        y[12:]=1e20
        np.testing.assert_array_equal(before,control_sim(u,1000*y[:12],b,"arx"))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            as_matrix([np.inf])
        with self.assertRaises(ValueError):
            as_matrix(np.zeros((1,2,3)))
        with self.assertRaises(ValueError):
            validate(False,"failure")
        with patch.object(Path,"is_file",return_value=True):
            with self.assertRaisesRegex(ValueError,"exactly one"):
                checked(Path("cache"),"SilverboxFiles/SNLS80mV.mat")
        with patch.object(Path,"is_file",return_value=True), patch.object(Path,"read_bytes",return_value=b"wrong"):
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                checked(Path("cache"),"SNLS80mV.mat")

    def test_prediction_markers(self):
        path = self.scratch()/"trial.f64"
        def read(values):
            np.asarray(values,dtype="<f8").tofile(path)
            return prediction_file(path,2,2)[1]
        self.assertEqual(read([LIMIT,-LIMIT,np.nan,np.nan]),1)
        self.assertEqual(read([np.nan]*4),0)
        for bad in ([1.,2.,3.], [1.,2.,-2*LIMIT,0.], [1.,2.,np.inf,np.inf],
                    [1.,2.,np.nan,3.], [np.nan,np.nan,1.,2.]):
            with self.subTest(values=bad), self.assertRaises(ValueError):
                read(bad)

    def test_divergence_and_undefined_fit(self):
        pred = np.array([3.,np.nan])
        target = np.array([3.,3.])
        row = dict(status="diverged",finite="1",first_invalid="52",rmse="Inf",
                   mae="Inf",p95="Inf",bias="NaN",fit_percent="")
        verify_component(row,pred,target,np.inf,50,1)
        for key,value in (("first_invalid","51"),("finite","2"),("status","ok"),
                          ("bias","0"),("fit_percent","0"),("rmse","0")):
            with self.subTest(key=key), self.assertRaises((ValueError,AssertionError)):
                verify_component({**row,key:value},pred,target,np.inf,50,1)
        constant = dict(status="ok",finite="2",first_invalid="",rmse="0",mae="0",
                        p95="0",bias="0",fit_percent="")
        verify_component(constant,target,target,0.,50,2)

    def test_emps_failure_has_a_numeric_cause(self):
        # y[k] = u[k-1] + y[k-1]^3 with two initial samples.
        coefficients = [0.,0.,0.,1.,0.,1.,0.,0.,0.]
        u = np.array([4.,1.,2.,3.,4.])
        history = np.array([0.,3.])
        pred = np.array([28.,21954.,np.nan])
        verify_emps_cubic(coefficients,u,history,pred,2)
        with self.assertRaisesRegex(ValueError, "before crossing"):
            verify_emps_cubic(coefficients,u,history,np.array([28.,np.nan,np.nan]),1)
        with self.assertRaisesRegex(ValueError, "recurrence mismatch"):
            verify_emps_cubic(coefficients,u,history,np.array([28.,21955.,np.nan]),2)
        # Valid finite predictions have no failed row to reconstruct.
        verify_emps_cubic(coefficients,u[:4],history,pred[:2],2)


class CheckJuliaRun(ScratchCase):
    """Tiny synthetic study covering the Julia on-disk contract, without raw data."""
    def setUp(self):
        self.root = self.scratch()
        self.folder = self.root/"tanks"/"single"
        self.folder.mkdir(parents=True)
        u = np.arange(53,dtype="<f8")[:,None]
        self.train = [("train",u,u+1,4.)]
        self.test = [("test",u,u-50,4.)]
        self.signals = [dict(trial=name,samples=len(y),raw_Ts=dt,model_Ts=dt,
                             max_time_jitter=0.,dropped=0,u_sha=digest(x.tobytes()),
                             y_sha=digest(y.tobytes())) for name,x,y,dt in self.train+self.test]
        models = ["mean","arx","fir12","polynomial","selected_prediction",
                  "selected_simulation","domain"]
        source = dataset_digest("tanks")
        self.config = dict(system="tanks",amplitude="single",unit="V",factor=1,
                           n_init=50,limit=LIMIT,models=models,source_sha256=source)
        self.scores,self.summary = [],[]
        # Observed [0,1,2], predicted [1,1,1], fit percentage zero.
        prediction = np.ones(3,dtype="<f8")
        for model in models:
            prediction.tofile(self.folder/f"{model}__test.f64")
            fields = dict(system="tanks",amplitude="single",model=model,unit="V",
                          rmse=np.sqrt(2/3))
            self.summary.append(dict(**fields,test="test"))
            self.scores.append(dict(**fields,split="test",trial="test",output=1,n_init=50,
                scored=3,finite=3,first_invalid="",status="ok",mae=2/3,p95=1.,bias=0.,
                fit_percent=0.,dataset_sha256=source,prediction_sha256=digest(prediction.tobytes())))

    def check_run(self):
        raw = "".join(f"{key} = {json.dumps(value)}\n" for key,value in self.config.items()).encode()
        (self.folder/"frozen.toml").write_bytes(raw)
        for row in self.scores:
            row["config_sha256"] = digest(raw)
        for name,data in (("signals",self.signals),("scores",self.scores),("summary",self.summary)):
            path = self.folder/f"{name}.csv"
            path.unlink(missing_ok=True)
            write_table(path,data)
        def metric(y,p,n_init):
            return np.sqrt(np.mean((p[n_init:]-y[n_init:])**2,axis=0))
        verify_julia(self.root,"tanks","single",self.train,self.test,metric)

    def test_intact(self):
        self.check_run()

    def test_duplicate_signal(self):
        self.signals.append(self.signals[0].copy())
        with self.assertRaisesRegex(ValueError,"Duplicate signal"):
            self.check_run()

    def test_over_limit_despite_matching_digest(self):
        prediction = np.full(3,2*LIMIT,dtype="<f8")
        prediction.tofile(self.folder/"mean__test.f64")
        self.scores[0]["prediction_sha256"] = digest(prediction.tobytes())
        with self.assertRaisesRegex(ValueError,"divergence limit"):
            self.check_run()

    def test_inconsistent_metadata(self):
        for record, changes in (
            (self.config,dict(system="other",amplitude="other",limit=2*LIMIT,source_sha256="wrong",
                              models=self.config["models"]+["mean"])),
            (self.signals[0],dict(model_Ts=0.1,dropped=2,max_time_jitter=1.)),
            (self.summary[0],dict(system="other",amplitude="other",unit="mV")),
            (self.scores[0],dict(system="other",amplitude="other",split="train",first_invalid=52,
                                 dataset_sha256="wrong",mae=0.,bias=2.,p95=3.,fit_percent=1.))):
            for key, value in changes.items():
                with self.subTest(key=key), patch.dict(record,{key:value}):
                    with self.assertRaises((ValueError,AssertionError)):
                        self.check_run()


if __name__=="__main__":
    unittest.main()

