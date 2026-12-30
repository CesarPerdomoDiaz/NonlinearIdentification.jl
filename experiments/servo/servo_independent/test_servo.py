"""Black-box and numerical checks on invented packets only."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import servo_verify as s
import invented as toy
import numpy as np


def training():
    b = toy.training(2)
    return s.parse_training(b,toy.digest(b))


def models(tr):
    b = toy.frozen(tr.digest)
    return s.parse_laws(b,toy.digest(b),tr.digest)


def parse_plan(buf):
    return s.parse_plan(buf,toy.digest(buf))


def corrupt(b, old, new):
    assert old in b
    return b.replace(old,new,1)


# Independent oracle. Trapezoids on the actual polygon, then position bisection.
KNOT = (0.,.045,.115,.22,.38,.66,1.05,1.55,2.35)


def polygon(v, p):
    t = abs(v)
    sign = -1. if v < 0. else 1.
    left = yl = 0.
    for right, yr in zip(KNOT[1:],p):
        if t <= right:
            return sign*(yl+(yr-yl)*((t-left)/(right-left)))
        left, yl = right, yr
    return sign*p[-1]


def drag(v, name, p):
    if name in ("signed","table"):
        a, b = v-.02, v+.02
        points = [a]+[x for x in BREAKS if a<x<b]+[b]
        return math.fsum((polygon(lo,p)+polygon(hi,p))*(hi-lo)
                         for lo,hi in zip(points,points[1:]))/.08
    f = p[0]*v
    if len(p)>1:
        f += p[1]*math.tanh(v/.045)+p[2]*abs(v)*v
    if len(p)>3:
        f += p[3]*math.exp(-(v/p[4])**2)*math.tanh(v/.045)
    return f


BREAKS = sorted(set(KNOT).union(-k for k in KNOT))


def position_root(last, q, um, u, name, p):
    def f(x):
        return ((x-2*q+last)/.0004 + 8*q + drag((x-last)/.04,name,p) - (um+u)/2.)
    a,b = -1.5,1.5
    if f(a)>0. or f(b)<0.:
        return None
    for _ in range(65):
        mid = (a+b)/2.
        if mid in (a,b):
            break
        if f(mid)>0.:
            b = mid
        else:
            a = mid
    return min((a,b),key=lambda x: abs(f(x)))


def oracle(run, name, law, closed):
    # Explicit, one-based indices, including all seven original observations.
    y,u = [None,*run.y[:7]],[None,*run.u]
    if closed:
        n = run.horizon + 7
        ref = [None]*8 + list(run.refs)
    else:
        n = len(run.y)
    out = []
    for k in range(7,n):
        if closed and k>=8:
            value = run.kp*(ref[k]-y[k])-run.kd*(y[k]-y[k-1])/.020
            u.append(max(-7.5,min(7.5,value)))
        predicted = position_root(y[k-1],y[k],u[k-1],u[k],name,law)
        if predicted is None:
            return k-6,[]
        y.append(predicted)
        out.append((predicted,u[k]))
    return 0,out


class WireTests(unittest.TestCase):
    def test_digest_encoding_fields(self):
        b = toy.training()
        good = toy.digest(b)
        for sha in [good.upper(), "a"*64, good[:-1]]:
            self.assertRaises(s.Blocked,s.parse_training,b,sha)
        for bad in [b+b"\n", b[:-1], b.replace(b"\n",b"\r\n"), b"\xef\xbb\xbf"+b,
                    b.replace(b"\t",b" ",1), b.replace(b"invented_1_0",b"a"*49),
                    b.replace(b"invented_1_0",b"one/two"),
                    b.replace(b"invented_1_1",b"invented_1_0"),
                    corrupt(b,b"\tNA\n",b"\t0\n"),corrupt(b,b"\t2\t",b"\t3\t"),
                    corrupt(b,b"\t1\t",b"\t01\t"),corrupt(b,b"\t1\t",b"\t1\t0\t")]:
            with self.assertRaises(s.Blocked):
                s.parse_training(bad,toy.digest(bad))
        for bad in ["nan","inf","0x01","1e9999"," 0", "1_0", ".", "NA", "-1.50001",
                    "-1e-9999", ".3E-500"]:
            self.assertRaises(s.Blocked,s.number,bad,1.5)
        for value in ("+1.50e0","-1.5","-.8","1.","0","-0.0","-0.0e-500","5e-324"):
            self.assertEqual(s.number(value,1.5),float(value))

    def test_order_and_lengths(self):
        tr = training()
        self.assertEqual([len(x.y) for x in tr.runs],[211,253,237,281])
        self.assertTrue(all(len(x.y)==len(x.u)+1 for x in tr.runs))
        b = toy.training(1)
        lines = b.splitlines(keepends=True)
        for idx,token in [(2,b"-1.5000001"),(3,b"7.50001"),(3,b"NA")]:
            fields = lines[1].rstrip().split(b"\t")
            fields[idx] = token
            bad = lines[0]+b"\t".join(fields)+b"\n"+b"".join(lines[2:])
            self.assertRaises(s.Blocked,s.parse_training,bad,toy.digest(bad))

    def test_laws(self):
        tr = training()
        b = toy.frozen(tr.digest)
        laws = models(tr)
        self.assertEqual(tuple(laws.laws),s.METHODS)
        self.assertEqual(s.encode_laws(tr.digest,laws.laws),b)
        for old,new in [(b"viscous",b"dry"), (b"\t1.1\n",b"\t1\t2\n"),
                        (b"\t1.1\n",b"\t-0.0001\n"),(b"\t0.3\n",b"\t0.079\n"),
                        (b"\t1.1\n",b"\tfailed\tdiverged\n"),(b"0.11",b"2.41"),
                        (b"-0.09",b"-2.401")]:
            bad = corrupt(b,old,new)
            self.assertRaises(s.Blocked,s.parse_laws,bad,toy.digest(bad),tr.digest)
        self.assertRaises(s.Blocked,s.parse_laws,b,toy.digest(b),"a"*64)
        self.assertRaises(s.Blocked,s.parse_laws,b+b,"\n",tr.digest)

    def test_plans(self):
        self.assertEqual(parse_plan(toy.plan(1,0.,100.)).horizon,1)
        b = toy.plan(5)
        for bad in [toy.plan(0),toy.plan(1,-.01,2.),toy.plan(1,0.,100.00001),
                    b+b"reference\t12\t0\n",corrupt(b,b"prefix\t1\t",b"prefix\t2\t"),
                    corrupt(b,b"-0.375",b"-7.501"),corrupt(b,b"0.003",b"1.5001"),
                    corrupt(b,b"reference\t8\t",b"force\t8\t"),
                    corrupt(b,b"reference\t8\t",b"reference\t8\t1\t"),
                    corrupt(b,b"reference\t8\t",b"reference\t7\t"),
                    corrupt(b,b"toy",b"bad:id")]:
            self.assertRaises(s.Blocked,parse_plan,bad)

    def test_receipt_rejections(self):
        tr = training()
        methods = {n:"no_convergence" for n in s.METHODS}
        b = s.encode_laws(tr.digest,methods)
        model = s.parse_laws(b,toy.digest(b),tr.digest)
        p = parse_plan(toy.plan(4))
        ok = s.issue(model,p)
        for old,new in [(b"\tNA\tNA\n",b"\t0\t0\n"),(b"\t1\n",b"\t0\n"),
                        (b"no_convergence",b"other"),(b"\t8\t",b"\t9\t"),
                        (b"\tviscous\t",b"\tdry\t"),(b"\ttoy\t",b"\tother\t"),
                        (b"no_convergence\t1",b"diverged\t5")]:
            bad = corrupt(ok,old,new)
            self.assertRaises(s.Blocked,s.parse_issue,bad,toy.digest(bad),model.digest,p)
        self.assertRaises(s.Blocked,s.parse_issue,ok,toy.digest(ok),model.digest,parse_plan(toy.plan(5)))


class NumericalTests(unittest.TestCase):
    def test_inverse_at_breaks_tails_and_extreme_slopes(self):
        xs = [0.,1.e-14,.03,2.75,7.,20.,150.]
        xs.extend(t+d+e for t in KNOT[1:] for d in (-.02,0.,.02)
                  for e in (-1.e-11,0.,1.e-11))
        v = np.unique(np.array(xs+[-x for x in xs]))
        for name,(lo,hi,starts) in s.SPECS.items():
            cases = [lo,hi,*starts]
            if name in ("table","signed"):
                cases.extend([tuple([lo[0],hi[0]]*4),tuple([hi[0],lo[0]]*4)])
            if name=="weakening":
                cases.extend([(0.,0.,0.,1.2,.08),(2.,1.5,.5,1.2,.08)])
            for p in cases:
                inv = s.inverse(name,p)
                truth = np.array([drag(float(x),name,p) for x in v])
                curve = s.force(name,p,v)
                np.testing.assert_allclose(curve,truth,atol=2.e-12,rtol=3.e-14)
                np.testing.assert_allclose(curve,-curve[::-1],atol=2.e-13)
                actual = [inv(float(z)) for z in v+.01*truth]
                np.testing.assert_allclose(actual,v,atol=2.e-13,rtol=3.e-15)
                slope = s.derivatives(name,p,v)[1]
                self.assertGreater(float(np.min(1.+.01*slope)),.31)
                if name in ("signed","table"):
                    exact = [(polygon(x+.02,p)-polygon(x-.02,p))/.04 for x in v]
                    np.testing.assert_allclose(slope,exact,atol=2.e-12)
        p = (2.4,0.)*4
        self.assertNotEqual(float(s.force("table",p,[.045])[0]),2.4)

    def test_position_bisection_and_weighted_fixed_loss(self):
        tr = training()
        exp = s.Experiment(tr)
        for name,p in models(tr).laws.items():
            r,_,bad = exp.evaluate(name,p)
            self.assertIsNone(bad)
            mse = []
            for run in tr.runs:
                first,path = oracle(run,name,p,False)
                self.assertEqual(first,0)
                e = np.array(path)[:,0]-np.array(run.y[7:])
                mse.append(float(np.mean(e*e)))
            avg = math.fsum(mse)/4
            self.assertLessEqual(abs(s.loss(r)-avg),1.e-14+1.e-8*abs(avg))
            self.assertEqual(len(r),954)

    def test_force_indexing_and_no_restarts(self):
        tr = training()
        base = s.Experiment(tr)
        p = (.7,)
        r0,_,_ = base.evaluate("viscous",p)
        self.assertNotAlmostEqual(s.loss(r0),float(np.mean((r0/base.weight)**2)),places=9)
        run = tr.runs[0]
        def edit(field,i):
            v = list(getattr(run,field))
            v[i] += .01
            run1 = replace(run,**{field:tuple(v)})
            exp = s.Experiment(replace(tr,runs=(run1,*tr.runs[1:])))
            return exp.evaluate("viscous",p)[0]
        np.testing.assert_array_equal(edit("y",0),r0)
        np.testing.assert_array_equal(edit("u",4),r0)
        self.assertEqual(np.flatnonzero(edit("y",30)-r0).tolist(),[23])
        self.assertEqual(np.flatnonzero(edit("u",-1)-r0).tolist(),[203])
        self.assertNotEqual(edit("u",5)[0],r0[0])
        self.assertNotEqual(edit("u",6)[0],r0[0])
        self.assertEqual(edit("u",7)[0],r0[0])
        np.testing.assert_array_equal(edit("u",5)[204:],r0[204:])

    def test_analytic_jacobian(self):
        exp = s.Experiment(training())
        for name,(_,_,starts) in s.SPECS.items():
            p = np.array(starts[0])
            r,v,bad = exp.evaluate(name,p)
            self.assertIsNone(bad)
            jac = exp.tangent(name,p,v)
            for j in range(len(p)):
                d = np.zeros_like(p)
                d[j] = 3.e-6
                fd = (exp.evaluate(name,p+d)[0]-exp.evaluate(name,p-d)[0])/(2*d[j])
                np.testing.assert_allclose(jac[:,j],fd,rtol=4.e-5,atol=1.e-8)
            diag = s.sensitivity(exp,name,p)
            self.assertEqual(diag["rank"],len(p))

    def test_closed_loop_indexing_against_position_bisection(self):
        plan = parse_plan(toy.plan(71, 37., 2.5))
        plan = replace(plan, refs=(4., -4., *plan.refs[2:]))
        for name, law in models(training()).laws.items():
            good = s.simulate(plan, name, law)
            bad, expected = oracle(plan, name, law, True)
            self.assertEqual((bad, good.status, good.first_bad), (0, "ok", 0))
            self.assertEqual([u for q, u in good.values[:3]], [plan.u[6], 7.5, -7.5])
            actual = np.asarray(good.values)
            diff = np.abs(actual - np.asarray(expected))
            self.assertTrue(np.all(diff <= (1.e-9, 1.e-7)), name)
            changed = replace(plan, refs=(-4., *plan.refs[1:]))
            other = s.simulate(changed, name, law)
            self.assertEqual(other.values[0], good.values[0])
            self.assertNotEqual(other.values[1][0], good.values[1][0])

    def test_exact_position_limit_and_whole_path_failure(self):
        for sign in (-1., 1.):
            plan = replace(parse_plan(toy.plan(1, 0., 0.)),
                           y=(0.,)*6+(.75*sign,), u=(0.,)*5+(6.*sign, 6.*sign))
            edge = s.simulate(plan, "viscous", (0.,))
            self.assertEqual(edge.values, ((1.5*sign, 6.*sign),))
            outside = replace(plan, u=(*plan.u[:6], 6.01*sign))
            self.assertEqual(s.simulate(outside, "viscous", (0.,)), s.PathResult("diverged", 1))
            extended = replace(plan, refs=(0., 0.))
            self.assertEqual(s.simulate(extended, "viscous", (0.,)), s.PathResult("diverged", 2))
            for status in ("no_convergence", "singular"):
                self.assertEqual(s.simulate(extended, "dry", status), s.PathResult(status, 1))

    def test_clipped_differences_rank_threshold_and_active_bounds(self):
        class Diagonal:
            def evaluate(self, name, p):
                if not (0. <= p[0] <= 2. and 0. <= p[1] <= 1.5 and 0. <= p[2] <= .5):
                    raise AssertionError("unclipped perturbation")
                # Unit-coordinate singular values 1, 6eps and exactly 3eps.
                r = [p[0]/2., 2.*s.EPS*p[1], 12.*s.EPS*(p[2]-.5)]
                return np.array(r), None, None
        d = s.sensitivity(Diagonal(), "dry", (0., 0., .5))
        self.assertEqual(d["rank"], 2)
        self.assertEqual(d["singular_values"], [1., 6.*s.EPS, 3.*s.EPS])
        self.assertEqual(d["ratio"], d["cutoff"])
        self.assertEqual([v["side"] for v in d["near_bounds"]], ["lower", "lower", "upper"])
        edge = s.sensitivity(Diagonal(), "dry", (2.e-6, .75, .5*(1.-1.e-6)))
        self.assertEqual([v["parameter"] for v in edge["near_bounds"]], [1, 3])

    def test_failed_perturbation_is_not_rank_zero(self):
        class Edge:
            def evaluate(self, name, p):
                if p[0] < .8:
                    return None, None, {"run":"invented", "first_bad":2, "k":9}
                return np.array([0.]), None, None
        diag = s.sensitivity(Edge(), "viscous", (.8,))
        self.assertIsNone(diag["rank"])
        self.assertEqual(diag["perturbation_failures"][0]["perturbation"], "lower")

    def test_strict_comparison_limits(self):
        paths = {n:s.PathResult("ok", 0, ((0., 0.),)) for n in s.METHODS}
        other = dict(paths)
        other["viscous"] = s.PathResult("ok", 0, ((1.e-9, 1.e-7),))
        other["dry"] = s.PathResult("ok", 0, ((math.nextafter(1.e-9, 1.), 0.),))
        other["weakening"] = s.PathResult("ok", 0, ((0., math.nextafter(1.e-7, 1.)),))
        paths["signed"] = s.PathResult("diverged", 1)
        other["signed"] = s.PathResult("diverged", 2)
        result = s.compare_paths(paths, other)
        self.assertTrue(result["viscous"]["match"])
        self.assertEqual(result["dry"]["first_mismatch"], 1)
        self.assertFalse(result["weakening"]["match"])
        self.assertFalse(result["signed"]["match"])
        base = dict(primary_status="ok", independent_status="ok", fixed_loss=1.e-14,
                    independent_loss=0., fixed_sensitivity={"rank":1})
        methods = {n:dict(base) for n in s.METHODS}
        methods["dry"].update(fixed_loss=math.nextafter(1.e-14, 1.))
        methods["weakening"].update(fixed_loss=.01, independent_loss=.009)
        methods["signed"].update(primary_status="singular")
        compared = s.compare_losses({"methods":methods, "blocked":False},
                                    ("0", "0", ".01", "0", "NA"))
        self.assertTrue(compared["viscous"]["fixed_match"])
        self.assertFalse(compared["dry"]["fixed_match"])
        self.assertTrue(compared["weakening"]["better_independent"])
        self.assertTrue(compared["signed"]["availability_mismatch"])


if __name__ == "__main__":
    unittest.main()
