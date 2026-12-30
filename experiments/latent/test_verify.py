"""Tiny hand-constructed cases only. No generator, run directory or seed."""
import io
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify as v
import numpy as np


def good_fit(method):
    pem = method == "pem"
    return dict(status="ok", t1=0.75 if pem else 0., t2=-0.125 if pem else 0., t3=0.,
                a=0.5 if pem else None, c=0.25 if pem else None, b=0. if pem else None,
                radius=0.5 if pem else 0., attempts=1, rank=3, solves=None if pem else 1,
                transitions=4 if pem else None, observations=5 if pem else None,
                cap=12500 if pem else None, iterations=None, f_calls=None, g_calls=None,
                convergence=True if pem else None, seconds=0.01, bytes=42, gc_seconds=0.001)


def failed_fit(status):
    return dict(good_fit("pem"), status=status, t1=None, t2=None, t3=None,
                a=None, c=None, b=None, radius=None, convergence=False)


def tiny_audit():
    # One device, five training targets. Orthogonal lag columns and zero X'y.
    u = np.array([0., 0., 1., 0., 0.])
    y = np.array([1., 0., 0., 0., 0.])
    support = {m: v.lag_fit(u, y, m) for m in ("linear", "package")}
    fits, scores, traces = {}, {}, {}
    for arm in v.ARMS:
        for m in v.METHODS:
            k = 1, arm, m
            fits[k] = good_fit(m)
            for e in v.ENDPOINTS:
                scores[k + (e,)] = dict(status="ok", n=4, nfinite=4, first_failed=None,
                                         rmse=0.5, p95=1., bias=-0.25)
                traces[k + (e,)] = np.zeros(4)
    audit = v.Audit(fits, scores, traces)
    for arm in v.ARMS:
        audit.arm(1, arm, 5, support, u[:4], y[:4])
    return audit


class Schema(unittest.TestCase):
    def test_import_has_no_generator_or_cli(self):
        for name in ("main", "stimulus", "uniform", "measure", "seed"):
            self.assertFalse(hasattr(v, name))

    def test_exact_keyed_tables(self):
        line = "1\tlinear\tpackage\tfree\t3\tNaN\n"
        head = "device\tarm\tmethod\tendpoint\ttick\tvalue\n"
        key = (1, "linear", "package", "free", 3)
        table = lambda s: v.read_table(io.StringIO(s), "traces", {key})
        self.assertTrue(math.isnan(table(head + line)[key]))
        for s in (head, head + line * 2, head + line.replace("3", "4"),
                  head + line.replace("NaN", "NA"), head + line.replace("NaN", "nan"),
                  head + line.replace("free", "other"), line + head, head + line + "\n"):
            with self.assertRaises(v.InputError):
                table(s)

    def test_fit_and_score_decoding(self):
        key = (1, "linear", "pem")
        head = v.HEADERS["fits"].replace(" ", "\t") + "\n"
        line = ("1 linear pem ok .75 -.125 0 .50 .25 0 .50 1 3 NA 4 5 12500 "
                "NA NA NA true .01 42 .001\n").replace(" ", "\t")
        self.assertEqual(v.read_table(io.StringIO(head + line), "fits", {key})[key], good_fit("pem"))
        path = key + ("free",)
        line = "1 linear pem free diverged 4 1 4 Inf Inf NA\n".replace(" ", "\t")
        head = v.HEADERS["scores"].replace(" ", "\t") + "\n"
        row = v.read_table(io.StringIO(head + line), "scores", {path})[path]
        self.assertEqual(row["rmse"], math.inf)
        self.assertIsNone(row["bias"])
        for name, value in (("cap", "-1"), ("attempts", "1.5"), ("convergence", "True"),
                            ("n", "inf"), ("rmse", "inf"), ("rmse", "1e400"), ("bias", "")):
            with self.assertRaises(ValueError):
                v.parse_field(name, value)

    def test_tolerance_is_absolute_plus_relative(self):
        self.assertTrue(v.close(1e-8, 0.))
        self.assertTrue(v.close(1 + 1.99e-8, 1.))
        self.assertFalse(v.close(1 + 2.01e-8, 1.))
        self.assertFalse(v.close(None, math.nan))
        self.assertFalse(v.close(-math.inf, math.inf))

    def test_artificial_read_only_streams(self):
        # Emulate three short read-only streams, with trace ticks in reverse order.
        dummy = tiny_audit()
        dummy.traces[1, "linear", "package", "free"] = np.array([0., .1, -.2, np.nan])
        def encode(x):
            if x is None:
                return "NA"
            if isinstance(x, float) and math.isnan(x):
                return "NaN"
            return str(x).lower() if isinstance(x, bool) else str(x)
        def lines(name, rows):
            out = [v.HEADERS[name].replace(" ", "\t")]
            for key, row in rows:
                out.append("\t".join(map(encode, (*key, *row.values()))))
            return "\r\n".join(out) + "\r\n"
        stream_data = {
            "fits.tsv": lines("fits", dummy.fits.items()),
            "scores.tsv": lines("scores", dummy.scores.items()),
            "traces.tsv": lines("traces", ((k + (j + 3,), {"value": float(trace[j])})
                                            for k, trace in dummy.traces.items() for j in (3, 2, 1, 0))),
        }
        opened = []
        class Streams:
            def __truediv__(self, filename):
                def open_stream(mode, **kwargs):
                    opened.append((filename, mode))
                    return io.StringIO(stream_data[filename])
                return SimpleNamespace(is_symlink=lambda: False, is_file=lambda: True, open=open_stream)
        with patch.object(v, "DEVICES", (1,)), patch.object(v, "HELD", 4):
            fits, scores, traces = v.read_run(Streams())
        self.assertEqual(opened, [(name, "r") for name in stream_data])
        self.assertEqual(fits, dummy.fits)
        self.assertEqual(scores, dummy.scores)
        self.assertEqual(len(traces), 12)
        for key in dummy.traces:
            np.testing.assert_equal(traces[key], dummy.traces[key])


class Mathematics(unittest.TestCase):
    def test_lag_fit_hand_solution_both_features(self):
        w = np.array([.25, -.5, .75, 0., .25, 0., 0.])
        y = np.array([0., 0., .5, -.75, 1.0625, .625, .6796875])
        for method, u in (("linear", w), ("package", np.arctanh(w))):
            rank, theta = v.lag_fit(u, y, method)
            self.assertEqual(rank, 3)
            np.testing.assert_allclose(theta, (.5, -.125, 2.), atol=1e-13)
            for e in v.ENDPOINTS:
                np.testing.assert_allclose(v.lag_forecast(theta, method, u, y, e), y, atol=1e-13)
        self.assertEqual(v.lag_fit(w, np.zeros(7), "linear"), (1, None))

    def test_strict_rank_screen_and_poles(self):
        y = np.array([1., 0., 0., 0., 0.])
        for value, expected in ((0., 2), (1e-10, 2), (1.01e-10, 3)):
            u = np.array([0., 0., value, 0., 0.])
            self.assertEqual(v.lag_fit(u, y, "linear")[0], expected)
        self.assertAlmostEqual(v.pole_radius((.75, -.125, 1.)), .5)
        self.assertAlmostEqual(v.pole_radius((0., -1.44, 1.)), 1.2)
        self.assertAlmostEqual(v.pole_radius((-2., 0., 0.)), 2.)

    def test_pem_prior_matches_independent_matrix_filter(self):
        # Unrelated values, explicit prior observation, Joseph covariance update.
        u = np.array([0., .7, -.1, .2, .4, -.6])
        y = np.array([9., 1., 2., -.25, -.5, .4])
        abc = (.5, .25, 2.)
        A = np.array([[.5, 0.], [1., .25]])
        Q = np.diag([.012**2, .008**2])
        R = .045**2
        H = np.array([0., 1.])
        P = np.zeros((2, 2))
        m = np.zeros(2)
        expected = []
        for j in range(len(y)):
            expected.append(H @ m)
            if j == len(y) - 1:
                break
            K = P @ H / (H @ P @ H + R)
            B = np.eye(2) - np.outer(K, H)
            P = A @ (B @ P @ B.T + R * np.outer(K, K)) @ A.T + Q
            m = A @ (m + K * (y[j] - H @ m)) + np.array([2. * np.tanh(u[j]), 0.])
        got = v.pem_forecast(abc, u, y, "one_step")
        self.assertEqual(list(got[:2]), [0., 0.])
        self.assertAlmostEqual(got[2], .25 * .008**2 / (.008**2 + R))
        np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-14)
        free = v.pem_forecast(abc, u, y, "free")
        arx = v.lag_forecast((.75, -.125, 2.), "package", u, y, "free")
        np.testing.assert_allclose(free, arx, atol=1e-14)

    def test_information_boundary(self):
        u, y = np.array([.3, .4, .2, .7, .8]), np.array([2., 3., 4., 5., 6.])
        altered = y.copy()
        altered[2] += 5.
        for f in (lambda yy, e: v.lag_forecast((.7, -.1, .4), "linear", u, yy, e),
                  lambda yy, e: v.pem_forecast((.5, .2, .4), u, yy, e)):
            np.testing.assert_array_equal(f(y, "free"), f(altered, "free"))
            prior, changed = f(y, "one_step"), f(altered, "one_step")
            np.testing.assert_array_equal(prior[:3], changed[:3])
            self.assertNotEqual(prior[3], changed[3])

    def test_metrics_and_failure_clock(self):
        s = v.summarize(np.arange(20.), np.ones(20))
        self.assertEqual(s["bias"], 8.5)
        self.assertEqual(s["p95"], 17.)
        self.assertEqual(s["first_failed"], None)
        out = v.lag_forecast((2., 0., 20.), "linear", np.ones(5), np.zeros(5), "free")
        np.testing.assert_equal(out, [0., 0., 20., 60., np.nan])
        s = v.summarize(out, np.zeros(5))
        self.assertEqual(s, dict(n=5, nfinite=3, first_failed=6, rmse=math.inf, p95=math.inf, bias=None))
        self.assertEqual(v.summarize([0., -math.inf], [0., 0.])["first_failed"], 4)


class Evidence(unittest.TestCase):
    def test_bad_metadata_and_missing_evidence(self):
        def issues(row, method="pem", rank=3):
            out = []
            v.check_fit(row, method, (rank, (0., 0., 0.)), 5, out)
            return out
        self.assertFalse(issues(good_fit("pem")))
        for change in (dict(attempts=2), dict(rank=2), dict(seconds=math.nan), dict(gc_seconds=.02),
                       dict(convergence=False), dict(convergence=None), dict(transitions=12496),
                       dict(transitions=3), dict(observations=4),
                       dict(cap=12501), dict(observations=None), dict(radius=.7), dict(t3=.03),
                       dict(a=None), dict(status="mystery")):
            self.assertTrue(issues(dict(good_fit("pem"), **change)), change)
        self.assertFalse(issues(failed_fit("nonconverged")))
        self.assertFalse(issues(dict(failed_fit("missing_convergence"), convergence=None)))
        self.assertTrue(issues(failed_fit("budget_exceeded")))
        self.assertFalse(issues(dict(failed_fit("budget_exceeded"), transitions=12496)))
        self.assertTrue(issues(failed_fit("not_run")))
        self.assertFalse(issues(dict(failed_fit("rank_deficient"), transitions=0, observations=0,
                                     attempts=0, rank=2), rank=2))
        for change in (dict(solves=2), dict(t2=.01), dict(t1=math.nan), dict(a=0.), dict(transitions=1)):
            self.assertTrue(issues(dict(good_fit("linear"), **change), "linear"), change)

    def test_failure_retention(self):
        bad = np.array([0., -20., -21., np.nan])
        nan = np.full(4, np.nan)
        score = dict(status="diverged", n=4, nfinite=2, first_failed=5, rmse=math.inf,
                     p95=math.inf, bias=None)
        def issues(row, trace, prediction=bad, status="ok"):
            out = []
            v.check_path(row, trace, prediction, np.zeros(4), status, out)
            return out
        self.assertFalse(issues(score, bad))
        self.assertFalse(issues(score, np.array([0., -20., np.nan, np.nan])))
        self.assertTrue(issues(score, np.array([0., -20., -21., 0.])))
        self.assertTrue(issues(dict(score, first_failed=3), bad))
        self.assertTrue(issues(dict(score, rmse=0., bias=0.), bad))
        self.assertTrue(issues(dict(score, status="nonfinite"), bad))
        none = dict(score, nfinite=0, first_failed=None, status="fit_failed")
        self.assertFalse(issues(none, nan, None, "nonconverged"))
        self.assertTrue(issues(none, bad, None, "nonconverged"))
        self.assertTrue(issues(none, nan, None, "not_run"))

    def test_tiny_complete_report_and_decision_drift(self):
        audit = tiny_audit()
        result = audit.report([1])
        self.assertEqual(result["verdict"], "consistent", result["issues"])
        self.assertTrue(json.dumps(v.json_safe(result), allow_nan=False))
        self.assertEqual(result["keys"], dict(fits=6, scores=12, traces=48))
        self.assertEqual(len(result["contrasts"]), 12)
        for contrast in result["contrasts"]:
            self.assertEqual(contrast["by_device"]["independent"]["tie"], [1])
        key = 1, "saturation", "package", "free"
        audit.losses[key] = (.5 - 1e-12, .5, .5)
        result = audit.report([1])
        self.assertEqual(result["primary"]["wins"], dict(reported=1, trace=0, independent=0))
        self.assertEqual(result["verdict"], "unresolved")
        self.assertEqual(len(result["decision_disagreements"]), 2)
        audit.losses[key] = (None, None, None)
        result = audit.report([1])
        self.assertEqual(result["primary"]["denominator"], 1)
        self.assertEqual(result["primary"]["wins"]["independent"], 0)
        self.assertEqual(result["contrasts"][0]["counts"]["independent"]["incomplete"], 1)
        self.assertEqual(v.decision(1., .5), "loss")

    def test_logged_coefficient_passes_but_replay_disagrees(self):
        fit = dict(good_fit("linear"), t3=9e-9)
        issues = []
        v.check_fit(fit, "linear", (3, (0., 0., 0.)), 5, issues)
        self.assertFalse(issues)
        u, y = np.array([2., 0., 0.]), np.zeros(3)
        logged = v.lag_forecast((0., 0., 9e-9), "linear", u, y, "free")
        score = dict(status="ok", n=3, nfinite=3, first_failed=None, rmse=0., p95=0., bias=0.)
        v.check_path(score, np.zeros(3), np.zeros(3), y, "ok", issues, logged)
        self.assertIn("1 logged theta trace mismatches, first tick 5", issues)

    def test_score_trace_and_independent_checks_are_distinct(self):
        score = dict(status="ok", n=3, nfinite=3, first_failed=None, rmse=0., p95=0., bias=0.)
        obs = np.array([0., .1, 0.])
        out = []
        v.check_path(score, obs, np.zeros(3), np.zeros(3), "ok", out)
        self.assertIn("rmse differs from trace score", out)
        self.assertIn("1 trace mismatches, first tick 4", out)
        self.assertNotIn("rmse differs from independent score", out)
        self.assertTrue(json.dumps(v.json_safe([math.inf, -math.inf, np.nan, None]), allow_nan=False)
                        == '["Inf", "-Inf", "NaN", null]')


if __name__ == "__main__":
    with patch.object(v.hashlib, "sha256", side_effect=AssertionError("generation disabled")):
        unittest.main(verbosity=2)
