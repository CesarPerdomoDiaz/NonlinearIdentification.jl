"""Offline regression checks using only the two small Linux score tables."""
import json
import unittest
from io import StringIO
from unittest.mock import patch

from compare_linux import COUNTS, KEYS, REFERENCE, compare, index, read_table


class LinuxComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = {kind: index(read_table(REFERENCE / f"{kind}.csv", kind), kind)
                         for kind in KEYS}

    def changed(self, kind, key, **fields):
        source = self.reference[kind]
        candidate = {**source, key: {**source[key], **fields}}
        return compare(kind, source, candidate)

    def test_permutation_and_failure_count(self):
        for kind, source in self.reference.items():
            shuffled = index(reversed(list(source.values())), kind)
            result = compare(kind, source, shuffled)
            self.assertTrue(result["passed"])
            self.assertEqual(result["finite"], COUNTS[kind] - 1)
            self.assertEqual(result["within_abs_tol"], result["finite"])
            self.assertEqual(len(result["failed_models"]), 1)
            json.dumps(result, allow_nan=False)

    def test_duplicate_or_missing(self):
        for kind, source in self.reference.items():
            row = next(iter(source.values()))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                index([row, row], kind)
            with self.assertRaisesRegex(ValueError, "missing"):
                compare(kind, source, {})

    def test_invalid_csv(self):
        for text in ("system,system,amplitude,model,test,unit,rmse\n",
                     "system,model,test,unit,rmse\n",
                     "system,amplitude,model,test,unit,rmse\nx,1,y,t,V,\n1,2,3\n"):
            path = REFERENCE / "summary.csv"
            with patch.object(type(path), "open", return_value=StringIO(text)):
                with self.assertRaises(ValueError):
                    list(read_table(path, "summary"))

    def test_changed_contract(self):
        for name in ("unit", "dataset_sha256", "terms", "scored", "n_init", "status",
                     "finite", "first_invalid", "split"):
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                self.changed("scores", next(iter(self.reference["scores"])), **{name: "wrong"})

    def test_rmse_range(self):
        for kind, source in self.reference.items():
            for value in ("-1", "nan", "-inf", "inf"):
                with self.subTest(kind=kind, value=value), self.assertRaises(ValueError):
                    self.changed(kind, next(iter(source)), rmse=value)
            failed = next(k for k in source if k[0] == "emps" and k[2] == "domain")
            for value in ("1", "-inf", "nan"):
                with self.assertRaises(ValueError):
                    self.changed(kind, failed, rmse=value)

    def test_refit_thresholds(self):
        for model, within in (("fir12", True), ("arx", False)):
            key = ("tanks", "single", model, "test")
            ref = float(self.reference["summary"][key]["rmse"])
            result = self.changed("summary", key, rmse=ref * (1 + 4e-7))
            self.assertEqual(result["passed"], within)
            self.assertEqual(len(result["changes"]), 1)
            self.assertFalse(self.changed("summary", key, rmse=ref * 1.01)["passed"])


if __name__ == "__main__":
    unittest.main()
