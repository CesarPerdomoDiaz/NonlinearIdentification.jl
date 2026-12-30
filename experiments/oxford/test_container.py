"""Fabricated archives only. No acquisition and no measurement reader."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import container_check as check


def fixture(names):
    buf = io.BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        for name in names:
            z.writestr(name, "invented")
    return buf.getvalue()


class Containers(unittest.TestCase):
    def test_inventory(self):
        blob = fixture(["run A/1.csv", "run A/2.csv"])
        with patch.object(ZipFile, "open", side_effect=AssertionError("read member")):
            rows = check.catalog(blob)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["length"], 8)
        self.assertEqual(rows[0]["method"], ZIP_DEFLATED)

    def test_names(self):
        for names in [["../x"], ["x:y"], ["/dir/x"], ["a", "A"],
                      ["dir//file"], ["dir./x"], ["X/", "x"]]:
            with self.subTest(names=names), self.assertRaises(ValueError):
                check.catalog(fixture(names))
        # A Windows ZipInfo writer rewrites backslashes at construction.
        # Put the original byte in the two name fields after serialization.
        with self.assertRaises(ValueError):
            check.catalog(fixture(["x/y"]).replace(b"x/y", b"x\\y"))
        link = ZipInfo("alias")
        link.external_attr = 0o120777 << 16
        with self.assertRaises(ValueError):
            check.catalog(fixture([link]))

    def test_receipt(self):
        blob = fixture(["mock/x.csv"])
        row = check.catalog(blob)[0]
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            a, b = path / "python.zip", path / "dotnet.zip"
            a.write_bytes(blob)
            b.write_bytes(blob)
            with self.assertRaises(ValueError):
                check.verify_copies([a, b])
            with patch.object(check, "MD5", check.md5(blob).hexdigest()):
                with self.assertRaises(ValueError):
                    check.verify_copies([a, a])
                index = path / "directory.json"
                index.write_text("[]")
                with self.assertRaises(ValueError):
                    check.receipt(path)
                index.write_text(check.json.dumps([{k: row[k] for k in ("name","length","packed")}]))
                check.receipt(path)
                with self.assertRaises(FileExistsError):
                    check.receipt(path)
                b.write_bytes(blob[:-1])
                with self.assertRaises(ValueError):
                    check.verify_copies([a,b])


if __name__ == "__main__":
    unittest.main()
