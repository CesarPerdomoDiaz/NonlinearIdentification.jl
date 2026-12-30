"""One-shot gate tests with artificial member bodies and fabricated metadata."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import sealed
from panel import TRAIN, HELD


class Gate(unittest.TestCase):
    def test_allowed_members(self):
        for training, labels, forbidden in ((True, TRAIN, HELD), (False, HELD, TRAIN)):
            a, b = Mock(), Mock()
            get = sealed.reader(a, b, training)
            with self.assertRaises(ValueError):
                get(forbidden[0])
            a.read.assert_not_called()
            b.read.assert_not_called()
            get = sealed.reader(a, b, training)
            for label in labels:
                get(label)
                a.read.assert_called_with(f"Experiment-I/ANOVA_{label}.mat")
                b.read.assert_called_with(f"Experiment-I/ANOVA_{label}.mat")
            with self.assertRaises(ValueError):
                get(labels[0])
            self.assertEqual(a.read.call_count, len(labels))

    def test_closed(self):
        with patch.object(sealed.tomllib, "loads", return_value={"stage": "closed"}):
            for stage in ("assessment", "development", "other"):
                with self.assertRaisesRegex(ValueError, "closed"):
                    sealed.main(Path("inaccessible"), stage)

    def test_freeze(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            f = root/"fit.tsv"
            f.write_bytes(b"first")
            pinned = sealed.manifest(root)
            f.write_bytes(b"second")
            self.assertNotEqual(sealed.manifest(root), pinned)
            f.write_bytes(b"first")
            self.assertEqual(sealed.manifest(root), pinned)
            (root/"extra").touch()
            self.assertNotEqual(sealed.manifest(root), pinned)


if __name__ == "__main__":
    unittest.main()
