"""Synthetic fixtures only. Also run --full for the 30-file CLI comparison."""
from hashlib import sha256
from io import BytesIO, StringIO
from csv import DictReader
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import verify_paced as replay


HERE = Path(__file__).resolve().parent
NODE = HERE / "check_paced_online.js"
P = 1_000_000
HEADER = b"kind,k,start_ns,finish_ns,gc_ns,nrows_after\n"


def fixture(block, n=2048, stall=0):
    """Simulate a FIFO clock with exact and one-nanosecond deadline crossings."""
    now = 0
    durations = {144: 3*P, 176: 3*P+1, 208: P, 240: P+1} if block == 1 else {}
    for t in range(129, n+1):
        now = max(now, (t-128)*P)
        if t % block == 0:
            start = now
            for k in range(t-block+1, t+1):
                if k == 129:
                    now += stall
                # Cumulative within a delivery, reset on each release. GC is
                # deliberately independent of wall time, including zero service.
                yield [0, k, start, now, (k-1) % block + 1, k-5]
        if t % 32 == 16:
            start = now
            now += durations.get(t, 0)
            yield [1, t, start, now, 7, (t//block)*block-5]


def csv(rows):
    return HEADER + b"".join((",".join(map(str, row)) + "\n").encode() for row in rows)


def node_cases(cases):
    # Use the existing parser on the same bytes. Only the test depends on Node.
    program = """
const {read} = require(process.argv[1]);
const cases = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map(([b,s]) => {
    try { return read(s,2048,b); } catch { return null; }
})));
"""
    data = json.dumps([(b, raw.decode()) for b, raw in cases])
    proc = subprocess.run(["node", "-e", program, str(NODE)], input=data,
                          capture_output=True, check=True, text=True)
    return json.loads(proc.stdout)


def study_names():
    for i in range(1, 6):
        for n in (2048, 32768, 262144):
            for b in ((32, 1) if i in (2, 4) else (1, 32)):
                yield f"{i}-{n}-{b}.csv", n, b


class TraceTests(unittest.TestCase):
    def test_summary_table(self):
        blob = csv(fixture(32))
        case = dict(repeat=1, **replay.read_case(BytesIO(blob), 2048, 32, sha256(blob).hexdigest()))
        stream = StringIO()
        replay.write_table([case], stream)
        stream.seek(0)
        rows = list(DictReader(stream))
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({r["metric"] for r in rows}), 8)
        for row in rows:
            origin = case[row["metric"]]
            self.assertEqual(int(row["events"]), origin["n"])
            for name in ("p50", "p95", "p99", "worst", "limit"):
                self.assertEqual(int(row[name+"_ns"]), origin[name])
            for name in ("misses", "longest"):
                self.assertEqual(int(row[name]), origin[name])
        self.assertEqual([r["metric"] for r in rows if r["gc_ns"]], ["block", "publication"])

    def test_deadlines_and_gc(self):
        cases = [(1, csv(fixture(1))), (32, csv(fixture(32, stall=18*P))),
                 (32, csv(fixture(32, stall=P)).replace(b"\n", b"\r\n"))]
        actual = [replay.read_case(BytesIO(raw), 2048, b) for b, raw in cases]
        self.assertEqual(actual, node_cases(cases))
        single, burst, tie = actual
        for result in actual:
            self.assertEqual(result["deliveryGC"], 1920)
            self.assertEqual(result["publicationGC"], 420)
        self.assertEqual(single["publication"], dict(n=60, p50=0, p95=P, p99=3*P+1,
                         worst=3*P+1, limit=P, misses=3, longest=2))
        self.assertEqual(single["pastTarget"]["misses"], 1)
        self.assertEqual(single["queue"]["misses"], 3)
        self.assertEqual(single["queue"]["longest"], 2)
        self.assertEqual(burst["block"]["misses"], 1)
        self.assertEqual(burst["response"]["longest"], 32)
        self.assertEqual(burst["age"], dict(n=1920, p50=16*P, p95=30*P, p99=31*P,
                         worst=49*P, limit=32*P, misses=17, longest=17))
        self.assertEqual(burst["bufferControl"]["longest"], 62)
        self.assertEqual(burst["snapshotQueue"]["worst"], 2*P)
        self.assertEqual(burst["publication"]["misses"], 1)
        self.assertEqual(tie["age"]["worst"], 32*P)
        for key in ("response", "age", "block"):
            self.assertEqual(tie[key]["misses"], 0)

    def test_corrupt_rows(self):
        bad = []
        rows = list(fixture(32, stall=18*P))
        bad.extend([(32, csv(x)) for x in (rows[:-1], rows + [rows[-1]],
                    [rows[0], rows[2], rows[1], *rows[3:]], [rows[0], rows[1], *rows[1:-1]])])
        # Snapshot prefix too new, early delivery, non-common start, reversed
        # completion, GC decrease, broken tag/id/row count, unsafe numbers.
        for i, j, value in ((0, 5, 139), (1, 2, 32*P-1), (2, 2, 32*P+1),
                            (2, 3, 50*P-1), (2, 4, 0), (1, 0, 1), (1, 1, 130),
                            (1, 5, 123), (1, 4, -1), (1, 4, 1.5), (0, 4, 2**53),
                            (0, 4, 2**53-1), (33, 2, 48*P), (0, 3, 16*P-1)):
            edited = list(fixture(32, stall=18*P))
            edited[i][j] = value
            bad.append((32, csv(edited)))
        single = list(fixture(1))
        single[15], single[16] = single[16], single[15]
        bad.append((1, csv(single)))  # snapshot cannot overtake same-time delivery
        bad.append((1, csv(fixture(1)).replace(b"start_ns", b"start_us")))
        self.assertEqual(node_cases(bad), [None]*len(bad))
        for i, (block, raw) in enumerate(bad):
            with self.subTest(case=i), self.assertRaises(ValueError):
                replay.read_case(BytesIO(raw), 2048, block)

    def test_exact_inventory_and_hash(self):
        names = [name for name, _, _ in study_names()]
        lines = [(sha256(name.encode()).hexdigest() + "  " + name + "\n").encode()
                 for name in names]
        cases = replay.inventory(BytesIO(b"".join(lines)))
        self.assertEqual([x[3] for x in cases], names)
        for invalid in ([], lines[:-1], lines + lines[-1:], [lines[0]] + lines[:-1],
                        [lines[1], lines[0]] + lines[2:], [b"x" + lines[0][1:]] + lines[1:]):
            with self.assertRaises(ValueError):
                replay.inventory(BytesIO(b"".join(invalid)))
        rows = list(fixture(32))
        raw = csv(rows)
        digest = sha256(raw).hexdigest()
        result = replay.read_case(BytesIO(raw), 2048, 32, digest)
        rows[0][3] = 20*P
        changed = csv(rows)
        self.assertEqual(result["pastTarget"]["misses"], 0)
        self.assertEqual(replay.read_case(BytesIO(changed), 2048, 32)["pastTarget"]["misses"], 1)
        for stale in (changed, raw.replace(b"\n", b"\r\n")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                replay.read_case(BytesIO(stale), 2048, 32, digest)
        first, rest = raw[len(HEADER):].split(b"\n", 1)
        joined = HEADER + first.rjust(128, b"0") + rest
        with self.assertRaisesRegex(ValueError, "overlong"):
            replay.read_case(BytesIO(joined), 2048, 32)

    def test_order_and_summary_comparison(self):
        results = [replay.read_case(BytesIO(csv(fixture(b))), 2048, b) for b in (1, 32)]
        lines = [json.dumps(row) + "\n" for row in results]
        replay.compare(results, StringIO("".join(lines)))
        for wrong in (lines[0], "".join(reversed(lines)), "".join(lines + lines[:1]),
                      "".join(lines).replace('"n": 2048', '"n": 1, "n": 2048'),
                      "".join(lines).replace('"publicationGC": 420', '"publicationGC": 421'),
                      "".join(lines).replace('"limit": 3000000', '"limit": 3000001')):
            with self.assertRaises(ValueError):
                replay.compare(results, StringIO(wrong))

    @unittest.skipUnless("--full" in sys.argv, "use --full for all 30 fabricated CSVs")
    def test_full_manifest(self):
        with tempfile.TemporaryDirectory(prefix="paced-synthetic-") as root:
            directory = Path(root)
            lines = []
            for name, n, block in study_names():
                raw = csv(fixture(block, n, stall=18*P if block == 32 else 0))
                (directory / name).write_bytes(raw)
                lines.append(sha256(raw).hexdigest() + "  " + name + "\n")
            (directory / "verified").write_bytes("".join(lines).encode())
            node = subprocess.run(["node", str(NODE), root], capture_output=True, check=True)
            reference = directory / "node.jsonl"
            reference.write_bytes(node.stdout)
            command = [sys.executable, "-B", str(HERE / "verify_paced.py"), root,
                       "--compare", str(reference)]
            result = subprocess.run(command, capture_output=True, check=True)
            self.assertEqual(result.stdout.splitlines(), node.stdout.splitlines())
            self.assertEqual(len(result.stdout.splitlines()), 30)
            correct = lines[-1]
            lines[-1] = "0"*64 + "  " + name + "\n"
            (directory / "verified").write_bytes("".join(lines).encode())
            stale = subprocess.run(command, capture_output=True)
            self.assertNotEqual(stale.returncode, 0)
            self.assertEqual(stale.stdout, b"")
            self.assertIn(b"SHA-256", stale.stderr)
            lines[-1] = correct
            (directory / "verified").write_bytes("".join(lines).encode())
            (directory / name).unlink()  # last case missing: no partial output
            failed = subprocess.run(command, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(failed.stdout, b"")
            self.assertIn(name.encode(), failed.stderr)


if __name__ == "__main__":
    unittest.main(argv=[arg for arg in sys.argv if arg != "--full"])
