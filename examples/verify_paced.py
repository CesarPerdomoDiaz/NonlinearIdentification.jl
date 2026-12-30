"""Replay a verified paced host study independently of Julia and Node.

    python examples/verify_paced.py TRACE [--compare NODE_JSONL] [--table SUMMARY_CSV]

Hash and parse the same binary stream. Keep only the latency vectors of
one case for exact order statistics. Emit JSON lines only after the entire
schedule passes. A matching digest binds the bytes to the worker's manifest.
The CSVs cannot independently certify the worker's numerical checks.
"""
import argparse
import csv
from array import array
import hashlib
from heapq import merge
import json
from pathlib import Path
import re


P = 1_000_000
LENGTHS = (2048, 32768, 262144)
MAX_INT = 2**53 - 1  # shared exact integer domain with the Node replay
HEADER = b"kind,k,start_ns,finish_ns,gc_ns,nrows_after"
ROW = re.compile(rb"[0-9]+(?:,[0-9]+){5}")


def binary_line(stream):
    # Even six 16-digit fields with separators and CRLF fit in 103 bytes.
    # Do not let a long line masquerade as two events at the read boundary.
    raw = stream.readline(128)
    if len(raw) == 128:
        raise ValueError("overlong line")
    return raw


def content(raw):
    return raw[:-2] if raw.endswith(b"\r\n") else raw.removesuffix(b"\n")


def schedule():
    for repeat in range(1, 6):
        for n in LENGTHS:
            for block in ((1, 32) if repeat % 2 else (32, 1)):
                yield repeat, n, block, f"{repeat}-{n}-{block}.csv"


def inventory(stream):
    """Match all 30 filenames in order before opening any CSV."""
    result = []
    for repeat, n, block, name in schedule():
        digest, _, filename = content(binary_line(stream)).partition(b"  ")
        if not re.fullmatch(rb"[0-9a-f]{64}", digest) or filename != name.encode():
            raise ValueError(f"invalid manifest entry for {name}")
        result.append((repeat, n, block, name, digest.decode()))
    if stream.read(1):
        raise ValueError("extra manifest entry")
    return result


def events(n, block):
    # Derive release times per label. Lexicographic merge puts the delivery
    # before the publication on ties, irrespective of how late the worker is.
    labels = ((k + (-k) % block, 0, k) for k in range(129, n + 1))
    snapshots = ((t, 1, t) for t in range(144, n, 32))
    return merge(labels, snapshots)


def describe(values, *limits):
    ordered = sorted(values)
    count = len(ordered)
    ranks = {f"p{q}": ordered[(q * count - 1) // 100] for q in (50, 95, 99)}
    for limit in limits:
        misses = longest = run = 0
        for ns in values:  # chronological order, across block boundaries
            if ns <= limit:
                run = 0
            else:
                misses += 1
                run += 1
                longest = max(longest, run)
        yield dict(n=count, **ranks, worst=ordered[-1], limit=limit,
                   misses=misses, longest=longest)


def read_case(stream, n, block, digest=None):
    if n not in LENGTHS or block not in (1, 32):
        raise ValueError("unregistered case")
    sha = hashlib.sha256()

    def read_line():
        raw = binary_line(stream)
        sha.update(raw)
        return content(raw)

    if read_line() != HEADER:
        raise ValueError("wrong trace schema")
    queue, age, response, finish, snapshot_queue, publication = (array("Q") for _ in range(6))
    previous = delivery_gc = publication_gc = 0
    for line, (release, kind, k) in enumerate(events(n, block), start=2):
        raw = read_line()
        if not ROW.fullmatch(raw):
            raise ValueError(f"line {line}: missing event or invalid integer fields")
        row = tuple(map(int, raw.split(b",")))
        tag, index, start, end, gc, prefix = row
        if max(row) > MAX_INT:
            raise ValueError(f"line {line}: unsafe integer")
        delivered = k if kind == 0 else k - k % block
        if (tag, index, prefix) != (kind, k, delivered - 5):
            raise ValueError(f"line {line}: expected kind {kind}, k {k}, prefix {delivered-5}")

        due = (release - 128) * P
        if start < due or end < start or end < previous:
            raise ValueError(f"line {line}: early start or reversed clock")
        if kind == 1 or (k - 1) % block == 0:
            if start < previous:
                raise ValueError(f"line {line}: overlapping work")
            if kind == 0:
                block_start, last_gc = start, 0
                queue.append(start - due)
        previous = end

        if kind == 1:
            snapshot_queue.append(start - due)
            publication.append(end - due)
            publication_gc += gc
        else:
            if start != block_start or gc < last_gc:
                raise ValueError(f"line {line}: inconsistent block start or decreasing GC")
            last_gc = gc
            age.append(end - (k - 128) * P)
            response.append(end - due)
            if k == release:
                finish.append(end - due)
                delivery_gc += gc  # cumulative since the start of this block
    if stream.read(1):
        raise ValueError("extra trace event")
    if digest is not None and sha.hexdigest() != digest:
        raise ValueError("SHA-256 mismatch")
    if delivery_gc + publication_gc > MAX_INT:
        raise ValueError("unsafe combined GC total")

    result = dict(n=n, B=block, deliveryGC=delivery_gc, publicationGC=publication_gc)
    result["queue"], = describe(queue, P)
    result["age"], result["bufferControl"] = describe(age, block * P, P)
    result["response"], = describe(response, P)
    result["block"], = describe(finish, P)
    result["snapshotQueue"], = describe(snapshot_queue, P)
    result["publication"], result["pastTarget"] = describe(publication, P, 3 * P)
    return result


def replay(directory):
    directory = Path(directory)
    with (directory / "verified").open("rb") as stream:
        cases = inventory(stream)
    for _, _, _, name, _ in cases:
        if not (directory / name).is_file():
            raise ValueError(f"missing trace {name}")
    results = []
    for repeat, n, block, name, digest in cases:
        with (directory / name).open("rb") as stream:
            try:
                case = read_case(stream, n, block, digest)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        results.append(dict(repeat=repeat, **case))
    return results


def compare(results, stream):
    """Require the same cases in order, and all integer fields and metrics."""
    def unique_fields(items):
        fields = dict(items)
        if len(fields) != len(items):
            raise ValueError("duplicate Node summary field")
        return fields

    for i, result in enumerate(results, start=1):
        line = stream.readline(8192)
        if not line:
            raise ValueError(f"missing Node result {i}")
        other = json.loads(line, object_pairs_hook=unique_fields)
        if json.dumps(other, sort_keys=True) != json.dumps(result, sort_keys=True):
            raise ValueError(f"Node mismatch at result {i}")
    if stream.read(1):
        raise ValueError("extra Node result")


def write_table(results, stream):
    """Report each case separately. Attach GC totals only once per event family."""
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("repeat", "samples", "batch", "metric", "events", "p50_ns",
                     "p95_ns", "p99_ns", "worst_ns", "limit_ns", "misses",
                     "longest", "gc_ns"))
    for case in results:
        for name in ("queue", "age", "bufferControl", "response", "block",
                     "snapshotQueue", "publication", "pastTarget"):
            stats = case[name]
            gc = {"block": case["deliveryGC"], "publication": case["publicationGC"]}
            writer.writerow((case["repeat"], case["n"], case["B"], name, stats["n"],
                             stats["p50"], stats["p95"], stats["p99"], stats["worst"],
                             stats["limit"], stats["misses"], stats["longest"], gc.get(name)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare", type=Path, help="JSONL from check_paced_online.js")
    parser.add_argument("--table", type=Path, help="new path for the validated per-case CSV")
    args = parser.parse_args()
    try:
        results = replay(args.directory)
        if args.compare:
            with args.compare.open(encoding="utf-8-sig") as stream:
                compare(results, stream)
        if args.table:
            with args.table.open("x", encoding="ascii", newline="") as stream:
                write_table(results, stream)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for result in results:
        print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
