"""Convert only the pinned Box–Jenkins Series J fixture to a local CSV.

Uses Python's standard library. The SHA gate precedes decoding. No general
R object deserialization or execution is needed. See docs/RESULTS.md.
"""
import argparse
import bz2
import csv
import hashlib
from pathlib import Path
import struct
from urllib.request import urlopen

REVISION = "b07db7232d10e25cb64c17614f3f2d050df6c831"
URL = f"https://raw.githubusercontent.com/cran/tfarima/{REVISION}/data/seriesJ.rda"
SHA = "14864516946b6175ddc5613c1fea6981c4c086f0f9f9ae633a25dc7ce6ab3416"


def source(local):
    if local:
        raw = local.read_bytes()
    else:
        with urlopen(URL, timeout=30) as reply:
            raw = reply.read(2031)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("unexpected source digest")
    data = bz2.decompress(raw)
    marker = struct.pack(">II", 0x30E, 296)
    if not data.startswith(b"RDX2\nX\n") or data.count(marker) != 2:
        raise ValueError("unexpected R serialization")
    return [struct.unpack_from(">296d", data, data.index(marker, start) + len(marker))
            for start in (0, 2400)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    x, y = source(args.source)
    with args.destination.open("x", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["X", "Y"])
        writer.writerows(zip(x, y))
