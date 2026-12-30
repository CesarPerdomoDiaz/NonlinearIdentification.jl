"""Download the ZIP files of one role and compare them with the archive's MD5 values. Opens none of them.

    python fetch.py ROLE DOWNLOADS
"""
import csv, hashlib, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def fetch(cell, folder):
    path = folder / f"S{cell['stage']}_{cell['cell']}.zip"
    right = lambda d: len(d) == int(cell["bytes"]) and cell["md5"] in ("", hashlib.md5(d).hexdigest())
    if path.is_file() and right(path.read_bytes()):
        return None
    why = "size or MD5 value differs"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"https://ndownloader.figshare.com/files/{cell['file']}", timeout=120) as r:
                data = r.read()
            if right(data):
                path.write_bytes(data)
                return None
        except OSError as error:
            why = str(error)
        time.sleep(5 * (attempt + 1))
    return f"{path.name}: {why}"


if __name__ == "__main__":
    role, folder = sys.argv[1], Path(sys.argv[2]) / sys.argv[1]
    folder.mkdir(parents=True, exist_ok=True)
    with open(Path(__file__).with_name("cells.csv"), encoding="utf-8") as f:
        wanted = [c for c in csv.DictReader(f) if c["role"] == role]
    with ThreadPoolExecutor(3) as pool:
        failed = [why for why in pool.map(lambda c: fetch(c, folder), wanted) if why]
    print(*failed, f"{role}: {len(wanted) - len(failed)} of {len(wanted)} files complete", sep="\n")
    sys.exit(bool(failed))
