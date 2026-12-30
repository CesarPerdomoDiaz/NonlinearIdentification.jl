"""One-shot stage driver. A closed gate fails before any archive access."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import os
import subprocess
import sys
import tomllib

import numpy
import scipy

from container_check import catalog, verify_copies
from panel import HERE, TRAIN, HELD, process


def digest(blob):
    return sha256(blob).hexdigest()


def identity():
    files = [HERE/name for name in (
        "forecast.jl", "reference.py", "panel.jl", "panel.py", "metrics.py",
        "score.jl", "oxreader.py", "container_check.py", "sealed.py", "forecast_design.md")]
    repo = HERE.parents[1]
    files += [repo/"Project.toml", *sorted((repo/"src").rglob("*.jl"))]
    fingerprint = {f.relative_to(repo).as_posix(): digest(f.read_bytes().replace(b"\r\n", b"\n"))
                   for f in files}
    exe = Path(os.environ["JULIA"])
    if not exe.is_absolute() or os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise ValueError("use an absolute Julia path and single-threaded BLAS")
    version = subprocess.check_output([exe, "--startup-file=no", "--version"], text=True).strip()
    fingerprint.update(python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__,
                       julia=version, executable=digest(exe.read_bytes()))
    return digest(json.dumps(fingerprint, sort_keys=True).encode())


def manifest(folder):
    if any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
        raise ValueError("unexpected output type")
    return digest(json.dumps({p.name: digest(p.read_bytes()) for p in folder.iterdir()},
                             sort_keys=True).encode())


def reader(left, right, training):
    remaining = list(TRAIN if training else HELD)

    def fetch(label):
        if not remaining or remaining[0] != label:
            raise ValueError("invalid record sequence")
        remaining.pop(0)
        name = f"Experiment-I/ANOVA_{label}.mat"
        return left.read(name), right.read(name)
    return fetch


def main(root, stage):
    lock = tomllib.loads((HERE.parent/"oxford_gate.toml").read_text())
    if stage not in ("development", "assessment") or lock["stage"] != stage:
        raise ValueError("stage closed")
    if root.name != lock["run"] or (root/"clock.attempt").read_text().strip() != lock["member"]:
        raise ValueError("wrong run or missing clock marker")
    if identity() != lock["implementation"]:
        raise ValueError("environment or source changed")
    development = None
    if stage == "assessment":
        development = root/"development"
        if manifest(development) != lock["training"]:
            raise ValueError("changed training inputs or fits")
    receipt = (root/"receipt.json").read_bytes()
    if digest(receipt) != lock["receipt"]:
        raise ValueError("changed directory receipt")
    files = [root/"python.zip", root/"dotnet.zip"]
    a = verify_copies(files)
    b = files[1].read_bytes()
    if a != b or digest(a) != lock["archive"] or catalog(a) != json.loads(receipt)["members"]:
        raise ValueError("archive mismatch")
    out = root/stage
    out.mkdir(exist_ok=False)  # retained even on failure
    (out/"attempt.txt").write_text(lock["implementation"]+"\n")
    with ZipFile(BytesIO(a)) as left, ZipFile(BytesIO(b)) as right:
        process(out, reader(left, right, development is None), development)
    print("verified output SHA-256", manifest(out))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("expected run directory and stage")
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
