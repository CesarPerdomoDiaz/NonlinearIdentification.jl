"""Single development member. Report names, classes and shapes only."""
import io
import json
from hashlib import sha256
from pathlib import Path
import sys
import tomllib
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

MEMBER = "Experiment-I/ANOVA_ID1_1.mat"


def describe(blob):
    fields = []

    def walk(path, a):
        if not isinstance(a, np.ndarray):
            raise ValueError("unexpected MAT structure")
        fields.append((path, str(a.shape), a.dtype.kind))
        if a.dtype.names and a.size == 1:
            for field in a.dtype.names:
                b = a[field].item()
                if isinstance(b, np.ndarray):
                    walk(path + "." + field, b)

    for name, a in loadmat(io.BytesIO(blob), verify_compressed_data_integrity=True).items():
        if not name.startswith("__"):
            walk(name, a)
    return fields


def main(root):
    lock = tomllib.loads(Path(__file__).resolve().parents[1].joinpath("oxford_gate.toml").read_text())
    if lock["stage"] != "schema" or root.name != lock["run"] or lock["member"] != MEMBER:
        raise ValueError("stage closed")
    receipt = (root / "receipt.json").read_bytes()
    if sha256(receipt).hexdigest() != lock["receipt"]:
        raise ValueError("wrong directory receipt")
    raw = (root / "python.zip").read_bytes()
    if sha256(raw).hexdigest() != lock["archive"]:
        raise ValueError("wrong container")
    with (root / "schema.attempt").open("x") as marker:
        marker.write(MEMBER + "\n")
    with ZipFile(io.BytesIO(raw)) as z:
        info = z.getinfo(MEMBER)
        if info.file_size != 47318 or info.CRC != 0x8B027EE8:
            raise ValueError("unexpected training member")
        fields = describe(z.read(info))
    print(json.dumps(fields, ensure_ascii=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
