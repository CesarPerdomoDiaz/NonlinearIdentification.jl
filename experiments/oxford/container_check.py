"""Read the central directory of the pinned Experiment I ZIP. Never open a member."""
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path
from stat import S_ISLNK
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
import json
import sys

MD5 = "868129c8537b1163f8816e850b587a3f"
MAX_ARCHIVE = 4_000_000


def verify_copies(paths):
    if len(paths) != 2 or paths[0].samefile(paths[1]):
        raise ValueError("two separate copies required")
    if any(p.is_symlink() or not p.is_file() or not 0 < p.stat().st_size <= MAX_ARCHIVE
           for p in paths):
        raise ValueError("unexpected file type or size")
    data = paths[0].read_bytes()
    if md5(data).hexdigest() != MD5 or paths[1].read_bytes() != data:
        raise ValueError("publisher digest or copy mismatch")
    return data


def catalog(data):
    entries = []
    seen = set()
    with ZipFile(BytesIO(data), "r") as z:
        if not 1 <= len(z.filelist) <= 500:
            raise ValueError("unexpected member count")
        for item in z.infolist():
            name = item.orig_filename
            key = name.removesuffix("/")
            if (not key or name != item.filename or ":" in name or "\\" in name
                    or any(p in {"", ".", ".."} or p.endswith((" ", "."))
                           for p in key.split("/"))
                    or not name.isprintable() or key.casefold() in seen):
                raise ValueError("ambiguous ZIP member")
            if item.flag_bits & 1 or S_ISLNK(item.external_attr >> 16):
                raise ValueError("encrypted content or link")
            if item.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
                raise ValueError("unsupported compression")
            seen.add(key.casefold())
            entries.append(dict(name=name, length=item.file_size, packed=item.compress_size,
                                crc=f"{item.CRC:08x}", method=item.compress_type,
                                flags=item.flag_bits))
    if sum(e["length"] for e in entries) > 200_000_000:
        raise ValueError("unexpected uncompressed size")
    return entries


def receipt(root):
    data = verify_copies([root / "python.zip", root / "dotnet.zip"])
    other = json.loads((root / "directory.json").read_text(encoding="utf-8-sig"))
    members = catalog(data)
    if [{k: entry[k] for k in ("name", "length", "packed")} for entry in members] != other:
        raise ValueError("independent directory comparison failed")
    out = dict(size=len(data), sha256=sha256(data).hexdigest(), md5=MD5, members=members)
    with (root / "receipt.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=True, indent=2, sort_keys=True)
        f.write("\n")
    print(out["size"], out["sha256"], len(members), "entries")


if __name__ == "__main__":
    receipt(Path(sys.argv[1]))
