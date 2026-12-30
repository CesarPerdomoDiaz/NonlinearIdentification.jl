"""Blind verifier helper. Standard library only, no solver or outcome reader."""
from hashlib import sha256
from pathlib import Path
import re


def digest(data):
    return sha256(data).hexdigest()


def require(value):
    if not value:
        raise ValueError("untrusted packet")


def manifest(tag, parent, files):
    require(tag in ("train", "pyfit", "fixed", "pyissue"))
    require(re.fullmatch("[0-9a-f]{64}", parent) and files)
    data = [f"servo-pack-v1\t{tag}\t{parent}\n"]
    for name in sorted(files):
        require(re.fullmatch(r"[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)?\.tsv", name))
        require(name != "manifest.tsv")
        data.append(f"{name}\t{digest(files[name])}\n")
    return "".join(data).encode("ascii")


def receive(folder, tag, pinned, parent=None):
    """The train parent is opaque. For fixed supply the pyfit manifest digest."""
    folder = Path(folder)
    require(folder.is_absolute() and folder.is_dir() and not folder.is_symlink())
    require(tag == "train" or (tag == "fixed" and parent is not None))
    index = folder/"manifest.tsv"
    require(index.is_file() and not index.is_symlink())
    doc = index.read_bytes()
    require(digest(doc) == pinned)
    lines = doc.decode("ascii").splitlines()
    magic, declared, inherited = lines[0].split("\t")
    require(magic == "servo-pack-v1" and tag == declared)
    require(parent is None or inherited == parent)
    names = [row.split("\t")[0] for row in lines[1:]]
    require(names == sorted(set(names)))
    require({item.name for item in folder.iterdir()} == set(names) | {"manifest.tsv"})
    suffix = "training" if tag == "train" else "(?:laws|plan)"
    require(all((tag == "fixed" and name == "links.tsv") or
                re.fullmatch(r"[a-zA-Z0-9_-]+\."+suffix+r"\.tsv", name) for name in names))
    files = {}
    for name in names:
        item = folder/name
        require(item.is_file() and not item.is_symlink())
        files[name] = item.read_bytes()
    require(doc == manifest(tag, inherited, files))
    return files


def publish(folder, tag, parent, files):
    """Write exactly one new return directory and return the manifest SHA-256."""
    folder = Path(folder)
    require(folder.is_absolute() and tag in ("pyfit", "pyissue"))
    doc = manifest(tag, parent, files)
    folder.mkdir(exist_ok=False)
    for name in sorted(files):
        (folder/name).write_bytes(files[name])
    (folder/"manifest.tsv").write_bytes(doc)
    return digest(doc)
