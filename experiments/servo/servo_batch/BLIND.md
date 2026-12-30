# Two returns for the independent writer

The optional [blind_pack.py](blind_pack.py) implements the byte envelope only. Its `receive` returns a filename-to-bytes dictionary and `publish` writes a new return folder and returns the digest. Supply absolute directories, exact tags and externally pinned digests. Check the original file contracts and unit set in your own reader.

Use only this note, the sealed `servo_verifier.md` and the authorized packet at each stage. The latter contract defines the recurrence, bounds, starts, weighting, status rules and original wire formats. Supply your own implementation and freeze its code before seeing primary fits. No outcomes or generator details are needed.

## Pack format

A pack is a flat folder of TSV files. Use ASCII, TAB fields, LF including the last line, no BOM, no comments or extra files. Use round-trip finite binary64 decimals. Integer indices are canonical decimal. A hash is 64 lowercase hex characters, SHA-256 over exact bytes. Independently confirm the incoming `manifest.tsv` digest with the coordinator. For your return, provide the digest to the coordinator separately before sending the contents. Never hash a rewritten version of an input.

`manifest.tsv` starts with `servo-pack-v1 TAG PARENT`. Each remaining line is `filename digest` for every other file in ascending ASCII filename order. No paths. PARENT is the digest of the indicated upstream manifest. Each return includes `implementation.tsv`, exactly one line `servo-writer-v1 code_sha environment_sha`. Use the same frozen bytes in both returns. Commit the source and environment manifests separately with the coordinator.

```python
from hashlib import sha256
def manifest(tag, parent, files):
    # files maps plain ASCII filenames to bytes, excluding manifest.tsv
    rows = [f"servo-pack-v1\t{tag}\t{parent}\n"]
    rows += [f"{name}\t{sha256(files[name]).hexdigest()}\n"
             for name in sorted(files)]
    data = "".join(rows).encode("ascii")
    return data, sha256(data).hexdigest()
```

## First return, before any primary coefficients

Receive `train` containing `UNIT.training.tsv` per unit. UNIT is the filename before the first dot. Its parent is an opaque commitment. Verify the manifest, hashes and four ordered run lengths. Fit all five methods once per unit. Return a `pyfit` pack parented by the `train` manifest digest, containing `implementation.tsv` plus two files per unit.

- `UNIT.laws.tsv` follows the original `servo-laws-v1` contract for your independently fitted laws.
- `UNIT.opt.tsv` starts with `servo-opt-v1 training_sha laws_sha`. For each method in the original order, write one row per listed start, then exactly one selection row. Include failures.

```text
start METHOD INDEX CONVERGED REASON LOSS FINAL_PARAMETERS
pick METHOD STATUS BEST RANK SINGULAR_VALUES ACTIVE
```

Indices start at 1. CONVERGED is 0 or 1. REASON is a nonempty ASCII word using letters, digits, underscore or hyphen, up to 48 characters. LOSS is the mean of per-run MSEs in m². Use `NA` for an unavailable nonconverged loss or unavailable final vector. Vectors are a single comma-separated field in parameter order, no spaces. List singular values largest first. ACTIVE is a comma-separated 0/1 vector, one per coefficient. BEST is the eligible start with least loss, first on an exact tie. For `ok` its final vector must equal the laws file. For `singular` retain its diagnostics and deficient rank. For `no_convergence` use BEST 0 and `NA` in the last three fields. Keep your full logs.

## Second return, after both optimizations are frozen

Receive `fixed` parented by your `pyfit` digest. It contains `UNIT.laws.tsv` for the **primary** model, `PLAN.plan.tsv` for each plan and `links.tsv` with header `unit plan` and four rows per unit. Verify the model-to-training digest and every plan identifier. Use the primary coefficients, including all failure codes. Independently compute each successful training loss at those coefficients. Issue the whole trajectories from the supplied measured prefix, controller and scheduled reference.

Return `pyissue` parented by the `fixed` digest. Include the identical `implementation.tsv`, one `PLAN.issued.tsv` per plan in the original `servo-issue-v1` format and one `UNIT.fixed.tsv` per unit. The latter starts with `servo-fixed-v1 training_sha primary_laws_sha`, then five lines `METHOD LOSS` in the original order. Use `NA` only for failed primary fits. Preserve every status and failure index. A failed trajectory requires every position and force to be `NA`. Never include a target or measured future force.

Commit this return before seeing any primary forecasts or targets. The coordinator compares numeric values within the sealed tolerances and retains optimization disagreements separately. Stop and report any malformed or disputed input. Do not repair a packet, silently drop a unit or optimize again.
