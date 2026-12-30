# Provenance and redistribution

The [benchmark site](https://www.nonlinearbenchmark.org/) and [Schoukens, Champneys, Beintema and Rogers (2026)](https://doi.org/10.1017/dce.2026.10067) describe the experimental systems and reporting process. The paper also reports the baseline errors quoted in the [results](reference/JULIA.md). This work uses the [Python loaders and metrics at f9fb388](https://github.com/MaartenSchoukens/nonlinear_benchmarks/tree/f9fb3883086870a27b31917ccde1f78c95d53cb2). Their code license is separate from rights in the recordings. Verify terms before any external distribution of data or derived material.

Evidence: **implemented**. The manifest pins the length, Git blob and SHA-256 of each downloaded file.

## Source records

| System | Attribution and access | Changes in this study |
|---|---|---|
| [Silverbox](https://www.nonlinearbenchmark.org/benchmarks/silverbox) | T. Wigren and J. Schoukens, [ECC 2013](https://doi.org/10.23919/ECC.2013.6669201). Public download. The provider states no terms for redistribution. No recording is included, see [NOTICE.md](../NOTICE.md). | Retained V1 and V2 from SNLS80mV. Applied the official chronological splits. Converted output and errors from V to mV. |
| [Cascaded tanks](https://doi.org/10.4121/12960104.v1) | M. Schoukens, P. Mattsson, T. Wigren and J. P. Noël. [Research record](https://research.tue.nl/p/en/datasets/cascaded-tanks-benchmark-combining-soft-and-hard-nonlinearities) lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See also [IFAC 2017](https://doi.org/10.1016/j.ifacol.2017.08.071). | Separate Est and Val signals. Model predictions and error summaries in V. Keep attribution and review share-alike requirements for derivatives. |
| [Wiener–Hammerstein](https://www.nonlinearbenchmark.org/benchmarks/wiener-hammerstein) | J. Schoukens, J. Suykens and L. Ljung, IFAC SYSID 2009, St. Malo. Public download. The provider states no terms for redistribution. No recording is included, see [NOTICE.md](../NOTICE.md). | Selected the prescribed samples of uBenchMark and yBenchMark. Converted output and errors to mV. |
| [Electro-mechanical positioning system](https://www.nonlinearbenchmark.org/benchmarks/emps) | A. Janot, M. Gautier and M. Brunot, 2019 Workshop on Nonlinear System Identification Benchmarks. Public download. The provider states no terms for redistribution. No recording is included, see [NOTICE.md](../NOTICE.md). | Used vir and qm. Converted output and errors from m to mm. Recorded timestamp jitter. |
| [CubeSpec fine steering mirror](https://github.com/merijnfloren/fsm-benchmark-data/tree/9389f33c0ee83d549c8c3a82fcb330ca706ab9e0) | Copyright 2025 Merijn Floren, KU Leuven. [Source notice](https://github.com/merijnfloren/fsm-benchmark-data/blob/9389f33c0ee83d549c8c3a82fcb330ca706ab9e0/LICENSE), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite M. Floren, L. Peri, J. De Maeyer, W. De Munter, D. Vandepitte and J.-P. Noël, ISMA-USD 2024, pp. 2042–2052. | Grouped individual arrays under the upstream keys, preserved periods and realizations, changed axes for Julia, converted displacement errors to micrometres and fitted new models. No endorsement is implied. |

## File-level evidence

Evidence: **unresolved**. The hashes of the five MAT files match a second public cache. No checksum from the rights holders was available.

[The manifest](sources.toml) pins the exact HTTPS URL, commit, file length, Git blob ID and SHA-256 for each downloaded file. The five MAT files are from public research caches. Their SHA-256 values match independent [Git LFS pointers](https://github.com/yellowos/DeVo/tree/163cffbe835d516e8932bb7187e40125d54f57ec/data/raw/nonlinear) for the corresponding datasets. These are cache consistency checks. No rights-holder archive checksum was available for independent authentication. The mirror uses the twelve original NPY files from the credited revision.

The cache contains independent files, so there is no enclosing ZIP checksum for this retrieval. No untrusted archives are expanded. The optional NPZ route accepts only the upstream Git blob and checks each unpacked array. The reference cache can be assembled without a personal account using the public URLs if the host permits HTTPS. The repository holds no recordings of these five systems, no cached upstream source and no local run directories. The only measurements in it are the [extract of one flight](../examples/kite/ATTRIBUTION.md).

