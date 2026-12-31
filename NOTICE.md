# Rights and attribution

The original code, documentation, logo, tutorial figures and the four synthetic test fixtures are available under the [MIT license](LICENSE). Copyright 2026 César Perdomo Díaz. The fixtures were generated from controlled synthetic recurrences and an independent NumPy oracle, and contain no measurements.

The MIT license does not cover the flight data in `examples/kite` or the figures, scores and targets derived from them. They remain under CC BY 4.0. The [flight attribution](examples/kite/ATTRIBUTION.md) covers the CC BY 4.0 observations, derived figures and source-provider requests. Keep it with all copies. See [experimental sources](benchmarks/SOURCES.md) for recording owners, applicable terms, cache provenance, transformations and scientific references.

| Material | Location | Licence or terms | Decision |
|---|---|---|---|
| Code, documentation, logo and tutorial figures | everywhere except the rows below | MIT | Cleared |
| Four synthetic test fixtures | `test/fixtures` | MIT | Cleared |
| Kite development extract | `examples/kite/reelout_01_55.csv` | CC BY 4.0 | Keep, with the [attribution](examples/kite/ATTRIBUTION.md) |
| Targets, scores and figures derived from this flight, among them two archived figures of cycles 66 to 87 | `examples/kite` | CC BY 4.0 | Keep, with the same attribution |
| Scores and signal checksums of the cascaded tanks | `benchmarks/reference` | CC BY-SA 4.0, M. Schoukens, P. Mattsson, T. Wigren and J. P. Noël | Keep, under the same licence |
| Scores and signal checksums of the steering mirror | `benchmarks/reference` | CC BY 4.0, copyright 2025 Merijn Floren, KU Leuven | Keep, with this attribution |
| Error tables from other public recordings, such as the two heaters, the Oxford cells and the battery cells | `examples/two_heater_reference.csv`, `experiments`, result pages in `docs` | Errors, counts and coefficients computed here, no recordings. Each page names its source. The archive page of the [battery cells](experiments/cells/README.md) names no licence | Keep the source on each page |
| Errors and fitted equations of the F-16 vibration test | `experiments/f16` | Computed here from recordings of J.P. Noël and M. Schoukens, CC BY-SA 4.0. No recordings are included | Keep, with the [source](experiments/f16/README.md#sources) named |
| Scores, lengths, sampling periods and checksums for Silverbox, Wiener–Hammerstein and EMPS | `benchmarks/reference` | Computed here. The providers state no terms for redistributing their recordings, and none are included | Keep, with the [sources](benchmarks/SOURCES.md) named |

`benchmarks/reference` holds scores, record lengths, sampling periods and checksums, no recordings and no parts of them. [Sources](benchmarks/SOURCES.md) names the changes made to each.

Third-party numerical libraries and their source caches are excluded from this source distribution. For locally retrieved comparator code keep each project's own notices and permissions. Review [the exact source inventory](comparisons/kernel_sources.toml) before using its optional comparison path.
