# Evidence levels

Every claim in the documentation has one of five levels. They say what kind of
check stands behind it, not how important it is.

| Level | Meaning | It does not mean |
|---|---|---|
| **implemented** | The code does this, and tests exercise it. | That the method suits your data. |
| **numerically verified** | The computed result was compared with an exact, higher-precision or independently written calculation. | That the model describes a real system. |
| **synthetic evidence** | A simulation with known truth supports it, under the stated conditions. | That a physical system behaves the same way. |
| **independent experimental validation** | It was scored on recordings of a physical system that played no part in fitting or selection. | That it holds for other equipment. The scoring was done by this project. |
| **unresolved** | The evidence is missing, or it is too weak to decide. | That the claim is false. |

**Who checked it.** All checks were made inside this project, and most of them are automated. "Independent" means apart from the program or
text that is checked, for example a second program that shares no code with the first. It does not mean another laboratory. Registered protocols and programs keep their
wording. Where they name an author, a reviewer, a coordinator or a custodian, a separate step or check inside this project is meant. No person outside the project has reviewed the package yet.

A negative result has a level too. "The last value beat both models" on held
recordings is independent experimental validation.

## Cases that do not fit at first sight

- **Timings and memory** measured by this project are *implemented*: the software
  ran and took this long on the named computer. Anything about another computer,
  and any real-time claim, is *unresolved*.
- **Development recordings** are recordings that were seen before the rules were
  fixed, or used more than once. An error on them says little about new
  recordings, so performance on the physical system is *unresolved*. If another
  program obtained the same number, the calculation is *numerically verified*.
- **Theorems and results of other authors** are cited. The label says what this
  project checked: *numerically verified* if it compared the formula with an
  independent calculation, *synthetic evidence* if it simulated the claim.
- **Two results of different kinds** go into two sections. If that is not
  possible, the lower level counts for both. From low to high: unresolved, implemented,
  synthetic evidence, numerically verified, independent experimental validation.
- **Blocked** claims need something this project cannot provide, such as a target
  device. They are *unresolved*, and the note says that they are blocked and by what.

## Where to find the level

A line that starts with `Evidence:` gives the level. The first one on a page
comes before its first section and covers every section without its own line. A
section with measured results has its own line. In a table with an `Evidence`
column each row has its own level. A docstring with a result has a line too.

Dated protocols record what was planned at the time. They are not the current claims. Those are on the
pages of the manual and of the [other tests](RESULTS.md). Short hashes such as `269c419` name versions from before this
repository began, so they cannot be looked up here.

`julia --startup-file=no docs/check_claims.jl` is an aid for authors. It checks
that every page starts with a level, that each label names one level, and that
sections and docstrings with signs of a result have their own. The signs are
patterns such as a percentage, a decimal number, "3 of 4" or "faster". A result in
other words is not found, nor is one with a unit that is not in the list, such as
17 mV, in a code block, in the text of an image or on an exempt page. An exempt
section lists the signs that were judged, so a new one needs a new decision. In a section with a label a
result of another kind passes. So the tool does not suffice, and no program can judge whether a level is right.
