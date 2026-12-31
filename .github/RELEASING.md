# Release a version

For the maintainer. The first release puts the package into Julia's General registry, so that `] add NonlinearIdentification` works.

## Before the first release

Read how the registry [treats new packages](https://github.com/JuliaRegistries/General#registering-a-package-in-general) and when a package
[should be registered](https://github.com/JuliaRegistries/General#should-i-register-my-package-now).

## Every release

1. Set `version` in `Project.toml`, `CITATION.bib` and `CITATION.cff`, and write what changed under that number in `CHANGELOG.md`. While the version starts with 0, a change that breaks user code raises the second number.
2. Check that all jobs of the last commit on `main` are green. That commit must not change a file in `.github/workflows`, or TagBot cannot tag it.
3. Install the [Registrator app](https://github.com/apps/juliateam-registrator) on this repository once. Then comment on the commit:
   `@JuliaRegistrator register`. It opens a pull request at the registry. A new package waits three days for comments, a new version is merged within the hour.
4. TagBot then makes the tag and the GitHub release. To build the manual of that version, start the workflow *CI* by hand for the new tag (Actions, CI, Run workflow, choose the tag).
   With a [deploy key](https://documenter.juliadocs.org/stable/man/hosting/#GitHub-Actions) named `DOCUMENTER_KEY` this happens by itself.
5. After the first release, change `/dev` to `/stable` in `docs/make.jl` (`canonical`) and in the links of `README.md`, and add the badge for the stable manual.
