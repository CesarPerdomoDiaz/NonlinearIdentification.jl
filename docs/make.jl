# Build the manual with
#
#     julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
#     julia --project=docs docs/make.jl
#
# and open docs/build/index.html. Every example on every page runs during the build.
ENV["GKSwstype"] = "100"    # draw without a window

using Documenter, NonlinearIdentification, Plots

default(
    size = (760, 300), linewidth = 1.6, legend = :outertop, legend_columns = -1, foreground_color_legend = nothing,
    palette = ["#257de0", "#f47230", "#1a7f37", "#8250df"], grid = true, gridalpha = 0.15, framestyle = :axes,
    left_margin = 4Plots.mm, bottom_margin = 4Plots.mm, guidefontsize = 10, tickfontsize = 9, legendfontsize = 9
)

DocMeta.setdocmeta!(NonlinearIdentification, :DocTestSetup, :(using NonlinearIdentification); recursive = true)

# Every page says what stands behind it. The levels are explained in results.md.
const LEVELS = ("implemented", "numerically verified", "synthetic evidence", "independent experimental validation", "unresolved")
for (folder, _, files) in walkdir(joinpath(@__DIR__, "src")), file in files
    endswith(file, ".md") || continue
    text = read(joinpath(folder, file), String)
    any(level -> occursin("How well is this tested? ($level", text), LEVELS) || error("$file does not state its evidence")
end

const PAGES = [
    "Home" => "index.md",
    "Tutorials" => [
        "tutorials/first_model.md",
        "tutorials/kite.md",
        "tutorials/pump_log.md",
    ],
    "How to" => [
        "guide/records.md",
        "guide/terms.md",
        "guide/lags.md",
        "guide/validation.md",
        "guide/forecasts.md",
        "guide/noise.md",
        "guide/feedback.md",
        "guide/physical_laws.md",
        "guide/response.md",
        "guide/blocks.md",
        "guide/streaming.md",
        "guide/uncertainty.md",
        "guide/connect.md",
        "guide/warnings.md",
    ],
    "Background" => [
        "background/basics.md",
        "background/numerics.md",
    ],
    "Other tests" => "results.md",
    "Reference" => [
        "reference/records.md",
        "reference/fitting.md",
        "reference/prediction.md",
        "reference/validation.md",
        "reference/uncertainty.md",
        "reference/index.md",
    ],
]

const online = get(ENV, "CI", "false") == "true"
makedocs(;
    sitename = "NonlinearIdentification.jl",
    authors = "César Perdomo Díaz",
    modules = [NonlinearIdentification],
    pages = PAGES,
    checkdocs = :exports,
    format = Documenter.HTML(;
        # Plain file names let you read a local build without a web server.
        prettyurls = online,
        canonical = "https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev",    # /stable after the first release
        edit_link = "main",
        assets = ["assets/custom.css"],
        description = "Find short, readable equations (NARX models) in input-output recordings with Julia, and test how far they predict on their own.",
        footer = "NonlinearIdentification.jl by César Perdomo Díaz, [MIT license](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/LICENSE). Built with [Documenter.jl](https://github.com/JuliaDocs/Documenter.jl).",
        size_threshold_warn = 300 * 2^10,
        size_threshold = 1000 * 2^10,
    ),
)

online && deploydocs(;
    repo = "github.com/CesarPerdomoDiaz/NonlinearIdentification.jl",
    devbranch = "main",
    push_preview = true,
)
