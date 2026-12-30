# Every script that CONTRIBUTING.md asks a contributor to run also appears in a
# workflow, in the same mode. Reads text only. Triggers, `if:` conditions and
# the handling of a failing step are not checked. Read those yourself.
module ContinuousIntegrationList
using Test

const ROOT = normpath(joinpath(@__DIR__,".."))
const MODES = ("--check","--optional","--offline","tables-first","package-first")

function scripts(text)
    found = Set{Tuple{String,String}}()
    for line in split(text,'\n')
        startswith(lstrip(line),'#') && continue
        m = match(r"(?:^|run:|\s)\s*(?:julia|python3?|node)\s(.*)$",line)
        isnothing(m) && continue
        words = split(m[1])
        at = findfirst(w -> occursin(r"^[\w./-]+\.(?:jl|py|js)$",w),words)
        isnothing(at) && continue
        mode = findfirst(in(MODES),words)
        push!(found,(words[at],isnothing(mode) ? "" : words[mode]))
    end
    found
end
blocks(text) = join((m[1] for m in eachmatch(r"```(?:sh|bash|shell|powershell|console)?\n(.*?)```"s,text)),'\n')

@testset "Every listed check runs in a workflow" begin
    listed = scripts(blocks(read(joinpath(ROOT,"CONTRIBUTING.md"),String)))
    folder = joinpath(ROOT,".github","workflows")
    run = union((scripts(read(joinpath(folder,f),String)) for f in readdir(folder))...)
    @test length(listed) > 30
    # The core suite runs through Pkg.test, which starts the same file.
    @test occursin("Pkg.test(coverage=true)",read(joinpath(folder,"ci.yml"),String))
    @test isempty(setdiff(listed,run,[("test/runtests.jl","")]))
    # The comparison notices a missing script and a missing mode.
    @test ("absent.jl","") in setdiff(scripts("julia absent.jl"),run)
    @test ("test/doc_snippets.jl","") ∉ run
    # A step that is commented out does not run, and a list in any shell counts.
    @test isempty(scripts("      # - run: julia absent.jl"))
    @test ("absent.jl","") in scripts(blocks("```bash\njulia absent.jl\n```"))
    # A step that hides its failure is not a check.
    for f in readdir(folder)
        @test !occursin(r"\|\|\s*true|continue-on-error:\s*true",read(joinpath(folder,f),String))
    end
end
end
