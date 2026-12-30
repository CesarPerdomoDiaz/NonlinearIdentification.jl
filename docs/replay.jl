# Pipe-free companion check for this repository's trusted local REPL examples.
# It covers the jldoctest blocks of docs/src. Plain julia blocks are run by
# test/doc_snippets.jl, and docstring examples by Documenter.
# Documenter remains the authoritative markup and doctest runner in normal CI.
using Test, NonlinearIdentification # Loaded inside a page, its objects would print in Julia's plain form.
function transcripts(source)
    # Blocks with the same label share one session, as in Documenter.
    sessions = Dict{String,Module}()
    replayed = 0
    for section in eachmatch(r"^```jldoctest[ \t]*([^\s;]*)([^\r\n]*)\r?\n(.*?)\r?\n```"ms, source)
        label, options, body = section.captures
        scope = isempty(label) ? Module(gensym(:Transcript)) :
                get!(() -> Module(gensym(:Transcript)), sessions, label)
        setup = match(r"^\s*;\s*setup\s*=\s*(.+)$", options)
        isnothing(setup) && !isempty(strip(options)) && error("unsupported doctest option: $options")
        isnothing(setup) || Core.eval(scope, Base.include_string(scope,setup.captures[1]))
        for entry in eachsplit(replace(body,"\r"=>""),
                               r"(?m)^julia> "; keepempty=false)
            lines = split(rstrip(entry),'\n')
            n = 1
            while n < length(lines) && startswith(lines[n+1],"       ")
                n += 1
            end
            script = join(lines[1:n],"\n")
            expected = join(lines[n+1:end],"\n")
            result = Base.include_string(scope,script)
            observed = isnothing(result) || endswith(script,";") ? "" :
                       sprint(show, MIME"text/plain"(),result;context=:limit=>false)
            @test observed == expected
        end
        replayed += 1
    end
    replayed
end
@testset "Documentation transcripts" verbose=true begin
    for name in readdir(joinpath(@__DIR__, "src"))
        endswith(name,".md") || continue
        @testset "$name" begin
            text = read(joinpath(@__DIR__, "src",name),String)
            # A block that the pattern above misses must not pass silently.
            @test transcripts(text) == count(r"^\s*[`~]{3,}\s*jldoctest"m,text)
        end
    end
end
