using Test
include("doc_snippets.jl")
const DS = DocSnippets

@testset "Documentation driver" begin
    @testset "Markdown fences" begin
        md = join(["intro", "````markdown","```julia","error()","```","````",
                   "  ~~~Julia label","  ans = 1","  ~~~~",
                   "```jldoctest plan; setup = :(nothing)","julia> 2","2","```",
                   "```sh","not a Julia expression","```",
                   "```@example named","@assert false","```",
                   "```{.julia}","x = 2","```"],"\r\n")
        b = DS.fences("test.md",md)
        @test getproperty.(b,:kind) == [:other,:julia,:doctest,:other,:documenter,:julia]
        @test b[2].line == 7 && b[2].code == "ans = 1"
        @test DS.fences("test.md",replace(md,"\r\n"=>"\n")) == b
        @test DS.fingerprint("a\r\nb") == DS.fingerprint("a\nb")
        @test_throws ErrorException DS.fences("short.md","````julia\nx=1\n```")
        @test_throws ErrorException DS.fences("mixed.md","~~~julia\n1\n```")
    end

    @testset "Approval attaches to the page and body" begin
        body = "```julia\nx=42\n```"
        b = only(DS.fences("page.md",body))
        rules = Dict((b.path,b.id) => DS.rule(:demo))
        audit(md,path="page.md") = DS.audit(DS.fences(path,md),rules;io=devnull)
        @test isempty(last(audit("new paragraph\n"*body)))
        @test length(last(audit("")))==1
        @test length(last(audit(replace(body,"42"=>"7"))))==2
        @test length(last(audit(body,"other.md")))==2
        @test length(last(audit(body*"\n"*body)))==1
        @test DS.badparse(Meta.parseall("unfinished("))
        @test !DS.badparse(Meta.parseall("missing_function()"))
        @test isempty(first(audit("```sh\n1+1\n```")))
        @test isempty(first(audit("```jldoctest\njulia> 42\n42\n```")))
        mktempdir() do root
            folder = mkdir(joinpath(root,"examples"))
            files = Dict("demo.jl"=>DS.fingerprint("x=42\n"))
            check() = DS.helper_issues(root,files;io=devnull)
            @test length(check()) == 1
            write(joinpath(folder,"demo.jl"),"x=42\r\n")
            @test isempty(check())
            write(joinpath(folder,"demo.jl"),"x=43\n")
            @test length(check()) == 1
            # A package-root example can itself include an adjacent helper.
            write(joinpath(folder,"parent.jl"),"include(\"demo.jl\")\n")
            parent = only(DS.fences("a.md","```julia\ninclude(\"examples/parent.jl\")\n```"))
            @test DS.execute(root,[(parent,DS.rule(:nested;check=:(@assert x==43)))];io=devnull)
        end
    end

    @testset "Session isolation, continuations and diagnostics" begin
        block(code) = only(DS.fences("demo.md","```julia\n"*code*"\n```"))
        a = (block("x += 2"),DS.rule(:a;setup=:(x=40),check=:(@assert snippet_value == 42)))
        b = (block("x + 1"),DS.rule(:a;check=:(@assert snippet_value == 43)))
        c = (block("@assert !isdefined(@__MODULE__, :x)"),DS.rule(:b))
        skip = (block("error()"),DS.skip("example"))
        @test DS.execute(@__DIR__,[a,b,c,skip];io=devnull)
        for (phase,first_step) in (
            ("setup",(block("true"),DS.rule(:a;setup=:(error("setup"))))),
            ("snippet",(block("error(\"body\")"),DS.rule(:a))),
            ("check",(block("1"),DS.rule(:a;check=:(@assert false)))))
            io = IOBuffer()
            @test !DS.execute(@__DIR__,[first_step,b,c];io)
            result = String(take!(io))
            @test occursin("FAIL demo.md:1 (a, $phase)",result)
            @test occursin("BLOCKED demo.md:1",result)
            @test occursin("PASS demo.md:1 (b)",result)
        end
    end
end
