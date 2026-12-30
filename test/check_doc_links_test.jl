using Test
include("check_doc_links.jl")

function fixture(body)
    DocLinks.check(Dict("index.md"=>"# Home\n\n" * body,
                        "guide.md"=>"# Working with clocks\n",
                        "api.md"=>"# API\n"))
end

@testset "Source navigation" begin
    valid = fixture("""
    | Goal | Destination |
    | --- | --- |
    | Start | [Working with clocks](guide.md) |
    | Types | [API](./api.md#types) |

    * [Guide](<guide.md> "A guide")
    * [`align_input`](@ref) and [time alignment](@ref align_input)
    * [`fit!`](@ref) and [models](@ref Package.Model)

    `[ignored](missing.md)`

    ```jldoctest
    [Working with clocks](@ref)
    ```
    """)
    @test isempty(valid.issues)
    @test valid.paths == 3 && valid.symbols == 4
    for bad in ("[Working with clocks](@ref)", "[read](@ref \"Working with clocks\")",
                "[API](@ref)", "[Old chapter name](@ref)", "[Working with clocks](api.md)",
                "[Guide](Guide.md)", "[Gone](missing.md#intro)", "[Gone](./bad.md?x=1)")
        issue = only(fixture(bad).issues)
        @test occursin("index.md",issue)
    end
    @test occursin("use guide.md",only(fixture("[Working with clocks](@ref)").issues))
    @test !isempty(DocLinks.check(Dict{String,String}()).issues)
    @test !isempty(DocLinks.check(Dict("a.md"=>"# Same", "b.md"=>"# Same")).issues)
    outside = fixture("""
    [remote](https://example.invalid/ghost.md) [site](//example.invalid/ghost.md)
    [parent](../other.md) [fragment](#here) [image](assets/diagram.svg)
    [excluded](flight.md) [outside](/root.md)
    """)
    @test isempty(outside.issues) && outside.paths == 0
end

@testset "Local manual" begin
    @test DocLinks.main()
end
