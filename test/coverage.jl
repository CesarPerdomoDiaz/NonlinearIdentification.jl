# Join the *.cov files of all test groups and print the share of lines that a test reaches.
#     julia test/coverage.jl FOLDER
# Julia writes the count of each line before its text, and `-` for a line without code.
counts = Dict{String, Vector{Union{Nothing, Int}}}()
for (folder, _, files) in walkdir(ARGS[1]), file in files
    endswith(file, ".cov") || continue
    name = joinpath(basename(folder), first(split(file, ".jl.")) * ".jl")
    lines = [(s = strip(first(line, 9)); s == "-" ? nothing : parse(Int, s)) for line in eachline(joinpath(folder, file))]
    old = get!(() -> fill!(similar(lines, Union{Nothing, Int}), nothing), counts, name)
    counts[name] = [isnothing(a) ? b : isnothing(b) ? a : a + b for (a, b) in zip(old, lines)]
end
isempty(counts) && error("no coverage files in " * ARGS[1])
println("| File | Lines with code | Reached |\n|:--|--:|--:|")
total = reached = 0
for name in sort!(collect(keys(counts)))
    code = filter(!isnothing, counts[name])
    hit = count(>(0), code)
    global total += length(code)
    global reached += hit
    println("| `", name, "` | ", length(code), " | ", isempty(code) ? "-" : string(round(100hit / length(code); digits = 1), " %"), " |")
end
println("| **all** | **", total, "** | **", round(100reached / total; digits = 1), " %** |")
