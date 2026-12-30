# Compare the forecasts of a finished study with the last voltage, and with that voltage plus R times
# the change of current that the programme sets. R comes from the development cells. The intervals
# hold together for three temperatures, so each has the level 1 - 0.05/3.
#
#     julia --project=. experiments/cells/compare.jl STUDY/coverage_23.toml
#
# Writes comparison.toml, comparison_cells.csv and comparison_visits.csv (every offset) into the results.
using NonlinearIdentification, Printf, TOML

const FORECASTS = ("equation","last_voltage","resistance")
columns(path) = [split(l,',') for l in eachline(path)]
rmse(e) = sqrt(sum(abs2,e)/length(e))
write_rows(path,header,rows) = open(io -> (println(io,header); foreach(r -> println(io,join(r,',')),rows)),path,"w")

# Samples of a visit: voltage, current and the current planned for `horizon` samples later.
function samples(path)
    table = columns(path)
    at = [findfirst(==(c),table[1]) for c in ("voltage_V","current_A","planned_A")]
    [parse.(Float64,r[at]) for r in table[2:end]]
end

function resistance(plan,folder)
    h,top,bottom = plan["horizon"],0.0,0.0
    for r in plan["records"]
        r["role"] == "development" || continue
        x = samples(joinpath(folder,r["file"]))
        for o in 1:length(x)-h
            change = x[o][3]-x[o][2]
            top += change*(x[o+h][1]-x[o][1])
            bottom += change^2
        end
    end
    top/bottom
end

function compare(path)
    plan,folder,out = TOML.parsefile(path),dirname(path),chopsuffix(path,".toml")*"-results"
    h,R = plan["horizon"],resistance(plan,folder)
    planned = unique(r["unit"] for r in plan["records"] if r["role"] == "assessment")
    laboratory = Dict(r["unit"] => first(split(r["condition"]," at ")) for r in plan["records"])
    table = columns(joinpath(out,"forecasts.csv"))
    at = Dict(c => i for (i,c) in enumerate(table[1]))
    # Errors in mV of the three forecasts, by cell and by visit with the offset of the origin.
    cells,visits = Dict{String,Vector{NTuple{3,Float64}}}(),Dict{Tuple{String,Int,Int},Vector{NTuple{3,Float64}}}()
    file,content = "",Vector{Float64}[]
    for r in table[2:end]
        r[at["file"]] == file || (file = r[at["file"]]; content = samples(joinpath(folder,file)))
        unit,o = String(r[at["unit"]]),parse(Int,r[at["origin"]])
        volts,now,later = content[o]
        measured = parse(Float64,r[at["measured"]])
        e = 1e3 .* ((parse(Float64,r[at["forecast"]]),volts,volts+R*(later-now)).-measured)
        push!(get!(cells,unit,NTuple{3,Float64}[]),e)
        push!(get!(visits,(unit,parse(Int,r[at["visit"]]),o%h),NTuple{3,Float64}[]),e)
    end
    scores(e) = Tuple(rmse(getindex.(e,k)) for k in 1:3)
    header = join(FORECASTS.*"_rmse_mV",',')
    write_rows(joinpath(out,"comparison_visits.csv"),"unit,visit,offset,targets,"*header,
               [(k...,length(visits[k]),scores(visits[k])...) for k in sort!(collect(keys(visits)))])
    covered = Dict(r[1] => r[3] == "true" for r in columns(joinpath(out,"units.csv"))[2:end])
    status(u) = !haskey(cells,u) ? "unusable" : all(e -> isfinite(e[1]),cells[u]) ? "compared" : "forecast failed"
    write_rows(joinpath(out,"comparison_cells.csv"),"unit,laboratory,covered,status,"*header,
               [(u,laboratory[u],covered[u],status(u),(haskey(cells,u) ? scores(cells[u]) : ("","",""))...) for u in planned])
    used = filter(u -> status(u) == "compared",planned)
    failed = count(u -> status(u) == "forecast failed",planned)
    result = Dict{String,Any}("resistance_ohm" => R,"cells_planned" => length(planned),"cells_compared" => length(used),
        "cells_unusable" => count(u -> status(u) == "unusable",planned),"cells_forecast_failed" => failed,
        "covered_by_laboratory" => Dict(l => [count(u -> covered[u] && laboratory[u] == l,planned),count(u -> laboratory[u] == l,planned)]
                                        for l in unique(laboratory[u] for u in planned)))
    println("$(length(planned)) cells planned, $(length(used)) compared, $(result["cells_unusable"]) unusable, $failed with a failed forecast")
    foreach(p -> println("  $(p.first): $(p.second[1]) of $(p.second[2]) covered"),result["covered_by_laboratory"])
    length(used) >= 2 || return result
    score = [scores(cells[u])[k] for u in used, k in 1:3]
    result["equation_rmse_mV"] = sum(score[:,1])/length(used)
    @printf("R = %.2f mOhm, mean RMSE of the equation %.3f mV\n",1e3R,result["equation_rmse_mV"])
    for k in 2:3
        c = paired_bootstrap(score[:,1],score[:,k];level=1-0.05/3)
        better = failed == 0 && c.upper < 0
        result[FORECASTS[k]] = Dict("rmse_mV" => sum(score[:,k])/length(used),"difference_mV" => [c.estimate,c.lower,c.upper],"equation_better" => better)
        @printf("  %-12s %.3f mV, difference %.3f [%.3f, %.3f] mV, equation better: %s\n",FORECASTS[k],
                result[FORECASTS[k]]["rmse_mV"],c.estimate,c.lower,c.upper,better ? "yes" : "not shown")
    end
    open(io -> TOML.print(io,result;sorted=true),joinpath(out,"comparison.toml"),"w")
    result
end

abspath(PROGRAM_FILE) == @__FILE__() && compare(only(ARGS))
