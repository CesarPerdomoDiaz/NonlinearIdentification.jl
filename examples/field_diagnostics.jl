# julia --project=. examples/field_diagnostics.jl pump.svg
module FieldDiagnostics
using NonlinearIdentification, LinearAlgebra, Printf
include("field_workflow.jl")
const F = FieldWorkflow
const RUNS = ("C1","C2")
const OUTPUTS = ("pressure","flow")
const MIDPOINT = 2.5 # V, the center of the synthetic drive at the origin

# One row per planned target and output, including failed and unattempted targets.
# All row numbers refer to the logger, after the header.
const Target = @NamedTuple{run::String,fragment::Int,row::Int,time::Float64,output::String,unit::String,
    origin::Int,drive::Float64,packet::Int,received::Float64,inlet::Float64,measured::Float64,
    forecast::Union{Missing,Float64},hold::Float64,error::Union{Missing,Float64},state::Symbol}

function targets(raw,data,result)
    cv = result.comparison
    isnothing(cv.model) && error("Assessment stopped with $(result.status). Inspect the comparison.")
    rows = Target[]
    a = data.audit
    for i in findall(x -> x.held_out,result.partition)
        d,source = a.records[i],a.ranges[i]
        p = predict(cv.model,d;limit=cv.limit)
        all(iszero,p.input_leads) || error("Expected a forecast using no future inputs")
        for r in filter(s -> s.trial == d.id,result.scores)
            j = only(findall(==(r.output),d.ynames))
            r.first_target == p.initialization+1 && r.last_target == length(d) &&
                p.status == r.status || error("Forecast and scorecard disagree")
            for k in r.first_target:r.last_target
                row,origin = source[k],source[k-r.horizon]
                packet = data.source[origin]
                data.status[origin] == :ok && raw.run[packet] == raw.run[row] &&
                    raw.ready[packet] <= raw.t[origin] || error("Missing delivered inlet at row $origin")
                y = d.y[j,k]
                yhat = p.valid[k] ? p.values[j,k] : missing
                e = y - yhat
                state = if ismissing(yhat)
                    k == p.first_invalid ? p.status : :stopped
                else
                    isfinite(e) ? :ok : :metric_overflow
                end
                push!(rows,Target((raw.run[row],i,row,raw.t[row],r.output,r.unit,
                    origin,raw.drive[origin],packet,raw.ready[packet],raw.inlet[packet],
                    y,yhat,d.y[j,k-r.horizon],state == :ok ? e : missing,state)))
            end
        end
    end
    rows
end

# Pool targets within a descriptive slice, never across physical units.
function summarize(rows)
    isempty(rows) && return (n=0,bad=0,rmse=missing,hold=missing)
    all(r -> r.output == rows[1].output && r.unit == rows[1].unit, rows) ||
        throw(ArgumentError("summarize one output at a time"))
    n = length(rows)
    bad = count(r -> r.state != :ok,rows)
    rms(f) = norm([f(r)/sqrt(n) for r in rows])
    (;n,bad,rmse=bad == 0 ? rms(r -> r.error) : Inf,hold=rms(r -> r.measured-r.hold))
end

function sample()
    mktempdir() do dir
        path = joinpath(dir,"pump.tsv")
        F.write_log(path)
        F.read_log(path)
    end
end

function study(raw=sample())
    data = F.prepare(raw)
    result = F.identify(data).result
    rows = targets(raw,data,result)
    regimes = [(;output,low,summarize(filter(r -> r.output == output &&
               (r.drive <= MIDPOINT) == low,rows))...) for output in OUTPUTS for low in (true,false)]
    (;raw,data,result,rows,regimes)
end

# A portable static SVG. The row table above can also feed a plotting package.
const INK, SOFT, MODEL, HOLD = "#183249","#486177","#007870","#B95711"
const WARM, DROP, GAP, BAD, MARK = "#E1EDFB","#FCE2CA","#BEC9D4","#BE1844","#6941AF"
const WIDTH = 568
esc(s) = replace(string(s),'&'=>"&amp;",'<'=>"&lt;",'>'=>"&gt;")
px(x) = round(x;digits=2)
fmt(x) = ismissing(x) ? "—" : !isfinite(x) ? "failed" :
         abs(x) >= 1e4 ? @sprintf("%.1e",x) : @sprintf("%.4f",x)
label(io,x,y,s;size=15,color=INK,bold=false,anchor="start") =
    println(io,"""<text x="$(px(x))" y="$(px(y))" font-size="$size" fill="$color" font-weight="$(bold ? 700 : 400)" text-anchor="$anchor">$(esc(s))</text>""")
line(io,x,y,u,v,c;w=1,dash="none") =
    println(io,"""<line x1="$(px(x))" y1="$(px(y))" x2="$(px(u))" y2="$(px(v))" stroke="$c" stroke-width="$w" stroke-dasharray="$dash"/>""")
rect(io,x,y,w,h,c,tip="") =
    println(io,"""<rect x="$(px(x))" y="$(px(y))" width="$(px(w))" height="$(px(h))" fill="$c"><title>$(esc(tip))</title></rect>""")
dot(io,x,y,c,tip="";r=2.7) =
    println(io,"""<circle cx="$(px(x))" cy="$(px(y))" r="$r" fill="white" stroke="$c" stroke-width="1.7"><title>$(esc(tip))</title></circle>""")
function cross(io,x,y)
    for dx in (-4,4)
        line(io,x-dx,y-4,x+dx,y+4,BAD;w=2.6)
    end
end

function path(io,rows,X,Y,field,c,dash)
    points = ["$(px(X(r.time))),$(px(Y(getproperty(r,field))))" for r in rows if !ismissing(getproperty(r,field))]
    isempty(points) && return
    if length(points) == 1
        r = first(rows)
        dot(io,X(r.time),Y(getproperty(r,field)),c;r=4)
    else
        println(io,"""<polyline data-series="$field" data-fragment="$(first(rows).fragment)" points="$(join(points,' '))" fill="none" stroke="$c" stroke-width="2.5" stroke-dasharray="$dash"/>""")
    end
end

# Common axes across runs. Keep extreme failures visible without emitting
# nonfinite drawing coordinates or drawing a line across a restart.
function panel(io,s,run,j,left,top)
    raw,a = s.raw,s.data.audit
    output = OUTPUTS[j]
    y = (raw.pressure,raw.flow)[j]
    unit = ("kPa","L/min")[j]
    ix = findall(==(run),raw.run)
    allrows = filter(r -> r.output == output,s.rows)
    rows = filter(r -> r.run == run,allrows)
    byrow = Dict(r.row=>r for r in rows)
    stats = summarize(rows)
    step = (10.,2.)[j]
    values = [y[i] for i in eachindex(y) if raw.run[i] in RUNS && isfinite(y[i])]
    append!(values,skipmissing(r.forecast for r in allrows))
    lo,hi = extrema(values)
    lo,hi = step*floor(lo/step),step*ceil(hi/step)
    hi > lo || (hi += step)
    limit = max((0.1,0.01)[j],maximum(abs,skipmissing(r.error for r in allrows);init=0.))
    dt = F.Ts
    last_time = maximum(raw.t[i] for i in eachindex(raw.run) if raw.run[i] in RUNS)
    dx = WIDTH/(last_time/dt+1)
    X(t) = left + (t/dt+0.5)*dx
    Y(v) = top + 108*(1 - (v/2-lo/2)/(hi/2-lo/2))
    zero_y = top+143
    right = left+WIDTH
    label(io,left-52,top-13,"$(uppercasefirst(output)) ($unit)";bold=true,size=16)
    label(io,right,top-13,"Forecast RMSE  $(fmt(stats.rmse))   /   Hold  $(fmt(stats.hold))";anchor="end",color=SOFT,size=14)
    rect(io,left,top+119,WIDTH,48,"#F2F6F8")
    drops = Dict(d.index=>d.reason for d in a.dropped)
    for i in ix
        x = X(raw.t[i])
        if i != first(ix) && raw.t[i]-raw.t[i-1] > dt
            start = X(raw.t[i-1])+dx/2
            rect(io,start,top,x-dx/2-start,167,GAP,"Clock gap before row $i")
        end
        if !haskey(byrow,i)
            reason = get(drops,i,:before_scoring)
            reason == :invalid_signal && s.data.status[i] != :ok && (reason=s.data.status[i])
            rect(io,x-dx/2,top,dx,167,reason == :before_scoring ? WARM : DROP,"Row $i  $reason")
        end
    end
    for t in 0:3:floor(Int,last_time)
        line(io,X(t),top,X(t),top+108,"#DFE6EC")
        j == 2 && label(io,X(t),top+187,t;anchor="middle",color=SOFT,size=13)
    end
    for z in 0:4
        v = (1-z/4)*lo + (z/4)*hi
        line(io,left,Y(v),right,Y(v),"#D5E0E7")
        label(io,left-10,Y(v)+4,@sprintf("%.3g",v);anchor="end",size=13,color=SOFT)
    end
    line(io,left,zero_y,right,zero_y,"#98ABBA")
    for sign in (-1,1)
        label(io,left-9,zero_y-22sign+4,@sprintf("%+.2g",sign*limit);anchor="end",size=12,color=SOFT)
    end
    for i in unique(r.fragment for r in rows)
        block = filter(r -> r.fragment == i,rows)
        path(io,block,X,Y,:hold,HOLD,"6 4")
        path(io,block,X,Y,:forecast,MODEL,"none")
    end
    for i in ix
        x = X(raw.t[i])
        tip = "Row $i   $(raw.t[i]) s   $(fmt(y[i])) $unit"
        if haskey(byrow,i)
            r = byrow[i]
            tip *= "   origin $(r.origin)   inlet row $(r.packet)   forecast $(fmt(r.forecast))   hold $(fmt(r.hold))   $(r.state)"
            if r.state == :ok
                line(io,x,zero_y,x,zero_y-22*(r.error/limit),MODEL;w=3)
            elseif r.state == :stopped
                line(io,x-2.5,zero_y,x+2.5,zero_y,BAD;w=2.5)
            else
                cross(io,x,zero_y)
            end
            if run == "C1" && i == 22 && j == 1
                line(io,X(raw.t[r.origin]),top,X(raw.t[r.origin]),top+108,MARK;w=1.6,dash="3 3")
                dot(io,x,Y(y[i]),MARK,"Target row 22";r=7)
            end
        end
        isfinite(y[i]) && dot(io,x,Y(y[i]),INK,tip)
    end
end

function detail(io,s)
    label(io,50,697,"RMSE by drive at the origin";size=22,bold=true)
    label(io,50,724,"Both runs pooled by target. Any invalid target fails its forecast group.";size=14,color=SOFT)
    for (x,name) in zip((50,234,356,438,552,670),("Output","Drive","Targets","Invalid","Forecast","Hold"))
        label(io,x,761,name;size=14,color=SOFT,bold=true,anchor=x==50 ? "start" : "end")
    end
    for (i,g) in enumerate(s.regimes)
        y = 762 + 35i
        line(io,50,y-24,670,y-24,"#D5E0E7")
        label(io,50,y,g.output == "pressure" ? "Pressure (kPa)" : "Flow (L/min)";size=14,bold=true)
        label(io,234,y,g.low ? "≤ 2.5 V" : "> 2.5 V";anchor="end")
        label(io,356,y,g.n;anchor="end")
        label(io,438,y,g.bad;anchor="end",color=g.bad>0 ? BAD : INK)
        label(io,552,y,fmt(g.rmse);anchor="end",color=g.bad>0 ? BAD : MODEL,bold=true)
        label(io,670,y,fmt(g.hold);anchor="end",color=HOLD)
    end
    dot(io,731,690,MARK;r=6)
    label(io,750,697,"C1   /   From origin 20 to target 22";size=22,bold=true)
    i = findfirst(r -> r.run == "C1" && r.row == 22 && r.output == "pressure",s.rows)
    isnothing(i) && return label(io,730,742,"No eligible target at row 22";color=BAD)
    r = s.rows[i]
    raw = s.raw
    drive = "Drive $(fmt(r.drive)) V"
    s.result.comparison.chosen == :dynamic && (drive *= "  ·  Previous $(fmt(raw.drive[r.origin-1])) V")
    trace = [(raw.t[r.packet],"Row $(r.packet)  ·  Inlet measured at $(fmt(r.inlet)) kPa"),
             (r.received,"Packet $(r.packet) arrived"),
             (raw.t[r.origin],"Origin $(r.origin)  ·  $drive"),
             (r.time,"Target at row $(r.row)  ·  Pressure $(fmt(r.measured)) kPa")]
    if raw.ready[r.origin] > raw.t[r.origin]
        push!(trace,(raw.ready[r.origin],"Packet $(r.origin) arrived after the decision"))
        sort!(trace;by=first)
    end
    line(io,731,727,731,863,"#C6B9E4";w=2)
    for (n,(t,msg)) in enumerate(trace)
        y = 730 + 136*(n-1)/(length(trace)-1)
        dot(io,731,y-4,MARK;r=4)
        label(io,750,y,@sprintf("%.3f s",t);color=MARK,bold=true)
        label(io,849,y,msg;bold=n==3)
    end
    label(io,750,902,"Forecast  $(fmt(r.forecast)) kPa    /    Hold  $(fmt(r.hold)) kPa";bold=true)
end

function render(io,s)
    println(io,"""<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="970" viewBox="0 0 1400 970" font-family="Arial, sans-serif">
    <title>Pump forecasts on held-out rig C</title><desc>Two synthetic runs. Each panel shows observations, direct forecasts, aligned persistence and signed errors. The drive table retains failed targets.</desc>""")
    rect(io,0,0,1400,970,"#FFFFFF")
    rect(io,50,27,6,45,MODEL)
    label(io,73,43,"SYNTHETIC PUMP STUDY     /     HELD-OUT RIG C";size=14,color=MODEL,bold=true)
    label(io,70,78,"Pressure and flow, 0.50 seconds ahead";size=32,bold=true)
    choice = uppercasefirst(string(s.result.comparison.chosen))
    label(io,1346,45,"$choice direct forecast    /    2 steps of 0.25 s";anchor="end",size=17,bold=true)
    label(io,1346,75,"Lower strips show measurement minus forecast, in the same units.";anchor="end",color=SOFT)
    dot(io,56,110,INK;r=3)
    label(io,70,115,"Measurement")
    for (x,c,dash,text) in ((221,MODEL,"none","Forecast"),(392,HOLD,"6 4","Hold (persistence)"))
        line(io,x,110,x+35,110,c;w=3,dash)
        label(io,x+44,115,text)
    end
    for (x,c,text) in ((602,WARM,"Before scoring"),(766,DROP,"Excluded row"),(934,GAP,"Clock gap"))
        rect(io,x,102,18,16,c)
        label(io,x+27,115,text)
    end
    cross(io,1100,110)
    label(io,1116,115,"Invalid")
    line(io,1200,110,1211,110,BAD;w=2.5)
    label(io,1220,115,"Stopped")
    for (run,left) in zip(RUNS,(104,778))
        subset = filter(r -> r.run == run && r.output == "pressure",s.rows)
        rect(io,left-54,140,624,37,"#EBF2F5")
        label(io,left-42,165,"Run $run";size=18,bold=true)
        last_time = s.raw.t[findlast(==(run),s.raw.run)]
        label(io,left+555,164,"$last_time s   /   $(length(subset)) targets per output    /    $(length(unique(r.fragment for r in subset))) fragments";anchor="end",size=14)
        panel(io,s,run,1,left,218)
        panel(io,s,run,2,left,437)
        label(io,left+WIDTH/2,648,"Time in run (s)";anchor="middle",color=SOFT,size=14)
    end
    line(io,50,663,1346,663,"#CBD8E0";w=1.5)
    detail(io,s)
    line(io,50,925,1346,925,"#CBD8E0")
    label(io,50,952,"Dots include unused readings. The hold uses the measurement two steps earlier. Purple marks the origin (dashed) and target (ring).";color=SOFT,size=14)
    ok = s.result.status == :scored
    label(io,1346,952,ok ? "All targets scored" : "Assessment failed";anchor="end",bold=true,color=ok ? MODEL : BAD)
    println(io,"</svg>")
end

function save(path,s=study())
    (ispath(path) || islink(path)) && error("Choose a new SVG filename")
    write(path,sprint(render,s))
    path
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    file = isempty(ARGS) ? "pump.svg" : only(ARGS)
    println(FieldDiagnostics.save(file))
end
