# Cross-language interchange for generated signals only.
include("test_forecast.jl")
function rehearsal(dir)
    mkdir(dir)
    function materialize(j)
        x = invented(j,j<=3)
        r = C.grid_record("rig$j",values(x)...;training=j<=3)
        open(joinpath(dir,"input$j.tsv"),"w") do io
            for k in eachindex(x.time)
                y = k <= length(x.voltage) ? x.voltage[k] : NaN
                println(io,join((x.time[k],x.amp[k],x.step[k],y),'\t'))
            end
        end
        open(joinpath(dir,"index$j.tsv"),"w") do io
            foreach(k -> println(io,k),r.source)
        end
        r
    end
    train = materialize.(1:3)
    result = C.trajectories(C.estimate(train),materialize(4))
    open(joinpath(dir,"predictions.tsv"),"w") do io
        for ((h,method),predicted) in sort!(collect(result);by=first)
            println(io,join((h,method,predicted...),'\t'))
        end
    end
end
rehearsal(only(ARGS))
