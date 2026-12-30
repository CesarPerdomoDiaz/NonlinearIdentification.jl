# Reproducible synthetic actuator logs. Each command schedule is fixed before
# the first sample. One recorder clock runs 40 ppm fast relative to the rig.
const Ts = 0.05
const clock_tolerance = 49e-6
const columns = "time_s,command_V,position_mm"

function write_logs(dir)
    for (i, id) in enumerate(("train-a", "train-b", "train-c", "test"))
        dt = id == "train-b" ? Ts + 2e-6 : Ts
        u = [sin(0.13k + i) + 0.45cos(0.47k - 0.1i) for k in 1:80]
        y = 0.5i
        open(joinpath(dir, id * ".csv"), "w") do io
            println(io, columns)
            for k in eachindex(u)
                println(io, (k - 1)*dt, ",", u[k], ",", y)
                y = 0.83y + 0.26u[k] + 0.08u[k]^2 + 0.012sin(0.32k + i)
            end
        end
    end
end

# This parser accepts only the three numeric columns of the example logs.
function inspect_log(dir, id)
    lines = readlines(joinpath(dir, id * ".csv"))
    first(lines) == columns || error("Unexpected columns or units in $id")
    t, u, y = Float64[], Float64[], Float64[]
    for row in lines[2:end]
        fields = split(row, ',')
        length(fields) == 3 || error("Expected three fields in $id")
        for (dest, field) in zip((t, u, y), fields)
            push!(dest, parse(Float64, field))
        end
    end
    return split_gaps(y, u, Ts; timestamps=t, atol=clock_tolerance, id,
                      unames=:command, uunits="V", availability=:scheduled,
                      ynames=:position, yunits="mm")
end
