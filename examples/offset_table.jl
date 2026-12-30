# Forecast errors by origin offset, for a cart whose command changes every fourth sample.
# The model is compared with the last value and with constant velocity. Synthetic records.
#
#     julia --project=. examples/offset_table.jl [--check]
#
# --check compares the result with the stored table offset_table.csv.
# verify_offset_table.py computes the same table with NumPy alone.
module OffsetTable
using NonlinearIdentification

const HORIZON, HOLD = 4, 4
const LAW = NARX([constant(),Y(1),Y(2),U(1),U(2)])
const STORED = joinpath(@__DIR__,"offset_table.csv")

# A linear congruential generator gives the same numbers in every language, from -1 to 1.
function draws(seed, n)
    x = seed
    map(1:n) do _
        x = (1103515245x+12345) % 2^31
        x/2^30-1
    end
end

# The command in volt holds for HOLD samples. The position is in millimeters.
function record(seed; n=600)
    command, noise = draws(seed,cld(n,HOLD)), draws(seed+1,n)
    u = [command[cld(k,HOLD)] for k in 1:n]
    y, position, speed = zeros(n), 0.0, 0.0
    for k in 1:n
        y[k] = position + 0.05noise[k]
        position, speed = position+speed, 0.8speed+0.5u[k]
    end
    Experiment(y,u,0.1;id="run $seed",ynames=["position"],yunits=["mm"],unames=["command"],uunits=["V"])
end

function table()
    model = fitdirect(LAW,record.((11,21,31));horizon=HORIZON)
    last_value, velocity = (cadence_report(model,record(41);stride=HOLD,baseline)
                            for baseline in (:persistence,:velocity))
    [(;offset=ismissing(a.offset) ? "all" : string(a.offset),a.n,model_rmse=a.rmse,model_p99=a.p99,
      last_rmse=a.baseline_rmse,last_p99=a.baseline_p99,velocity_rmse=b.baseline_rmse,velocity_p99=b.baseline_p99)
     for (a,b) in zip(last_value,velocity)]
end

lines(rows) = [join(keys(first(rows)),','); [join(values(r),',') for r in rows]]

function matches(rows, stored)
    a, b = split.(lines(rows),','), split.(stored,',')
    length(a) == length(b) && first(a) == first(b) && all(zip(a[2:end],b[2:end])) do (x,y)
        x[1:2] == y[1:2] && isapprox(parse.(Float64,x[3:end]),parse.(Float64,y[3:end]);rtol=1e-9)
    end
end

function main(args)
    rows = table()
    foreach(println,lines(rows))
    "--check" in args || return
    matches(rows,readlines(STORED)) || error("the stored table differs")
    println("equal to the stored table")
end
end

abspath(PROGRAM_FILE) == @__FILE__() && OffsetTable.main(ARGS)
