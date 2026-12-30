# Run this file directly or include it to use the teaching example.
# One output per tick, delivered one tick after acquisition. Commands are current.
module FixedOutputLatency
using NonlinearIdentification

const AGE = 1
const LEAD = 2
const LAST_TICK = 9
const TS = 0.25
const VISITS = 2

# Column r describes what has arrived at physical tick o = r + AGE.
# Only delivered samples may enter the record. Do not pad the missing tail.
function received(log, tick)
    tick isa Integer && !(tick isa Bool) && AGE < tick <= LAST_TICK ||
        throw(ArgumentError("choose a decision tick with a delivered output"))
    length(log.y) == tick-AGE && length(log.u) == tick ||
        throw(DimensionMismatch("supply exactly the delivered outputs and commands through this tick"))
    Experiment(log.y,log.u[AGE+1:tick],TS;id=log.id,
               timestamps=TS .* (AGE:tick-1),ynames="received_pressure",unames="drive",
               yunits="kPa",uunits="V")
end

# Hand-built logs end at tick 9. Eight outputs have arrived. The last output
# includes a known discrepancy to make the unit maxima easy to check by hand.
function visit(unit,number,offset,last_error=0.)
    y = [1.,2.,-1.,3.,2.,-3.,7.,0.] .+ offset
    y[end] += last_error
    u = [9.,1.,0.,-1.,2.,-1.,0.,1.,-1.]
    (;id="$unit-$number",unit,y,u)
end

function build()
    # Declare the acquisition schedule, unit roles, terms and level up front.
    # Y(1) now means the last output RECEIVED, never the still pending y[o].
    candidates = (output=NARX([Y(1)]), command=NARX([U(1)]),
                  joint=NARX([Y(1),U(1)]))
    training = [visit("T1",1,0.),visit("T1",2,1.),
                visit("T2",1,-1.),visit("T2",2,2.)]
    calibration = [visit("C1",1,0.,.5),visit("C1",2,1.,-1.),
                   visit("C2",1,2.,2.),visit("C2",2,-1.,-1.5),
                   visit("C3",1,1.,-1.),visit("C3",2,0.,3.)]
    # The label y[o+LEAD] arrives at o+LEAD+AGE. The same transform precedes
    # every training fold, the refit and every calibration score.
    calibrate_runs(candidates,received.(training,LAST_TICK),received.(calibration,LAST_TICK);
                   horizon=LEAD+AGE,level=3//4,visits=VISITS,
                   training_units=getproperty.(training,:unit),
                   calibration_units=getproperty.(calibration,:unit))
end

function issue(band,log,tick)
    band.selection.horizon == LEAD+AGE && band.samples == LAST_TICK-AGE ||
        throw(ArgumentError("band does not match the fixed schedule"))
    d = received(log,tick)
    interval = run_interval(band,d;unit=log.unit)
    # Column r contains physical output r, received at tick r+AGE.
    (;decision=tick,target=interval.target,delivered_at=interval.target+AGE,interval)
end

function demo()
    band = build()
    # At tick 5 only four outputs have arrived. The target is y[7].
    live = (;id="fresh-1",unit="fresh",y=[1.,2.,-1.,3.],u=[9.,1.,0.,-1.,2.])
    prediction = issue(band,live,5)
    (;band,prediction)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    let result = FixedOutputLatency.demo()
        p = result.prediction
        println("Chosen equation ",result.band.selection.chosen)
        println("Decision ",p.decision,", physical target ",p.target,", receipt ",p.delivered_at)
        println("Status ",p.interval.status)
        if p.interval.status === :ok
            println("Pressure ",only(p.interval.values)," kPa, bounds ",
                    (only(p.interval.lower),only(p.interval.upper)))
        end
    end
end
