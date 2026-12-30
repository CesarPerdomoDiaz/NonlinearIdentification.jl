# How optimistic is the loss of the winning candidate? Synthetic white noise,
# so no candidate is better than any other. From the package root run
#
#     julia --project=. benchmarks/selection_optimism.jl [seed]
#
# Four runs of 24 samples are used for selection and refitting, 20 fresh runs
# for an honest loss. All losses are mean RMSEs in units of the noise standard
# deviation. One candidate is the control, since nothing is selected there. The
# last two rows repeat the selection with ten times the data. It takes about a
# minute.
using Printf, Random, NonlinearIdentification

const WARMUP = 4
const POOL = [[U(i) for i in 1:4];[Y(i) for i in 1:4];[U(i)^2 for i in 1:4]]
const PAIRS = [NARX([constant(),POOL[i],POOL[j]];warmup=WARMUP) for i in 1:12 for j in i+1:12][1:60]

noise(rng,id;n=24) = Experiment(randn(rng,n),randn(rng,n),1.;id)
score(m,records) = (rows = scorecard(m,records;simulation=false); sum(r.rmse for r in rows)/length(rows))

function by_tune(train,candidates)
    cv = tune([(c,LeastSquares()) for c in candidates],train;objective=:prediction)
    spec,solver = cv.chosen
    cv.history[cv.best].loss,fit(spec,train,solver)
end
function by_compare(train,candidates)
    names = Tuple(Symbol(:c,i) for i in eachindex(candidates))
    r = compare_direct(NamedTuple{names}(Tuple(candidates)),train;horizon=1)
    minimum(x -> x.loss,r.summary),r.model
end
# No selection at all, but the training runs are scored again.
by_training(train,candidates) = (m = fit(only(candidates),train,LeastSquares()); (score(m,train),m))

function study(label,method,candidates,seed;repetitions=400,n=24)
    rng = Xoshiro(seed)
    reported,fresh = zeros(repetitions),zeros(repetitions)
    for i in 1:repetitions
        train = [noise(rng,"train-$j";n) for j in 1:4]
        reported[i],model = method(train,candidates)
        # Same length as in training, because a mean RMSE is lower on short runs.
        fresh[i] = score(model,[noise(rng,"fresh-$j";n) for j in 1:20])
    end
    r = paired_bootstrap(reported,fresh;draws=2)
    average = sum(fresh)/repetitions
    @printf("%-36s %8.3f %8.3f  %+6.1f%% [%+.1f, %+.1f]  %5.1f%%\n",label,sum(reported)/repetitions,average,
            100r.estimate/average,100r.lower/average,100r.upper/average,
            100count(reported .< fresh)/repetitions)
end

function main(seed)
    println("seed $seed, 400 repetitions")
    println("source of the loss                   reported    fresh  difference [95%]        reported lower")
    everything = [NARX([constant();POOL];warmup=WARMUP)]
    study("tune, 1 candidate",by_tune,PAIRS[1:1],seed+1)
    study("tune, best of 60",by_tune,PAIRS,seed+2)
    study("compare_direct, 1 candidate",by_compare,PAIRS[1:1],seed+3)
    study("compare_direct, best of 60",by_compare,PAIRS,seed+4)
    study("scorecard on training runs, 13 terms",by_training,everything,seed+5)
    study("tune, best of 60, 240 samples",by_tune,PAIRS,seed+6;n=240)
    study("compare_direct, best of 60, 240",by_compare,PAIRS,seed+7;n=240)
end

main(isempty(ARGS) ? 5520500 : parse(Int,only(ARGS)))
