# Do the standard errors of ELS cover the true coefficients, does `:undetermined_coefficients` come if the orders are too high, and
# `:start_follows_input` if an input that repeats itself meets many records?
# Simulated processes with white sensor noise, except those with a noise model of their own.
#
#   julia --project=. --threads=4 perf/els_errors.jl FIRST_SEED COUNT [PART PARTS]
#
# Every case has COUNT seeds of its own, one after the other from FIRST_SEED on. The cases with many records and needless terms use the first half of theirs. The first line of a case counts the fits
# that converged, those with standard errors and those with the first warning, the next one those with the second warning. Then, for each coefficient of a right model:
# how often 1.96 standard errors around the estimate cover the true value, and the median standard error over the spread
# of the estimates (half the distance of the 16 and 84 % quantiles). For models with terms too many: how often such
# an interval leaves zero for one or for all of the needless terms, and how far the estimates spread.
module ELSErrors
using LinearAlgebra, NonlinearIdentification, Printf, Random, Statistics
const NI = NonlinearIdentification

# The output of a process with these poles, in a loop with the gain `loop`, plus white sensor noise.
function sensor(rng,n,poles,sd;loop=0.0,level=0.0,id="run",T=Float64)
    a = ComplexF64[1]
    for p in poles; a = [a;0] .- p.*[0;a]; end
    a, order = -real.(a[2:end]), length(poles)
    u, x, v = zeros(n), zeros(n), sd.*randn(rng,n)
    for k in 1:n
        k > order && (x[k] = sum(a[i]*x[k-i] for i in 1:order)+u[k-1])
        u[k] = randn(rng)-loop*(x[k]+v[k])
    end
    Experiment(T.(x.+v.+level),T.(u),1.0;id)
end
function product(rng,n)
    u, x = 2 .* rand(rng,n) .- 1, zeros(n)
    for k in 2:n; x[k] = (0.7+0.25u[k-1])*x[k-1]+0.3u[k-1]+0.1; end
    Experiment(x.+0.1randn(rng,n),u,1.0)
end
# One pole and a noise model of its own with six lags.
function six_lags(rng,n)
    u, e, y, h = randn(rng,n), randn(rng,n), zeros(n), 0.6:-0.1:0.1
    for k in 7:n; y[k] = 0.7y[k-1]+u[k-1]+e[k]+sum(h[i]*e[k-i] for i in 1:6); end
    Experiment(y,u,1.0)
end
function own_noise(rng,n)
    u, e, y = randn(rng,n), randn(rng,n), zeros(n)
    for k in 2:n; y[k] = 0.6y[k-1]+0.5u[k-1]+e[k]+0.5e[k-1]; end
    Experiment(y,u,1.0)
end
# An input that stays at each random level in [-1,1] for `hold` samples on average, and measured noise of `sd` deviations.
equation(poles) = (a = ComplexF64[1]; for p in poles; a = [a;0] .- p.*[0;a]; end; -real.(a[2:end]))
held(rng,n,hold) = (level = 2rand(rng)-1; [(rand(rng) < 1/hold && (level = 2rand(rng)-1); level) for _ in 1:n])
measured(rng,x,sd) = x.+sd*std(x).*randn(rng,length(x))
# A white input if `hold` is zero.
function levels(rng,n,poles,sd,hold)
    a, order, u, x = equation(poles), length(poles), hold == 0 ? randn(rng,n) : held(rng,n,hold), zeros(n)
    for k in order+1:n; x[k] = sum(a[i]*x[k-i] for i in 1:order)+u[k-1]; end
    Experiment(measured(rng,x,sd),u,1.0)
end
# The square of the output, an output that varies about 0.9.
function square(rng,n,hold)
    u, x = held(rng,n,hold), fill(0.9,n)
    for k in 2:n; x[k] = 0.3+1.2x[k-1]-0.4x[k-1]^2+0.2u[k-1]; end
    Experiment(measured(rng,x,0.3),u,1.0)
end
# A flow from 4 to 6 moves the pole from 0.7 to 0.9.
function flow(rng,n,hold)
    u, x = 5 .+ held(rng,n,hold), fill(2.0,n)
    for k in 2:n; x[k] = (0.3+0.1u[k-1])*x[k-1]+0.08u[k-1]; end
    Experiment(measured(rng,x,0.3),u,1.0)
end
# Two stages in series with the pole 0.6 + 0.3u.
function stages(rng,n)
    u, x = held(rng,n,1), zeros(n)
    for k in 3:n; p, q = 0.6+0.3u[k-1], 0.6+0.3u[k-2]; x[k] = (p+q)*x[k-1]-q^2*x[k-2]+0.2u[k-2]; end
    Experiment(measured(rng,x,0.3),u,1.0)
end
static(rng,n) = (u = 5 .+ held(rng,n,1); Experiment([5;u[1:end-1]].+0.3randn(rng,n),u,1.0))
gain(rng,n,g) = (u = randn(rng,n); Experiment([0;g.*u[1:end-1]].+0.3randn(rng,n),u,1.0))
three(rng) = [sensor(rng,n,(0.8,),0.5;id="run $n") for n in (150,400,900)]
arx(a,b=1,c=a;first=NI.Term[]) = NARX([first;[Y(i) for i in 1:a];[U(i) for i in 1:b];[E(i) for i in 1:c]])
const SQUARE = NARX([constant(),Y(1),Y(1)^2,U(1),E(1),Y(1)*E(1),E(1)^2])
const FLOW = NARX([constant(),Y(1),U(1),U(1)*Y(1),E(1),U(1)*E(1)])
const STAGES = NARX([Y(1),U(1)*Y(1),U(2)*Y(1),Y(2),U(2)*Y(2),U(2)^2*Y(2),U(2),E(1),U(1)*E(1),U(2)*E(1),E(2),U(2)*E(2),U(2)^2*E(2)])
# The flow with one lag more of everything, and a pole that follows the input where there is none.
const FLOW2 = NARX([constant(),Y(1),Y(2),U(1),U(2),U(1)*Y(1),U(2)*Y(1),U(1)*Y(2),U(2)*Y(2),U(1)*U(2),U(1)*U(2)*Y(2),
                    E(1),E(2),U(1)*E(1),U(2)*E(1),U(1)*E(2),U(2)*E(2),U(1)*U(2)*E(2)])
const STATIC = NARX([constant(),Y(1),U(1),U(2),U(1)*U(2),U(1)*Y(1),E(1),U(1)*E(1)])
# Records whose starts matter: step tests, cooling, a cold start, many short runs and runs with lost readings.
function start(rng,u,a,b,sd;first=0.0,level=0.0,id="run")
    x = fill(first,length(u))
    for k in 2:length(u); x[k] = a*x[k-1]+b*u[k-1]; end
    Experiment(x.+level.+sd.*randn(rng,length(u)),u,1.0;id)
end
stays(rng,n,hold) = repeat(randn(rng,cld(n,hold));inner=hold)[1:n]
steps(rng,runs) = [start(rng,ones(200),0.9,0.1,0.05;id="run $i") for i in 1:runs]
cooling(rng) = (d = start(rng,zeros(200),0.95,0.0,0.05;first=1.0); Experiment(d.y,1.0))
many(rng,runs,n,a,b,sd,hold;first=0.0) = [start(rng,stays(rng,n,hold),a,b,sd;first,id="run $i") for i in 1:runs]
function lost(rng,d,share)
    y = copy(d.y); y[rand(rng,length(d)) .< share] .= NaN
    split_gaps(y,d.u,1.0;min_samples=8).records
end
# A loop whose input answers the noisy output, and noise that acts on the process itself.
function loop(rng,n,a,b,gain,reference,sd)
    x,y,u = 0.0,zeros(n),zeros(n)
    for k in 1:n; y[k] = x+sd*randn(rng); u[k] = reference*randn(rng)-gain*y[k]; x = a*x+b*u[k]; end
    Experiment(y,u,1.0)
end
function in_process(rng,n)
    u,y = randn(rng,n),zeros(n)
    for k in 2:n; y[k] = 0.8y[k-1]+u[k-1]+randn(rng); end
    Experiment(y,u,1.0)
end
function late_noise(rng,runs,n)
    map(1:runs) do i
        u,v,y = randn(rng,n+40),randn(rng,n+40),zeros(n+40)
        for k in 3:n+40; y[k] = 1.2y[k-1]-0.4y[k-2]+u[k-1]+v[k]-0.6v[k-2]; end
        Experiment(y[41:end],u[41:end],1.0;id="run $i")
    end
end
# Step tests of second order with the static gain one, at rest before the first sample.
second(rng,runs,n,sd) = map(1:runs) do i
    x = zeros(n)
    for k in 2:n; x[k] = 1.5x[k-1]-(k > 2 ? 0.54x[k-2] : 0.0)+0.04; end
    Experiment(x.+sd.*randn(rng,n),ones(n),1.0;id="run $i")
end
ramp(rng) = start(rng,min.(1,(1:200)./50),0.9,0.1,0.05)
const TURN = sqrt(0.7)*cis(acos(0.75/sqrt(0.7)))

# Name, terms, records and the true coefficients.
const RIGHT = [
    ("pole 0.8, noise 0.5, 200 samples",arx(1),rng -> sensor(rng,200,(0.8,),0.5),[0.8,1,-0.8]),
    ("the same, 2,000 samples",arx(1),rng -> sensor(rng,2000,(0.8,),0.5),[0.8,1,-0.8]),
    ("the same, 500 samples in Float32",arx(1),rng -> sensor(rng,500,(0.8,),0.5;T=Float32),[0.8,1,-0.8]),
    ("pole 0.9, noise 2, 2,000 samples",arx(1),rng -> sensor(rng,2000,(0.9,),2.0),[0.9,1,-0.9]),
    ("pole 0.8 in a loop, level 20, 1,000 samples",arx(1;first=[constant()]),rng -> sensor(rng,1000,(0.8,),0.5;loop=0.3,level=20.0),[4.0,0.8,1,-0.8]),
    ("three runs, equal weights for runs",arx(1),three,[0.8,1,-0.8]),
    ("pole 0.7 + 0.25u, noise 0.1, 1,000 samples",NARX([constant(),Y(1),U(1),U(1)*Y(1),E(1),U(1)*E(1)]),rng -> product(rng,1000),[0.1,0.7,0.3,0.25,-0.7,-0.25]),
    ("noise model of its own, 1,000 samples",arx(1),rng -> own_noise(rng,1000),[0.6,0.5,0.5]),
    ("pole 0.95, input held for 20, noise 0.3 deviations, 2,000 samples",arx(1),rng -> levels(rng,2000,(0.95,),0.3,20),[0.95,1,-0.95]),
    ("square of the output, 2,000 samples",SQUARE,rng -> square(rng,2000,1),[0.3,1.2,-0.4,0.2,-1.2,0.8,-0.4]),
    ("the same, input held for 20",SQUARE,rng -> square(rng,2000,20),[0.3,1.2,-0.4,0.2,-1.2,0.8,-0.4]),
    ("pole follows a flow from 4 to 6, 2,000 samples",FLOW,rng -> flow(rng,2000,1),[0,0.3,0.08,0.1,-0.3,-0.1]),
    ("the same, input held for 20",FLOW,rng -> flow(rng,2000,20),[0,0.3,0.08,0.1,-0.3,-0.1])]
# The same with starts that matter.
const STARTS = [
    ("step test, pole 0.9, 200 samples",arx(1),rng -> steps(rng,1),[0.9,0.1,-0.9]),
    ("ten step tests",arx(1),rng -> steps(rng,10),[0.9,0.1,-0.9]),
    ("cooling, pole 0.95, 200 samples, no input",NARX([Y(1),E(1)]),cooling,[0.95,-0.95]),
    ("cold start, pole 0.95, level 2, 400 samples",arx(1;first=[constant()]),rng -> start(rng,stays(rng,400,40),0.95,0.05,0.05;first=-3.0,level=2.0),[0.1,0.95,0.05,-0.95]),
    ("20 runs of 100 from 10, pole 0.95",arx(1),rng -> many(rng,20,100,0.95,1.0,1.0,1;first=10.0),[0.95,1,-0.95]),
    ("many: 100 runs of 40, pole 0.95",arx(1),rng -> many(rng,100,40,0.95,1.0,1.0,1),[0.95,1,-0.95]),
    ("many: 100 runs of 60, pole 0.9, input held for 10",arx(1),rng -> many(rng,100,60,0.9,0.1,0.3,10),[0.9,0.1,-0.9]),
    ("many: 6,000 samples, 2 % lost, pole 0.9, input held for 10",arx(1),rng -> lost(rng,start(rng,stays(rng,6000,10),0.9,0.1,0.3),0.02),[0.9,0.1,-0.9]),
    ("many: 6,000 samples, 1 % lost, pole 0.95, input held for 20",arx(1),rng -> lost(rng,start(rng,stays(rng,6000,20),0.95,0.05,0.3),0.01),[0.95,0.05,-0.95]),
    ("many: 6,000 samples, 2 % lost, pole 0.8",arx(1),rng -> lost(rng,sensor(rng,6000,(0.8,),0.5),0.02),[0.8,1,-0.8]),
    ("many: loop, weak reference, 2 % lost",arx(1),rng -> lost(rng,loop(rng,6000,0.9,1.0,0.4,0.1,0.5),0.02),[0.9,1,-0.9]),
    ("many: faster loop, pole 0.95, 2 % lost",arx(1),rng -> lost(rng,loop(rng,6000,0.95,1.0,0.8,0.3,0.5),0.02),[0.95,1,-0.95]),
    ("many: loop, 100 runs of 40",arx(1),rng -> (d = loop(rng,4000,0.95,1.0,0.5,1.0,1.0); [Experiment(d,40i-39:40i;id="run $i") for i in 1:100]),[0.95,1,-0.95]),
    ("many: noise in the process, 2 % lost",arx(1),rng -> lost(rng,in_process(rng,6000),0.02),[0.8,1,0]),
    ("many: a noise term at lag two only, 200 runs of 20",NARX([Y(1),Y(2),U(1),E(2)]),rng -> late_noise(rng,200,20),[1.2,-0.4,1,-0.6]),
    ("five step tests",arx(1),rng -> steps(rng,5),[0.9,0.1,-0.9]),
    ("ramp over 50 of 200 samples",arx(1),ramp,[0.9,0.1,-0.9])]
# Models of second to fourth order whose lags the record needs. The coefficients of the noise can look loose here too.
const NEAR, FAR = (0.7+0.5im,0.7-0.5im,0.3+0.6im,0.3-0.6im), (0.9,0.5+0.5im,0.5-0.5im)
right(name,poles,n,sd,hold) = (name,arx(length(poles)),rng -> levels(rng,n,poles,sd,hold),[equation(poles);1;-equation(poles)])
const ORDERS = [
    right("poles 0.9 and 0.6, noise 0.1 deviations, 500 samples",(0.9,0.6),500,0.1,0),
    right("1.5, -0.7, input held for 20, noise 0.3 deviations, 1,000 samples",(TURN,conj(TURN)),1000,0.3,20),
    right("poles 0.8, 0.5 and 0.2, noise 0.1 deviations, 500 samples",(0.8,0.5,0.2),500,0.1,0),
    right("poles 0.9 and 0.5 +- 0.5i, noise 0.3 deviations, 2,000 samples",FAR,2000,0.3,0),
    right("two resonances, noise 0.1 deviations, 500 samples",NEAR,500,0.1,0),
    right("two resonances, noise 0.3 deviations, 2,000 samples",NEAR,2000,0.3,0),
    ("one pole and six noise lags, 300 samples",NARX([Y(1);U(1);[E(i) for i in 1:6]]),rng -> six_lags(rng,300),[0.7;1;0.6:-0.1:0.1]),
    ("poles 0.8 and 0.1, noise 0.3 deviations, 1,000 samples",arx(2),rng -> levels(rng,1000,(0.8,0.1),0.3,0),[0.9,-0.08,1,-0.9,0.08]),
    ("many: 6,000 samples, 2 % lost, poles 0.9 and 0.6",arx(2),rng -> lost(rng,levels(rng,6000,(0.9,0.6),0.3,0),0.02),[1.5,-0.54,1,-1.5,0.54]),
    ("20 step tests of 100, order 2, noise 2 %",arx(2),rng -> second(rng,20,100,0.02),[1.5,-0.54,0.04,-1.5,0.54]),
    ("one step test of 300, order 2, noise 0.5 %",arx(2),rng -> second(rng,1,300,0.005),[1.5,-0.54,0.04,-1.5,0.54]),
    ("many: 3,000 samples, 2 % lost, two resonances",arx(4),rng -> lost(rng,levels(rng,3000,NEAR,0.1,0),0.02),[equation(NEAR);1;-equation(NEAR)])]
# Slow zeros of the noise model, or poles close together, or a short record.
const HARD = [
    ("1.5, -0.7, noise 0.5, 1,000 samples",arx(2),rng -> sensor(rng,1000,(TURN,conj(TURN)),0.5),[1.5,-0.7,1,-1.5,0.7]),
    ("poles 0.9 and 0.6, noise 0.5, 2,000 samples",arx(2),rng -> sensor(rng,2000,(0.9,0.6),0.5),[1.5,-0.54,1,-1.5,0.54]),
    ("poles 0.98 and 0.7, noise 1, 2,000 samples",arx(2),rng -> sensor(rng,2000,(0.98,0.7),1.0),[1.68,-0.686,1,-1.68,0.686]),
    ("poles 0.8, 0.7 and 0.6, noise 1, 2,000 samples",arx(3),rng -> sensor(rng,2000,(0.8,0.7,0.6),1.0),[2.1,-1.46,0.336,1,-2.1,1.46,-0.336]),
    ("poles 0.95 and 0.8, input held for 20, noise 0.1 deviations, 2,000 samples",arx(2),rng -> levels(rng,2000,(0.95,0.8),0.1,20),[1.75,-0.76,1,-1.75,0.76]),
    ("poles 0.9 and 0.6, input held for 20, noise 0.3 deviations, 2,000 samples",arx(2),rng -> levels(rng,2000,(0.9,0.6),0.3,20),[1.5,-0.54,1,-1.5,0.54]),
    ("two stages with the pole 0.6 + 0.3u, 2,000 samples",STAGES,rng -> stages(rng,2000),[1.2,0.3,0.3,-0.36,-0.36,-0.09,0.2,-1.2,-0.3,-0.3,0.36,0.36,0.09]),
    ("pole 0.8, noise 0.5, 80 samples",arx(1),rng -> sensor(rng,80,(0.8,),0.5),[0.8,1,-0.8])]
# Name, terms, records and the positions of the needless terms.
const HIGH = [
    ("pole 0.8, orders 2, 500 samples",arx(2,2),rng -> sensor(rng,500,(0.8,),0.5),[2,4,6]),
    ("the same, 2,000 samples",arx(2,2),rng -> sensor(rng,2000,(0.8,),0.5),[2,4,6]),
    ("the same, 10,000 samples",arx(2,2),rng -> sensor(rng,10_000,(0.8,),0.5),[2,4,6]),
    ("pole 0.8, orders 3, 2,000 samples",arx(3,3),rng -> sensor(rng,2000,(0.8,),0.5),[2,3,5,6,8,9]),
    ("poles 0.9 and 0.6, orders 3, 2,000 samples",arx(3,3),rng -> sensor(rng,2000,(0.9,0.6),0.5),[3,6,9]),
    ("pole 0.8 in a loop, orders 2, 1,000 samples",arx(2,2;first=[constant()]),rng -> sensor(rng,1000,(0.8,),0.5;loop=0.3,level=20.0),[3,5,7]),
    ("noise model of its own, orders 2, 1,000 samples",arx(2,2),rng -> own_noise(rng,1000),[2,4,6]),
    ("pole 0.8, input held for 20, orders 2, 1,000 samples",arx(2,2),rng -> levels(rng,1000,(0.8,),0.3,20),[2,4,6]),
    ("pole follows a flow from 4 to 6, one lag more of everything, 2,000 samples",FLOW2,rng -> flow(rng,2000,1),[3,5]),
    ("1.5, -0.7, orders 3, noise 0.1 deviations, 500 samples",arx(3,2),rng -> levels(rng,500,(TURN,conj(TURN)),0.1,0),[3,5,8]),
    ("poles 0.8, 0.5 and 0.2, orders 4, noise 0.3 deviations, 2,000 samples",arx(4,2),rng -> levels(rng,2000,(0.8,0.5,0.2),0.3,0),[4,6,10]),
    ("no input and no pole, 1,000 samples",NARX([Y(1),E(1)]),rng -> Experiment(randn(rng,1000),1.0),[1,2]),
    ("static gain, flow from 4 to 6, a pole that follows it, 1,000 samples",STATIC,rng -> static(rng,1000),[2,6]),
    ("an input without effect, 1,000 samples",arx(1),rng -> gain(rng,1000,0.0),[1,2,3]),
    ("no pole and a gain of 0.02, noise 0.3, 2,000 samples",arx(1),rng -> gain(rng,2000,0.02),[1,3])]
const HIGH_STARTS = [
    ("ten step tests, orders 2 without a second input lag",arx(2),rng -> steps(rng,10),[2,5]),
    ("cooling, orders 2, no input",NARX([Y(1),Y(2),E(1),E(2)]),cooling,[2,4]),
    ("20 runs of 60, pole 0.8, orders 2",arx(2,2),rng -> many(rng,20,60,0.8,1.0,0.5,1),[2,4,6]),
    ("many: 6,000 samples, 0.5 % lost, pole 0.9, orders 2",arx(2,2),rng -> lost(rng,start(rng,stays(rng,6000,10),0.9,0.1,0.3),0.005),[2,4,6]),
    ("many: 6,000 samples, 2 % lost, pole 0.9, orders 2",arx(2,2),rng -> lost(rng,start(rng,stays(rng,6000,10),0.9,0.1,0.3),0.02),[2,4,6]),
    ("many: 6,000 samples, 2 % lost, pole 0.8, orders 2",arx(2,2),rng -> lost(rng,sensor(rng,6000,(0.8,),0.5),0.02),[2,4,6]),
    ("many: noise in the process, 2 % lost, orders 2",arx(2,2),rng -> lost(rng,in_process(rng,6000),0.02),[2,4,6]),
    ("three runs of 300 and one of zeros, pole 0.8, orders 2",arx(2,2),rng -> [many(rng,3,300,0.8,1.0,0.5,1);[Experiment(zeros(100),zeros(100),1.0;id="still")]],[2,4,6]),
    ("many: loop, weak reference, 2 % lost, orders 2",arx(2,2),rng -> lost(rng,loop(rng,6000,0.9,1.0,0.4,0.3,0.5),0.02),[2,4,6])]
# A level of the output beside which it hardly varies, and lag lists with holes, whose first regressors do not show all that was measured before.
on_level(name,level,b,sd,runs,n) = (name,arx(1;first=[constant()]),rng -> [start(rng,randn(rng,n),0.9,b,sd;level,id="run $i") for i in 1:runs],[0.1level,0.9,b,-0.9])
function seasonal(rng,n)
    u, v, x = randn(rng,n), 0.5randn(rng,n), zeros(n)
    for k in 5:n; x[k] = 0.8x[k-4]+u[k-1]; end
    Experiment(x.+v,u,1.0)
end
# A loop whose input acts after four samples.
function late(rng,n)
    x, y, u = zeros(n), zeros(n), zeros(n)
    for k in 1:n; k > 4 && (x[k] = 0.8x[k-1]+0.3u[k-4]); y[k] = x[k]+0.3randn(rng); u[k] = randn(rng)-0.3y[k]; end
    Experiment(y,u,1.0)
end
function squared(rng)
    v, x = repeat(2 .*rand(rng,200).-1;inner=5), zeros(1000)
    for k in 2:1000; x[k] = 0.8x[k-1]+0.3v[k-1]+0.1v[k-1]^2; end
    Experiment(x.+0.05randn(rng,1000),v.+20,1.0)
end
batches(rng) = map(1:40) do i
    r, x, y, u = 0.5+randn(rng), 0.0, zeros(40), zeros(40)
    for k in 1:40; y[k] = x+0.1randn(rng); u[k] = 3(r-y[k]); x = 0.9x+0.1u[k]; end
    Experiment(y,u,1.0;id="batch $i")
end
function pi_loop(rng,n)
    x, sum_, y, u = 0.0, 0.0, zeros(n), zeros(n)
    for k in -300:n
        v = x+0.1randn(rng); e = 0.1randn(rng)-v; sum_ += 0.2e; w = e+sum_
        k >= 1 && (y[k] = v; u[k] = w)
        x = 0.9x+0.1w
    end
    Experiment(y,u,1.0)
end
const LEVELS = [
    on_level("a temperature of 293.15 K that varies by 0.5 K, 1,000 samples",293.15,0.2,0.05,1,1000),
    on_level("a pressure of 101,325 Pa that varies by 50 Pa, 1,000 samples",101325.0,20.0,5.0,1,1000),
    on_level("many: that temperature in 10 runs of 100",293.15,0.2,0.05,10,100),
    ("many: the lag 4 alone, 6,000 samples, 2 % lost",NARX([Y(4),U(1),E(4)]),rng -> lost(rng,seasonal(rng,6000),0.02),[0.8,1,-0.8]),
    ("many: loop with a dead time of 4, 6,000 samples, 2 % lost",NARX([Y(1),U(4),E(1)]),rng -> lost(rng,late(rng,6000),0.02),[0.8,0.3,-0.8]),
    ("the square of an input that moves by 1 about 20, 1,000 samples",NARX([constant(),Y(1),U(1),U(1)^2,E(1)]),squared,[34,0.8,-3.7,0.1,-0.8]),
    ("many: 40 batches of 40 from rest in a loop, each with a set point of its own",arx(1),batches,[0.9,0.1,-0.9])]
# A controller that remembers. The start of a record then depends on more than its first readings, and the errors come out too small.
memory(share) = ("many: PI controller, 6,000 samples, $(round(Int,100share)) % lost",arx(1),rng -> lost(rng,pi_loop(rng,6000),share),[0.9,0.1,-0.9])
const MEMORY = [memory(0.02),memory(0.05)]
# Inputs that repeat themselves, and many records. The phase is random.
wave(rng,n,period) = (s = rand(rng,0:period-1); [mod(k+s,period) < period÷2 ? 1.0 : -1.0 for k in 1:n])
sine(rng,n,period) = sqrt(2).*sin.(2pi/period.*(1:n).+2pi*rand(rng))
sines(rng,n) = (f = 2pi.*(0.02.+0.13.*rand(rng,6)); p = 2pi.*rand(rng,6); [sum(sin.(f.*k.+p))/sqrt(3) for k in 1:n])
slow(rng,u,sd) = start(rng,u,0.95,0.05,sd)
function tracked(rng,n)
    r, x, y, u = wave(rng,n,20), 0.0, zeros(n), zeros(n)
    for k in 1:n; y[k] = x+0.3randn(rng); u[k] = r[k]-0.5y[k]; x = 0.95x+0.05u[k]; end
    Experiment(y,u,1.0)
end
repeats(name,make) = (name,arx(1),make,[0.95,0.05,-0.95])
const REPEATING = [
    repeats("many: square wave of period 20, 2 % lost",rng -> lost(rng,slow(rng,wave(rng,6000,20),0.3),0.02)),
    repeats("many: square wave of period 20, 0.5 % lost",rng -> lost(rng,slow(rng,wave(rng,6000,20),0.3),0.005)),
    repeats("many: square wave of period 20, a third of the noise, 2 % lost",rng -> lost(rng,slow(rng,wave(rng,6000,20),0.1),0.02)),
    repeats("many: square wave of period 40, 2 % lost",rng -> lost(rng,slow(rng,wave(rng,6000,40),0.3),0.02)),
    repeats("many: sine of period 30, 2 % lost",rng -> lost(rng,slow(rng,sine(rng,6000,30),0.3),0.02)),
    repeats("many: six sines, 2 % lost",rng -> lost(rng,slow(rng,sines(rng,6000),0.3),0.02)),
    repeats("many: square wave of period 20, 30 runs of 100",rng -> map(i -> (d = slow(rng,wave(rng,200,20),0.3); Experiment(d.y[101:200],d.u[101:200],1.0;id="run $i")),1:30)),
    repeats("many: loop with a square wave as the set point, 2 % lost",rng -> lost(rng,tracked(rng,6000),0.02))]
# Short runs, cut where they happen to be. The check for such inputs has little to look at. And the same with inputs that do not repeat themselves.
function cut_runs(rng,runs,n,pole,sd,input)
    map(1:runs) do i
        d = start(rng,input(rng,n+100),pole,1-pole,sd); Experiment(d.y[101:n+100],d.u[101:n+100],1.0;id="run $i")
    end
end
short(name,runs,n,pole,sd,input) = ("$runs runs of $n, $name, pole $pole, noise $sd",arx(1),rng -> cut_runs(rng,runs,n,pole,sd,input),[pole,1-pole,-pole])
square(period) = (rng,n) -> wave(rng,n,period)
const SHORT_REPEATING = [
    short("square wave of period 20",70,15,0.95,0.2,square(20)), short("sine of period 12",60,14,0.9,0.1,(rng,n) -> sine(rng,n,12)),
    short("square wave of period 20",40,15,0.9,0.3,square(20)), short("square wave of period 20",20,20,0.95,0.3,square(20)),
    short("square wave of period 20",10,30,0.95,0.3,square(20)), short("square wave of period 20",30,40,0.95,0.3,square(20)),
    short("square wave of period 10",100,20,0.9,0.2,square(10)), short("sine of period 30",50,25,0.95,0.2,(rng,n) -> sine(rng,n,30)),
    short("square wave of period 40",25,30,0.95,0.2,square(40)), short("sine of period 20",15,40,0.95,0.2,(rng,n) -> sine(rng,n,20))]
const SHORT_RANDOM = [
    short("white input",40,40,0.9,0.3,randn), short("white input",60,16,0.9,0.3,randn),
    short("input held for 5",30,30,0.9,0.3,(rng,n) -> repeat(randn(rng,cld(n,5));inner=5)[1:n]), short("white input",20,20,0.95,0.3,randn)]
const SHORT = [("pole 0.8, orders 2, 100 samples",arx(2,2),rng -> sensor(rng,100,(0.8,),0.5),[2,4,6])]

weighting(name) = startswith(name,"three runs") ? :records : :rows
function fits((name,spec,make),first_seed,count_)
    startswith(name,"many: ") && occursin("orders",name) && (count_ = cld(count_,2))
    out = Vector{Any}(undef,count_)
    Threads.@threads for i in 1:count_
        r = fit(spec,make(Xoshiro(first_seed+i-1)),ELS();weighting=weighting(name))
        out[i] = (; r.converged,b=Float64.(only(r.model.equations).coefficients),r.stderr,warned=:undetermined_coefficients in r.warnings,zeros=:start_not_estimated in r.warnings,follows=:start_follows_input in r.warnings,unchecked=:start_unchecked in r.warnings)
    end
    # A fit that keeps the solution with zeros before each record says so and has no standard errors.
    z = filter(x -> x.converged && !x.zeros,out)
    known = filter(x -> all(isfinite,x.stderr),z)
    println("\n$name\n  converged $(length(z)) of $count_, with standard errors $(length(known)), warned $(count(x -> x.warned,z))")
    println("  start not estimated in $(count(x -> x.converged && x.zeros,out)) more, input tells of the start in $(count(x -> x.follows,z)), not checked in $(count(x -> x.unchecked,z))")
    known
end
names_of(spec) = string.(only(spec.terms))
spread(v) = (quantile(v,0.84)-quantile(v,0.16))/2

# Part i of n does every n-th case. The seeds do not depend on it, so parts can run at the same time.
function main(first_seed,count_,part=1,parts=1)
    BLAS.set_num_threads(1)
    groups = (("Right orders",RIGHT),("Right orders, starts that matter",STARTS),("Right orders, several lags",ORDERS),("Right orders, hard cases",HARD),("Right orders, levels, holes and batches",LEVELS),("Right orders, a controller that remembers",MEMORY),("Right orders, inputs that repeat themselves",REPEATING),("Terms too many",HIGH),("Terms too many, starts that matter",HIGH_STARTS),("Terms too many, short record",SHORT),("Right orders, short runs, inputs that repeat themselves",SHORT_REPEATING),("Right orders, short runs, random inputs",SHORT_RANDOM))
    println("standard errors of ELS, $count_ records for each case, seeds $first_seed to $(first_seed+count_*sum(length(last(g)) for g in groups)-1)")
    seed, number = first_seed, 0
    for (title,cases) in groups
        println("\n== $title")
        for case in cases
            number += 1
            seed += count_
            mod1(number,parts) == part || continue
            z = fits(case[1:3],seed-count_,count_)
            if startswith(title,"Right")
                for (j,t) in enumerate(names_of(case[2]))
                    s, b = [x.stderr[j] for x in z], [x.b[j] for x in z]
                    @printf("  %-18s true %7.3f  covered %6d  median error %.4f  over the spread %.2f\n",t,case[4][j],count(abs.(b.-case[4][j]) .<= 1.96s),median(s),median(s)/spread(b))
                end
            else
                leaves(x,j) = abs(x.b[j]) > 1.96x.stderr[j]
                silent = filter(x -> !x.warned,z)
                println("  not warned, and the interval of a needless term leaves zero in $(count(x -> any(j -> leaves(x,j),case[4]),silent)) of $(length(silent))")
                println("  an interval leaves zero for one needless term in $(count(x -> any(j -> leaves(x,j),case[4]),z)), for all in $(count(x -> all(j -> leaves(x,j),case[4]),z))")
                for (j,t) in enumerate(names_of(case[2]))
                    s, b = quantile([x.stderr[j] for x in z],(0.05,0.5,0.95)), quantile([x.b[j] for x in z],(0.05,0.95))
                    @printf("  %-18s estimate 5 to 95 %% %7.3f to %7.3f, error 5, 50, 95 %% %.3f %.3f %.3f\n",t,b...,s...)
                end
            end
        end
    end
end
end
length(ARGS) in (2,4) || error("give the first seed and the number of records for each case, and part i of n if you like")
ELSErrors.main(parse.(Int,ARGS)...)
