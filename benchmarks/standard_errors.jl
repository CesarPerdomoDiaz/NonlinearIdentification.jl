# Coverage of ols_uncertainty and hac_uncertainty on synthetic systems with
# known coefficients, for the table in docs/src/linear_inference.md. From the
# package root run
#
#     julia --project=. benchmarks/standard_errors.jl [seed]
#
# Each row forms estimate +/- quantile*stderr for a nominal 95% interval, once
# with Student's t at the returned dof and once with 1.96. It takes about a
# minute. The default seed gives the published table and the figures below it.
using LinearAlgebra, Printf, Random, NonlinearIdentification
const NI = NonlinearIdentification

function wilson(k,n;z=1.959964)
    p = k/n
    half = z*sqrt(p*(1-p)/n+z^2/4n^2)
    (p+z^2/2n-half,p+z^2/2n+half)./(1+z^2/n)
end

# study(rng) returns the error of the estimate, its standard error and dof.
function row(label,study,rng,repetitions)
    student = normal = 0
    errors = zeros(repetitions)
    for i in 1:repetitions
        e,se,dof = study(rng)
        errors[i] = e
        student += abs(e) <= NI._student_quantile(0.025,dof)*se
        normal += abs(e) <= 1.959964se
    end
    lo,hi = wilson(student,repetitions)
    @printf("| %-52s | %5.1f%% [%.1f, %.1f] | %5.1f%% | %+.3f |\n",label,100student/repetitions,
            100lo,100hi,100normal/repetitions,sum(errors)/repetitions)
end

# Twelve rows, four fixed columns, independent normal noise.
function fixed_design(rng)
    X = [ones(12) randn(rng,12,3)]
    u = ols_uncertainty(X,X*[1.,2.,-1.,0.5]+randn(rng,12))
    u.coefficients[2]-2,u.stderr[2],u.dof
end

# y[k] = a*y[k-1] + u[k-1] + e[k] with unit white input and noise. The first
# 200 samples are discarded so that each run starts in its steady state.
function run_arx(rng,a,n;id="run")
    m = n+200
    u,e = randn(rng,m),randn(rng,m)
    y = zeros(m)
    for k in 2:m
        y[k] = a*y[k-1]+u[k-1]+e[k]
    end
    Experiment(y[201:end],u[201:end],1.;id)
end

# White noise and a correct one-step equation. Only the lagged output breaks
# the fixed-design assumption.
function lagged_output(rng,a,n)
    A = designmatrix(NARX([constant(),Y(1),U(1)]),run_arx(rng,a,n+1))
    u = ols_uncertainty(A.X,A.y)
    u.coefficients[2]-a,u.stderr[2],u.dof
end

# With white input the ten-step equation y[k] on y[k-10] and u[k-10] has the
# exact coefficients a^10 and a^9. Neighbouring targets share nine shocks.
function direct_ten(rng,runs,n,lags;a=0.9)
    ds = [run_arx(rng,a,n;id="run-$i") for i in 1:runs]
    h = hac_uncertainty(NARX([constant(),Y(1),U(1)]),ds;lags,horizon=10)
    h.coefficients[2]-a^10,h.stderr[2],h.dof
end

# Six rigs, four visits each, one offset per rig with the size of the noise.
function visits(rng)
    [(offset=randn(rng); [begin
        u = randn(rng,100)
        Experiment([0.;u[1:end-1]].+offset.+randn(rng,100),u,1.;id="rig-$r-visit-$v")
    end for v in 1:4]) for r in 1:6]
end
const AFFINE = NARX([constant(),U(1)])
function shared_offset(rng)
    h = hac_uncertainty(AFFINE,reduce(vcat,visits(rng));lags=20)
    h.coefficients[1],h.stderr[1],h.dof
end
# One estimate per rig, then the spread between rigs.
function rig_estimates(rng)
    fits = [fit(AFFINE,ds,LeastSquares()).equations[1].coefficients[1] for ds in visits(rng)]
    r = paired_bootstrap(fits,zeros(6);draws=2)
    r.estimate,r.stderr,r.dof
end

# A constant in noise e[k] + c*e[k-1]. For c < 0 neighbours offset each other.
function moving_average(rng,lags;c=-0.5)
    ds = [(e=randn(rng,101); Experiment(e[2:end].+c.*e[1:end-1],zeros(100),1.;id="run-$i")) for i in 1:5]
    h = hac_uncertainty(NARX([constant()]),ds;lags)
    h.coefficients[1],h.stderr[1],h.dof
end
# One pole estimate per rig. The spread between rigs does not show their
# common bias.
function rig_poles(rng,rigs,n;a=0.9)
    poles = [fit(NARX([constant(),Y(1),U(1)]),run_arx(rng,a,n),LeastSquares()).equations[1].coefficients[2] for _ in 1:rigs]
    r = paired_bootstrap(poles,fill(a,rigs);draws=2)
    r.estimate,r.stderr,r.dof
end
function ratio(label,study,rng,repetitions)
    x = [study(rng) for _ in 1:repetitions]
    m = sum(first,x)/repetitions
    @printf("| %-52s | %.2f |\n",label,sum(v -> v[2],x)/repetitions/sqrt(sum(v -> abs2(v[1]-m),x)/(repetitions-1)))
end

function main(seed)
    println("seed $seed, nominal 95%")
    println("| Case | t with `dof` | 1.96 | mean error |")
    cases = (
        ("OLS, 12 rows, 4 fixed columns",fixed_design,20_000),
        ("OLS, lagged output, pole 0.95, 60 rows",r -> lagged_output(r,0.95,60),10_000),
        ("OLS, lagged output, pole 0.95, 1000 rows",r -> lagged_output(r,0.95,1000),2_000),
        ("HAC, ten steps ahead, 5 runs of 100, lags=0",r -> direct_ten(r,5,100,0),2_000),
        ("HAC, same, lags=9",r -> direct_ten(r,5,100,9),2_000),
        ("HAC, same, lags=30",r -> direct_ten(r,5,100,30),2_000),
        ("HAC, same, 5 runs of 1000, lags=30",r -> direct_ten(r,5,1000,30),2_000),
        ("HAC, 6 rigs of 4 visits, shared offset, lags=20",shared_offset,2_000),
        ("One estimate per rig, same data",rig_estimates,2_000))
    for (i,(label,study,repetitions)) in enumerate(cases)
        row(label,study,Xoshiro(seed+i),repetitions)
    end
    println("Pole 0.9 estimated once per rig, 30 samples each")
    for rigs in (6,20)
        row("One estimate per rig, $rigs rigs",r -> rig_poles(r,rigs,30),Xoshiro(seed+100+rigs),2_000)
    end
    println("Mean standard error over the true one, constant in noise e[k]-0.5e[k-1], 5 runs of 100")
    for lags in (0,4,9)
        ratio("HAC, lags=$lags",r -> moving_average(r,lags),Xoshiro(seed+200+lags),4_000)
    end
end

main(isempty(ARGS) ? 5520300 : parse(Int,only(ARGS)))
