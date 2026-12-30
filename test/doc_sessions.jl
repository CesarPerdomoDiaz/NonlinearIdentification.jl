# Register each reviewed body once per page. Share a session only when the
# next block continues that example. The exact final expression is snippet_value.
const RULES = Dict{Tuple{String,String},NamedTuple}()
function page(path, pairs...)
    for (id,r) in pairs
        haskey(RULES,(path,id)) && error("duplicate rule for $path $id")
        RULES[(path,id)] = r
    end
end

const HELPERS = Dict(
    "closed_loop_workflow.jl"=>"88673624130a047f", "feedback_assignment.jl"=>"7a731f5942473291",
    "delayed_feedback.jl"=>"f2938b8777c53d53", "feedback_bands.jl"=>"f681743d0878ea64",
    "five_minutes.jl"=>"ebd6a2c85e34cd75",
    "joint_visit_bands.jl"=>"5d999d46e1e181f0", "pilot_roster.jl"=>"102581909772ffaf",
    "run_bands.jl"=>"0ce9878f0ce534bb", "unit_bands.jl"=>"f784f543076f5604",
    "visit_roster.jl"=>"66e18f7109e470fd")
const install = skip("package installation")

# A module with the exports that StatsBase.jl shares with this package. The
# documented imports have to work next to it, each in a session of its own.
const statslike = Expr(:toplevel, :(module StatsLike
    export fit, predict, fitted
    fit(x) = x
    predict(x) = x
    fitted(x) = x
end), :(using .StatsLike))
qualified(session) = rule(session;setup=statslike,check=quote
    @assert snippet_value.status == :ok && only(m.equations).coefficients ≈ [0.5,1.0]
    @assert fit === StatsLike.fit && predict === StatsLike.predict
end)
explicit(session) = rule(session;setup=statslike,check=quote
    package = parentmodule(fit)
    @assert nameof(package) == :NonlinearIdentification && predict === package.predict
    @assert fitted === StatsLike.fitted
end)
page("README.md",
    "ec623ff8504d9376"=>install,
    "7cc0d6b75927048a"=>rule(:quick;check=quote
        @assert equation(model; sigdigits=3) == "speed[k] = 0.899 * speed[k-1] + 1.99 * throttle[k-1] - 0.0493 * speed[k-1]^2"
        @assert alone.status == :ok && count(alone.valid) == 398
        @assert round(only(metrics(alone,test)).rmse;digits=2) == 0.05
    end))
page("docs/src/index.md","ec623ff8504d9376"=>install,
    "4c75cc025d793a04"=>qualified(:index_prefix), "5bfb203be7d8f060"=>explicit(:index_names))
page("docs/src/five_minutes.md",
    "9e42acf35ec3836d"=>rule(:installed_bench;check=:(@assert snippet_value === nothing)),
    "88590430abaa4ada"=>rule(:bench;check=:(@assert train.id != test.id)),
    "8364aa74364a5c2c"=>rule(:bench;check=:(@assert report.rank==report.nterms==4 && report.nrows==239)),
    "01096dccec71d5b7"=>rule(:bench;check=:(@assert snippet_value == 4)),
    "515f4d08b835948a"=>rule(:bench;check=quote
        @assert length(rows)==15 && all(s->s.first_target==6 && s.last_target==240,rows)
        @assert all(s->s.status==:ok && s.nfinite==s.n==235, rows)
        @assert count(s->s.mode==:forecast && s.evidence==:plan, rows) == 6
        @assert [round(s.rmse;digits=5) for s in rows if s.evaluation==:simulation] ==
                [1.11547,0.34249,0.01053]
    end))
page("docs/src/channel_order.md",
    "3de12efa4d655445"=>rule(:channels;check=quote
        @assert p.valid == [false,false,false,true] && p.evidence == :plan
        @assert p.availability == [:scheduled,:forecast] && p.yunits == ["mm","mm/s"]
    end))

# Exact two-channel arithmetic for the entry and IV examples. No study logs.
const signals = quote
    function signals(j)
        reference = [sin(0.7k^2+j) + 0.1cos(0.13k) for k in 1:72]
        applied = 0.8 .* reference
        y = zeros(72)
        for k in 2:72
            y[k] = 0.25y[k-1] + 0.5applied[k-1] + 0.125applied[k-1]^2
        end
        (y,applied,reference)
    end
end
page("docs/src/closed_loop_workflow.md",
    "18c1f346e28e8120"=>rule(:controllers;check=quote
        @assert f.test_ids == ["panel-7", "panel-8"] && length(a.inner) == 3
        @assert isempty(intersect(f.train_ids,f.test_ids)) && !isempty(snippet_value)
    end),
    "3eef65e6710a083b"=>rule(:loop;setup=:(using NonlinearIdentification),check=quote
        $signals
        logs = [entry(j==3 ? "delay-0-12" : "dev",string(j),"log"*string(j),
                      collect(0.:0.25:17.75),0.25,signals(j)...) for j in 1:3]
        @assert first(logs).record.uunits == ["N m","rad/s"]
    end),
    "2003b71edb73b6ee"=>rule(:loop;check=quote
        @assert dx.rank == 3 && dz.rank == iv.instrument_rank == 5 && iv.nrows == 138
        @assert only(iv.model.equations).coefficients ≈ [0.25,0.5,0.125]
    end),
    "e285c226df7e67cc"=>rule(:loop;check=:(@assert p.valid[t+H] && s.valid[end])))
page("docs/src/instrument_diagnostics.md",
    "f2b4ac31efc15d92"=>rule(:iv;setup=quote
        using NonlinearIdentification
        $signals
        runs = map(1:2) do j
            y,u,r = signals(j)
            Experiment(Float32.(y),Float32.([u';r']),0.25;id=string(j),unames=["applied","reference"])
        end
    end,check=quote
        @assert v.nrows == 138 && v.instrument_rank == 5
        @assert v.rank_range == 3:3 && v.instrument_rank_range == 5:5 && isempty(v.warnings)
    end),
    "c7b60c8cd993a47c"=>rule(:iv;check=quote
        @assert beta ≈ only(v.model.equations).coefficients
        @assert eltype(first(runs).y) == Float32 && eltype(x.X) == eltype(i.X) == Float64
        @assert isapprox(beta, [0.25,0.5,0.125];rtol=8eps(Float32))
    end))

page("docs/src/delays.md",
    "27742dac190e2080"=>rule(:delay;setup=:(using NonlinearIdentification),
                            check=:(@assert length(candidates) == 7)),
    "cece64d54f3f5bbe"=>rule(:delay;setup=quote
        function delayed(j)
            u = [sin(j+0.35k^2) for k in 1:30]
            y = zeros(30)
            for k in 4:30
                x = u[k-3]
                y[k] = 0.25y[k-1] + x + 0.2y[k-1]*x
            end
            Experiment(y,u,0.1;id=string(j))
        end
        trials = delayed.(1:6)
        # Exact tie after the common warm-up. No excitation or later output.
        constant_trials = [Experiment([j;zeros(29)],zeros(30),0.1;id=string(j)) for j in 1:6]
    end,check=:(@assert cv.best == 4 && length(cv.history) == 7)),
    "0355466f4a668822"=>rule(:delay;check=quote
        @assert flat.best == 1 && flat.ties == collect(1:7)
        @assert all(h->iszero(h.loss),flat.history)
        # A nonzero constant gives numerical ties. The raw minimum can move.
        near = map(1:6) do j
            y = zeros(30)
            for k in 2:30
                y[k] = 0.25y[k-1] + 1 + 0.2y[k-1]
            end
            Experiment(y,ones(30),0.1;id=string(j))
        end
        tied = tune(candidates,near;groups=[:a,:a,:b,:b,:c,:c])
        @assert tied.ties == collect(1:7) && tied.best == argmin(getproperty.(tied.history,:loss))
    end))

page("docs/src/forecasting.md",
    "adc14d7bbe5963f0"=>rule(:issues;setup=quote
        using NonlinearIdentification
        d = Experiment(zeros(6),collect(1.:6.),1.;id="rig")
        issues = [(origin=o,issued_at=d.timestamps[o],values=fill(d.u[1,o],2)) for o in 2:5]
    end,check=:(@assert snippet_value.clock_tolerance == 1e-3)),
    "e4730c864341d86a"=>rule(:cards;setup=quote
        using NonlinearIdentification
        trials = [Experiment(zeros(10),collect(1.:10.),1.;id=string(j)) for j in 1:2]
        plans = [InputPlan(d.u,d.Ts;id=d.id,issued_at=-Inf) for d in trials]
        m1 = fitted(NARX([U(1)]),trials,[0.25])
        m2 = fitted(NARX([U(1)^2]),trials,[0.25])
    end,check=quote
        @assert length(rows)==20 && count(r->r.evidence==:plan,rows)==8
        @assert all(r->r.status==:ok && r.first_target==6 && r.n==5,rows)
    end))
page("docs/src/prediction.md",
    "6e552082e813e8f8"=>rule(:prediction;setup=quote
        using NonlinearIdentification
        d = Experiment([4.,8.,-2.,7.],[1.,2.,-1.,0.],0.1)
        m = fitted(NARX([Y(1),U(1)]),d,[0.5,2.])
    end,check=quote
        @assert single.values[1,2:end] ≈ [4.1,5.95,1.175]
        @assert length(paths)==100 && failures==0
    end),
    "085b3785be327723"=>rule(:plots;setup=quote
        using NonlinearIdentification
        d = Experiment([4.,8.,-2.,7.],[1.,2.,-1.,0.],0.1)
        m = fitted(NARX([Y(1),U(1)]),d,[0.5,2.])
    end,check=quote
        @assert p.valid == [false,false,true,true]
        @assert occursin("<svg", sprint(show,MIME"image/svg+xml"(),snippet_value))
    end))
page("docs/src/records.md",
    "ab9d438f3e48fbf4"=>rule(:tables;check=quote
        @assert d.yunits==["m"] && d.uunits==["N"] && d.y[1,3]==0.3
    end),
    "8547f70823260ac2"=>rule(:tables;check=quote
        @assert a.ranges==[1:13,15:30,31:60,61:90]
        @assert a.groups==["A","A","B","C"] && r.horizon==2
    end))

page("docs/src/grouped.md",
    "18f213a563f72434"=>rule(:runbands;check=quote
        @assert point.target==14 && !result.failed && b.rank==36
    end),
    "bba5baa957772bb0"=>rule(:units;setup=quote
        using NonlinearIdentification
        function unit(id)
            u = repeat([1.,2.,-1.,0.],12)
            y = [0.;0.;u[1:end-2]]
            id => [Experiment(y,u,0.25;id=id*s) for s in ("-A","-B")]
        end
        training = unit.(["D1","D2"])
        calibration = [unit("C"*string(j)) for j in 1:9]
        test_unit = unit("A1")
    end,check=:(@assert band.rank==9 && !result.failed && bounds.target==5)),
    "5e87bd7bc9ee21e7"=>rule(:units;setup=:(observed = Pair[]),check=quote
        @assert !out.issued && out.reason==:insufficient_finite_scores
        @assert length(out.visits)==58 && all(v->v.status==:missing,out.visits)
    end),
    "b01f1789ee15243c"=>rule(:units;check=:(@assert pilot.feasible && pilot.issuance>=0.96)))
page("docs/src/joint_visit_bands.md",
    "954f746a32b63614"=>rule(:joint;check=quote
        @assert bands.issued && report.summary.planned == 8
        @assert getproperty.(now,:target)==[5,5,7,7]
    end),
    "bb512f31adad3053"=>rule(:joint;check=:(@assert isequal(snippet_value,now))))
page("docs/src/visit_roster.md",
    "6c687d7d67bacd59"=>rule(:roster;check=:(@assert point.target==5 && report.summary.planned==5)),
    "6a2fed2b908b8a1d"=>rule(:roster;check=:(@assert !check.complete)))

page("docs/src/streaming.md",
    "bb1bd132f4496abe"=>rule(:stream;setup=:(using NonlinearIdentification),
                             check=:(@assert state.nrows == 12 && recent.horizon == older.horizon == 3)),
    "e79f969eb19a17d4"=>rule(:stream;check=quote
        @assert state.nrows == 13 && before !== after
        @assert only(before.model.equations).coefficients ≈ only(older.model.equations).coefficients
    end),
    "7deaffcdb81ad467"=>rule(:bank;setup=quote
        using NonlinearIdentification
        include("examples/delayed_feedback.jl")
        training = [(sin.((1:32)./3 .+ j),cos.((1:32).^2 ./ 4 .+ j)) for j in 1:2]
    end,check=:(@assert length(models)==8 && all(m->m.horizon==3,models))))

page("docs/src/trials.md",
    "80508dbcb89600e5"=>install,
    "d29b104416120c1e"=>rule(:trials;setup=quote
        using NonlinearIdentification
        t = [0.05k for k in 0:79]
        function signals(phase)
            u = sin.(t .* 9 .+ phase)
            y = zeros(80)
            for k in 2:80
                y[k] = 0.25y[k-1] + u[k-1] - 0.125u[k-1]^2
            end
            y,u
        end
        y,u = signals(0.)
    end,check=:(@assert audit.ranges == [1:80] && isempty(audit.breaks))),
    "162de666664d8e59"=>rule(:trials;setup=quote
        function trace(id,phase)
            a = only(audit.records)
            Experiment(signals(phase)...,a.Ts;id,ynames=a.ynames,unames=a.unames,
                       yunits=a.yunits,uunits=a.uunits,availability=a.availability)
        end
        train = [only(audit.records),trace("train-c",0.5)]
        d = trace("test",1.)
    end,check=quote
        @assert start==6 && maximum(snippet_value) < 1e-10
        @assert all(p->only(metrics(p,d;start)).n==75,(one_step,five_step,free))
    end))
