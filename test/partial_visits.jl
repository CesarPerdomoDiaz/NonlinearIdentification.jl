using NonlinearIdentification, Test
if !isdefined(@__MODULE__, :PartialVisits)
    include(joinpath(@__DIR__,"..","examples","partial_visits.jl"))
end

@testset "Two horizons on a fixed visit roster" begin
    V = PartialVisits
    p,data = V.fixture()
    rows = data.rows
    @testset "Registration and source isolation" begin
        @test_throws ArgumentError V.main(["--preview"])
        @test_throws ArgumentError V.main(["--assess"])
        @test_throws ArgumentError V.main(["--assess","--seed=123"])
        @test_throws ArgumentError V.main(["--assess","out.csv","--panels=1"])
        @test_throws ArgumentError V.main(["--assess","  "])
        @test V.result_path(["--assess","output path.csv"]) == "output path.csv"
        @test_throws ArgumentError V.registration("Assessment seed = UNREGISTERED")
        fake = "Assessment seed = " * repeat("f",64)
        @test V.registration(fake * "\r\n") == repeat("f",64)
        @test_throws ArgumentError V.registration(fake * "\n" * fake)
        @test_throws ArgumentError V.registration(fake * "0")
        # First 16 bytes of the SHA-256 digest of ASCII abc, split explicitly.
        @test V.uniforms("abc") == (Float64(0xba7816bf8f01cfea >> 11)/2^53,
                                    Float64(0x414140de5dae2223 >> 11)/2^53)
        addresses = Tuple{Int,Int,Int}[]
        function drivers(i,v,t)
            push!(addresses,(i,v,t))
            if v==0
                t==0 && return (i==4 ? 0.01 : i==7 ? 0.99 : 0.5,0.)
                return (i==5 ? 0.049 : 0.05,0.)
            end
            (v==1 ? 0.75 : 0.25,t==1 ? 0.75 : 0.5)
        end
        generated = V.generate(p,drivers)
        @test length(addresses)==8*(1+2*9)+5 && allunique(addresses)
        @test generated.independent == Bool[0,1,0,0,0]
        @test generated.informative == Bool[1,0,0,1,0]
        # At gain 0.6 the first two innovations are 0.03 and 0, so
        # e₂=0.03, e₃=0.021. Each visit restarts from zero.
        a,b = generated.rows[1:2]
        @test a.record.y[1,1:3] ≈ [0.,0.33875,0.499125] atol=2eps()
        @test b.record.y[1,1:2] ≈ [0.,-0.26125] atol=2eps()
        @test all(r -> iszero(r.record.u[1,end]),generated.rows)
    end

    @testset "Roster membership precedes masking" begin
        @test (p.rank,p.adjusted,V.fresh(p)) == (3,4,8)
        @test_throws ArgumentError V.Plan(1,4,10,3//5)
        @test_throws ArgumentError V.Plan(3,4,10,9//10)
        @test_throws ArgumentError V.Plan(3,4,10,0.6)
        a = V.inventory(p,reverse(rows))
        @test all(a.complete)
        @test a.ds[5,2] === rows[10].record
        @test_throws ArgumentError V.inventory(p,rows[2:end])
        @test_throws ArgumentError V.inventory(p,[rows;rows[7]])
        bad = copy(rows)
        bad[8] = merge(bad[8],(;record=rows[10].record))
        bad[10] = merge(bad[10],(;record=rows[8].record))
        @test_throws ArgumentError V.truncate_visits(p,bad,trues(5),5)
        @test_throws ArgumentError V.inventory(p,[rows;V.row(9,1,zeros(10),zeros(10))])
        @test_throws ArgumentError V.inventory(p,[rows[1:15];V.row(8,2,zeros(11),zeros(11))])
        broken = deepcopy(rows)
        broken[end].record.availability[1] = :scheduled
        @test_throws ArgumentError V.inventory(p,broken)
        @test_throws DimensionMismatch V.truncate_visits(p,rows,falses(4),5)
        @test_throws ArgumentError V.truncate_visits(p,rows,trues(5),10)
        @test_throws ArgumentError V.truncate_visits(p,rows,trues(5),false)

        absent = V.inventory(p,filter(r -> r.unit ∉ (4,8),rows))
        @test absent.complete == Bool[1,1,1,0,1,1,1,0]
        @test all(==(:absent),absent.status[[4,8],:])
        @test V.inventory(p,rows[1:end-1]).status[8,:] == [:complete,:absent]
        short = [r.unit<=3 ? r : V.row(r.unit,r.visit,zeros(5),zeros(5)) for r in rows]
        @test all(==(:short),V.inventory(p,short).status[4:8,:])
        @test_throws ArgumentError V.truncate_visits(p,short,trues(5),5)
    end

    @testset "Grouped selection, independent raw recovery and masked scoring" begin
        a = V.inventory(p,rows)
        fit = V.freeze(p,a)
        @test fit.models[1].winner === :quadratic
        @test fit.models[1].beta ≈ [0.,0.5,0.6,0.125] atol=1e-13
        @test fit.bands[1].scores ≈ [0.10,0.12,0.14,0.16] atol=1e-13
        @test fit.bands[1].radius ≈ 0.14 atol=1e-13
        @test all(b -> b.score_units == ["4","5","6","7"],fit.bands)
        @test [f.validation_ids for f in fit.bands[2].selection.history.affine.folds] ==
              [["rig-$i-1","rig-$i-2"] for i in 1:3]
        @test_throws ErrorException V.score_units(p,a,reverse(fit.models))
        changed = deepcopy(rows)
        for r in changed
            r.unit>3 && (r.record.y[1,end] += 5.)
        end
        perturbed = V.freeze(p,V.inventory(p,changed))
        for h in 1:2
            @test equation(fit.models[h].model)==equation(perturbed.models[h].model)
            @test fit.models[h].beta==perturbed.models[h].beta
            @test fit.bands[h].scores != perturbed.bands[h].scores
        end

        # No clean calibration records are needed to obtain the same training
        # models. Removing a whole rig leaves its score slot in place.
        observed = filter(r -> r.unit ∉ (4,8),rows)
        b = V.inventory(p,observed)
        partial = V.freeze(p,b)
        @test all(isnothing,partial.bands)
        @test all(h -> equation(fit.models[h].model)==equation(partial.models[h].model),1:2)
        grid = V.score_units(p,b,partial.models)
        @test all(isinf,grid.scores[[1,5],:])
        @test grid.scores[2:4,1] == fit.bands[1].scores[2:4]
        result = V.evaluate(p,b,partial.models)
        @test all(r -> r.incomplete && !r.hit,result)
        @test !any(r -> r.issued,result[:,1])
        @test [r.issued for r in result[:,2]] == [true,true,false]
        onlydev = V.inventory(p,rows[1:6])
        @test all(r -> !r.issued && r.lost==4 && r.incomplete,V.evaluate(p,onlydev,fit.models))

        masked = V.truncate_visits(p,rows,data.independent,5)
        before = V.score_units(p,V.inventory(p,masked),fit.models)
        hidden = deepcopy(masked)
        for r in hidden
            r.unit in (4,8) && (r.record.y .= 1e100)
        end
        after = V.score_units(p,V.inventory(p,hidden),fit.models)
        @test before == after
        @test V.panel(p,data,5) == V.panel(p,merge(data,(;rows=reverse(rows))),5)
    end

    @testset "Known two-step laws and full generator to policy path" begin
        # Held input makes the two-step law exactly (0.25,0.9,0.0525).
        # Changing the rig gain by delta then shifts h=1 by delta*u and
        # h=2 by 1.5delta*u. Drivers are deterministic and never read a seed.
        function constant_input(i,v,t)
            if v==0
                t==1 && return (i==5 ? 0.01 : 0.5,0.)
                gain_draw = i<=3 ? 0.5 : i==8 ? 0.98 : 0.5+0.08*(i-3)
                return (gain_draw,0.)
            end
            u = i<=3 ? (-0.875,-0.5,-0.25,0.25,0.5,0.875)[2i-2+v] : (-0.5,0.5)[v]
            ((1+u)/2,0.5)
        end
        generated = V.generate(p,constant_input)
        a = V.inventory(p,generated.rows)
        fit = V.freeze(p,a)
        @test fit.models[1].beta ≈ [0.,0.5,0.6,0.035] atol=1e-13
        @test fit.models[2].beta ≈ [0.,0.25,0.9,0.0525] atol=1e-13
        @test V.score_units(p,a,fit.models).scores ≈
              [0.016 0.024; 0.032 0.048; 0.048 0.072; 0.064 0.096; 0.096 0.144] atol=1e-13
        result = V.panel(p,generated,5)
        @test result.winners == (:quadratic,:quadratic)
        @test collect(result.arms[1][1,1].widths) ≈ [0.072,0.072] atol=1e-13
        @test collect(result.arms[1][2,1].widths) ≈ [0.048,0.072] atol=1e-13
        @test collect(result.arms[1][3,1].widths) ≈ [0.064,0.096] atol=1e-13
        @test !result.arms[2][1,1].issued && result.arms[2][1,2].issued
        @test collect(result.arms[2][1,2].widths) ≈ [0.096,0.096] atol=1e-13
        @test all(r -> r.issued && r.incomplete && !r.hit,result.arms[3])

        # Force different winners. Substitute u[t+1] = 2u[t]^2 - 1
        # into the one-step affine law to derive the quadratic h=2 law.
        mixed = [begin
            u,y = zeros(p.samples),zeros(p.samples)
            u[1] = (2i+v-9)/17
            for t in 1:p.samples-1
                y[t+1] = 0.25*y[t]+0.75*u[t]
                u[t+1] = 2*u[t]^2-1
            end
            i>3 && (y[end] += 0.01i)
            V.row(i,v,y,u)
        end for i in 1:8 for v in 1:2]
        pair = V.freeze(p,V.inventory(p,mixed))
        @test map(f -> f.winner,pair.models) == (:affine,:quadratic)
        @test pair.models[1].beta ≈ [0.,0.25,0.75] atol=1e-13
        @test pair.models[2].beta ≈ [-0.75,0.0625,0.1875,1.5] atol=1e-13
    end

    @testset "Marginal ranks can miss different rigs" begin
        plan = V.Plan(6,19,48,9//10)
        @test (plan.rank,plan.adjusted) == (18,19)
        for shift in 0:2
            x = collect(1.:20.)
            paired = hcat(x,2 .* circshift(x,shift))
            counts = zeros(Int,3,3)
            for held in 1:20
                scores = paired[[setdiff(1:20,[held]);held],:]
                for (j,m) in enumerate(V.METHODS)
                    r = V.decide(plan,scores,trues(20),m,:strict)
                    V.verify_decision(plan,r,scores,trues(20))
                    counts[j,:] .+= (r.hits...,r.hit)
                end
            end
            @test counts[1,3] >= 18
            @test counts[2,:] == [18,18,18-shift]
            @test counts[3,:] == [19,19,shift==0 ? 19 : 18]
        end
        scores = ones(20,2)
        for m in V.METHODS, s in V.POLICIES, losses in 0:2, missing_fresh in (false,true)
            ok = trues(20)
            ok[1:losses] .= false
            ok[end] = !missing_fresh
            r = V.decide(plan,scores,ok,m,s)
            V.verify_decision(plan,r,scores,ok)
            @test r.issued == (losses==0 || (losses==1 && m!==:bonferroni && s===:padded))
            @test r.hit == (r.issued && !missing_fresh)
            @test r.incomplete == missing_fresh && !r.failed
        end
        @test_throws DimensionMismatch V.decide(plan,scores[2:end,:],trues(19),:joint,:strict)
        @test_throws ArgumentError V.decide(plan,scores,trues(20),:other,:padded)
        scores[end,2] = Inf
        r = V.decide(plan,scores,trues(20),:joint,:padded)
        @test r.issued && r.failed && !r.hit && r.hits==(true,false)
        @test_throws ErrorException V.verify_decision(plan,merge(r,(;hit=true)),scores,trues(20))
    end

    @testset "Portable CSV from fabricated decisions" begin
        # Exercise the writer independently of registration and generation.
        function fabricated(fail)
            z = [1. 2.; 2. 4.; nextfloat(3.) 6.; 4. 8.; 3. 7.]
            fail && (z[end,2] = Inf)
            masks = (trues(5),Bool[0,1,1,1,1],Bool[1,1,1,1,0])
            arms = map(c -> [V.decide(p,z,c,m,s) for m in V.METHODS,s in V.POLICIES],masks)
            (;winners=fail ? (:quadratic,:affine) : (:affine,:quadratic),arms)
        end
        samples = (fabricated(false),fabricated(true))
        mktempdir() do dir
            path = joinpath(dir,"two panels.csv")
            V.with_csv(path) do io
                for (j,r) in enumerate(samples)
                    V.write_panel(io,j,r)
                end
            end
            original = read(path,String)
            @test endswith(original,"\n") && !occursin('\r',original)
            lines = readlines(path)
            @test length(lines)==37
            @test lines[1]=="panel,winner1,winner2,mask,method,policy,issued,incomplete,hit1,hit2,hit,width1,width2,lost,failed"
            @test lines[2]=="1,affine,quadratic,clean,joint,strict,1,0,1,0,0,6.0,6.0,0,0"
            @test lines[8]=="1,affine,quadratic,independent,joint,strict,0,0,0,0,0,Inf,Inf,1,0"
            @test lines[14]=="1,affine,quadratic,informative,joint,strict,1,1,0,0,0,6.0,6.0,0,0"
            @test lines[20]=="2,quadratic,affine,clean,joint,strict,1,0,1,0,0,6.0,6.0,0,1"
            for j in 1:2, i in 1:3, m in 1:3, s in 1:2
                fields = split(lines[1+18*(j-1)+6*(i-1)+2*(m-1)+s],',')
                r = samples[j].arms[i][m,s]
                @test length(fields)==15 && parse(Int,fields[1])==j
                @test Symbol.(fields[2:6]) == [samples[j].winners...,V.MASKS[i],r.method,r.policy]
                @test parse.(Int,fields[7:11]) == Int[r.issued,r.incomplete,r.hits...,r.hit]
                @test parse.(Float64,fields[12:13]) == collect(r.widths)
                @test parse.(Int,fields[14:15]) == [r.lost,Int(r.failed)]
            end
            entered = Ref(false)
            @test_throws ArgumentError V.with_csv(_ -> (entered[]=true),path)
            @test !entered[] && read(path,String)==original
            # An interrupted output remains reserved and contains only completed rows.
            partial = joinpath(dir,"interrupted.csv")
            @test_throws ErrorException V.with_csv(partial) do io
                V.write_panel(io,1,samples[1])
                error("fixture interrupted")
            end
            @test readlines(partial)==lines[1:19]
            @test_throws ArgumentError V.with_csv(identity,partial)
        end
    end

    @testset "Report all attempts and use paired panel changes" begin
        r = V.panel(p,data,5)
        @test length(r.arms)==3 && all(a -> size(a)==(3,2),r.arms)
        @test all(x->x.issued,r.arms[1])
        @test all(x->!x.issued,r.arms[3])
        @test all(x->x.incomplete && !x.hit,r.arms[2])
        out = V.summarize([r])
        @test length(out.summaries)==18 && length(out.paired)==33
        @test all(a -> a.attempted==1 && ismissing(a.operational.se),out.summaries)
        @test all(a -> a.issued>0 || (ismissing(a.among_issued.mean) &&
                  all(w -> ismissing(w.mean),a.halfwidth)),out.summaries)
        @test_throws ArgumentError V.checks(out)
        # A forged total cannot compensate for omitted panels or methods.
        @test_throws ErrorException V.checks(merge(out,(;panels=V.PANELS)))
        @test_throws ArgumentError V.checks((;panels=V.PANELS,summaries=out.summaries[2:end]))
        @test_throws DimensionMismatch V.contrast([(;hit=true)],NamedTuple[],:hit)
        @test V.within((;mean=1.),1.) && !V.within((;mean=prevfloat(1.)),1.)
        @test V.within((;mean=0.93),0.9) && !V.within((;mean=0.94),0.9)
        for m in V.METHODS, s in V.POLICIES
            @test V.issue_probability(:clean,m,s)==1.
            # At q=19/20, exactly one outage has the same probability as none.
            expected = (s===:padded && m!==:bonferroni ? 2 : 1)*(big(19)//20)^19
            for mask in (:independent,:informative)
                @test V.issue_probability(mask,m,s) ≈ Float64(expected) rtol=16eps()
            end
        end
        @test_throws ArgumentError V.summarize([])
        @test V.estimate([false,true]) == (;n=2,mean=0.5,se=0.5)
        delta = V.contrast([(;hit=true),(;hit=false)],[(;hit=false),(;hit=true)],:hit)
        @test (delta.gain,delta.loss,delta.change.mean,delta.change.se) == (1,1,0.,1.)
    end
end
