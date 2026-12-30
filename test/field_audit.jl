module FieldAuditChecks
using Test, TOML, SHA, NonlinearIdentification
include(joinpath(@__DIR__,"..","examples","field_audit.jl"))
const A = FieldAudit

hex(bytes) = bytes2hex(sha256(bytes))
write_doc(path,doc) = open(io -> TOML.print(io,doc;sorted=true),path,"w")

# Alter a copy of the fixed logger, counting data rows after the header.
function altered(bytes,edits)
    lines = String.(split(String(copy(bytes)),'\n'))
    for (i,column,value) in edits
        fields = String.(split(lines[i+1],'\t'))
        fields[column] = value
        lines[i+1] = join(fields,'\t')
    end
    join(lines,'\n')
end

@testset "Fixed pump audit" begin
    mktempdir() do root
        dir = joinpath(root,"original")
        written = A.create(dir)
        @test_throws Base.IOError A.create(dir)
        @test_throws ArgumentError A.publish(dir)
        audit,log,model = [joinpath(dir,f) for f in ("audit.toml","pump.tsv","direct.toml")]
        originals = read.([audit,log,model])
        bytes,input,fitted = originals
        doc = TOML.parsefile(audit)
        @test 0 < length(bytes) <= 64*1024
        @test written.sha256 == hex(bytes)
        @test doc["sha256"]["input"] == hex(input)
        @test doc["sha256"]["model"] == hex(fitted)
        @test "src/rank_refinement.jl" in A.SOURCES
        @test issorted(A.SOURCES) && allunique(A.SOURCES)
        files = readdir(joinpath(pkgdir(NonlinearIdentification),"src"))
        @test A.SOURCES == ["Project.toml"; "src/" .* filter(f -> endswith(f,".jl"),files)]
        @test !occursin("pump[",read(model,String))
        @test !occursin(dir,read(audit,String))
        @test A.verify(dir;expected_sha256=written.sha256) ==
              (;replay=:verified,status="scored",chosen="dynamic",score_rows=12,sha256=hex(bytes))
        @test read.([audit,log,model]) == originals
        @test_throws ArgumentError A.verify(dir;expected_sha256="0"^64)
        @test doc["import"]["packets"] == Dict("ok"=>420,"stale"=>6,"unavailable"=>6,"invalid"=>0)
        @test length(doc["fragment"]) == length(doc["drop"]) == 16
        @test [b["row"] for b in doc["break"]] == [331,403]
        @test doc["comparison"]["rank"] == 5 && doc["comparison"]["nrows"] == 249
        @test doc["fold"][1]["validation"] == doc["fold"][2]["train"] == [4,5,6,9,10]
        @test [f["group"] for f in doc["fold"]] == ["A","B"]
        @test sum(r["n"] for r in doc["score"] if r["output"] == "flow") == 119
        @test doc["score"][1]["rmse"]["value"] ≈ 0.0597 atol=5e-5
        @test doc["score"][1]["persistence"]["value"] ≈ 8.3335 atol=5e-5
        s = load_model(model).scaling
        @test doc["refit"]["transform"]["center"] == [s.ucenter;s.ycenter]
        @test doc["refit"]["transform"]["scale"] == [s.uscale;s.yscale]

        @testset "Strict types, trusted recipe and complete replay" begin
            for change in (
                x -> (x["schema_version"] = true), x -> (x["schema_version"] = 2),
                x -> (x["file"] = "../other.toml"), x -> delete!(x,"run"),
                x -> (x["recipe"] = "pump-v2"), x -> (x["status"] = "forecast_failed"),
                x -> (x["sha256"]["package"] = "xyz"), x -> (x["sha256"]["recipe"] = "f"^64),
                x -> (x["sha256"]["packets"] = "0"^64), x -> (x["environment"]["threads"] = true),
                x -> (x["selection"]["margin"] = nextfloat(0.02)),
                x -> (x["selection"]["transform"]["constant_scale"] = 1),
                x -> reverse!(x["candidate"]), x -> (x["candidate"][1]["terms"][1] = "unknown()"),
                x -> (x["channel"][4]["unit"] = "mL/s"), x -> (x["channel"][4]["factor"] = 60.),
                x -> (x["access"]["max_age_s"] = 0.5), x -> (x["access"]["input_leads"][1] = 1),
                x -> (x["run"][1]["rig"] = "B"), x -> pop!(x["drop"]),
                x -> push!(x["fragment"],x["fragment"][1]), x -> (x["fragment"][3]["role"] = "development"),
                x -> (x["fold"][1]["train"][1] = 1), x -> (x["fold"][1]["transform"]["center"][1] += 1),
                x -> (x["fold"][1]["result"][1]["loss"]["value"] = NaN),
                x -> (x["comparison"]["result"][2]["failed_folds"] = 1),
                x -> (x["refit"]["transform"]["scale"][2] *= 2),
                x -> (x["score"][1]["first_row"] += 1), x -> pop!(x["score"]),
                x -> (x["score"][1]["rmse"]["value"] = Inf),
                x -> (x["score"][1]["persistence"]["value"] += 0.1))
                changed = deepcopy(doc)
                change(changed)
                write_doc(audit,changed)
                @test_throws ArgumentError A.verify(dir)
            end
            for (section,key,value) in (("environment","julia","1.10.0-rc1"),
                                         ("sha256","package","0"^64))
                changed = deepcopy(doc)
                changed[section][key] = value
                write_doc(audit,changed)
                @test A.verify(dir).replay == :environment_mismatch
                @test_throws ArgumentError A.verify(dir;expected_sha256=written.sha256)
            end
            for malformed in ("x = [","x = 1\nx = 2\n"," "^65537,"x = "*("["^2048)*("]"^2048))
                write(audit,malformed)
                @test_throws ArgumentError A.verify(dir)
            end
            write(audit,bytes)
        end

@testset "Raw bytes, saved model and fixed paths" begin
            for edit in ((7,6,"92000"),(12,3,"3000"),(34,7,"5"),(74,1,"B1"))
                write(log,altered(input,[edit]))
                @test_throws ArgumentError A.verify(dir)
            end
            write(log,input)
            write(model,"x = "*("["^2048)*("]"^2048))
            @test_throws ArgumentError A.verify(dir)
            # Even replacing both the model and its hash cannot bypass the refit.
            for change in (
                m -> (m["model"]["equations"][1]["coefficients"][2] += 0.01),
                m -> (m["model"]["equations"][1]["terms"][2]["lag"] = 3),
                m -> (m["scaling"]["ycenter"][1] += 1.0),
                m -> (m["model"]["availability"][1] = "forecast"),
                m -> (m["model"]["Ts"] = nextfloat(0.25)),
                m -> (m["model"]["equations"][1]["terms"][2] =
                      Dict("kind"=>"basis","key"=>"arbitrary","args"=>[Dict("kind"=>"one")])))
                m = TOML.parse(String(copy(fitted)))
                change(m)
                write_doc(model,m)
                altered_doc = deepcopy(doc)
                altered_doc["sha256"]["model"] = hex(read(model))
                write_doc(audit,altered_doc)
                @test_throws ArgumentError A.verify(dir)
            end
            write(audit,bytes)
            @test_throws ArgumentError A.verify(dir)
            write(model,fitted)
            @test A.verify(dir).replay == :verified
        end

        @testset "Reproduced failures remain failures" begin
            for (name,edits) in (("path",[(7,4,"1e200")]),
                                  ("metric",[(7,4,"1.22346e154"),(9,6,"-1.75e308")]),
                                  ("rejected",[(150,4,"1e308"),(151,4,"-1e308")]))
                sub = mkdir(joinpath(root,name))
                write(joinpath(sub,"pump.tsv"),altered(input,edits))
                saved = A.publish(sub)
                replay = A.verify(sub;expected_sha256=saved.sha256)
                @test replay.replay == :verified && replay.status == saved.status
                file = joinpath(sub,"audit.toml")
                failed = TOML.parsefile(file)
                if name == "rejected"
                    @test replay.status == "not_selected" && replay.score_rows == 0
                    @test failed["refit"]["state"] == "skipped"
                    @test all(c -> c["failed_folds"] == 1,failed["comparison"]["result"])
                    @test !haskey(failed["sha256"],"model") && !ispath(joinpath(sub,"direct.toml"))
                    write(joinpath(sub,"direct.toml"),fitted)
                else
                    @test replay.status == "forecast_failed" && replay.score_rows == 12
                    r = first(failed["score"])
                    @test r["rmse"] == Dict("state"=>"nonfinite")
                    @test r["persistence"]["state"] == "finite"
                    if name == "path"
                        @test r["status"] != "ok" && r["nfinite"] == 4 && r["first_invalid_row"] == 9
                    else
                        # Finite prediction near floatmax, overflowing subtraction.
                        @test r["status"] == "ok" && r["nfinite"] == r["n"] == 8
                    end
                    popfirst!(failed["score"])
                    write_doc(file,failed)
                end
                @test_throws ArgumentError A.verify(sub)
            end
            # The fixed least-squares fixture passes its rank gate. Exercise the
            # refit exception representation without changing the estimator.
            raw = A.F.read_log(log)
            data = A.F.prepare(raw)
            report,result = A.F.identify(data)
            cv = merge(result.comparison,(;model=nothing,refit_failure=EstimationError(:overflow,"detail")))
            failed = merge(result,(;comparison=cv,status=:refit_failed,scores=nothing))
            changed = A.results!(deepcopy(doc),raw,data,report,failed)
            delete!(changed["sha256"],"model")
            @test changed["refit"]["reason"] == "overflow" && isempty(changed["score"])
            @test changed["refit"]["transform"]["state"] == "unavailable"
            @test_throws ArgumentError A.scores(raw,data,result.scores[2:end])
            sub = mkdir(joinpath(root,"refit"))
            write(joinpath(sub,"pump.tsv"),input)
            write_doc(joinpath(sub,"audit.toml"),changed)
            @test_throws ArgumentError A.verify(sub) # forged failure disagrees with a fresh refit
        end
    end
end
end
