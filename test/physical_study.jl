# The runner for studies on physical units follows its plan, opens the
# assessment once and never loses a unit. Synthetic records only.
module PhysicalStudyTests
using Test, NonlinearIdentification, SHA, TOML
using LinearAlgebra: BLAS
include("../examples/physical_study.jl")
const PS = PhysicalStudy

quiet(f) = redirect_stdout(f,devnull)
spoken(f) = mktemp() do name,io
    redirect_stdout(f,io)
    close(io)
    read(name,String)
end
function example(f;units=(3,9,6),kw...)
    mktempdir() do root
        path = quiet(() -> PS.demo(joinpath(root,"study");units,samples=40,kw...))
        f(path,dirname(path))
    end
end
base(path) = first(splitext(path))
rewrite(change,path) = (d=TOML.parsefile(path); change(d); open(io -> TOML.print(io,d),path,"w"))
function table(path,name="units")
    lines = [split(l,',') for l in readlines(joinpath(base(path)*"-results",name*".csv"))]
    [Dict(zip(lines[1],l)) for l in lines[2:end]]
end
summary(path) = TOML.parsefile(joinpath(base(path)*"-results","summary.toml"))
number(x) = parse(Float64,x)
# The script without the package, where Python 3.11 or later exists.
const PYTHON = let found = filter(!isnothing,Sys.which.(["python3","python"]))
    i = findfirst(x -> success(pipeline(`$x -c "import tomllib"`;stdout=devnull,stderr=devnull)),found)
    isnothing(i) ? nothing : found[i]
end
isnothing(PYTHON) && @info "Python 3.11 not found, physical_rescore.py is not tested here"
function rescore(path)
    code,text = verdict(path)
    code == 0,text
end
# 0 agrees, 1 something differs, 2 rounding leaves a unit or the band open.
function verdict(path)
    isnothing(PYTHON) && return 0,""
    out = IOBuffer()
    script = joinpath(@__DIR__,"..","examples","physical_rescore.py")
    code = run(pipeline(ignorestatus(`$PYTHON -B $script $path`);stdout=out,stderr=out)).exitcode
    code,String(take!(out))
end
# Run a few lines of Python that may use that script as `q`. Return the output.
function python(code,args...)
    script = joinpath(@__DIR__,"..","examples")
    read(`$PYTHON -B -c $("import sys; sys.path.insert(0,sys.argv[1]); import physical_rescore as q\n"*code) $script $args`,String)
end
# Run a command that must stop and leave the assessment closed. Return the message.
function refusal(f,path)
    message = try
        quiet(f)
        ""
    catch err
        err isa ArgumentError || rethrow()
        err.msg
    end
    @test !isempty(message)
    @test !isfile(base(path)*".opened")
    message
end

@testset "Exact binomial intervals and the range of a valid study" begin
    # Independent values from Python's exact binomial sums, in percent.
    for (k,n,lo,hi) in ((18,20,68.3,98.8),(36,40,76.3,97.2),(126,140,83.8,94.4))
        @test round.(100 .*PS.binomial_interval(k,n);digits=1) == (lo,hi)
    end
    @test PS.binomial_interval(0,10)[1] == 0 && PS.binomial_interval(10,10)[2] == 1
    @test PS.binomial_interval(0,10)[2] ≈ 1-0.025^(1/10)
    # The table in docs/physical_study.md. A separate calculation gave the same percentages.
    page = read(joinpath(@__DIR__,"..","docs","physical_study.md"),String)
    for (n,m,percent) in ((19,140,44),(9,140,59),(99,140,16),(19,40,20))
        @test round(Int,100PS.exclusion(n,m,9//10)) == percent
        lo,hi = PS.covered_range(n,m,9//10)
        @test occursin("| $n | $m | 9/10 | $percent% | $lo to $hi |",page)
    end
    # With one calibration unit and level 1/2, each count from 0 to 79 has the share 1/80.
    # Three of them exceed 1/40 and 78 reach 39/40 exactly.
    @test PS.covered_range(1,79,1//2) == (2,77)
    p = PS.covered_distribution(19,140,9//10)
    @test sum(p) ≈ 1
    @test sum((0:140).*p) ≈ 140*18/20                    # mean of the Beta(18,2) coverage
    lo,hi = PS.covered_range(19,140,9//10)
    @test sum(p[lo+1:hi+1]) >= 0.95 && sum(p[1:lo]) <= 0.025 && sum(p[hi+2:end]) <= 0.025
end

# A cumulative share can be exactly 1/40, and then the same rule must hold in both.
isnothing(PYTHON) || @testset "Ranges and intervals in the second program" begin
    text = python("""
        from fractions import Fraction
        for level in (Fraction(1, 2), Fraction(4, 5), Fraction(9, 10)):
            for n in range(1, 31):
                if q.math.ceil((n + 1) * level) <= n:
                    for m in range(1, 46):
                        print(level, n, m, *q.covered_range(n, m, level))
        """)
    lines = split.(split(strip(text),r"\r?\n"))
    @test length(lines) == 45*(30+27+22)
    @test all(lines) do l
        level,n,m,lo,hi = //(parse.(Int,split(l[1],'/'))...),parse.(Int,l[2:end])...
        PS.covered_range(n,m,level) == (lo,hi)
    end
    # A sum of rounded shares goes wrong here.
    @test split(python("print(*q.covered_range(1, 79, q.Fraction(1, 2)))")) == ["2","77"]
    # The rounding bound by hand: one product of one value and one sum with one part, so
    # 3+1+3 operations on numbers of the size 1+2*3*5, twice.
    model = """{"scaling": {"ycenter": [1.0], "yscale": [2.0], "ucenter": [0.0], "uscale": [1.0]}, "model": {"equations": [
        {"coefficients": [3.0], "terms": [{"kind": "u", "channel": 1, "lag": 1}]}]}}"""
    @test number.(split(python("print(*q.forecasts($model, [[0.0, 0.0]], [[5.0, 0.0]])(2)[0])"))) == [31,2*7*31*2.0^-53]
    # Large studies, where a binomial coefficient is larger than any double.
    for (k,n) in ((0,1100),(990,1100),(1100,1100),(1700,2000))
        lo,hi = number.(split(python("print(*q.binomial_interval($k, $n))")))
        @test all(isapprox.(PS.binomial_interval(k,n),(lo,hi);atol=1e-9))
    end
end

@testset "A locked study equals the same calls made by hand" begin
    example() do path,dir
        quiet(() -> PS.check(path))
        refusal(() -> PS.run(path),path)
        quiet(() -> PS.lock(path))
        refusal(() -> PS.lock(path),path)
        r = quiet(() -> PS.run(path))
        p = PS.Plan(path)
        load(role) = [PS.load(p,x) for x in PS.rows(p,role)]
        label(role) = [x["unit"] for x in PS.rows(p,role)]
        spec(degree) = NARX(ylags=1:2,ulags=1:2,basis=PolynomialBasis(degree))
        threads = BLAS.get_num_threads()
        BLAS.set_num_threads(1)                            # as in the runner, for equal last digits
        band = calibrate_runs((linear=spec(1),quadratic=spec(2)),load("development"),load("calibration");horizon=3,
            level=9//10,scales=[1.],limit=1e3,preprocess=:standardize,training_units=label("development"),
            calibration_units=label("calibration"),visits=2)
        BLAS.set_num_threads(threads)
        fresh,names = load("assessment"),label("assessment")
        by_hand = [assess_unit(band,fresh[names .== u];unit=u) for u in unique(names)]
        # The band is a billionth wider than the call by hand, which changes no unit here.
        frozen = TOML.parsefile(joinpath(base(path)*"-results","frozen.toml"))
        large = sort(abs.(reduce(vcat,[d.y[1,:] for d in load("development")])))[238]      # of 240
        @test frozen["calibration_error"] == band.radius
        @test only(frozen["half_widths"]) ≈ band.radius*(1+1e-9)+1e-12large rtol=1e-15
        @test r.half_widths == frozen["half_widths"]
        @test [x.covered for x in r.results] == [x.covered for x in by_hand]
        @test [x.score for x in r.results] == [x.score for x in by_hand]
        @test (r.judged,r.planned) == (6,6)
        # The model against a regression written without the package.
        function plain(ds)
            rows = [(v=[d.y[1,o],d.y[1,o-1],d.u[1,o],d.u[1,o-1]]; [1;v;[v[i]*v[j] for i in 1:4 for j in i:4]]) for d in ds for o in 2:37]
            permutedims(reduce(hcat,rows)),[d.y[1,o+3] for d in ds for o in 2:37]
        end
        A,target = plain(load("development"))
        B,truth = plain(fresh[1:2])
        points = table(path,"forecasts")
        first_unit = points[1:72]
        @test band.selection.chosen === :quadratic
        @test number.(getindex.(first_unit,"forecast")) ≈ B*(A\target)
        @test number.(getindex.(first_unit,"measured")) == truth
        @test number.(getindex.(first_unit,"last_value")) == [d.y[1,o] for d in fresh[1:2] for o in 2:37]
        # Everything in units.csv and visits.csv follows from the stored forecasts.
        rms(e) = sqrt(sum(abs2,e)/length(e))
        for u in table(path)
            q = [x for x in points if x["unit"] == u["unit"]]
            e = [number(x["forecast"])-number(x["measured"]) for x in q]
            h = [number(x["last_value"])-number(x["measured"]) for x in q]
            @test maximum(abs,e) ≈ number(u["score"])
            @test (maximum(abs,e) <= band.radius) == (u["covered"] == "true")
            @test rms(e) ≈ number(u["model_rmse"]) && rms(h) ≈ number(u["last_value_rmse"])
            @test sort(abs.(e))[ceil(Int,0.99length(e))] ≈ number(u["model_p99"])
        end
        visits = table(path,"visits")
        @test length(visits) == 6*2*4                      # three offsets and all of them
        for v in visits
            q = [x for x in points if x["file"] == v["file"] && (v["offset"] == "all" || number(x["origin"])%3 == number(v["offset"]))]
            @test length(q) == number(v["targets"])
            @test rms([number(x["forecast"])-number(x["measured"]) for x in q]) ≈ number(v["model_rmse"])
            @test v["sha256"] == bytes2hex(open(sha256,joinpath(dir,v["file"])))
            @test v["condition"] == "random drive"
        end
        s = summary(path)
        @test s["planned"]["covered"] == r.hits && s["planned"]["units"] == 6
        # A second program evaluates the saved equation and derives all figures again.
        agree,text = rescore(path)
        agree || println(text)
        @test agree
        # The last line names what the second program cannot check.
        isnothing(PYTHON) || @test occursin("Not checked",last(split(strip(text),'\n')))
        isnothing(PYTHON) || @test occursin(PS.digest(base(path)*".lock.toml"),text)
        if !isnothing(PYTHON)
            stored = joinpath(base(path)*"-results","forecasts.csv")
            original = read(stored,String)
            row = split(split(original,'\n')[10],',')
            row[8] = string(number(row[8])+1e-6)
            write(stored,replace(original,split(original,'\n')[10]=>join(row,',')))
            @test !first(rescore(path))
            write(stored,original)
            units = joinpath(base(path)*"-results","units.csv")
            kept = read(units,String)
            write(units,replace(kept,",true,"=>",false,";count=1))
            @test !first(rescore(path))
            write(units,kept)
            @test first(rescore(path))
            # Changes that would alter the result or hide where it comes from.
            results = base(path)*"-results"
            function tampered(change,file)
                before = read(file)
                change(file)
                agree,text = rescore(path)
                write(file,before)
                !agree && occursin("DIFFERENT",text)
            end
            frozen = joinpath(results,"frozen.toml")
            @test tampered(f -> rewrite(d -> d["calibration_error"]*=2,f),frozen)
            @test tampered(f -> rewrite(d -> d["half_widths"]./=2,f),frozen)
            @test tampered(f -> rewrite(d -> d["half_widths"]./=2,f),joinpath(results,"summary.toml"))
            @test tampered(f -> write(f,first(split(read(f,String),'\n';limit=2))*"\n"),joinpath(results,"visits.csv"))
            @test tampered(f -> write(f,replace(read(f,String),"assessment 1,scored"=>"assessment 1,unusable: no reason")),units)
            for role in ("development","calibration","assessment")
                @test tampered(f -> write(f,read(f,String)*"\n"),joinpath(dir,"$role-1-1.csv"))
            end
            # A runner that lets the equation read inputs before they arrive, or
            # fits another equation, writes results that agree with each other.
            # Here the plan and its digests are changed instead of the runner.
            lockfile = base(path)*".lock.toml"
            originals = Dict(f => read(f) for f in (path,lockfile,frozen))
            changes = (d -> (d["input_delay"]=1; foreach(c -> c["inputs_back"].+=1,d["candidates"])),
                       d -> foreach(c -> c["degree"]+=1,d["candidates"]))
            for (change,words) in zip(changes,("had not arrived","candidate"))
                rewrite(change,path)
                rewrite(d -> d["plan"]=PS.digest(path),lockfile)
                rewrite(d -> d["lock"]=PS.digest(lockfile),frozen)
                agree,found = rescore(path)
                different = filter(startswith("DIFFERENT"),split(found,'\n'))
                @test !agree && any(contains(words),different)
                foreach(((f,bytes),) -> write(f,bytes),originals)
            end
            @test tampered(f -> rewrite(d -> d["conclusion"]="covers every device",f),joinpath(results,"summary.toml"))
            @test occursin("0 of 12 assessment files were recorded after the lock, 0 were emptied",text)
            @test first(rescore(path))
        end
        # A run that stopped after the opening finishes with the same tables.
        results = base(path)*"-results"
        names = ("forecasts.csv","visits.csv","units.csv","summary.toml")
        complete = Dict(f => read(joinpath(results,f)) for f in names)
        opened = read(base(path)*".opened")
        stop() = (foreach(f -> rm(joinpath(results,f)),names[2:4]);
                  write(joinpath(results,"forecasts.csv"),complete["forecasts.csv"][1:2000]))
        stop()
        @test quiet(() -> PS.run(path)).hits == r.hits
        @test all(f -> read(joinpath(results,f)) == complete[f],names) && read(base(path)*".opened") == opened
        # Not with another band, and not with another recording.
        stop()
        frozen = joinpath(results,"frozen.toml")
        band_file = read(frozen)
        rewrite(d -> d["calibration_error"]*=1.01,frozen)
        @test_throws r"band" quiet(() -> PS.run(path))
        write(frozen,band_file)
        late = joinpath(dir,"assessment-1-1.csv")
        kept = read(late)
        write(late,"")
        @test_throws r"already opened" quiet(() -> PS.run(path))
        write(late,kept)
        @test quiet(() -> PS.run(path)).hits == r.hits
        @test_throws r"already opened" quiet(() -> PS.run(path))
        # Two files that trade places change which unit is covered.
        a,b = joinpath(dir,"assessment-1-1.csv"),joinpath(dir,"assessment-2-1.csv")
        swap() = (mv(a,a*".x"); mv(b,a); mv(a*".x",b))
        stop()
        swap()
        @test_throws r"already opened" quiet(() -> PS.run(path))
        swap()
        # A stop can leave no equation, an empty summary, or no marker next to the plan.
        model = read(joinpath(results,"model.toml"))
        for damage in (() -> rm(joinpath(results,"model.toml")),() -> write(joinpath(results,"summary.toml"),""))
            damage()
            @test quiet(() -> PS.run(path)).hits == r.hits
            @test read(joinpath(results,"model.toml")) == model && all(f -> read(joinpath(results,f)) == complete[f],names)
            stop()
        end
        # The number of BLAS threads does not stop the finish.
        threads = BLAS.get_num_threads()
        BLAS.set_num_threads(4)
        @test quiet(() -> PS.run(path)).hits == r.hits
        @test BLAS.get_num_threads() == 4
        BLAS.set_num_threads(threads)
        # The assessment opens once, even after the results are deleted.
        rm(base(path)*"-results";recursive=true)
        @test_throws ArgumentError quiet(() -> PS.run(path))
    end
end

@testset "Changes after the lock stop the study before the assessment" begin
    lockfile(path) = base(path)*".lock.toml"
    changes = ((path,dir) -> rewrite(d -> d["horizon"]=2,path),
               (path,dir) -> write(joinpath(dir,"calibration-1-1.csv"),"time_s,drive_V,speed_rad_s\n0,0,0\n"),
               (path,dir) -> cp(joinpath(dir,"assessment-3-1.csv"),joinpath(dir,"assessment-2-1.csv");force=true),
               (path,dir) -> rewrite(d -> d["package"]="0",lockfile(path)),
               (path,dir) -> rewrite(d -> d["runner"]="0",lockfile(path)),
               (path,dir) -> rewrite(d -> d["julia"]="1.0.0",lockfile(path)))
    for change in changes
        example() do path,dir
            quiet(() -> PS.lock(path))
            change(path,dir)
            refusal(() -> PS.run(path),path)
        end
    end
end

@testset "Copies are not new units" begin
    # Copies known at the lock.
    example() do path,dir
        cp(joinpath(dir,"development-1-1.csv"),joinpath(dir,"assessment-1-1.csv");force=true)
        @test occursin("same content",refusal(() -> PS.lock(path),path))
    end
    # Copies that arrive after the lock.
    example() do path,dir
        late = joinpath(dir,"assessment-1-1.csv")
        rm(late)
        quiet(() -> PS.lock(path))
        cp(joinpath(dir,"calibration-1-1.csv"),late)
        @test occursin("same content",refusal(() -> PS.run(path),path))
    end
end

@testset "An opened assessment stays spent under a new plan" begin
    example() do path,dir
        quiet(() -> PS.lock(path))
        quiet(() -> PS.run(path))
        second = joinpath(dir,"plan2.toml")
        cp(path,second)
        rewrite(d -> d["scales"]=[2.0],second)
        @test occursin("already opened",refusal(() -> PS.lock(second),second))
        # Also from another folder that points at the same recordings.
        other = mkpath(joinpath(dir,"other"))
        third = joinpath(other,"plan3.toml")
        cp(path,third)
        rewrite(d -> foreach(r -> r["file"]=joinpath("..",r["file"]),d["records"]),third)
        @test occursin("already opened",refusal(() -> PS.lock(third),third))
        # Units that fitted or calibrated one study cannot judge the next.
        for role in ("development","calibration")
            fourth = joinpath(dir,"plan-$role.toml")
            cp(path,fourth)
            rewrite(fourth) do d
                d["level"] = "1/2"
                for r in d["records"]
                    r["role"] = get(Dict(role => "assessment","assessment" => role),r["role"],r["role"])
                end
            end
            @test occursin("already used",refusal(() -> PS.lock(fourth),fourth))
        end
    end
end

@testset "A marker that cannot be written leaves the assessment closed" begin
    example() do path,dir
        rewrite(path) do d
            for r in d["records"]
                r["role"] == "assessment" || continue
                mv(joinpath(dir,r["file"]),joinpath(mkpath(joinpath(dir,"raw")),r["file"]))
                r["file"] = joinpath("raw",r["file"])
            end
        end
        quiet(() -> PS.lock(path))
        # A folder in the place of the marker makes writing fail on every system.
        blocked = joinpath(dir,"raw",basename(base(path))*"-"*PS.digest(path)[1:16]*".opened")
        mkdir(blocked)
        @test occursin("Nothing was opened",refusal(() -> PS.run(path),path))
        # The calibrated band must not guide a new plan on the same units.
        @test isempty(readdir(base(path)*"-results"))
        rm(blocked)
        @test quiet(() -> PS.run(path)).planned == 6
        @test isfile(blocked) && isfile(base(path)*".opened")
    end
end

@testset "A stop between two markers can be finished" begin
    example() do path,dir
        rewrite(path) do d
            for r in d["records"]
                r["role"] == "assessment" || continue
                mv(joinpath(dir,r["file"]),joinpath(mkpath(joinpath(dir,"raw")),r["file"]))
                r["file"] = joinpath("raw",r["file"])
            end
        end
        quiet(() -> PS.lock(path))
        r = quiet(() -> PS.run(path))
        rm(base(path)*".opened")
        rm(joinpath(base(path)*"-results","summary.toml"))
        @test quiet(() -> PS.run(path)).hits == r.hits
        @test isfile(base(path)*".opened")
        @test first(rescore(path))
        @test_throws r"already opened" quiet(() -> PS.run(path))
        @test isempty([f for (_,_,files) in walkdir(dir) for f in files if endswith(f,".part")])
    end
end

# Nothing here can cut the power, so the files are put as a stop would leave them.
struct Half end
Base.write(io::IO,::Half) = (write(io,"half"); error("stopped while writing"))
@testset "A stop at any moment and damaged files" begin
    mktempdir() do dir
        file = PS.write_whole(joinpath(dir,"a.toml"),"before")
        @test_throws ErrorException PS.write_whole(file,Half())
        @test read(file,String) == "before" && readdir(dir) == ["a.toml"]
    end
    example() do path,dir
        rewrite(path) do d
            for r in d["records"]
                r["role"] == "assessment" || continue
                mv(joinpath(dir,r["file"]),joinpath(mkpath(joinpath(dir,"raw")),r["file"]))
                r["file"] = joinpath("raw",r["file"])
            end
        end
        quiet(() -> PS.lock(path))
        out = mkpath(base(path)*"-results")
        # The equation and the band are stored before any marker.
        for name in ("model.toml","frozen.toml")
            mkdir(joinpath(out,name))
            @test_throws Exception quiet(() -> PS.run(path))
            @test isempty([f for (_,_,files) in walkdir(dir) for f in files if endswith(f,".opened")])
            rm(joinpath(out,name);force=true)
        end
        r = quiet(() -> PS.run(path))
        markers = [PS.marker(PS.Plan(path),d,PS.digest(path)) for d in PS.folders(PS.Plan(path))]
        order = [joinpath.(out,("model.toml","frozen.toml"))...;markers;joinpath.(out,("forecasts.csv","visits.csv","units.csv","summary.toml"))...]
        complete = read.(order)
        function stop_after(n,half)
            for (i,(f,bytes)) in enumerate(zip(order,complete))
                i <= n ? write(f,bytes) : rm(f;force=true)
            end
            half && write(order[n+1]*(endswith(order[n+1],".csv") ? "" : ".part"),complete[n+1][1:end÷2])
        end
        for n in 0:7, half in (false,true)
            stop_after(n,half)
            @test quiet(() -> PS.run(path)).hits == r.hits
            @test all(i -> read(order[i]) == complete[i],[1,2,5,6,7,8]) && all(isfile,markers)
        end
        # A power cut can empty a file or fill it with zeros. The message names it.
        for i in 1:4, damage in (UInt8[],zeros(UInt8,300))
            stop_after(4,true)
            write(order[i],damage)
            message = try quiet(() -> PS.run(path)); "" catch err; err isa ArgumentError ? err.msg : "" end
            @test occursin(basename(order[i]),message) && occursin("damaged",message)
        end
        # A finished study does not write its tables again, so it must name a damaged one.
        for i in (1,2,5:length(order)-1...), damage in (UInt8[],zeros(UInt8,300),complete[i][1:end÷2],nothing)
            foreach(write,order,complete)
            isnothing(damage) ? rm(order[i]) : write(order[i],damage)
            message = try quiet(() -> PS.run(path)); "" catch err; err isa ArgumentError ? err.msg : "" end
            named = occursin(basename(order[i]),message) && occursin(isnothing(damage) ? "missing" : "damaged",message)
            # Half a table that ends with a whole line looks complete. The second program sees it.
            @test named || !isnothing(damage) && i > 2 && !isempty(damage) && last(damage) == UInt8('\n')
            agree,text = rescore(path)
            isnothing(PYTHON) || @test !agree && occursin("DIFFERENT",text) && !occursin("Traceback",text)
        end
        foreach(write,order,complete)
        @test occursin("already opened",try quiet(() -> PS.run(path)); "" catch err; err.msg end)
        # The way out that the page gives. The lock leaves only one possible result.
        rm(out;recursive=true)
        foreach(rm,markers)
        quiet(() -> PS.run(path))
        @test all(i -> read(order[i]) == complete[i],[1,2,5,6,7,8])
        write(base(path)*".lock.toml","")
        message = try quiet(() -> PS.run(path)); "" catch err; err.msg end
        @test occursin("plan.lock.toml",message) && occursin("damaged",message)
    end
end

@testset "Git keeps the bytes that the lock describes" begin
    example() do path,dir
        quiet(() -> PS.lock(path))
        @test "* -text" in readlines(joinpath(dir,".gitattributes"))
    end
    example() do path,dir
        write(joinpath(dir,".gitattributes"),"*.png binary")
        quiet(() -> PS.lock(path))
        @test readlines(joinpath(dir,".gitattributes")) == ["*.png binary","* -text"]
    end
    # The last matching rule wins, so the line must come last.
    example() do path,dir
        write(joinpath(dir,".gitattributes"),"* -text\n*.csv text eol=crlf\n# end\n\n")
        quiet(() -> PS.lock(path))
        @test readlines(joinpath(dir,".gitattributes"))[end] == "* -text"
        before = read(joinpath(dir,".gitattributes"))
        PS.keep_bytes(PS.Plan(path))
        @test read(joinpath(dir,".gitattributes")) == before
    end
end

@testset "Plans with the same name do not hide each other's opened recordings" begin
    mktempdir() do root
        data = mkpath(joinpath(root,"data"))
        make(folder,seed) = begin
            path = quiet(() -> PS.demo(joinpath(root,folder);units=(3,9,6),samples=40,seed))
            rewrite(path) do d
                for r in d["records"]
                    mv(joinpath(root,folder,r["file"]),joinpath(data,folder*r["file"]))
                    r["file"] = joinpath("..","data",folder*r["file"])
                end
            end
            path
        end
        first_plan,second_plan = make("a",1),make("b",2)
        for path in (first_plan,second_plan)
            quiet(() -> (PS.lock(path); PS.run(path)))
        end
        @test count(endswith(".opened"),readdir(data)) == 2
        third = joinpath(mkpath(joinpath(root,"c")),"plan.toml")
        cp(first_plan,third)
        @test occursin("already opened",refusal(() -> PS.lock(third),third))
    end
end

@testset "A run needs every visit or an empty file in its place" begin
    example() do path,dir
        for name in ("assessment-1-1.csv","assessment-1-2.csv")
            rm(joinpath(dir,name))
        end
        quiet(() -> PS.lock(path))
        @test occursin("assessment-1-1.csv",refusal(() -> PS.run(path),path))
        foreach(name -> write(joinpath(dir,name),""),("assessment-1-1.csv","assessment-1-2.csv"))
        r = quiet(() -> PS.run(path))
        @test (r.judged,r.planned) == (5,6)
    end
end

# A broken export must cost nothing. It is named before the lock and again
# before the opening, for both roles and without a value from the file.
@testset "Files that cannot be read stop the study before the opening" begin
    damages = (lines -> "\n\n\n",lines -> zeros(UInt8,200),lines -> UInt8[(37i)%256 for i in 1:400],
               lines -> join([lines[1:20];"0.95,NaN,1.0";lines[22:end]],'\n'),lines -> join(lines[1:20],'\n'),
               lines -> replace(join(lines,'\n'),"\n0.05,"=>"\n0.06,"),lines -> replace(join(lines,'\n'),','=>';'))
    for role in ("calibration","assessment")
        example() do path,dir
            file = joinpath(dir,"$role-2-1.csv")
            good = read(file)
            for damage in damages
                write(file,damage(readlines(IOBuffer(good))))
                text = spoken(() -> PS.check(path))
                @test occursin("$role-2-1.csv",text) && !occursin("NaN",text)
                @test occursin("$role-2-1.csv",refusal(() -> PS.lock(path),path))
                write(file,good)
            end
            quiet(() -> PS.lock(path))
        end
    end
    # Files recorded after the lock can still be repaired.
    example() do path,dir
        files = filter(startswith("assessment"),readdir(dir))
        good = Dict(f => read(joinpath(dir,f)) for f in files)
        foreach(f -> rm(joinpath(dir,f)),files)
        quiet(() -> PS.lock(path))
        for f in files
            write(joinpath(dir,f),replace(String(copy(good[f])),','=>';'))
        end
        @test occursin("assessment-1-1.csv",spoken(() -> PS.check(path)))
        @test occursin("assessment-1-1.csv",refusal(() -> PS.run(path),path))
        foreach(f -> write(joinpath(dir,f),good[f]),files)
        @test quiet(() -> PS.run(path)).judged == 6
    end
end

# Change one result file, ask the second program, and restore the file.
function noticed(change,path,name)
    file = joinpath(base(path)*"-results",name)
    before = read(file)
    change(file)
    agree,text = rescore(path)
    write(file,before)
    !agree && occursin("DIFFERENT",text)
end
function column(file,name,change)
    lines = split.(readlines(file),',')
    i = findfirst(==(name),lines[1])
    write(file,join([join(lines[1],',');[join([k == i && !isempty(x) ? string(change(number(x))) : x for (k,x) in enumerate(l)],',') for l in lines[2:end]]],'\n')*"\n")
end
# Every number of the results, changed by a part in a thousand of itself.
function every_number_is_checked(path,channel="speed_rad_s")
    more = x -> 1.001x
    for (name,file) in (("forecast","forecasts.csv"),("measured","forecasts.csv"),("last_value","forecasts.csv"),("score","units.csv"),
                        (("model_rmse","last_value_rmse","model_p99","last_value_p99") .=> "units.csv")...,
                        (("model_rmse","last_value_rmse","model_p99","last_value_p99") .=> "visits.csv")...)
        @test noticed(f -> column(f,name,more),path,file)
    end
    @test noticed(f -> rewrite(d -> d["calibration_error"]*=1.001,f),path,"frozen.toml")
    @test noticed(f -> rewrite(d -> d["half_widths"].*=1.001,f),path,"frozen.toml")
    @test noticed(f -> rewrite(d -> d["half_widths"].*=1.001,f),path,"summary.toml")
    @test noticed(f -> rewrite(d -> d["rmse_difference_$channel"].*=1.001,f),path,"summary.toml")
    foreach(x -> (@test noticed(f -> rewrite(d -> d["rmse_difference_$channel"]=x,f),path,"summary.toml")),(0.0,Float64[]))
end
function agrees(path)
    agree,text = rescore(path)
    agree || println(text)
    @test agree
    text
end
function scale_column!(file,k,change)
    lines = split.(readlines(file),',')
    write(file,join([join(lines[1],',');[join([i == k ? string(change(j,number(x))) : x for (i,x) in enumerate(l)],',') for (j,l) in enumerate(lines[2:end])]],'\n'))
end

# The second program must notice the same changes in any unit, also if the plan
# leaves the scale at 1, and say how much the lock could not know.
isnothing(PYTHON) || @testset "Small numbers and late recordings in the second program" begin
    example() do path,dir
        foreach(f -> scale_column!(f,3,(_,x) -> 1e-10x),filter(endswith(".csv"),readdir(dir;join=true)))
        late = Dict(f => read(joinpath(dir,f)) for f in ("assessment-1-1.csv","assessment-1-2.csv"))
        foreach(f -> rm(joinpath(dir,f)),keys(late))
        quiet(() -> PS.lock(path))
        foreach(f -> write(joinpath(dir,f),late[f]),keys(late))
        write(joinpath(dir,"assessment-2-1.csv"),"")
        quiet(() -> PS.run(path))
        @test occursin("2 of 12 assessment files were recorded after the lock, 1 were emptied",agrees(path))
        every_number_is_checked(path)
    end
end

# Terms of a cubic nearly cancel when neighbouring samples are almost equal. The
# two programs then differ by more than rounding of the result alone.
isnothing(PYTHON) || @testset "A cubic of a slow signal in the second program" begin
    mktempdir() do root
        path = quiet(() -> PS.demo(joinpath(root,"study");units=(6,9,6),samples=300))
        dir = dirname(path)
        for (i,f) in enumerate(filter(endswith(".csv"),readdir(dir;join=true)))
            rng,y,u = PS.Xoshiro(i),0.0,0.0
            lines = ["time_s,drive_V,speed_rad_s"]
            for k in -300:299
                k < 0 || push!(lines,"$(0.05k),$u,$y")
                y,u = 0.99y+0.01*(u+0.1u^2)+(k < 0 ? 0.0 : 1e-6randn(rng)),0.999u+0.04randn(rng)
            end
            write(f,join(lines,'\n'))
        end
        rewrite(d -> d["candidates"]=[Dict("name" => "cubic","outputs_back" => [0,1],"inputs_back" => [0,1],"degree" => 3)],path)
        quiet(() -> (PS.lock(path); PS.run(path)))
        # The case is hard: the sum loses more than nine of sixteen digits.
        saved = only(TOML.parsefile(joinpath(base(path)*"-results","model.toml"))["model"]["equations"])
        @test saved["condition"] > 1e9
        agrees(path)
        every_number_is_checked(path)
    end
end

# Without noise every error is rounding, and only the margin gives the band a width.
# It covers every unit, and both programs agree.
isnothing(PYTHON) || @testset "A plant without noise in the second program" begin
    example() do path,dir
        for (i,f) in enumerate(filter(endswith(".csv"),readdir(dir;join=true)))
            rng,y = PS.Xoshiro(i),0.0
            lines = ["time_s,drive_V,speed_rad_s"]
            for k in 0:39
                u = randn(rng)
                push!(lines,"$(0.05k),$u,$y")
                y = 0.8y+0.4u
            end
            write(f,join(lines,'\n'))
        end
        rewrite(d -> (d["horizon"]=1; pop!(d["candidates"])),path)
        quiet(() -> (PS.lock(path); PS.run(path)))
        frozen = TOML.parsefile(joinpath(base(path)*"-results","frozen.toml"))
        @test frozen["calibration_error"] < 1e-13 && 1e-13 < only(frozen["half_widths"]) < 1e-10
        @test summary(path)["planned"]["covered"] == 6
        # The band is about as wide as the rounding of the forecasts, and no unit is open.
        @test !occursin("could not be checked",agrees(path))
    end
end

# An instrument that writes 9.9e37 for an overload must not hide other changes.
isnothing(PYTHON) || @testset "One extreme reading in the second program" begin
    for (reading,at,limit) in ((9.9e37,20,1e3),(9.9e37,40,1e3),(5e3,20,1e3),(9.9e37,20,1e30))
        example() do path,dir
            rewrite(d -> d["limit"]=limit,path)
            scale_column!(joinpath(dir,"assessment-5-1.csv"),3,(j,x) -> j == at ? reading : x)
            quiet(() -> (PS.lock(path); PS.run(path)))
            r = [x for x in table(path) if x["unit"] == "assessment 5"][1]
            @test r["covered"] == "false"
            # The output says so if rounding could hide a change, and only then.
            @test occursin("rounding could hide a change",agrees(path)) == (reading > 1e37)
            @test noticed(f -> rewrite(d -> d["calibration_error"]*=1.001,f),path,"frozen.toml")
            others = f -> begin
                lines = readlines(f)
                i = findfirst(startswith("assessment 1,"),lines)
                l = split(lines[i],',')
                l[8] = string(1.001number(l[8]))
                lines[i] = join(l,',')
                write(f,join(lines,'\n')*"\n")
            end
            @test noticed(others,path,"forecasts.csv")
        end
    end
end

# With a coarse sensor several units have the error that sets the band, from the same
# readings or, in an equation with many terms, from others. All of them are covered.
isnothing(PYTHON) || @testset "Units exactly at the edge of the band" begin
    function thermostat(file,rng)
        level,on,outside = 19+2rand(rng),false,5+2randn(rng)
        gain,lines = 0.35*(1+0.05randn(rng)),["time_s,drive_V,speed_rad_s"]
        for k in -50:119
            on = level < 19.5 || (level <= 20.5 && on)
            k < 0 || push!(lines,"$(0.05k),$(Float64(on)),$(round(level/0.5)*0.5)")
            level += gain*on-0.012*(level-outside)+0.02randn(rng)
        end
        write(file,join(lines,'\n'))
    end
    # At degree 3 different readings have the same error up to rounding. The output listed
    # twice has two equal errors at every target.
    for (seed,scale,degree,twice) in ((2,1.0,1,false),(12,2.7,1,false),(14,1.7,1,false),
                                      (6,1.0,3,false),(7,1.0,3,false),(8,1.0,3,false),(2,1.0,1,true),(6,0.3,1,true))
        example(;units=(4,19,30)) do path,dir
            foreach(((i,f),) -> thermostat(f,PS.Xoshiro(1000seed+i)),enumerate(filter(endswith(".csv"),readdir(dir;join=true))))
            rewrite(path) do d
                d["samples"],d["scales"],d["candidates"] = 120,[scale],d["candidates"][1:1]
                only(d["candidates"])["degree"] = degree
                twice || return
                foreach(((k,v),) -> push!(d[k],v),("outputs" => "fahrenheit","output_units" => "F","output_positive" => "warmer","scales" => 1.8scale))
            end
            for f in filter(f -> twice && endswith(f,".csv"),readdir(dir;join=true))
                lines = split.(readlines(f),',')
                write(f,join(["time_s,drive_V,speed_rad_s,fahrenheit";[join([l;string(1.8number(l[3])+32)],',') for l in lines[2:end]]],'\n'))
            end
            quiet(() -> (PS.lock(path); PS.run(path)))
            results = base(path)*"-results"
            frozen = TOML.parsefile(joinpath(results,"frozen.toml"))
            error = frozen["calibration_error"]
            tied = unique(x["unit"] for x in table(path) if isapprox(number(x["score"]),frozen["calibration_error"];rtol=1e-12))
            @test !isempty(tied) && all(x -> x["covered"] == "true",filter(x -> x["unit"] in tied,table(path)))
            @test !occursin("could not be checked",agrees(path))
            # The same study with these units counted as misses, in every table, or with
            # another score.
            s = summary(path)
            inside = PS.covered_range(19,30,9//10)
            units,total = joinpath(results,"units.csv"),joinpath(results,"summary.toml")
            for (covered,new_score,word) in ((false,error,"covered"),(false,(1+1e-9)error,"covered"),(true,(1+1e-9)error,"another score"))
                hits = s["planned"]["covered"]-(covered ? 0 : length(tied))
                kept = read(units),read(total)
                write(units,join([(l=split(line,','); l[1] in tied && (l[3]=string(covered); l[4]=string(new_score)); join(l,',')) for line in readlines(units)],'\n')*"\n")
                rewrite(total) do d
                    for key in ("planned","judged")
                        d[key]["covered"],d[key]["interval_95"] = hits,collect(PS.binomial_interval(hits,30))
                    end
                    d["inside_that_range"] = inside[1] <= hits <= inside[2]
                end
                agree,text = rescore(path)
                @test !agree && occursin("$(first(tied)): $word",text)
                foreach(write,(units,total),kept)
            end
        end
    end
    # A sensor that never changes gives coefficients of 0 and a band without width. The
    # inputs differ from unit to unit then, but they do not enter the forecast.
    example() do path,dir
        foreach(f -> scale_column!(f,3,(_,x) -> 20.5),filter(endswith(".csv"),readdir(dir;join=true)))
        quiet(() -> (PS.lock(path); PS.run(path)))
        @test summary(path)["half_widths"] ≈ [1e-12*20.5] rtol=1e-15
        @test summary(path)["planned"]["covered"] == 6
        @test !occursin("could not be checked",agrees(path))
    end
    # Rounding at this size cannot be squared, although every error is zero.
    example() do path,dir
        foreach(f -> scale_column!(f,3,(_,x) -> 1e300),filter(endswith(".csv"),readdir(dir;join=true)))
        rewrite(d -> d["limit"]=1e301,path)
        quiet(() -> (PS.lock(path); PS.run(path)))
        @test summary(path)["units_in_rmse_comparison"] == 6
        agrees(path)
    end
end

# A valve that reads 0 or 1. Different readings give the same error up to rounding, so
# without the margin some of these units would miss. An offset adds rounding, and the
# margin grows with it, also if only every third recording has the offset and most readings are small.
@testset "Errors that differ in the last digit" begin
    function valve(file,rng,offset)
        x,command,lines = 0.0,0.0,["time_s,drive_V,speed_rad_s"]
        for k in 0:99
            k%10 == 0 && (command = Float64(rand(rng,-1:1)))
            x = clamp(x+0.15command+0.05randn(rng),-0.2,1.2)
            push!(lines,"$(0.05k),$command,$(offset+Int(x > 0.5))")
        end
        write(file,join(lines,'\n'))
    end
    # Which of the equal errors is the largest depends on the computer. The test of a unit
    # within rounding of the edge checks the margin itself.
    ties = 0
    for seed in (18,27), offset in (i -> 0,i -> 2^23,i -> 2^23*(i%3 == 0))
        example(;units=(4,19,30)) do path,dir
            foreach(((i,f),) -> valve(f,PS.Xoshiro(1000seed+i),offset(i)),enumerate(filter(endswith(".csv"),readdir(dir;join=true))))
            rewrite(path) do d
                d["samples"],d["horizon"],d["limit"],d["candidates"] = 100,2,1e9,d["candidates"][1:1]
                merge!(only(d["candidates"]),Dict("degree" => 3,"outputs_back" => [0]))
            end
            r = quiet(() -> (PS.lock(path); PS.run(path)))
            error = TOML.parsefile(joinpath(base(path)*"-results","frozen.toml"))["calibration_error"]
            tied = filter(x -> isapprox(x.score,error;rtol=1e-8),r.results)
            @test all(x -> x.covered && all(v -> v.inside,x.visits),tied)
            ties += length(tied)
            isnothing(PYTHON) || @test verdict(path)[1] == 0
        end
    end
    @test ties > 20
end

# The last reading of a visit enters no forecast. Placed one half width from its own
# forecast, only rounding decides whether that unit is covered.
isnothing(PYTHON) || @testset "A unit within rounding of the edge" begin
    example() do path,dir
        quiet(() -> (PS.lock(path); PS.run(path)))
        width = only(summary(path)["half_widths"])
        # A unit that is covered whatever happens at its last reading.
        unit = first(x["unit"] for x in table(path) if x["covered"] == "true")
        hits = summary(path)["planned"]["covered"]
        last_ = [x for x in table(path,"forecasts") if x["unit"] == unit][36]
        at = number(last_["forecast"])
        @test last_["target"] == "40"
        for (shift,covered) in ((-1e-15,true),(1e-15,false))
            rm(base(path)*"-results";recursive=true)
            foreach(rm,(base(path)*".lock.toml",base(path)*".opened"))
            scale_column!(joinpath(dir,last_["file"]),3,(j,x) -> j == 40 ? at-width*(1+shift) : x)
            quiet(() -> (PS.lock(path); PS.run(path)))
            @test only(summary(path)["half_widths"]) == width
            @test summary(path)["planned"]["covered"] == hits-!covered
            code,text = verdict(path)
            @test code == 2 && !occursin("DIFFERENT",text)
            @test occursin("the coverage of 1 units could not be checked",text)
            @test occursin("Counted either way, $(hits-1) to $hits of 6",text)
        end
    end
end

# Each output has its own margin. A leak that stays zero is counted in
# amperes next to a temperature, and its scale must not change that band.
@testset "Two outputs of very different size" begin
    widths = map((1.0,1e-12)) do scale
        example() do path,dir
            rewrite(path) do d
                foreach(((k,v),) -> push!(d[k],v),("outputs" => "leak_A","output_units" => "A","output_positive" => "out of the tank","scales" => scale))
            end
            for f in filter(endswith(".csv"),readdir(dir;join=true))
                lines = readlines(f)
                # One unit leaks at the end, by ten times its scale. Its speed is not touched.
                leak = [startswith(basename(f),"assessment-2-2") && k == 40 ? 10scale : 0.0 for k in 1:40]
                write(f,join([lines[1]*",leak_A";lines[2:end] .* "," .* string.(leak)],'\n'))
            end
            text = spoken(() -> (PS.lock(path); PS.run(path)))
            shown = [PS.@sprintf("%.4g",w) for w in summary(path)["half_widths"]]
            @test occursin("Half width of the band: speed_rad_s $(shown[1]) rad/s, leak_A $(shown[2]) A\n",text)
            leaking = [x for x in table(path,"forecasts") if x["unit"] == "assessment 2" && x["output"] == "speed_rad_s"]
            @test maximum(abs(number(x["forecast"])-number(x["measured"])) for x in leaking) < summary(path)["half_widths"][1]
            @test [x["unit"] for x in table(path) if x["covered"] == "true" && x["output"] == "leak_A"] == "assessment " .* ["3","5","6"]
            if !isnothing(PYTHON)
                agrees(path)
                # Every row counts, also those of the second output, and no width may be added.
                @test noticed(path,"units.csv") do f
                    lines = readlines(f)
                    i = findfirst(l -> startswith(l,"assessment 3,") && occursin(",leak_A,",l),lines)
                    lines[i] = replace(lines[i],",true," => ",false,")
                    write(f,join(lines,'\n')*"\n")
                end
                both = joinpath.(base(path)*"-results",("frozen.toml","summary.toml"))
                kept = read.(both)
                foreach(f -> rewrite(d -> push!(d["half_widths"],1.0),f),both)
                @test occursin("the half widths are",rescore(path)[2])
                write.(both,kept)
            end
            summary(path)["half_widths"]
        end
    end
    @test widths[1][1] == widths[2][1] && widths[1][2] ≈ 1e12widths[2][2]
end

# The same equation with another scaling gives the same forecasts. It must not give another
# band, and the scaling must be the one of the development records.
isnothing(PYTHON) || @testset "The band does not depend on the scaling of the equation" begin
    example() do path,dir
        rewrite(d -> pop!(d["candidates"]),path)
        quiet(() -> (PS.lock(path); PS.run(path)))
        model = joinpath(base(path)*"-results","model.toml")
        rewrite(model) do d
            equation = only(d["model"]["equations"])
            for (i,t) in enumerate(equation["terms"])
                equation["coefficients"][i] *= 2.0^(t["kind"] == "y" ? 0 : -30)
            end
            d["scaling"]["yscale"] .*= 2.0^30
        end
        text = rescore(path)[2]
        @test occursin("ycenter or yscale does not follow",text) && occursin(r"\n1 differences",text)
        frozen,total = joinpath.(base(path)*"-results",("frozen.toml","summary.toml"))
        foreach(f -> rewrite(d -> d["half_widths"].+=1e-9*2.0^30,f),(frozen,total))
        @test occursin("the half widths are",rescore(path)[2])
    end
    # The same for an input. The equation stays the same in physical units.
    example() do path,dir
        rewrite(d -> pop!(d["candidates"]),path)
        quiet(() -> (PS.lock(path); PS.run(path)))
        agrees(path)
        rewrite(joinpath(base(path)*"-results","model.toml")) do d
            equation = only(d["model"]["equations"])
            for (i,t) in enumerate(equation["terms"])
                t["kind"] == "u" && (equation["coefficients"][i] *= 2)
            end
            d["scaling"]["uscale"] .*= 2
        end
        text = rescore(path)[2]
        @test occursin("ucenter or uscale does not follow",text) && occursin(r"\n1 differences",text)
    end
    text = python("""
        from random import Random
        ordinary = [Random(1).gauss(20, 3) + i % 7 for i in range(1000)]
        mean = q.math.fsum(ordinary) / 1000
        spread = q.math.sqrt(q.math.fsum((v - mean) ** 2 for v in ordinary) / 1000)
        level = [1e9 + (i % 2) * 2.0**-20 for i in range(10)]
        for case in ((ordinary, mean, spread), (ordinary, mean * (1 + 1e-10), spread), (ordinary, mean, spread * (1 + 1e-8)), (ordinary, 0.0, 1.0),
                     ([5.0] * 9, 5.0, 1), ([5.0] * 9, 5.0, 2.0), ([5.0] * 9, 5.1, 1.0), ([0.0] * 9, 0.0, 1.0),
                     (level, 1e9, 1.0), ([1.7e308, -1.7e308], 0.0, 1.7e308)):
            print(q.standardized(*case))
        """)
    @test split(text) == ["True","False","False","False","True","False","False","True","True","True"]
end

# A weak design is saved with two more entries for each equation, as format 2.
isnothing(PYTHON) || @testset "Both formats of the equation in the second program" begin
    example() do path,dir
        quiet(() -> (PS.lock(path); PS.run(path)))
        model = joinpath(base(path)*"-results","model.toml")
        @test TOML.parsefile(model)["model"]["schema_version"] == 1
        extend(d) = foreach(e -> (e["rank_range"]=[e["rank"],e["rank"]]; e["warnings"]=["ill_conditioned"]),d["model"]["equations"])
        @test noticed(f -> rewrite(extend,f),path,"model.toml")
        @test noticed(f -> rewrite(d -> d["model"]["schema_version"]=2,f),path,"model.toml")
        rewrite(d -> (extend(d); d["model"]["schema_version"]=2),model)
        agrees(path)
    end
end

# A redirected output may not know the letters of a name.
isnothing(PYTHON) || @testset "Names outside the code page of the output" begin
    example() do path,dir
        rewrite(d -> foreach(r -> r["unit"]=replace(r["unit"],"assessment" => "Gerät Ω"),d["records"]),path)
        quiet(() -> (PS.lock(path); PS.run(path)))
        column(joinpath(base(path)*"-results","units.csv"),"score",x -> 2x)
        code,text = withenv(() -> verdict(path),"PYTHONIOENCODING" => "ascii")
        @test code == 1 && occursin("Ger\\xe4t \\u03a9 1: another score",text)
    end
end

# Some loggers write the largest double for "no value". Its square is infinite, so
# a unit can have every forecast and no finite RMSE. The run must still finish.
@testset "Readings too large to square" begin
    fir(d) = foreach(c -> c["outputs_back"]=Int[],d["candidates"])
    for (role,reading,at,column,change) in (("assessment",floatmax(),40,3,identity),("assessment",-1e160,40,3,identity),
            ("assessment",floatmax(),20,3,fir),("assessment",-floatmax(),20,2,identity),("assessment",nextfloat(0.0),40,3,identity),
            # Divided by this scale the error is infinite. Every forecast exists all the same.
            ("assessment",floatmax(),40,3,d -> d["scales"]=[0.5]),
            ("calibration",floatmax(),40,3,d -> d["level"]="1/2"),("development",1e150,40,3,d -> d["limit"]=1e155))
        example() do path,dir
            rewrite(change,path)
            scale_column!(joinpath(dir,"$role-2-1.csv"),column,(j,x) -> j == at ? reading : x)
            quiet(() -> PS.lock(path))
            text = spoken(() -> PS.run(path))
            @test isfile(joinpath(base(path)*"-results","summary.toml"))
            infinite = column == 3 && role == "assessment" && abs(reading) > 1
            scored = [x for x in table(path) if x["status"] == "scored"]
            @test summary(path)["units_in_rmse_comparison"] == length(scored)-infinite
            @test infinite == occursin("and 1 with an infinite RMSE",text)
            overflows = infinite && only(PS.Plan(path)["scales"]) < 1
            infinite && @test all(x -> (x["score"] == "Inf") == overflows,filter(x -> x["unit"] == "assessment 2",scored))
            infinite && @test "assessment 2" in getindex.(scored,"unit") && all(x -> x["covered"] == "false",filter(x -> x["unit"] == "assessment 2",scored))
            isnothing(PYTHON) || agrees(path)
            isnothing(PYTHON) || @test noticed(f -> rewrite(d -> d["units_in_rmse_comparison"]+=1,f),path,"summary.toml")
        end
    end
end

@testset "An error too large for a finite band" begin
    example() do path,dir
        scale_column!(joinpath(dir,"calibration-2-1.csv"),3,(j,x) -> j == 40 ? floatmax() : x)
        quiet(() -> PS.lock(path))
        @test occursin("no finite band",refusal(() -> PS.run(path),path))
        @test !isfile(joinpath(base(path)*"-results","frozen.toml"))
    end
end

# A forecast exactly at the limit counts, as it does if a tank is full. Only at a
# billionth above the limit does rounding decide.
isnothing(PYTHON) || @testset "Forecasts at the limit" begin
    open = 0
    for seed in 1:3, role in ("calibration","assessment")
        example(;seed) do path,dir
            rewrite(d -> d["level"]="1/2",path)
            quiet(() -> (PS.lock(path); PS.run(path)))
            model = load_model(joinpath(base(path)*"-results","model.toml"))
            records = [PS.load(PS.Plan(path),x) for x in PS.rows(PS.Plan(path),role)]
            top = maximum(abs(forecast(model,d;origin=o).values[1]) for d in records for o in 2:37)
            for limit in (top,prevfloat(top),top/(1+1e-9))
                rm(base(path)*"-results";recursive=true)
                foreach(rm,(base(path)*".lock.toml",base(path)*".opened"))
                rewrite(d -> d["limit"]=limit,path)
                quiet(() -> (PS.lock(path); PS.run(path)))
                if limit >= prevfloat(top)
                    role == "assessment" && @test !any(==("forecast failed"),getindex.(table(path),"status"))
                    agrees(path)
                else
                    code,text = verdict(path)
                    @test code == (occursin("could not be checked",text) ? 2 : 0) && !occursin("DIFFERENT",text)
                    # It matters only if the unit has no other miss, or if it can set the band.
                    said = occursin("the coverage of 1 units could not be checked",text)
                    @test said == occursin(r"Counted either way, \d+ to \d+ of 6",text)
                    open += said
                end
            end
        end
    end
    @test open >= 1
    # A calibration unit at the limit may have an infinite error. Two bands are then
    # possible, but the one in the results must still be the error of a unit.
    opened = map((3,20271399)) do seed
      example(;seed) do path,dir
        quiet(() -> (PS.lock(path); PS.run(path)))
        model = load_model(joinpath(base(path)*"-results","model.toml"))
        records = [PS.load(PS.Plan(path),x) for x in PS.rows(PS.Plan(path),"calibration")]
        rm(base(path)*"-results";recursive=true)
        foreach(rm,(base(path)*".lock.toml",base(path)*".opened"))
        # Each unit's largest forecast and largest error. Of nine errors the seventh sets the band.
        tops = [maximum(abs(forecast(model,d;origin=o).values[1]) for d in records[2i-1:2i] for o in 2:37) for i in 1:9]
        rewrite(d -> (d["limit"]=maximum(tops)/(1+1e-9); d["level"]="7/10"),path)
        quiet(() -> (PS.lock(path); PS.run(path)))
        code,text = verdict(path)
        frozen,total = joinpath.(base(path)*"-results",("frozen.toml","summary.toml"))
        # That is so if this unit is among the seven best, and the program says it.
        kept = TOML.parsefile(frozen)["calibration_error"]
        errors = sort([maximum(abs(forecast(model,d;origin=o).values[1]-d.y[1,o+3]) for d in records[2i-1:2i] for o in 2:37) for i in 1:9])
        at_limit = maximum(abs(forecast(model,d;origin=o).values[1]-d.y[1,o+3]) for d in records[2argmax(tops)-1:2argmax(tops)] for o in 2:37)
        two = at_limit <= errors[7]
        @test occursin("the band",text) == occursin("the calibration error is",text) == two
        @test !occursin("DIFFERENT",text) && code == (occursin("could not be checked",text) ? 2 : 0)
        # Consistent results with a band that no unit gives, between the two or beyond.
        fitted = [PS.load(PS.Plan(path),x) for x in PS.rows(PS.Plan(path),"development")]
        for error in ((errors[7]+errors[8])/2,1.5kept)
            widths = PS.half_widths(PS.Plan(path),fitted,error)
            rewrite(d -> (d["calibration_error"]=error; d["half_widths"]=widths),frozen)
            rewrite(d -> d["half_widths"]=widths,total)
            @test occursin("the calibration files give the error",rescore(path)[2])
        end
        two
      end
    end
    @test opened == (true,false)
end

# With two outputs, a failed origin has no forecast of either one, and offsets
# without a failed origin keep their scores.
@testset "A failed forecast with two outputs" begin
    example() do path,dir
        for f in filter(endswith(".csv"),readdir(dir;join=true))
            lines = split.(readlines(f),',')
            write(f,join(["time_s,drive_V,speed_rad_s,twice";[join([l;string(2number(l[3])+0.01sin(i))],',') for (i,l) in enumerate(lines[2:end])]],'\n'))
        end
        rewrite(path) do d
            for (k,v) in ("outputs" => "twice","output_units" => "rad/s","output_positive" => "forward","scales" => 2.0)
                push!(d[k],v)
            end
        end
        scale_column!(joinpath(dir,"assessment-5-1.csv"),4,(j,x) -> j == 20 ? 5e3 : x)
        quiet(() -> (PS.lock(path); PS.run(path)))
        failed = [x for x in table(path,"forecasts") if x["file"] == "assessment-5-1.csv" && x["forecast"] == "NaN"]
        @test sort(unique(getindex.(failed,"output"))) == ["speed_rad_s","twice"] && length(failed) == 4
        rows = [x for x in table(path,"visits") if x["file"] == "assessment-5-1.csv"]
        @test sort([x["offset"] for x in rows if isempty(x["model_rmse"])]) == ["0","0","2","2","all","all"]
        isnothing(PYTHON) || agrees(path)
    end
end

# One entry at a time: every column in one row of each kind, and every entry of
# the three TOML files, changed and removed. Prints what the second program misses.
const ONE_BY_ONE = raw"""
import contextlib, io, re
from pathlib import Path
plan = Path(sys.argv[2])

def attempt(path, i, new, what, replaced=1):
    lines = path.read_text(encoding="utf-8").split("\n")
    kept = path.read_bytes()
    path.write_text("\n".join(lines[:i] + new + lines[i + replaced:]), encoding="utf-8", newline="")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            missed = not q.rescore(plan)
    except (Exception, SystemExit):
        missed = False
    path.write_bytes(kept)
    if missed:
        print(path.name, what)

def other(x):
    if x in ("true", "false"):
        return "false" if x == "true" else "true"
    if re.fullmatch(r"-?\d+", x):
        return str(int(x) + 1)
    if re.fullmatch(r"-?[\d.]+(e-?\d+)?", x):
        return repr(float(x) * 1.001 or 0.001)
    return "1.0" if x in ("", "NaN", "Inf") else x + "x"

results = plan.with_name("plan-results")
for name in ("units", "visits", "forecasts"):
    path, kinds = results / f"{name}.csv", {}
    lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    head = lines[0].split(",")
    for i, line in enumerate(lines[1:], 1):
        cells = line.split(",")
        kinds[cells[head.index("status")][:8] if "status" in head else "NaN" in cells] = i, cells
    for kind, (i, cells) in kinds.items():
        for j, x in enumerate(cells):
            attempt(path, i, [",".join([*cells[:j], other(x), *cells[j + 1:]])], f"{head[j]} ({kind})")
    attempt(path, i, [], "last row")
    attempt(path, i, [lines[i]] * 2, "last row twice")
    attempt(path, 1, [lines[2], lines[1]], "order", 2)
for name in ("summary", "frozen", "model"):
    path = results / f"{name}.toml"
    for i, line in enumerate(path.read_text(encoding="utf-8").split("\n")):
        if " = " in line:
            key, value = line.split(" = ", 1)
            attempt(path, i, [], f"{key.strip()} removed")
            for k, m in enumerate(re.finditer(r'"[^"]*"|[-\w.]+', value)):
                x = m[0].strip('"')
                attempt(path, i, [f"{key} = {value[:m.start()]}{m[0].replace(x, other(x)) if x else 1}{value[m.end():]}"], f"{key.strip()} {k + 1}")
    attempt(path, 0, ["extra = 1", *path.read_text(encoding="utf-8").split("\n")[:1]], "extra entry")
"""
isnothing(PYTHON) || @testset "Every entry of the results in the second program" begin
    example(;units=(3,9,5)) do path,dir
        rewrite(d -> (d["level"]="4/5"; pop!(d["candidates"])),path)
        foreach(f -> write(joinpath(dir,f),""),("calibration-3-1.csv","assessment-2-1.csv"))
        scale_column!(joinpath(dir,"assessment-5-1.csv"),3,(j,x) -> j == 20 ? 5e3 : x)
        quiet(() -> (PS.lock(path); PS.run(path)))
        @test sort(unique(first.(getindex.(table(path),"status"),8))) == ["forecast","scored","unusable"]
        agrees(path)
        # The interval of the RMSE difference and three notes about the fit. The last line says so.
        difference = "rmse_difference_speed_rad_s"
        @test split(strip(python(ONE_BY_ONE,path)),r"\r?\n") ==
            ["summary.toml $difference 2","summary.toml $difference 3","model.toml condition 1","model.toml rank 1","model.toml stop 1"]
        @test all(word -> occursin(word,rescore(path)[2]),("interval of the RMSE difference","condition","path","rank","stop"))
        # An equation without its last term is not the candidate of that name.
        model = joinpath(base(path)*"-results","model.toml")
        kept = read(model)
        rewrite(d -> foreach(k -> pop!(d["model"]["equations"][1][k]),("selected","coefficients")),model)
        @test occursin("is not the candidate",rescore(path)[2])
        write(model,kept)
        # Records that the lock lists as unusable.
        lockfile,frozen = base(path)*".lock.toml",joinpath(base(path)*"-results","frozen.toml")
        kept = read.((lockfile,frozen))
        rewrite(d -> d["unusable_calibration_units"]=String[],lockfile)
        @test occursin("the lock differs from the run",rescore(path)[2])
        rewrite(d -> d["lock"]=PS.digest(lockfile),frozen)
        @test occursin("unusable calibration units",rescore(path)[2])
        write.((lockfile,frozen),kept)
        # An ordinary study leaves little room for a change: most forecasts could differ
        # by 1e-13 of the half width without notice, none by 1e-9.
        results = base(path)*"-results"
        room = number.(split(python("""
            import statistics, tomllib
            from pathlib import Path
            plan, model, frozen = (tomllib.loads(Path(x).read_text(encoding="utf-8")) for x in sys.argv[2:])
            at = q.forecasts(model, *q.recording(Path(sys.argv[2]).parent / "assessment-1-1.csv", plan))
            room = [at(k)[0][1] / frozen["half_widths"][0] for k in range(model["model"]["warmup"] + 1, plan["samples"] + 1)]
            print(statistics.median(room), max(room))
            """,path,joinpath(results,"model.toml"),joinpath(results,"frozen.toml"))))
        @test room[1] < 1e-13 && room[2] < 1e-9
        half = only(TOML.parsefile(joinpath(results,"frozen.toml"))["half_widths"])
        @test noticed(path,"forecasts.csv") do f
            lines = readlines(f)
            l = split(lines[2],',')
            l[8] = string(number(l[8])+1e-9half)
            lines[2] = join(l,',')
            write(f,join(lines,'\n')*"\n")
        end
        for key in ("calibration_error","half_widths")
            @test noticed(f -> rewrite(d -> d[key]*=1+1e-9,f),path,"frozen.toml")
        end
        # The same width in both files, and not the one that follows from the error.
        both = joinpath.(results,("frozen.toml","summary.toml"))
        kept = read.(both)
        foreach(f -> rewrite(d -> d["half_widths"]*=1+1e-9,f),both)
        @test occursin("the half widths are",rescore(path)[2])
        write.(both,kept)
        agrees(path)
    end
end

# Results that agree with each other but not with the plan.
isnothing(PYTHON) || @testset "A later start, other entries and exchanged files in the second program" begin
    example() do path,dir
        quiet(() -> (PS.lock(path); PS.run(path)))
        text = agrees(path)
        model = joinpath(base(path)*"-results","model.toml")
        start = TOML.parsefile(model)["model"]["warmup"]
        original = read(model,String)
        write(model,replace(original,"warmup = $start"=>"warmup = $(start+5)"))
        agree,found = rescore(path)
        @test !agree && occursin("starts at another sample",found)
        write(model,original)
        for (key,entry) in (("planned","conclusion"),("judged","remark"))
            @test noticed(f -> rewrite(d -> d[key][entry]="99%",f),path,"summary.toml")
        end
        @test noticed(f -> rewrite(d -> d["conditions"]["random drive"]["remark"]=1,f),path,"summary.toml")
        @test noticed(f -> rewrite(d -> d["conditions"]["random drive"]["inside_band"]-=1,f),path,"summary.toml")
        @test noticed(f -> rewrite(d -> d["scaling"]["remark"]="all covered",f),path,"model.toml")
        @test noticed(f -> rewrite(d -> d["model"]["equations"][1]["terms"][1]["remark"]="all covered",f),path,"model.toml")
        for name in ("units.csv","visits.csv","forecasts.csv")
            @test noticed(f -> write(f,join([l*(i == 1 ? ",covered_after_review" : ",true") for (i,l) in enumerate(readlines(f))],'\n')*"\n"),path,name)
        end
        # The marker names every file, so the second program sees an exchange too.
        opened = base(path)*".opened"
        kept = read(opened)
        rewrite(d -> ((a,b)=("assessment-1-1.csv","assessment-2-1.csv"); (d["files"][a],d["files"][b])=(d["files"][b],d["files"][a])),opened)
        @test !first(rescore(path))
        rm(opened)
        @test !first(rescore(path))
        write(opened,kept)
        agrees(path)
    end
    # All candidates start where the one with the longest memory can start.
    example() do path,dir
        rewrite(path) do d
            d["candidates"] = [Dict("name" => "$n back","outputs_back" => collect(0:n),"inputs_back" => collect(0:n),"degree" => 2) for n in (1,6)]
        end
        quiet(() -> (PS.lock(path); PS.run(path)))
        @test TOML.parsefile(joinpath(base(path)*"-results","frozen.toml"))["chosen"] == "1 back"
        @test number(table(path,"forecasts")[1]["origin"]) == 7
        agrees(path)
    end
end

@testset "Unusable assessment units stay in the count" begin
    example(;units=(3,9,9)) do path,dir
        file(i) = joinpath(dir,"assessment-$i-1.csv")
        foreach(i -> write(file(i),""),1:7)
        quiet(() -> PS.lock(path))
        r = quiet(() -> PS.run(path))
        @test (r.judged,r.planned) == (2,9)
        @test all(x -> !x.covered && startswith(x.status,"unusable"),r.results[1:7])
        @test all(i -> occursin("assessment-$i-1.csv",r.results[i].status),1:7)
        @test length(table(path)) == 9
        s = summary(path)
        @test s["planned"]["units"] == 9 && s["judged"]["units"] == 2
        # Losing the units that miss must not improve the headline.
        @test s["planned"]["covered"] == s["judged"]["covered"] <= 2
        @test s["planned"]["interval_95"][2] < 0.7
        agree,text = rescore(path)
        agree || println(text)
        @test agree
    end
end

@testset "An unusable calibration unit counts as an infinite error" begin
    example(;units=(3,12,4)) do path,dir
        write(joinpath(dir,"calibration-3-1.csv"),"")
        # Rank ceil(13*0.9)=12 of 12 planned units is the broken one, so no band exists.
        @test occursin("no finite band",refusal(() -> PS.lock(path),path))
        p = PS.Plan(path)
        good = [x for x in PS.rows(p,"calibration") if x["unit"] != "calibration 3"]
        dev = PS.rows(p,"development")
        spec(degree) = NARX(ylags=1:2,ulags=1:2,basis=PolynomialBasis(degree))
        band = calibrate_runs((linear=spec(1),quadratic=spec(2)),[PS.load(p,x) for x in dev],[PS.load(p,x) for x in good];
            horizon=3,level=1//2,scales=[1.],limit=1e3,preprocess=:standardize,training_units=[x["unit"] for x in dev],
            calibration_units=[x["unit"] for x in good],visits=2)
        rewrite(d -> d["level"]="4/5",path)
        quiet(() -> PS.lock(path))
        r = quiet(() -> PS.run(path))
        # Rank ceil(13*0.8)=11 of the 12 scores, the largest of the 11 finite ones.
        @test only(r.half_widths) ≈ maximum(band.scores)
        agree,text = rescore(path)
        agree || println(text)
        @test agree
    end
end

@testset "Plans that cannot support the claim are refused" begin
    changes = (d -> d["records"][1]["unit"]="calibration 1",          # unit in two roles
               d -> d["records"][1]["file"]=d["records"][2]["file"],
               d -> d["level"]="19/20",                                # too few units
               d -> d["level"]="0.9",
               d -> pop!(d["records"]),                                # missing visit
               d -> delete!(d,"limit"),
               d -> delete!(d,"clock"),
               d -> d["records"][1]["unit"]=7,
               d -> d["records"][1]["unit"]="motor, left",
               d -> foreach(r -> r["unit"] == "assessment 1" && (r["unit"]="assessment 1 "),d["records"]),
               d -> d["samples"]=4,                                    # no target after the lags and the horizon
               d -> (d["output_delay"]=37; foreach(c -> c["outputs_back"]=Int[],d["candidates"])),
               d -> d["output_positive"]=[""],
               d -> d["input_delay"]=1,                                # a candidate uses the input at the origin
               d -> d["output_delay"]=1,
               d -> d["horizon"]=0,
               d -> d["scales"]=[0.0])
    example() do path,dir
        original = read(path)
        for change in changes
            rewrite(change,path)
            @test_throws ArgumentError PS.Plan(path)
            write(path,original)
        end
        @test PS.Plan(path).level == 9//10
    end
end

@testset "Files as loggers write them" begin
    example() do path,dir
        p = PS.Plan(path)
        row = PS.rows(p,"development")[1]
        file = joinpath(dir,row["file"])
        original = read(file,String)
        d = PS.load(p,row)
        write(file,"\ufeff"*replace(original,"\n"=>"\r\n"))        # Excel
        @test PS.load(p,row).y == d.y
        for text in (replace(original,"drive_V"=>"speed_rad_s";count=1),replace(original,"drive_V"=>"volts";count=1),
                     replace(original,"0.05,"=>"0.05;";count=1))
            write(file,text)
            message = try PS.load(p,row); "" catch err; err.msg end
            @test occursin(row["file"],message)
        end
    end
    # Both programs must read the same number, so there is one way to write it. A
    # quote in a column that the plan does not use must not swallow later rows.
    example() do path,dir
        p,row = PS.Plan(path),PS.rows(PS.Plan(path),"assessment")[1]
        file = joinpath(dir,row["file"])
        original = readlines(file)
        y = split(original[6],',')[3]
        with(cell,note="ok") = write(file,join([[original[1]*",note"];[l*",\"fine\"" for l in original[2:5]];
            replace(original[6],y=>cell)*","*note;[l*",5\" pipe" for l in original[7:end]]],'\n'))
        for (cell,note) in (("0x1.8p+1","ok"),("1.0f0","ok"),("1_0","ok"),("Inf","ok"),("","ok"),("\"1.5\"","ok"),("٣","ok"),("1e999","ok"),
                            (y,"\""),(y,"\"open"),(y,"\"a\"b\""),(y,"\"one, two\""))
            with(cell,note)
            @test occursin(row["file"],refusal(() -> PS.lock(path),path))
        end
        for cell in ("+1.5","1.","1.5E+00"," .5 ","-0")
            with(cell,"\"a \"\"b\"\" c\"")
            @test PS.load(p,row).y[1,5] == number(strip(cell))
        end
        with("+1.25E-01","x"^200_000)
        # A clock that adds the period up is off by rounding, whatever the tolerance.
        t = 0.0
        lines = split.(readlines(file),',')
        write(file,join([join(lines[1],',');[(l[1]=string(t); t+=0.05; join(l,',')) for l in lines[2:end]]],'\n'))
        rewrite(d -> d["time_tolerance_s"]=1e-17,path)
        quiet(() -> (PS.lock(path); PS.run(path)))
        isnothing(PYTHON) || agrees(path)
    end
    # A plant without inputs.
    example() do path,dir
        rewrite(path) do d
            d["inputs"] = d["input_units"] = d["input_positive"] = String[]
            foreach(c -> c["inputs_back"]=Int[],d["candidates"])
        end
        quiet(() -> (PS.check(path); PS.lock(path)))
        @test quiet(() -> PS.run(path)).planned == 6
    end
    # Delayed channels: the last value is the last one delivered.
    example() do path,dir
        rewrite(path) do d
            d["output_delay"],d["input_delay"] = 1,2
            foreach(c -> (c["outputs_back"]=[1,2]; c["inputs_back"]=[2]),d["candidates"])
        end
        quiet(() -> PS.lock(path))
        quiet(() -> PS.run(path))
        p = PS.Plan(path)
        d = PS.load(p,PS.rows(p,"assessment")[1])
        q = table(path,"forecasts")[1]
        @test number(q["last_value"]) == d.y[1,parse(Int,q["origin"])-1]
    end
end

@testset "An equation without outputs starts before the last value has arrived" begin
    example() do path,dir
        rewrite(path) do d
            d["output_delay"] = 5
            foreach(c -> c["outputs_back"]=Int[],d["candidates"])
        end
        quiet(() -> (PS.check(path); PS.lock(path); PS.run(path)))
        points = [x for x in table(path,"forecasts") if x["file"] == "assessment-1-1.csv"]
        @test number.(getindex.(points,"origin")) == 2:37           # every target enters the band
        @test all(i -> isempty(points[i]["last_value"]) == (i <= 4),eachindex(points))
        @test [v["targets"] for v in table(path,"visits") if v["file"] == "assessment-1-1.csv" && v["offset"] == "all"] == ["32"]
        agree,text = rescore(path)
        @test agree
    end
end

@testset "A forecast beyond the limit is a miss outside the RMSE comparison" begin
    example() do path,dir
        rewrite(d -> d["limit"]=20.0,path)
        file = joinpath(dir,"assessment-1-1.csv")
        lines = split.(readlines(file),',')
        write(file,join([join(lines[1],',');[join([l[1],string(50number(l[2])),string(50number(l[3]))],',') for l in lines[2:end]]],'\n'))
        quiet(() -> PS.lock(path))
        r = quiet(() -> PS.run(path))
        @test r.results[1].status == "forecast failed" && !r.results[1].covered
        @test r.judged == 6
        @test summary(path)["units_in_rmse_comparison"] == 5
        @test isempty(table(path)[1]["model_rmse"])
        agree,text = rescore(path)
        agree || println(text)
        @test agree
    end
end
end
