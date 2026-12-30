# One forecasting study on physical units, from a plan file to coverage.
#
#     julia --project=. examples/physical_study.jl design 19 140 9/10   what the unit counts can show
#     julia --project=. examples/physical_study.jl demo DIR      write a synthetic example
#     julia --project=. examples/physical_study.jl check PLAN    read development, test calibration files
#     julia --project=. examples/physical_study.jl lock PLAN     fix the plan and the data
#     julia --project=. examples/physical_study.jl run PLAN      fit, calibrate, then assess once
#
# docs/physical_study.md explains the plan. `check` and `lock` say whether the
# calibration and assessment files can be read and never print their values.
# Only `run` compares assessment recordings with forecasts, last and once.
module PhysicalStudy
using NonlinearIdentification, Dates, Printf, Random, SHA, TOML
using LinearAlgebra: BLAS

const ROLES = ("development","calibration","assessment")
const FIELDS = ["name","clock","period_s","time_tolerance_s","samples","visits","horizon","level","limit","time",
                "outputs","output_units","output_positive","output_delay","scales",
                "inputs","input_units","input_positive","input_delay","candidates","records"]

struct Plan
    fields::Dict{String,Any}
    path::String
    level::Rational{Int}
    units::Dict{String,Vector{String}}
end
Base.getindex(p::Plan,key) = p.fields[key]
bad(message) = throw(ArgumentError(message))
digest(path) = bytes2hex(open(sha256,path))
beside(p,suffix) = first(splitext(p.path))*suffix
file(p,row) = normpath(joinpath(dirname(p.path),row["file"]))
rows(p,role) = [r for r in p["records"] if r["role"] == role]
rows(p,role,unit) = sort([r for r in rows(p,role) if r["unit"] == unit];by=r -> r["visit"])
isempty_file(path) = filesize(path) == 0

# A program that stops while it writes leaves the old file or none, never half a file.
# A power cut can still empty a file written shortly before: Julia's libraries have
# no function that forces a file to the disk.
function write_whole(path,text)
    part = path*".part"
    try
        write(part,text)
        isfile(path) && rm(path)
        mv(part,path)
    finally
        rm(part;force=true)
    end
    path
end
toml(entries) = sprint(io -> TOML.print(io,entries;sorted=true))
entries(path) = (d=isfile(path) ? TOML.tryparsefile(path) : nothing; d isa AbstractDict ? d : Dict{String,Any}())
function intact(path,needed...)
    d = entries(path)
    !isempty(d) && all(k -> haskey(d,k),needed) ? d : damaged(path)
end
damaged(path) = bad("$path is $(isfile(path) ? "damaged, perhaps by a power cut" : "missing"). See \"If a file is damaged\" in docs/physical_study.md")

# Line endings depend on the checkout, so they do not enter the value.
source_digest(paths) = bytes2hex(sha256(join(bytes2hex(sha256(replace(read(f,String),"\r\n"=>"\n"))) for f in paths)))
package_digest() = source_digest(sort(readdir(pkgdir(NonlinearIdentification,"src");join=true)))
runner_digest() = source_digest([@__FILE__])

# Names end up in CSV files and messages.
name(x,what) = x isa String && !isempty(x) && x == strip(x) && !occursin(r"[,\"\r\n]",x) ? x :
    bad("$what must be text without commas, quotes, line breaks or outer spaces, got $(repr(x))")
names(x,what) = x isa Vector ? String[name(v,what) for v in x] : bad("$what must be a list")
whole(x,what,low) = x isa Integer && !(x isa Bool) && x >= low ? Int(x) : bad("$what must be a whole number of at least $low")
positive(x,what) = x isa Real && !(x isa Bool) && isfinite(x) && x > 0 ? Float64(x) : bad("$what must be positive")

function Plan(path::AbstractString)
    f = TOML.parsefile(path)
    issetequal(keys(f),FIELDS) || bad("plan fields differ from the expected ones: $(join(symdiff(keys(f),FIELDS),", "))")
    foreach(k -> name(f[k],k),("name","clock","time"))
    for (kind,least) in (("output",1),("input",0))
        channels = names(f[kind*"s"],kind*"s")
        length(channels) >= least && allunique([channels;f["time"]]) || bad("name each $kind column once")
        for k in (kind*"_units",kind*"_positive")
            length(names(f[k],k)) == length(channels) || bad("give one entry in $k per $kind")
        end
        whole(f[kind*"_delay"],kind*"_delay",0)
    end
    f["scales"] isa Vector && length(f["scales"]) == length(f["outputs"]) || bad("give one scale per output")
    foreach(x -> positive(x,"scales"),f["scales"])
    foreach(k -> positive(f[k],k),("period_s","time_tolerance_s","limit"))
    foreach(k -> whole(f[k],k,1),("samples","visits","horizon"))
    part = f["level"] isa String ? match(r"^([0-9]+)/([0-9]+)$",f["level"]) : nothing
    isnothing(part) && bad("write the level as a fraction such as \"9/10\"")
    level = parse(Int,part[1])//parse(Int,part[2])
    0 < level < 1 || bad("the level lies between 0 and 1")
    isempty(f["candidates"]) && bad("list at least one candidate")
    for c in f["candidates"]
        issetequal(keys(c),["name","outputs_back","inputs_back","degree"]) || bad("a candidate needs name, outputs_back, inputs_back and degree")
        name(c["name"],"candidate name")
        for kind in ("output","input"), k in c[kind*"s_back"]
            whole(k,kind*"s_back",0) >= f[kind*"_delay"] ||
                bad("candidate $(c["name"]) uses an $kind $k samples before the origin, but $(kind)s arrive $(f[kind*"_delay"]) samples late")
        end
        oldest = maximum([c["outputs_back"];c["inputs_back"];f["output_delay"]])
        oldest+1+f["horizon"] <= f["samples"] ||
            bad("candidate $(c["name"]) has no target with a last value in a visit of $(f["samples"]) samples")
    end
    owner = Dict{String,String}()
    for r in f["records"]
        issetequal(keys(r),["file","unit","visit","role","condition"]) || bad("a record needs file, unit, visit, role and condition")
        foreach(k -> name(r[k],k),("file","unit","condition"))
        whole(r["visit"],"visit",1)
        r["role"] in ROLES || bad("unknown role $(r["role"])")
        get!(owner,r["unit"],r["role"]) == r["role"] || bad("unit $(r["unit"]) has two roles")
    end
    allunique(normpath(r["file"]) for r in f["records"]) || bad("a file is listed twice")
    units = Dict(role => unique(String[r["unit"] for r in f["records"] if r["role"] == role]) for role in ROLES)
    for role in ROLES[2:3], unit in units[role]
        sort([r["visit"] for r in f["records"] if r["unit"] == unit]) == 1:f["visits"] ||
            bad("unit $unit needs visits 1 to $(f["visits"])")
    end
    length(units["development"]) >= 2 || bad("selection needs at least two development units")
    band_rank(length(units["calibration"]),level) <= length(units["calibration"]) ||
        bad("level $level needs at least $(ceil(Int,level/(1-level))) calibration units")
    isempty(units["assessment"]) && bad("list the assessment units")
    Plan(f,abspath(path),level,units)
end

# One way to write a number and a quote, so that every program reads the same values.
const NUMBER = r"^[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$"
const CELL = r"^(?:[^\"].*|\"(?:[^\"]|\"\")*\")?$"

# Comma-separated text with one header row. Every scheduled sample must be there.
function load(p,row)
    fail(message) = bad("$(row["file"]) $message")
    text = read(file(p,row),String)
    isvalid(text) && !occursin('\0',text) || fail("is not a text file")
    lines = filter(!isempty,strip.(split(chopprefix(text,"\ufeff"),r"\r\n|\n|\r")))
    isempty(lines) && fail("has no rows")
    table = [strip.(split(l,',')) for l in lines]
    header,cells = table[1],table[2:end]
    allunique(header) || fail("names a column twice")
    column(c) = something(findfirst(==(c),header),0) |> i -> i > 0 ? i : fail("has no column $c")
    all(c -> length(c) == length(header),cells) || fail("has a row with missing cells")
    all(r -> all(c -> occursin(CELL,c),r),table) || fail("has a cell with an open quote or a comma inside quotes")
    length(cells) == p["samples"] || fail("has $(length(cells)) samples instead of $(p["samples"])")
    function values(c)
        i = column(c)
        x = [something(occursin(NUMBER,r[i]) ? tryparse(Float64,r[i]) : nothing,NaN) for r in cells]
        all(isfinite,x) || fail("has a cell in $c that is no finite decimal number")
        x
    end
    matrix(channels) = isempty(channels) ? zeros(0,length(cells)) : permutedims(reduce(hcat,values.(channels)))
    t = values(p["time"])
    y,u = matrix(p["outputs"]),matrix(p["inputs"])
    try
        Experiment(y,u,p["period_s"];id=row["file"],timestamps=t.-first(t),atol=p["time_tolerance_s"],
                   ynames=String.(p["outputs"]),unames=String.(p["inputs"]),yunits=String.(p["output_units"]),
                   uunits=String.(p["input_units"]))
    catch err
        err isa ArgumentError || rethrow()
        fail("has an unusable clock or signal: $(err.msg)")
    end
end

# Why a file or a unit cannot be used, or nothing. Never says what the file contains.
function flaw(p,r)
    isfile(file(p,r)) || return "$(r["file"]) is missing"
    isempty_file(file(p,r)) && return "$(r["file"]) is empty"
    try
        load(p,r)
        nothing
    catch err
        err isa InterruptException && rethrow()
        err isa ArgumentError ? err.msg : "$(r["file"]) cannot be read"
    end
end
defect(p,role,unit) = something(flaw.(Ref(p),rows(p,role,unit))...,Some(nothing))
plain(text) = replace(text,r"[\n\r,\"]+" => " ")

# In a direct model Y(1) and U(1) are the samples at the forecast origin. A plan
# counts samples before the origin, so 0 is the newest one.
function candidates(p)
    spec(c) = NARX(;ylags=1 .+Int.(c["outputs_back"]),ulags=1 .+Int.(c["inputs_back"]),basis=PolynomialBasis(c["degree"]))
    NamedTuple{Tuple(Symbol(c["name"]) for c in p["candidates"])}(Tuple(spec(c) for c in p["candidates"]))
end

# Exact two-sided binomial interval (Clopper and Pearson).
logfactorials(n) = [0;cumsum(log.(1:n))]
function binomial_interval(k,n;alpha=0.05)
    logs = logfactorials(n)
    below(k,q) = sum(i -> exp(logs[n+1]-logs[i+1]-logs[n-i+1]+i*log(q)+(n-i)*log1p(-q)),0:k;init=0.0)
    function solve(f)
        lo,hi = 0.0,1.0
        for _ in 1:60
            mid = (lo+hi)/2
            f(mid) ? (lo = mid) : (hi = mid)
        end
        lo
    end
    (k == 0 ? 0.0 : solve(q -> 1-below(k-1,q) < alpha/2),k == n ? 1.0 : solve(q -> below(k,q) > alpha/2))
end

# The band is the k-th smallest of n calibration errors. If all units are
# exchangeable, its true coverage follows a Beta(k,n+1-k) law, so the number of
# covered units among m new ones is beta-binomial.
band_rank(n,level) = ceil(Int,(n+1)*level)
# The number of ways to order all n+m errors with j of the m new ones covered.
function orderings(n,m,level)
    a = band_rank(n,level)
    b = n+1-a
    b >= 1 || bad("level $level needs at least $(ceil(Int,level/(1-level))) calibration units")
    [binomial(big(j+a-1),j)*binomial(big(m-j+b-1),m-j) for j in 0:m]
end
covered_distribution(n,m,level) = (w=orderings(n,m,level); Float64.(w./big(1.0)./sum(w)))
# Whole numbers, because a share can be exactly 1/40.
function covered_range(n,m,level)
    c = cumsum(orderings(n,m,level))
    findfirst(x -> 40x > c[end],c)-1,findfirst(x -> 40x >= 39c[end],c)-1
end
# How often the binomial interval of a valid study leaves the level out.
function exclusion(n,m,level)
    outside(j) = (i=binomial_interval(j,m); !(i[1] <= level <= i[2]))
    sum(q for (j,q) in zip(0:m,covered_distribution(n,m,level)) if outside(j);init=0.0)
end

function design(n,m,level)
    lo,hi = covered_range(n,m,level)
    a,b = binomial_interval(round(Int,m*level),m)
    share = "$(numerator(level))/$(denominator(level))"
    @printf("%d calibration and %d assessment units, level %s\n",n,m,share)
    @printf("  If all units are alike, %d to %d of %d are covered in 95%% of studies.\n",lo,hi,m)
    @printf("  If the share covered equals the level, its 95%% interval is about %.0f to %.0f%%.\n",100a,100b)
    @printf("  One calibration gives one band, whose own coverage differs from the level. So the interval\n  leaves out %s in %.0f%% of valid studies.\n",share,100exclusion(n,m,level))
end
design(p::Plan) = design(length(p.units["calibration"]),length(p.units["assessment"]),p.level)

function check(path)
    p = Plan(path)
    println("Development records. Compare signs, units and ranges with the acquisition notes.")
    train = Experiment[]
    for r in rows(p,"development")
        d = load(p,r)
        push!(train,d)
        for (channels,units,signs,x) in ((d.ynames,d.yunits,p["output_positive"],d.y),(d.unames,d.uunits,p["input_positive"],d.u)), j in eachindex(channels)
            @printf("  %-28s %-16s from %.5g to %.5g %s, positive: %s\n",r["file"],channels[j],minimum(x[j,:]),maximum(x[j,:]),units[j],signs[j])
        end
    end
    for (label,spec) in pairs(candidates(p))
        r = design_report(spec,train)
        println("  candidate $label: rank $(r.rank) of $(r.nterms) terms on $(r.nrows) targets")
    end
    for role in ROLES[2:3]
        found = filter(r -> isfile(file(p,r)),rows(p,role))
        broken = unreadable(p,role)
        println("$(uppercasefirst(role)) files: $(length(rows(p,role))) planned, $(length(found)) recorded, ",
                "$(count(r -> isempty_file(file(p,r)),found)) empty, $(length(broken)) unreadable. No value is shown.")
        foreach(why -> println("  $why"),broken)
        isempty(broken) || println("  $REPAIR")
    end
    design(p)
    p
end
defects(p,role) = [(u,why) for u in p.units[role] for why in (defect(p,role,u),) if !isnothing(why)]

# Files with content that cannot be used. The same rule for both roles: repair
# them before they count, or give the recording up with an empty file.
const REPAIR = "Repair the export. If the recording itself is unusable, put an empty file in its place. The unit then counts against the band."
function unreadable(p,role)
    found = String[]
    for r in rows(p,role)
        isfile(file(p,r)) && !isempty_file(file(p,r)) || continue
        why = flaw(p,r)
        isnothing(why) || push!(found,why)
    end
    found
end
function refuse_unreadable(p)
    broken = [unreadable(p,"calibration");unreadable(p,"assessment")]
    isempty(broken) || bad("$(join(first(broken,5),". ")). $(length(broken)) unreadable files. $REPAIR")
end

# Digests of all recordings present. An empty file says that a visit has no recording.
function digests(p)
    found = Dict{String,String}()
    owner = Dict{String,String}()
    for r in p["records"]
        isfile(file(p,r)) || continue
        h = found[r["file"]] = digest(file(p,r))
        isempty_file(file(p,r)) && continue
        other = get!(owner,h,r["file"])
        other == r["file"] || bad("$other and $(r["file"]) have the same content. A copy is not another recording.")
    end
    found
end

# Markers lie next to the recordings and next to the plan.
folders(p) = unique([[dirname(file(p,r)) for r in p["records"]];dirname(p.path)])
function refuse_opened(p,hashes)
    mine = Dict(hashes[r["file"]] => r["file"] for r in rows(p,"assessment") if haskey(hashes,r["file"]) && !isempty_file(file(p,r)))
    for dir in filter(isdir,folders(p)), marker in filter(f -> endswith(f,".opened") && isfile(f),readdir(dir;join=true))
        seen = intact(marker,"plan","files","fitted")
        for (key,what) in (("files","opened"),("fitted","used to fit or calibrate a study"))
            spent = intersect(keys(mine),values(seen[key]))
            isempty(spent) || bad("$(mine[first(spent)]) was already $what, see $marker. A new study needs new units.")
        end
    end
    isfile(beside(p,".opened")) && bad("the assessment of this plan was already opened. Only a run that stopped before it wrote " *
        "summary.toml can continue, with the same recordings under the same names and the results folder as it was left")
end

# Another plan of the same name may have left its marker next to the recordings.
marker(p,dir,plan) = joinpath(dir,basename(beside(p,(dir == dirname(p.path) ? "" : "-"*plan[1:16])*".opened")))
# Each recording under its name, so that two files cannot trade places later.
content(p,hashes,roles) = Dict(r["file"] => hashes[r["file"]] for role in roles for r in rows(p,role) if !isempty_file(file(p,r)))

# A power cut or Ctrl-C after the band is stored must not cost the study. The same
# run may finish while it has no summary and every marker names the present files.
# Markers can be missing if it stopped while writing them. Nothing was read then.
finished(out) = !isempty(entries(joinpath(out,"summary.toml")))
function interrupted(p,hashes,plan)
    found,out = filter(isfile,[marker(p,dir,plan) for dir in folders(p)]),beside(p,"-results")
    !isempty(found) && isfile(joinpath(out,"frozen.toml")) && !finished(out) && all(found) do m
        s = intact(m,"plan","files","fitted")
        s["plan"] == plan && s["files"] == content(p,hashes,ROLES[3:3]) && s["fitted"] == content(p,hashes,ROLES[1:2])
    end
end

# All markers or none. A study that could not be marked has not begun.
function mark_opened(p,hashes,plan)
    text = toml(Dict("opened_utc" => string(now(UTC)),"plan" => plan,"files" => content(p,hashes,ROLES[3:3]),"fitted" => content(p,hashes,ROLES[1:2])))
    written = String[]
    try
        for target in filter(!isfile,[marker(p,dir,plan) for dir in folders(p)])
            write_whole(target,text)
            push!(written,target)
        end
    catch err
        foreach(f -> rm(f;force=true),written)
        err isa InterruptException && rethrow()
        bad("a marker could not be written: $(sprint(showerror,err)). Nothing was opened. Give the folders of the plan and the recordings write permission")
    end
end

# Git may change line endings on another computer, and with them every digest.
function keep_bytes(p)
    path = joinpath(dirname(p.path),".gitattributes")
    text = isfile(path) ? read(path,String) : ""
    # The last matching rule wins, so the line must stand after all others.
    rules = filter(l -> !isempty(l) && !startswith(l,'#'),strip.(split(text,'\n')))
    !isempty(rules) && last(rules) == "* -text" && return
    write(path,text,isempty(text) || endswith(text,'\n') ? "" : "\n","* -text\n")
end

function lock(path)
    p = Plan(path)
    target = beside(p,".lock.toml")
    isfile(target) && bad("$target exists. This plan is locked.")
    for r in [rows(p,"development");rows(p,"calibration")]
        isfile(file(p,r)) || bad("record $(r["file"]) before locking, or put an empty file in its place if there will be none")
    end
    hashes = digests(p)
    refuse_opened(p,hashes)
    foreach(r -> load(p,r),rows(p,"development"))
    refuse_unreadable(p)
    unusable = defects(p,"calibration")
    planned = length(p.units["calibration"])
    band_rank(planned,p.level) <= planned-length(unusable) ||
        bad("no finite band is possible: $(length(unusable)) of $planned calibration units are unusable. $(join(last.(unusable),". "))")
    keep_bytes(p)
    write_whole(target,toml(Dict("plan" => digest(p.path),"runner" => runner_digest(),"package" => package_digest(),
        "julia" => string(VERSION),"locked_utc" => string(now(UTC)),"unusable_calibration_units" => first.(unusable),
        "files" => Dict(r["file"] => get(hashes,r["file"],"not recorded yet") for r in p["records"]))))
    foreach(((u,why),) -> println("Counted as an infinite error: $u, $why"),unusable)
    println("Locked in $target\nCommit both files, or send this value to a second person, before running:\n  $(digest(target))")
    target
end

# With a coarse sensor many units have the error that sets the band, and rounding would
# decide on which side of the edge each one falls. So each half width is larger by a
# billionth of itself and by 1e-12 of a large reading, because rounding grows with the
# readings. That is the size that 99% of this output's development readings do not exceed.
# The median would be near zero for an axis that is mostly at home, and a maximum could be
# one overload. A forecast may exceed the limit by a billionth.
const MARGIN,ROUNDING = 1e-9,1e-12
half_widths(p,dev,error) = [error*Float64(s)*(1+MARGIN)+ROUNDING*tail(reduce(vcat,[Float64.(d.y[j,:]) for d in dev]))
                            for (j,s) in enumerate(p["scales"])]
limit(p) = min(Float64(p["limit"])*(1+MARGIN),floatmax())

# The last digits of a fit depend on the number of BLAS threads.
function run(path)
    threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        run_once(path)
    finally
        BLAS.set_num_threads(threads)
    end
end

function run_once(path)
    p = Plan(path)
    lockfile,out = beside(p,".lock.toml"),beside(p,"-results")
    isfile(lockfile) || bad("lock the plan first")
    locked = intact(lockfile,"plan","files","unusable_calibration_units")
    for (key,now_,what) in (("plan",digest(p.path),"the plan"),("runner",runner_digest(),"this script"),
                            ("package",package_digest(),"the package"),("julia",string(VERSION),"the Julia version"))
        get(locked,key,"") == now_ || bad("$what changed after the plan was locked")
    end
    absent = [r["file"] for r in p["records"] if !isfile(file(p,r))]
    isempty(absent) || bad("not recorded yet: $(join(first(absent,5),", ")). Put an empty file in place of a visit that has no recording")
    hashes = digests(p)
    finishing = interrupted(p,hashes,locked["plan"])
    finishing || refuse_damaged(out)
    finishing || refuse_opened(p,hashes)
    for r in p["records"]
        before = locked["files"][r["file"]]
        before in ("not recorded yet",hashes[r["file"]]) || (r["role"] == "assessment" && isempty_file(file(p,r))) ||
            bad("$(r["file"]) changed after the lock")
    end
    refuse_unreadable(p)
    # An unusable calibration unit has an infinite error. Leaving it out and
    # raising the level keeps the same rank among the planned units.
    planned = length(p.units["calibration"])
    first.(defects(p,"calibration")) == locked["unusable_calibration_units"] || bad("the usable calibration units changed after the lock")
    usable = filter(r -> !(r["unit"] in locked["unusable_calibration_units"]),rows(p,"calibration"))
    level = band_rank(planned,p.level)//(length(unique(r["unit"] for r in usable))+1)
    dev = rows(p,"development")
    fitted = [load(p,r) for r in dev]
    band = calibrate_runs(candidates(p),fitted,[load(p,r) for r in usable];horizon=p["horizon"],level,
        scales=Float64.(p["scales"]),limit=limit(p),preprocess=:standardize,training_units=[r["unit"] for r in dev],
        calibration_units=[r["unit"] for r in usable],visits=p["visits"])
    widths = half_widths(p,fitted,band.radius)
    all(isfinite,widths) || bad("no finite band is possible: the error that sets it is $(band.radius) times the scale. Nothing was opened")
    # Everything is fixed on disk before the first assessment byte is parsed.
    stored = [joinpath(out,"model.toml"),joinpath(out,"frozen.toml")]
    frozen = Dict{String,Any}("chosen" => string(band.selection.chosen),"calibration_error" => band.radius,"rank" => band.rank,
        "calibration_units" => planned,"half_widths" => widths,"units" => p["output_units"],"lock" => digest(lockfile))
    equation = mktempdir(dir -> read(save_model(joinpath(dir,"model.toml"),band.selection.model),String))
    texts = (equation,toml(frozen))
    if finishing
        for (f,text) in zip(stored,texts)
            !isfile(f) || (intact(f); read(f,String) == text) ||
                bad("the band or the equation differs from the one stored before the opening. Finish on the computer that began the study")
        end
        println("The earlier run stopped after it had stored the band. Finishing it with the same band.")
    end
    mkpath(out)
    try
        foreach((f,text) -> finishing && isfile(f) || write_whole(f,text),stored,texts)
        mark_opened(p,hashes,locked["plan"])
    catch
        # Nobody may see the band and then write another plan for these units.
        finishing || foreach(f -> rm(f;force=true),stored)
        rethrow()
    end
    # Store each unit at once. Whatever stops the program later, its forecasts remain.
    results = open(joinpath(out,"forecasts.csv"),"w") do io
        println(io,TABLES.forecasts)
        map(p.units["assessment"]) do unit
            r = assess(p,band,widths,unit)
            foreach(l -> println(io,join(l,',')),forecast_rows(p,r))
            flush(io)
            r
        end
    end
    report(p,band,widths,results,hashes,out)
end

# Whatever is wrong with one unit, the others keep their result.
function assess(p,band,widths,unit)
    none = (;unit,covered=false,score=NaN,visits=nothing)
    why = defect(p,"assessment",unit)
    isnothing(why) || return (;none...,status="unusable: "*plain(why))
    try
        records = [load(p,r) for r in rows(p,"assessment",unit)]
        a = assess_unit(band,records;unit)
        visits = [(v=visit(p,band.selection.model,d); (;v...,inside=all(abs.(v.forecast.-v.measured) .<= widths))) for d in records]
        # An error can be too large for double precision although every forecast exists.
        ok = all(v -> all(isfinite,v.forecast),visits)
        (;unit,covered=all(v -> v.inside,visits),score=a.score,visits,status=ok ? "scored" : "forecast failed")
    catch err
        err isa InterruptException && rethrow()
        (;none...,status="unusable: "*plain(first(sprint(showerror,err),200)))
    end
end

# Every target enters the band. The comparison leaves out the first ones if no
# output had arrived yet. Their last value is NaN here and empty in the table.
function visit(p,model,d)
    origins = model.warmup:length(d)-model.horizon
    points = [forecast(model,d;origin=o,limit=limit(p)) for o in origins]
    (;origins,forecast=reduce(hcat,[q.values for q in points]),measured=d.y[:,origins.+model.horizon],
      last=[o > p["output_delay"] ? Float64(d.y[j,o-p["output_delay"]]) : NaN for j in axes(d.y,1), o in origins])
end
rmse(e) = sqrt(sum(abs2,e)/length(e))
tail(e) = sort(abs.(e))[ceil(Int,0.99length(e))]
function scores(forecast,last,measured)
    all(isfinite,forecast) || return ("","","","")
    late = isnan.(last)
    any(late) && return scores(forecast[.!late],last[.!late],measured[.!late])
    string.((rmse(forecast.-measured),rmse(last.-measured),tail(forecast.-measured),tail(last.-measured)))
end

function forecast_rows(p,r)
    isnothing(r.visits) && return Any[]
    [(r.unit,row["visit"],row["condition"],row["file"],o,o+p["horizon"],channel,v.forecast[j,i],v.measured[j,i],
      isnan(v.last[j,i]) ? "" : v.last[j,i])
     for (row,v) in zip(rows(p,"assessment",r.unit),r.visits) for (j,channel) in enumerate(p["outputs"]) for (i,o) in enumerate(v.origins)]
end

const TABLES = (
    forecasts="unit,visit,condition,file,origin,target,output,forecast,measured,last_value",
    visits="unit,visit,condition,file,sha256,status,output,offset,targets,model_rmse,last_value_rmse,model_p99,last_value_p99",
    units="unit,status,covered,score,output,unit_of_output,model_rmse,last_value_rmse,model_p99,last_value_p99")
# A finished study does not run again, so nothing would write a damaged file anew.
function refuse_damaged(out)
    finished(out) || return
    foreach(f -> intact(joinpath(out,f)),("model.toml","frozen.toml"))
    for (name,header) in pairs(TABLES)
        path = joinpath(out,"$name.csv")
        text = isfile(path) ? read(path,String) : ""
        startswith(text,header*"\n") && endswith(text,'\n') && !occursin('\0',text) || damaged(path)
    end
end

function report(p,band,widths,results,hashes,out)
    write_table(name,lines) = open(io -> (println(io,TABLES[name]); foreach(l -> println(io,join(l,',')),lines)),joinpath(out,"$name.csv"),"w")
    h,channels = p["horizon"],p["outputs"]
    visits,units = Any[],Any[]
    for r in results
        for (row,v) in zip(rows(p,"assessment",r.unit),something(r.visits,fill(nothing,p["visits"]))), j in eachindex(channels)
            id = (r.unit,row["visit"],row["condition"],row["file"])
            if isnothing(v)
                push!(visits,(id...,hashes[row["file"]],r.status,channels[j],"all",0,"","","",""))
                continue
            end
            # A forecast repeated every h samples starts at one of h offsets.
            for offset in ("all",(0:h-1)...)
                keep = [offset == "all" || o%h == offset for o in v.origins] .& .!isnan.(v.last[j,:])
                any(keep) || continue
                push!(visits,(id...,hashes[row["file"]],r.status,channels[j],offset,count(keep),
                              scores(v.forecast[j,keep],v.last[j,keep],v.measured[j,keep])...))
            end
        end
        for j in eachindex(channels)
            joined(field) = reduce(vcat,[getproperty(v,field)[j,:] for v in r.visits])
            push!(units,(r.unit,r.status,r.covered,r.score,channels[j],p["output_units"][j],
                         (isnothing(r.visits) ? ("","","","") : scores(joined(:forecast),joined(:last),joined(:measured)))...))
        end
    end
    write_table(:visits,visits)
    write_table(:units,units)
    println("Chosen on development units: $(band.selection.chosen)")
    println("Half width of the band: ",join(["$c $(@sprintf("%.4g",w)) $u" for (c,w,u) in zip(channels,widths,p["output_units"])],", "))
    judged = filter(r -> !isnothing(r.visits),results)
    hits = count(r -> r.covered,results)
    # Unusable units count against the band, as they do in the calibration.
    all_units = share("All planned units",hits,length(results))
    lo,hi = covered_range(length(p.units["calibration"]),length(results),p.level)
    println("  If calibration and assessment units are alike, $lo to $hi are covered in 95% of studies. This one is ",
            lo <= hits <= hi ? "inside." : "outside.")
    summary = Dict{String,Any}("name" => p["name"],"chosen" => string(band.selection.chosen),"level" => p["level"],"half_widths" => widths,
        "planned" => all_units,"covered_if_alike_95" => [lo,hi],"inside_that_range" => lo <= hits <= hi)
    length(judged) < length(results) && (summary["judged"] = share("Usable units only",hits,length(judged)))
    get!(summary,"judged",all_units)
    summary["conditions"] = conditions(p,results)
    # The square of a reading above 1.3e154 is infinite. Such a unit has every
    # forecast and still no RMSE that can be compared.
    pair(r,j) = [rmse(reduce(vcat,[(getproperty(v,k)[j,:].-v.measured[j,:])[.!isnan.(v.last[j,:])] for v in r.visits])) for k in (:forecast,:last)]
    complete = filter(r -> r.status == "scored",results)
    scored = filter(r -> all(j -> all(isfinite,pair(r,j)),eachindex(channels)),complete)
    summary["units_in_rmse_comparison"] = length(scored)
    length(scored) < length(results) && println("The RMSE comparison leaves out $(length(results)-length(complete)) units without a complete forecast ",
                                                "and $(length(complete)-length(scored)) with an infinite RMSE.")
    for (j,channel) in enumerate(channels)
        length(scored) >= 2 || break
        a,b = first.(pair.(scored,j)),last.(pair.(scored,j))
        c = paired_bootstrap(a,b)
        summary["rmse_difference_$channel"] = [c.estimate,c.lower,c.upper]
        @printf("%s: mean RMSE %.4g %s, last value %.4g, difference %.4g [%.4g, %.4g]\n",channel,
                sum(a)/length(a),p["output_units"][j],sum(b)/length(b),c.estimate,c.lower,c.upper)
    end
    write_whole(joinpath(out,"summary.toml"),toml(summary))
    println("Every unit, visit and forecast is stored in $out")
    (;hits,judged=length(judged),planned=length(results),half_widths=widths,results)
end

function share(label,hits,n)
    n == 0 && return Dict{String,Any}("covered" => 0,"units" => 0)
    lo,hi = binomial_interval(hits,n)
    @printf("%s: %d of %d covered, %.1f%% [%.1f, %.1f]\n",label,hits,n,100hits/n,100lo,100hi)
    Dict{String,Any}("covered" => hits,"units" => n,"interval_95" => [lo,hi])
end

# Visits per operating condition. The band holds for whole units on average,
# so these counts describe the study and carry no level of their own.
function conditions(p,results)
    counts = Dict{String,Any}()
    for r in results, (i,row) in enumerate(rows(p,"assessment",r.unit))
        c = get!(() -> Dict{String,Any}("visits" => 0,"inside_band" => 0),counts,row["condition"])
        c["visits"] += 1
        isnothing(r.visits) || (c["inside_band"] += r.visits[i].inside)
    end
    for (label,c) in sort!(collect(counts);by=first)
        println("  $label: $(c["inside_band"]) of $(c["visits"]) visits inside the band")
    end
    counts
end

# Synthetic units with their own gain and correlated noise. The numbers show the
# procedure and are no evidence about any device.
function demo(dir;seed=20271399,units=(6,19,40),visits=2,samples=80)
    mkpath(dir)
    isempty(readdir(dir)) || bad("choose an empty directory")
    rng = Xoshiro(seed)
    records = Dict{String,Any}[]
    for (role,n) in zip(ROLES,units), i in 1:n
        gain = 1+0.1randn(rng)
        for visit in 1:visits
            u,y,drift = zeros(samples),zeros(samples),0.0
            for k in 2:samples
                u[k] = 0.9u[k-1]+randn(rng)
                drift = 0.7drift+0.05randn(rng)
                y[k] = 0.8y[k-1]+gain*(0.3u[k-1]+0.03u[k-1]^2)+drift
            end
            name = "$role-$i-$visit.csv"
            open(joinpath(dir,name),"w") do io
                println(io,"time_s,drive_V,speed_rad_s")
                foreach(k -> println(io,0.05(k-1),',',u[k],',',y[k]),1:samples)
            end
            push!(records,Dict("file" => name,"unit" => "$role $i","visit" => visit,"role" => role,"condition" => "random drive"))
        end
    end
    path = joinpath(dir,"plan.toml")
    fields = Dict{String,Any}("name" => "Synthetic motor speed","clock" => "simulated sample counter","period_s" => 0.05,"time_tolerance_s" => 1e-6,
        "samples" => samples,"visits" => visits,"horizon" => 3,"level" => "9/10","limit" => 1e3,"time" => "time_s",
        "outputs" => ["speed_rad_s"],"output_units" => ["rad/s"],"output_positive" => ["shaft turns forward"],"output_delay" => 0,
        "scales" => [1.0],"inputs" => ["drive_V"],"input_units" => ["V"],"input_positive" => ["drives forward"],"input_delay" => 0,
        "candidates" => [Dict("name" => "linear","outputs_back" => [0,1],"inputs_back" => [0,1],"degree" => 1),
                         Dict("name" => "quadratic","outputs_back" => [0,1],"inputs_back" => [0,1],"degree" => 2)],
        "records" => records)
    open(io -> TOML.print(io,fields;sorted=true,by=k -> k in ("candidates","records") ? "~$k" : k),path,"w")
    println("Wrote $(length(records)) records and $path")
    path
end

const COMMANDS = Dict("demo" => demo,"check" => check,"lock" => lock,"run" => run)
function main(args)
    if length(args) == 4 && args[1] == "design"
        return design(parse(Int,args[2]),parse(Int,args[3]),//(parse.(Int,split(args[4],'/'))...))
    end
    length(args) == 2 && haskey(COMMANDS,args[1]) || bad("use design CALIBRATION ASSESSMENT LEVEL, demo DIR, check PLAN, lock PLAN or run PLAN")
    COMMANDS[args[1]](args[2])
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    PhysicalStudy.main(ARGS)
end
