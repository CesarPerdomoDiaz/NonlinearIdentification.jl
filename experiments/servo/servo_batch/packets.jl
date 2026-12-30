const Files = Dict{String,String}
validsha(x) = x isa AbstractString && occursin(r"^[0-9a-f]{64}\z",x)
safeid(x) = X.identifier(string(x))
num(x) = X.number(x)
field(x) = ismissing(x) || isnothing(x) ? "NA" : string(x)
function line(items...)
    cells = field.(items)
    check(all(s->occursin(r"^[!-~]+\z",s),cells),"unsafe TSV cell")
    join(cells,'\t')*"\n"
end
emit(io,x...) = print(io,line(x...))
function records(text)
    check(isascii(text) && all(x->('!'<=x<='~' || x in ('\t','\n')),text),"non-ASCII or whitespace")
    rows = X.fields(text)
    check(all(r->all(!isempty,r),rows),"empty cell")
    rows
end
function exactset(got,want)
    check(length(got)==length(want) && Set(got)==Set(want),"incomplete, duplicate or extra files")
end
function filecell(x)
    check(occursin(r"^[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)?\.tsv\z",x) &&
          x!="manifest.tsv","invalid filename")
    x
end
function packet(tag,parent,files)
    check(validsha(parent) && !isempty(files),"missing pack or upstream binding")
    io=IOBuffer()
    emit(io,"servo-pack-v1",safeid(tag),parent)
    for name in sort(collect(keys(files)))
        emit(io,filecell(name),sha(files[name]))
    end
    String(take!(io))
end

function absdir(path)
    check(isabspath(path) && isdir(path) && !islink(path),"absolute, nonsymlink directory required")
    normpath(path)
end
function readfile(dir,name)
    check(basename(name)==name && !(name in (".","..")),"unsafe local name")
    path=joinpath(absdir(dir),name)
    check(isfile(path) && !islink(path),"missing or linked packet file")
    read(path,String)
end
function create(path,data)
    check(isabspath(path) && !ispath(path) && !islink(path),"existing file or relative output")
    write(path,data)
    check(read(path,String)==data,"write mismatch")
end
function savepack(dir,tag,parent,files)
    doc=packet(tag,parent,files)
    check(isabspath(dir) && !ispath(dir) && !islink(dir),"refuse to overwrite a stage")
    mkdir(dir)
    for name in sort(collect(keys(files)))
        create(joinpath(dir,name),files[name])
    end
    create(joinpath(dir,"manifest.tsv"),doc)
    sha(doc)
end
function loadpack(dir,tag,parent,digest)
    doc=readfile(dir,"manifest.tsv")
    check(validsha(digest) && sha(doc)==digest,"manifest commitment mismatch")
    rows=records(doc)
    check(first(rows)==["servo-pack-v1",tag,parent],"wrong stage or parent")
    files=Files()
    for row in rows[2:end]
        check(length(row)==2 && validsha(row[2]),"bad pack row")
        name=String(filecell(row[1]))
        check(!haskey(files,name),"duplicate filename")
        data=readfile(dir,name)
        check(sha(data)==row[2],"content digest mismatch")
        files[name]=data
    end
    exactset(readdir(dir),["manifest.tsv";collect(keys(files))])
    check(doc==packet(tag,parent,files),"noncanonical manifest")
    files
end

# Only this allowlist is hashed. No path, timestamp, repository metadata or key is included.
function fingerprints()
    verify_sources()
    package=dirname(dirname(pathof(NonlinearIdentification)))
    src=joinpath(package,"src")
    code=join(line(p,filehash(joinpath(HERE,p))) for p in NAMES) *
         join(line("greybox/"*f,h) for (f,h) in FROZEN)
    env=line("Julia",VERSION,Sys.MACHINE,Threads.nthreads(),BLAS.get_num_threads(),
             filehash(joinpath(Sys.BINDIR,Base.julia_exename()))) *
        line("Project.toml",filehash(joinpath(package,"Project.toml"))) *
        join(line("src/"*f,filehash(joinpath(src,f))) for f in sort(readdir(src)) if endswith(f,".jl"))
    (;code=sha(code),environment=sha(env),code_files=code,environment_files=env)
end

# A production call cannot enter the generator through a CLI switch or environment setting.
function authorization()
    check(!isnothing(REGISTERED),"LOCKED: coordinator registration required")
    a=REGISTERED
    check(occursin(r"^(?:[a-f0-9]{40}|[a-f0-9]{64})\z",a.commit) &&
          validsha(a.registration),"incomplete registration anchor")
    a
end
function registration(path)
    a=authorization()
    check(isabspath(path) && isfile(path) && !islink(path),"absolute registration file required")
    data=read(path,String)
    check(sha(data)==a.registration,"unregistered release")
    fp=fingerprints()
    rows=records(data)
    check(length(rows)==6 && length(rows[6])==2 && validsha(rows[6][2]),"bad registration")
    keycommit=String(rows[6][2])
    expected=line("servo-registration-v1")*line("code",fp.code)*line("environment",fp.environment)*
             line("protocol",last(FROZEN[1]))*line("contract",last(FROZEN[2]))*line("key",keycommit)
    check(data==expected,"registration does not bind this code, environment or protocol")
    check(Threads.nthreads()==BLAS.get_num_threads()==1,"use one thread")
    (;keycommit,root=sha(line("servo-run-v1",a.commit,a.registration)),data,fp)
end

# The coordinator enforces the Git trust boundary outside this process.
struct Batch
    root::String
    units::Vector{String}
    live::Bool
    function Batch()
        new(sha("servo development fixture only"),["dev1","dev2"],false)
    end
    function Batch(regpath::AbstractString)
        reg=registration(regpath)
        new(reg.root,["u"*lpad(i,2,'0') for i in 1:16],true)
    end
end
planid(u,j) = u*"p"*string(j)
function linktext(b)
    line("unit","plan")*join(line(u,planid(u,j)) for u in b.units for j in 1:4)
end
function identity(b)
    if b.live
        anchor=authorization()
        check(b.root==sha(line("servo-run-v1",anchor.commit,anchor.registration)) &&
              b.units==["u"*lpad(i,2,'0') for i in 1:16],"wrong live binding")
    else
        check(b.root==Batch().root && b.units==Batch().units,"wrong development binding")
    end
end
