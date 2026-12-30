# Standalone companion to Documenter. Use --index, --check or --optional [package-root].
module DocSnippets
using SHA

normalize(s) = replace(s, "\r\n"=>"\n", '\r'=>'\n')
fingerprint(s) = bytes2hex(sha256(normalize(s)))[1:16]

# Track the enclosing delimiter even on non-Julia blocks, e.g. a four-tick
# Markdown example containing a literal three-tick Julia block.
function fences(path, text)
    lines = split(normalize(text),'\n')
    result = NamedTuple[]
    i = 1
    while i <= length(lines)
        opening = match(r"^( {0,3})(`{3,}|~{3,})[ \t]*(.*)$",lines[i])
        i += 1
        isnothing(opening) && continue
        indent, delim, info = opening.captures
        startswith(delim,"`") && occursin('`',info) && continue
        label = lowercase(first(split(strip(info),r"[\s;]";limit=2,keepempty=true)))
        start = i
        body = String[]
        while i <= length(lines)
            close = match(r"^ {0,3}(`{3,}|~{3,})[ \t]*$",lines[i])
            !isnothing(close) && startswith(close[1],delim) && break
            line = lines[i]
            for _ in indent
                startswith(line," ") || break
                line = chop(line;head=1,tail=0)
            end
            push!(body,line)
            i += 1
        end
        i <= length(lines) || error("$path:$(start-1) unclosed $delim fence")
        i += 1
        code = join(body,"\n")
        kind = label in ("julia","{.julia}") ? :julia :
               label == "jldoctest" ? :doctest :
               label in ("@example","@repl","@setup") ? :documenter : :other
        push!(result,(;path,line=start-1,label,kind,code,id=fingerprint(code)))
    end
    result
end

function inventory(root)
    dir = joinpath(root,"docs","src")
    pages = ["README.md"; ["docs/src/"*p for p in readdir(dir) if endswith(p,".md")]]
    blocks = [b for page in pages for b in fences(page,read(joinpath(root,page),String))]
    pages, blocks
end

# Explicit approvals for trusted repository examples. A changed fence never
# inherits permission from a neighbour or its old line number.
rule(session; setup=nothing, check=nothing) = (;session,setup,check,reason="")
skip(reason) = (;session=nothing,setup=nothing,check=nothing,reason)
include("doc_sessions.jl")

# Parse ordinary Julia even when, for example, Plots is unavailable. Parsing
# does not expand macros, import packages or run the snippet.
badparse(x) = x isa Expr && (x.head in (:error,:incomplete) || any(badparse,x.args))

function audit(blocks, rules; io=stdout, verbose=false)
    seen = Set{Tuple{String,String}}()
    problems = String[]
    selected = Tuple[]
    for b in blocks
        loc = "$(b.path):$(b.line)"
        if b.kind != :julia
            verbose && println(io,"$(b.kind)\t$loc\t$(b.label)")
            continue
        end
        key = (b.path,b.id)
        badparse(Meta.parseall(b.code)) && push!(problems,"$loc invalid Julia syntax")
        key in seen && push!(problems,"$loc duplicate Julia fence $(b.id)")
        push!(seen,key)
        r = get(rules,key,nothing)
        if isnothing(r)
            push!(problems,"$loc unreviewed Julia fence $(b.id)")
            println(io,"REVIEW\t$loc\t$(b.id)")
        else
            push!(selected,(b,r))
            mode = isnothing(r.session) ? "SKIP $(r.reason)" : "session=$(r.session)"
            println(io,"$(b.id)\t$loc\t$mode")
        end
    end
    for (path,id) in sort!(collect(setdiff(keys(rules),seen)))
        push!(problems,"$path removed or changed fence $id")
    end
    selected, problems
end

function helper_issues(root, files; io=stdout, verbose=false)
    problems = String[]
    for (name,id) in sort!(collect(files);by=first)
        file = joinpath(root,"examples",name)
        actual = isfile(file) ? fingerprint(read(file,String)) : "absent"
        verbose && println(io,"helper\t$name\t$actual")
        actual == id || push!(problems,"examples/$name expected $id, found $actual")
    end
    problems
end

function workspace(root, name)
    m = Module(gensym(name))
    # Match the documented package-root include paths in a fresh session.
    Core.eval(m, :(include(p::AbstractString) = Base.include(@__MODULE__,
        startswith(p,"examples/") ? joinpath($root,p) : p)))
    m
end

function execute(root, selected; io=stdout)
    modules = Dict{Symbol,Module}()
    failed = Set{Symbol}()
    passed = blocked = 0
    for (b,r) in selected
        name = r.session
        isnothing(name) && continue
        loc = "$(b.path):$(b.line)"
        if name in failed
            blocked += 1
            println(io,"BLOCKED $loc after earlier failure in $name")
            continue
        end
        m = get!(()->workspace(root,name),modules,name)
        phase = "setup"
        try
            isnothing(r.setup) || Core.eval(m,r.setup)
            phase = "snippet"
            # Preserve the source filename and line numbers in Julia errors.
            value = Base.include_string(m,"\n"^b.line * b.code,joinpath(root,b.path))
            phase = "check"
            Core.eval(m,:(snippet_value = $(QuoteNode(value))))
            isnothing(r.check) || Core.eval(m,r.check)
            passed += 1
            println(io,"PASS $loc ($name)")
        catch e
            e isa InterruptException && rethrow()
            push!(failed,name)
            println(io,"FAIL $loc ($name, $phase) ",sprint(showerror,e))
        end
    end
    println(io,"Executed $passed passing, $(length(failed)) failing, $blocked blocked")
    isempty(failed)
end

function main(args)
    length(args) in 1:2 && first(args) in ("--index","--check","--optional") ||
        error("use --index, --check or --optional [package-root]")
    verbose = first(args) == "--index"
    root = abspath(length(args)==2 ? args[2] : dirname(@__DIR__))
    pages, blocks = inventory(root)
    selected, problems = audit(blocks,RULES;verbose)
    append!(problems,helper_issues(root,HELPERS;verbose))
    n(kind) = count(b->b.kind == kind,blocks)
    skipped = count(x -> isnothing(last(x).session),selected)
    println("$(length(pages)) pages, $(n(:julia)) Julia ($(length(selected)-skipped) ready, ",
            "$skipped excluded), $(n(:doctest)) doctests, $(n(:documenter)) Documenter, ",
            "$(n(:other)) other fences")
    foreach(p->println(stderr,"REVIEW ",p),problems)
    verbose && return true
    isempty(problems) || return false
    source = Base.find_package("NonlinearIdentification")
    !isnothing(source) && samefile(source,joinpath(root,"src","NonlinearIdentification.jl")) ||
        error("activate an environment with this checkout of NonlinearIdentification")
    optional = first(args) == "--optional"
    cases = filter(selected) do (_,r)
        !isnothing(r.session) && ((r.session in (:tables,:plots)) == optional)
    end
    isempty(cases) && error("no snippets selected")
    execute(root,cases)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS) || exit(1)
end
end
