# Does every public page say what evidence stands behind it? The rules are in
# docs/EVIDENCE.md. Run from any directory with
#
#     julia --startup-file=no docs/check_claims.jl
module ClaimLevels
using TOML

const ROOT = normpath(joinpath(@__DIR__,".."))
const LEVELS = ("implemented","numerically verified","synthetic evidence",
                "independent experimental validation","unresolved")
# Signs of a measured or computed result, after links, names in code marks and
# version numbers are taken out. This is an aid and not a proof: a false alarm costs one
# entry with a reason in claims_exempt.toml, and a result in plain words is missed. So is
# one in code marks with a dash, brackets, a written unit or no digit before the point,
# such as `0.42–0.17 kPa`, `[0.42, 0.17]`, `3.4 millivolts`, `.03` or `3 h`.
const WORDS = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|all|both|none|no"
const RESULT = Regex(join((
    raw"\d\s?%", raw"\d\.\d", raw"\d\s?[×·]\s?10", raw"\d[\d.]*e[-−+]?\d", raw"\d\s?(?:x|×)(?![\w×])",
    raw"\bRMSEs?\b[^\n]*\d|\d[^\n]*\bRMSEs?\b", raw"\b\d[\d,]*\s?/\s?\d",
    raw"\b(?:\d[\d,]*|"*WORDS*raw") (?:out )?of (?:the |all )?(?:\d|(?:"*WORDS*raw")\b)",
    raw"\b(?:all|only|none of the) \d[\d,]* [^.\n]*\b(?:pass|fail|cover|miss|agree|match|converge|succe)\w*",
    raw"\b(?:pass|fail|cover|miss|agree|match|converge)\w* (?:in |on )?(?:all )?\d",
    raw"\b\d[\d.,]*\s?(?:µs|ms|ns|s|seconds|minutes|[kKMG]i?B|bytes)\b",
    raw"\b(?:faster|slower|agreed|matched|coverage (?:of|was|is|fell|rose)|outperform\w*|beat)\b"),"|"),"i")
# A docstring states defaults and settings, so a lone decimal says nothing there.
const DOCSTRING = Regex(join((raw"\d\s?%",raw"\bRMSEs?\b[^\n]*\d|\d[^\n]*\bRMSEs?\b",raw"\bfrom \d[\d.]* to \d",
    raw"\b\d[\d,]* (?:out )?of (?:the |all )?\d",raw"\d\s?(?:µs|ms|ns)\b",
    raw"\b(?:faster|slower|agreed|matched|coverage (?:of|was|fell|rose)|outperform\w*|beat)\b"),"|"),"i")
const LINE = r"^\s*(?:>\s*)?Evidence:\s*(.*)$"

struct Section
    heading::String
    line::Int
    body::Vector{String}
end

# Code holds examples, not claims, and may contain '#' lines. Printed output in
# a `text` block is read like prose.
function sections(text)
    found = [Section("",1,String[])]
    fence,printed = nothing,false
    for (i,l) in enumerate(split(text,'\n'))
        l = rstrip(l,'\r')
        m = match(r"^\s*(```+|~~~+)\s*(\w*)",l)
        if !isnothing(m)
            printed = isnothing(fence) && m[2] == "text"
            fence = isnothing(fence) ? m[1][1:3] : startswith(m[1],fence) ? nothing : fence
            continue
        end
        if !isnothing(fence)
            printed && push!(found[end].body,l)
        elseif occursin(r"^#{1,6} ",l)
            push!(found,Section(strip(lstrip(l,'#')),i,String[]))
        else
            push!(found[end].body,l)
        end
    end
    found
end

# One or more numbers and perhaps a unit, such as `3.4e-6, 2.1e-5` or `12 ms`.
const NUMBERS = let n = raw"[≤≥<>≈~±−+-]*+\s?\.?\d[\d.,⁻⁰¹²³⁴⁵⁶⁷⁸⁹]*+(?:\s?e[−+-]?\d+)?"
    Regex(raw"^\s*"*n*raw"(?:(?:\s(?:of|to|and)\s|[\s,/×·^]+)"*n*raw")*+(?:\s?(?:%|[a-zµ°Ω][a-zµΩ/²³]{0,7}))?\s*$","i")
end

function prose(text)
    # A number in code marks is still a number. Names such as Float64 or p95 are not,
    # and neither is the name of a commit, even if it looks like 0e84215. An exponent of
    # up to three digits or with a sign belongs to a number, such as 12345678e2. A commit whose
    # name has that form is known by the word "commit" before it. Elsewhere it needs an exemption.
    text = replace(text,r"`[^`\n]*`" => s -> (inner=strip(s,'`'); occursin(NUMBERS,inner) ? inner : ""))
    for (pattern,by) in (r"\bcommits?\s+(?=\d*[a-f])[0-9a-f]{7,40}(?!\w|\.\d|[-−+]\d)"i => "",r"(?<![\w.])(?=\d*[a-f])(?=[a-f]*\d)(?!\d+e\d{1,3}(?!\w))[0-9a-f]{7,40}(?![\w.]*\w|[-−+]\d)" => "",
                         r"\b(?:Float|Int|UInt|Complex|p)\d+\b" => "",r"\]\([^)\n]*\)" => "]",r"https?://\S+" => "",r"\bv?\d+\.\d+\.\d+\b" => "",
                         r"\b(?:Julia|Python|Node|Documenter|version|CC BY(?:-SA)?|section|figure|table|equation)\s+v?\d+(?:\.\d+)?"i => "")
        text = replace(text,pattern => by)
    end
    text
end
# Every sign in a text with the words it touches, cut to a length that fits a list.
const WHOLE = Regex(raw"\S*(?:"*RESULT.pattern*raw")\S*","i")
signs(text) = unique(String(first(strip(m.match,collect("*|.,;:()[] ")),60)) for m in eachmatch(WHOLE,prose(text)))

bold(text) = [l for l in LEVELS if occursin("**$l**",text)]
mentions(text) = sum(count(l,lowercase(text)) for l in LEVELS)
cells(l) = strip.(split(strip(strip(l),'|'),r"(?<!\\)\|"))

# One label names one level, once, up to the end of its paragraph.
function check_label!(problems,where,body,i,rest)
    j = something(findnext(l -> isempty(strip(l)) || occursin(LINE,l) || startswith(lstrip(l),"|"),body,i+1),length(body)+1)
    paragraph = join([rest;body[i+1:j-1]],' ')
    length(bold(paragraph)) == 1 && mentions(paragraph) == 1 ||
        push!(problems,"$where: a label names one level in bold and no other: $(first(paragraph,80))")
    # "**unresolved** is not the word" would name a level without giving it.
    any(l -> occursin(Regex("^\\*\\*$l\\*\\*(?: on [^.]*)?[.,;:]"),rest*'.'),LEVELS) ||
        push!(problems,"$where: a label is the level and a full stop: $(first(paragraph,80))")
end

# Table rows with an Evidence column carry their own level. Any other row is a
# result as soon as a cell after the first holds a number and little else.
function check_tables!(problems,where,body)
    column,covered,numbers = 0,falses(length(body)),false
    header = ""
    for (i,l) in enumerate(body)
        if !startswith(lstrip(l),"|")
            column,header = 0,""
            continue
        end
        c = cells(l)
        if isempty(header)
            header = l
            column = something(findfirst(==("Evidence"),c),0)
        elseif column > 0 && !all(x -> occursin(r"^:?-+:?$",x),c)
            length(c) >= column && c[column] in LEVELS ||
                push!(problems,"$where: table row without one level: $(first(l,80))")
        elseif column == 0
            numbers |= any(x -> occursin(r"^[^\w]*\d[\d.,]*(?:\s?\S{1,6})?$",strip(prose(x))),c[2:end])
        end
        covered[i] = column > 0
    end
    covered,numbers
end

function check_page(name,text;exempt=Dict{String,Any}())
    problems,used = String[],String[]
    page_level = nested = false
    for s in sections(text)
        where = isempty(s.heading) ? name : "$name:$(s.line) ($(s.heading))"
        # Sections start at the second heading level. The title belongs to the page.
        nested |= !isempty(s.heading) && !startswith(split(text,'\n')[s.line],"# ")
        covered,numbers = check_tables!(problems,where,s.body)
        labels = findall(l -> occursin(LINE,l),s.body)
        foreach(i -> check_label!(problems,where,s.body,i,match(LINE,s.body[i])[1]),labels)
        length(labels) > 1 && push!(problems,"$where: more than one Evidence line")
        nested || (page_level |= !isempty(labels))
        for (a,b) in zip(s.body,s.body[2:end])
            occursin(r"^\s*(=+|-{3,})\s*$",b) && !isempty(strip(a)) && !startswith(lstrip(a),"|") &&
                push!(problems,"$where: write the heading \"$(strip(a))\" with #")
        end
        isempty(labels) || continue
        found = signs(join([s.heading;[l for (l,c) in zip(s.body,covered) if !c]],'\n'))
        numbers && push!(found,"table with numbers")
        isempty(found) && continue
        if haskey(exempt,s.heading)
            # The reason holds for the signs that were judged, not for later ones.
            push!(used,s.heading)
            judged = exempt[s.heading][2:end]
            append!(problems,["$where: the exemption does not list \"$x\"" for x in setdiff(found,judged)])
            append!(problems,["$where: the exemption lists \"$x\", which is gone" for x in setdiff(judged,found)])
        else
            push!(problems,"$where: result without a level: \"$(first(found))\"")
        end
    end
    page_level || push!(problems,"$name: no Evidence line on the page before its first section")
    for h in keys(exempt)
        n = count(==(h),used)
        n == 1 || push!(problems,"$name: exemption for \"$h\" "*(n == 0 ? "is not needed" : "covers $n sections"))
    end
    problems
end

# The manual prints docstrings, so a result in one needs a level too.
function check_docstrings(name,text;exempt=Dict{String,Any}())
    problems,used = String[],Set{String}()
    for m in eachmatch(r"^\"\"\"\n(.*?)^\"\"\""ms,text)
        body = String.(split(m[1],'\n'))
        title = strip(first(body))
        where = "$name ($title)"
        labels = findall(l -> occursin(LINE,l),body)
        foreach(i -> check_label!(problems,where,body,i,match(LINE,body[i])[1]),labels)
        found = match(DOCSTRING,prose(join(body[2:end],'\n')))
        isempty(labels) && !isnothing(found) || continue
        haskey(exempt,title) ? push!(used,title) : push!(problems,"$where: result without a level: \"$(strip(found.match))\"")
    end
    append!(problems,["$name: exemption for \"$h\" is not needed" for h in setdiff(keys(exempt),used)])
    problems
end

# Records, templates and rules contain no current claims about the package.
function public_pages(root,skip)
    pages = String[]
    for (dir,folders,files) in walkdir(root)
        filter!(f -> !startswith(f,".") && !(f in ("build","node_modules","local-results","outputs")),folders)
        for f in files
            path = replace(relpath(joinpath(dir,f),root),'\\' => '/')
            endswith(f,".md") && !any(p -> path == p || (endswith(p,"/") && startswith(path,p)),keys(skip)) && push!(pages,path)
        end
    end
    sort!(pages)
end

function check(;root=ROOT,rules=TOML.parsefile(joinpath(@__DIR__,"claims_exempt.toml")))
    for (name,reason) in rules["pages"]
        isempty(strip(reason)) && error("give a reason for skipping $name")
    end
    pages = public_pages(root,rules["pages"])
    problems = ["$name: exemption for a page that does not exist" for name in keys(rules["pages"]) if !ispath(joinpath(root,name))]
    for page in pages
        append!(problems,check_page(page,read(joinpath(root,page),String);exempt=get(rules["sections"],page,Dict{String,Any}())))
    end
    docstrings = get(rules,"docstrings",Dict{String,Any}())
    sources = ["$d/$f" for d in ("src","ext") if isdir(joinpath(root,d)) for f in readdir(joinpath(root,d)) if endswith(f,".jl")]
    for f in sources
        append!(problems,check_docstrings(f,read(joinpath(root,f),String);exempt=get(docstrings,f,Dict{String,Any}())))
    end
    append!(problems,["$p: exemption for a page that does not exist" for p in setdiff([keys(rules["sections"])...;keys(docstrings)...],[pages;sources])])
    pages,problems
end

function main()
    pages,problems = check()
    foreach(println,problems)
    println("$(length(pages)) public pages, $(length(problems)) problems")
    exit(isempty(problems) ? 0 : 1)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    ClaimLevels.main()
end
