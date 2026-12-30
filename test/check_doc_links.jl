# Run directly with Julia. This reads the flat docs/src Markdown sources only.
module DocLinks
using Markdown

const EXCLUDED = "flight.md"

function sources(dir=joinpath(@__DIR__, "..", "docs", "src"))
    pages = Dict{String,String}()
    for name in readdir(dir)
        endswith(name, ".md") && lowercase(name) != EXCLUDED || continue
        path = joinpath(dir, name)
        !islink(path) && isfile(path) && (pages[name] = read(path, String))
    end
    pages
end

# Walk Markdown containers, including tables and lists. Code examples are inert.
function collect_links!(links, node)
    if node isa Markdown.Link
        push!(links, node)
    elseif node isa AbstractArray
        foreach(child -> collect_links!(links, child), node)
    elseif parentmodule(typeof(node)) === Markdown && !(node isa Markdown.Code)
        for field in fieldnames(typeof(node))
            collect_links!(links, getfield(node, field))
        end
    end
    links
end

label(s::AbstractString) = s
label(v::AbstractVector) = join(split(join(label.(v))), " ")
label(x::Markdown.Code) = x.code
label(x) = hasproperty(x, :text) ? label(x.text) : ""

# A link can only be compared with the in-memory page names. Never open a URL
# or a destination supplied by Markdown. Fragments belong to the renderer.
function local_page(url)
    dest = replace(url, r"""\s+(?:"[^"]*"|'[^']*')$""" => "")
    dest = replace(dest, r"^<(.+)>$" => s"\1")
    occursin(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|/|\\)",dest) && return nothing
    path = first(split(dest, r"[?#]"; limit=2))
    path = replace(path, r"^(?:\./)+" => "")
    endswith(lowercase(path), ".md") || return nothing
    (startswith(path, "../") || lowercase(path) == EXCLUDED) && return nothing
    path
end

function check(pages)
    issues = String[]
    files = sort!(collect(keys(pages)))
    isempty(files) && push!(issues, "No Markdown pages found")
    titles = Dict{String,String}()
    links = Dict{String,Vector{Markdown.Link}}()
    for file in files
        doc = Markdown.parse(pages[file])
        links[file] = collect_links!(Markdown.Link[],doc)
        i = findfirst(x -> x isa Markdown.Header{1}, doc.content)
        isnothing(i) && continue
        title = label(doc.content[i].text)
        haskey(titles,title) && push!(issues, "$file and $(titles[title]) share title '$title'")
        titles[title] = file
    end
    paths = symbols = 0
    for file in files, link in links[file]
        text, url = label(link.text), strip(link.url)
        target = get(titles,text,nothing)
        if occursin(r"^@ref(?:\s|$)",url)
            # A named symbol can have a descriptive label. A quoted target
            # explicitly names a heading, regardless of the visible label.
            ref = strip(chopprefix(url,"@ref"))
            quoted = startswith(ref,'"') && endswith(ref,'"')
            name = isempty(ref) ? text : strip(ref,'"')
            page = get(titles,name,nothing)
            code = length(link.text) == 1 && only(link.text) isa Markdown.Code
            symbol = if isempty(ref)
                code || (isnothing(page) && Base.isidentifier(text))
            else
                !quoted && (isnothing(page) || Base.isidentifier(ref))
            end
            if symbol
                symbols += 1
            else
                hint = isnothing(page) ? "unknown page title" : "use $page"
                push!(issues, "$file [$text]($url) needs a relative page link ($hint)")
            end
            continue
        end
        path = local_page(url)
        isnothing(path) && continue
        paths += 1
        if !haskey(pages,path)
            push!(issues, "$file [$text]($url) has no matching source page (check case)")
        elseif !isnothing(target) && path != target
            push!(issues, "$file [$text]($url) points to the wrong page (expected $target)")
        end
    end
    (; pages=length(files), paths, symbols, issues)
end

function main()
    r = check(sources())
    foreach(s -> println(stderr,s),r.issues)
    println("$(r.pages) pages, $(r.paths) local Markdown links, $(r.symbols) API references, ",
            "$(length(r.issues)) issues")
    isempty(r.issues)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main() || exit(1)
end
end
