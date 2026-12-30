# Scaled SVG from the scored arrays, with no plotting package required.
function traceplot(path,title,cycle,arrays,labels; bycycle=false)
    n = length(first(arrays))
    @assert all(a -> length(a)==n && all(isfinite,a),arrays)
    lo, hi = minimum(minimum,arrays), maximum(maximum,arrays)
    pad = max(0.08*(hi-lo),1e-8)
    lo -= pad
    hi += pad
    X(i) = 106 + (i-1)*940/(n-1)
    Y(v) = 394 - (v-lo)*269/(hi-lo)
    colors = ("#527092","#c24925")
    open(path,"w") do io
        println(io,"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 495">
        <title>$title</title><rect width="1100" height="495" fill="white"/>
        <g fill="#163048" font-family="system-ui,sans-serif" font-size="16">
        <text x="44" y="46" font-size="26" font-weight="600">$title</text>""")
        header = bycycle ? "Traction cycles $(cycle)–$(cycle+n-1)" : "Traction cycle $cycle"
        println(io,"""<text x="1046" y="46" text-anchor="end">$header</text>""")
        for (i,label) in enumerate(labels)
            x = 106+320*(i-1)
            println(io,"""<path d="M$x 84 h34" stroke="$(colors[i])" stroke-width="4"/>
            <text x="$(x+44)" y="89">$label</text>""")
        end
        for v in range(lo,hi,length=5)
            y = Y(v)
            mark = abs(hi-lo)<1e-3 ? @sprintf("%.2e",v) : @sprintf("%.3f",v)
            println(io,"""<path d="M106 $y h940" stroke="#d8e2eb"/>
            <text x="93" y="$(y+6)" text-anchor="end">$mark</text>""")
        end
        for i in unique(round.(Int,range(1,n,length=min(n,8))))
            label = bycycle ? cycle+i-1 : round((i-1)*TS,digits=1)
            println(io,"""<text x="$(X(i))" y="422" text-anchor="middle">$label</text>""")
        end
        for (j,a) in enumerate(arrays)
            points = join((@sprintf("%.2f,%.2f",X(i),Y(v)) for (i,v) in enumerate(a)),' ')
            println(io,"""<polyline fill="none" stroke="$(colors[j])" stroke-width="2.1" points="$points"/>""")
        end
        xname = bycycle ? "Cycle number" : "Seconds from first plotted sample"
        println(io,"""<text x="576" y="450" text-anchor="middle">$xname</text>
        <text x="44" y="480" font-size="13">Schelbergen et al. · TU Delft / Kitepower · 8 Oct 2019 · doi:10.4121/19376174 · CC BY 4.0 · derived values</text>
        </g></svg>""")
    end
end
