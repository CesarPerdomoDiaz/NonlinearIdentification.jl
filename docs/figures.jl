# Redraw the figures of the README and two figures of the manual from the example studies.
#   julia --project=. docs/figures.jl [output directory]
# Plain SVG keeps the manual free of a plotting dependency. Every curve comes from a run of the package.
using NonlinearIdentification, Printf, Random
include(joinpath(@__DIR__, "..", "examples", "quickstart.jl"))
include(joinpath(@__DIR__, "..", "examples", "delay_study.jl"))
include(joinpath(@__DIR__, "..", "examples", "forecast_information.jl"))
include(joinpath(@__DIR__, "..", "examples", "field_diagnostics.jl"))

# The colours are told apart with common colour blindness. A dark page gets files of its own, `NAME-dark.svg`.
const LIGHT = """<style>
.bg{fill:#fff;stroke:#d1d9e0}.ink{fill:#191919}.soft{fill:#59636e}.grid{stroke:#e7e7e7}.axis{stroke:#c2c2c2}
.first{stroke:#257de0}.second{stroke:#f47230}.dots{fill:#8c959f}.quiet{fill:#b9c2cc}.chip{fill:#eef1f4}.lost{fill:#e4e8ec}.line{stroke:#59636e}
.firstfill{fill:#257de0}.secondfill{fill:#f47230}.ring{stroke:#fff}
</style>"""
const DARK = """<style>
.bg{fill:#0d1117;stroke:#3d444d}.ink{fill:#f0f6fc}.soft{fill:#9198a1}.grid{stroke:#262c36}.axis{stroke:#3d444d}
.first{stroke:#338ced}.second{stroke:#e76624}.dots{fill:#7d8590}.quiet{fill:#4b535d}.chip{fill:#21262d}.lost{fill:#262c36}.line{stroke:#9198a1}
.firstfill{fill:#338ced}.secondfill{fill:#e76624}.ring{stroke:#0d1117}
</style>"""
const MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"

r1(x) = round(x; digits=1)
label(x, y, s; class="soft", anchor="start", size=14, weight=400, font="") =
    """<text class="$class" x="$(r1(x))" y="$(r1(y))" text-anchor="$anchor" font-size="$size" font-weight="$weight"$(isempty(font) ? "" : " font-family=\"$font\"")>$s</text>"""
hair(x1, y1, x2, y2; class="grid") = """<path class="$class" d="M$(r1(x1)) $(r1(y1))L$(r1(x2)) $(r1(y2))"/>"""
curve(points, class; width=2, dash="") =
    """<polyline class="$class" points="$(join(("$(r1(x)),$(r1(y))" for (x, y) in points), " "))" fill="none" stroke-width="$width" stroke-linejoin="round" stroke-linecap="round"$(isempty(dash) ? "" : " stroke-dasharray=\"$dash\"")/>"""
# Many points as one path keep the file small.
dots(points; r=1.5, class="dots") =
    """<path class="$class" d="$(join(("M$(r1(x-r)) $(r1(y))a$r $r 0 1 0 $(2r) 0a$r $r 0 1 0 -$(2r) 0" for (x, y) in points)))"/>"""
stairs(xs, ys) = [p for i in 2:length(xs) for p in ((xs[i-1], ys[i-1]), (xs[i], ys[i-1]))]
scale(from, to) = v -> to[1] + (to[2]-to[1])*(v-from[1])/(from[2]-from[1])

function svg(path, width, height, title, body; dark=true)
    for (file, style) in (path => LIGHT, replace(path, ".svg" => "-dark.svg") => DARK)
        style === DARK && !dark && continue
        open(file, "w") do io
            println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width $height" role="img" font-family="system-ui,-apple-system,'Segoe UI',sans-serif">
            <title>$title</title>
            $style
            <rect class="bg" x="0.5" y="0.5" width="$(width-1)" height="$(height-1)" rx="10"/>""")
            foreach(line -> println(io, line), body)
            println(io, "</svg>")
        end
    end
end
heading(title, subtitle) = [label(24, 34, title; class="ink", size=18, weight=600), label(24, 56, subtitle)]

## The motor of the README

const linear = fit(NARX(ylags=1:2, ulags=1:2), train)
const alone_linear = simulate(linear, test.u; history=prefix(test, linear.warmup))
rmse(p) = only(metrics(p, test)).rmse
seconds(k) = 0.1(k-1)

# What the package does, in three steps.
function overview(path)
    body = String[]
    for (i, (x, title, note)) in enumerate(((24, "Record", "Throttle in, noisy speed out"), (344, "Find the equation", "15 possible terms, 3 chosen"),
                                            (664, "Let it predict alone", "A new run, without the sensor")))
        push!(body, """<circle class="firstfill" cx="$(x+11)" cy="35" r="11"/>""",
              """<text x="$(x+11)" y="40" text-anchor="middle" font-size="14" font-weight="600" fill="#fff">$i</text>""",
              label(x+30, 41, title; class="ink", size=18, weight=600), label(x, 65, note))
        i < 3 && push!(body, """<path class="line" d="M$(x+284) 186h18m-6 -6l6 6l-6 6" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>""")
    end
    # The recording
    rows = 1:200
    X = scale((0, 20), (24, 290))
    T, S = scale((0, 1), (134, 100)), scale((0, 6), (296, 164))
    push!(body, label(24, 91, "throttle"; size=12), curve(stairs(X.(seconds.(rows)), T.(train.u[1, rows])), "second"),
          label(24, 157, "speed"; size=12), hair(24, 296, 290, 296; class="axis"),
          dots(zip(X.(seconds.(rows)), S.(train.y[1, rows]))), label(290, 314, "20 seconds"; anchor="end", size=12))
    # The search
    names = ["1", "s₁", "s₂", "t₁", "t₂", "s₁²", "s₁s₂", "s₁t₁", "s₁t₂", "s₂²", "s₂t₁", "s₂t₂", "t₁²", "t₁t₂", "t₂²"]
    v = [Y(1), Y(2), U(1), U(2)]
    order = [constant(); v; [v[i]*v[j] for i in 1:4 for j in i:4]]
    found = only(model.equations)
    chosen = [t in found.terms for t in order]
    @assert length(order) == length(names) == 15 && count(chosen) == 3
    for i in 1:15
        x, y = 344 + 54mod(i-1, 5), 84 + 34div(i-1, 5)
        push!(body, """<rect class="$(chosen[i] ? "firstfill" : "chip")" x="$x" y="$y" width="48" height="27" rx="6"/>""",
              chosen[i] ? """<text x="$(x+24)" y="$(y+18)" text-anchor="middle" font-size="13" font-weight="600" fill="#fff">$(names[i])</text>""" :
                          label(x+24, y+18, names[i]; anchor="middle", size=13))
    end
    push!(body, label(344, 202, "s₁: speed one sample ago, t₁: throttle"; size=12))
    number(t) = (c = found.coefficients[findfirst(==(t), found.terms)]; round(abs(c); sigdigits=3))
    for (i, line) in enumerate(("speed[k] = $(number(Y(1))) speed[k-1]", "  + $(number(U(1))) throttle[k-1]", "  − $(number(Y(1)^2)) speed[k-1]²"))
        push!(body, """<text class="ink" xml:space="preserve" x="344" y="$(212+22i)" font-size="14" font-family="$MONO">$line</text>""")
    end
    push!(body, label(344, 314, "True values: 0.9, 2 and 0.05"; size=12))
    # The prediction
    X = scale((0, 20), (664, 936))
    S = scale((0, 6), (296, 116))
    push!(body, hair(664, 296, 936, 296; class="axis"), dots(zip(X.(seconds.(rows)), S.(test.y[1, rows]))),
          curve(zip(X.(seconds.(rows[alone.valid[rows]])), S.(alone.values[1, rows[alone.valid[rows]]])), "first"; width=2.5),
          dots([(670, 86)]; r=3), label(680, 91, "sensor"; class="ink", size=13),
          """<path class="first" d="M740 86h22" stroke-width="2.5" stroke-linecap="round"/>""", label(770, 91, "equation alone"; class="ink", size=13),
          label(664, 314, "typical error $(round(rmse(alone); digits=2)), as large as the noise"; size=12))
    svg(path, 960, 332, "From a recording to an equation that predicts alone: record, find the equation, let it predict alone. Simulated motor.", body)
end

# The result of the example, next to a linear model with the same lags.
function motor_figure(path)
    left, right = 58, 836
    X, S, T = scale((0, 40), (left, right)), scale((0, 6), (330, 104)), scale((0, 1), (410, 366))
    body = heading("40 seconds without a look at the sensor", "A simulated run that no fit has seen. Both models get the first two readings, then only the throttle.")
    x = left
    for (class, text, wide) in (("dots", "sensor", 90), ("first", "found equation, error $(round(rmse(alone); digits=2))", 226),
                                ("second", "linear model, error $(round(rmse(alone_linear); digits=2))", 200))
        push!(body, class == "dots" ? dots([(x+6, 80)]; r=3) : """<path class="$class" d="M$x 80h20" stroke-width="2.5" stroke-linecap="round"/>""",
              label(x + (class == "dots" ? 16 : 28), 85, text; class="ink"))
        x += wide
    end
    for v in 0:2:6
        push!(body, hair(left, S(v), right, S(v)), label(left-10, S(v)+5, v; anchor="end", size=13))
    end
    push!(body, label(right, 96, "speed in 1000 rpm"; anchor="end", size=13), label(right, 360, "throttle"; anchor="end", size=13))
    for v in (0, 1)
        push!(body, hair(left, T(v), right, T(v)), label(left-10, T(v)+5, v; anchor="end", size=13))
    end
    for t in 0:10:40
        push!(body, label(X(t), 432, t == 40 ? "40 s" : t; anchor=t == 40 ? "end" : "middle", size=13))
    end
    all_ = 1:length(test)
    push!(body, dots(zip(X.(seconds.(all_)), S.(test.y[1, :])); r=1.7))
    for (p, class) in ((alone_linear, "second"), (alone, "first"))
        ks = all_[p.valid]
        push!(body, curve(zip(X.(seconds.(ks)), S.(p.values[1, ks])), class))
    end
    push!(body, curve(stairs(X.(seconds.(all_)), T.(test.u[1, :])), "line"; width=1.5))
    svg(path, 860, 446, "Measured speed of a new run, the found equation on top of it and a linear model that misses the extremes. Simulated motor.", body)
end

## Small pictures of what else the package does

const CARD = (320, 190)

function delay_card(path, cv)
    rows = [(l, h.loss) for (l, h) in zip(DelayStudy.LABELS, cv.history) if startswith(l, "delay")]
    X = scale((0, 0.65), (70, 300))
    body = String[]
    for (i, (name, loss)) in enumerate(rows)
        y, best = 14 + 24(i-1), loss == minimum(last, rows)
        push!(body, label(60, y+13, replace(name, "delay " => ""); anchor="end", size=13, class=best ? "ink" : "soft", weight=best ? 600 : 400),
              """<path class="$(best ? "firstfill" : "quiet")" d="M70 $(y)h$(r1(max(X(loss)-74, 1)))a4 4 0 0 1 4 4v8a4 4 0 0 1 -4 4h-$(r1(max(X(loss)-74, 1)))z"/>""")
        best && push!(body, label(X(loss)+10, y+13, "the delay that fits"; class="ink", size=13))
    end
    push!(body, hair(70, 8, 70, 158; class="axis"), label(70, 177, "error of each delay on new sessions"; size=13))
    svg(path, CARD..., "Prediction error of six possible delays. Only 0.3 s has a small one. Simulated data.", body)
end

function forecast_card(path, rows)
    X, Y = scale((1, 10), (24, 296)), scale((0, 1.8), (150, 22))
    body = [hair(24, 150, 296, 150; class="axis")]
    for (mode, class, name, dy) in ((:forecast, "second", "input not known", -12), (:replay, "first", "input known", -12))
        v = [r.rmse for r in rows if r.mode === mode]
        push!(body, curve(zip(X.(1:10), Y.(v)), class; width=2.5), label(296, Y(last(v))+dy, name; class="ink", anchor="end", size=13))
        push!(body, """<circle class="$(class)fill ring" cx="$(r1(X(10)))" cy="$(r1(Y(last(v))))" r="4.5" stroke-width="2"/>""")
    end
    push!(body, label(24, 172, "1"; size=13), label(296, 172, "10 steps ahead"; anchor="end", size=13), label(24, 24, "error"; size=13))
    svg(path, CARD..., "Forecast error from one to ten steps ahead, small if the future input is known and growing if it is not. Simulated data.", body)
end

function gap_card(path, s)
    rows = [t for t in s.rows if t.run == "C2" && t.output == "pressure"]
    times = [t.time for t in rows]
    X, Y = scale((minimum(times), maximum(times)), (20, 300)), scale((60, 96), (150, 20))
    body = [hair(20, 150, 300, 150; class="axis")]
    parts = unique(t.fragment for t in rows)
    for (a, b) in zip(parts[1:end-1], parts[2:end])
        from, to = maximum(t.time for t in rows if t.fragment == a), minimum(t.time for t in rows if t.fragment == b)
        push!(body, """<rect class="lost" x="$(r1(X(from)+3))" y="14" width="$(r1(max(X(to)-X(from)-6, 2)))" height="136" rx="3"/>""")
    end
    push!(body, dots([(X(t.time), Y(t.measured)) for t in rows if isfinite(t.measured)]; r=2.4))
    for part in parts
        line = [(X(t.time), Y(t.forecast)) for t in rows if t.fragment == part && t.state === :ok]
        length(line) > 1 && push!(body, curve(line, "first"))
    end
    push!(body, label(20, 172, "one late packet, one stop of the logger"; size=13))
    svg(path, CARD..., "Measured pressure and its forecast, interrupted by a late packet and by a stop of the logger. Simulated data.", body)
end

# 40 records of a process with pole 0.8 and a noisy sensor, each fitted twice.
function noise_card(path)
    estimates = map(1:40) do i
        rng = Xoshiro(6200 + i); u = randn(rng, 500); x = zeros(500)
        for k in 2:500
            x[k] = 0.8x[k-1] + u[k-1]
        end
        d = Experiment(x + 0.8randn(rng, 500), u, 1.0)
        plain = fit(NARX([Y(1), U(1)]), d)
        noise = fit(NARX([Y(1), U(1), E(1)]), d, ELS())
        @assert noise.converged
        only(plain.equations).coefficients[1], only(noise.model.equations).coefficients[1]
    end
    X = scale((0.55, 0.9), (24, 296))
    body = [hair(24, 146, 296, 146; class="axis"), """<path class="line" d="M$(r1(X(0.8))) 18V146" stroke-width="1.5" stroke-dasharray="6 4"/>""",
            label(X(0.8), 164, "true pole 0.8"; anchor="middle", size=13)]
    for (j, (class, name)) in enumerate((("secondfill", "least squares"), ("firstfill", "with a noise model")))
        v = getindex.(estimates, j)
        y = 52 + 56(j-1)
        push!(body, dots([(X(e), y + 5*(mod(i, 5) - 2)) for (i, e) in enumerate(v)]; r=2.6, class))
        push!(body, label(24, y-20, name; class="ink", size=13))
    end
    svg(path, CARD..., "Estimates of a pole from 40 noisy records. Least squares misses the true value, the fit with a noise model finds it. Simulated data.", body)
end

# The parameters of a law that is not linear in them: a gain that saturates.
function law_card(path)
    law(p, y, u) = p[1]*y + p[2]*tanh(p[3]*u)
    truth, rng, n = (0.4, 1.4, 1.2), Xoshiro(6301), 160
    u = [1.8sin(k/7) + 0.5cos(k/2) for k in 1:n]; y = zeros(n)
    for k in 2:n
        y[k] = law(truth, y[k-1], u[k-1]) + 0.05randn(rng)
    end
    f = fitmap(ParametricMap(:actuator, law, [Y(1), U(1)]), Experiment(y, u, 0.05), [0.2, 1.0, 0.8]; starts=3, seed=6302, lower=[0.0, 0.3, 0.3], upper=[0.9, 3.0, 3.0])
    @assert f.converged
    a, b, c = f.parameters
    X, Y_ = scale((-2.4, 2.4), (24, 296)), scale((-1.75, 1.75), (150, 16))
    body = [hair(24, Y_(0), 296, Y_(0)), hair(X(0), 16, X(0), 150), dots([(X(u[k-1]), Y_(y[k] - a*y[k-1])) for k in 2:n]; r=2),
            curve([(X(v), Y_(b*tanh(c*v))) for v in range(-2.35, 2.35; length=60)], "first"; width=2.5),
            label(24, 172, "a valve that saturates, and the fitted law"; size=13)]
    svg(path, CARD..., "Response of a saturating actuator against its input, with the fitted curve through the points. Simulated data.", body)
end

# A plant whose gain drops while the fit runs.
function live_card(path)
    rng, n = Xoshiro(6401), 600
    gain(k) = k <= 300 ? 1.0 : 0.6
    u = randn(rng, n); y = zeros(n)
    for k in 2:n
        y[k] = 0.5y[k-1] + gain(k)*u[k-1] + 0.1randn(rng)
    end
    d = Experiment(y, u, 0.1)
    state = OnlineQR(NARX([Y(1), U(1)]), d; forgetting=0.96)
    seen = Tuple{Int,Float64}[]
    for k in 1:n
        push!(state, d.y[1, k], d.u[1, k])
        k >= 12 && push!(seen, (k, only(fit(state).equations).coefficients[2]))
    end
    X, Y_ = scale((1, n), (24, 296)), scale((0.4, 1.2), (150, 18))
    body = [hair(24, 150, 296, 150; class="axis"), curve([(X(1), Y_(1.0)), (X(300), Y_(1.0)), (X(300), Y_(0.6)), (X(n), Y_(0.6))], "line"; width=1.5, dash="6 4"),
            curve([(X(k), Y_(v)) for (k, v) in seen], "first"), label(X(390), Y_(1.0)+5, "true gain"; class="ink", size=13),
            label(24, 172, "gain, followed sample by sample"; size=13)]
    svg(path, CARD..., "The gain of a plant drops suddenly and the running fit follows it within seconds. Simulated data.", body)
end

## Two figures of the manual

# Horizontal bars. Color marks the selected candidate and nothing else.
function delay_figure(path, cv)
    left, right, top, step, bar = 120, 640, 84, 34, 20
    X = scale((0, 0.7), (left, right))
    bottom = top + step*length(cv.history)
    body = heading("Only one delay explains the held-out sessions", "Synthetic data. Mean simulation RMSE by candidate model, lower is better.")
    for v in 0:0.2:0.6
        push!(body, hair(X(v), top-6, X(v), bottom), label(X(v), bottom+20, v; anchor="middle"))
    end
    for (i, h) in enumerate(cv.history)
        y, w = top + (i-1)*step, X(h.loss) - left
        r = min(4, w/2)
        push!(body, label(left-12, y+15, DelayStudy.LABELS[i]; class="ink", anchor="end"),
              """<path class="$(i == cv.best ? "firstfill" : "quiet")" d="M$left $(y)h$(r1(w-r))a$(r1(r)) $(r1(r)) 0 0 1 $(r1(r)) $(r1(r))v$(r1(bar-2r))a$(r1(r)) $(r1(r)) 0 0 1 -$(r1(r)) $(r1(r))h-$(r1(w-r))z"/>""",
              label(X(h.loss)+8, y+15, @sprintf("%.3f", h.loss); class="ink"))
    end
    svg(path, 700, bottom+36, "Only one delay explains the held-out sessions", body; dark=false)
end

function forecast_figure(path, rows)
    left, right, top, bottom = 64, 560, 84, 320
    X, Y = scale((1, 10), (left, right)), scale((0, 2), (bottom, top))
    body = heading("Same equation, different knowledge of future inputs", "Synthetic data. RMSE on a new trial, same forecast origins at every horizon.")
    for v in 0:0.5:2
        push!(body, hair(left, Y(v), right, Y(v)), label(left-10, Y(v)+5, v; anchor="end"))
    end
    append!(body, (label(X(h), bottom+20, h; anchor="middle") for h in 1:10))
    push!(body, label((left+right)/2, bottom+42, "Steps ahead"; anchor="middle"))
    for (mode, class, name) in ((:forecast, "second", "Last input held"), (:replay, "first", "Recorded inputs"))
        v = [r.rmse for r in rows if r.mode === mode]
        push!(body, curve(zip(X.(1:10), Y.(v)), class))
        append!(body, ("""<circle class="$(class)fill ring" cx="$(r1(X(h)))" cy="$(r1(Y(e)))" r="4" stroke-width="2"/>""" for (h, e) in enumerate(v)))
        push!(body, label(right+14, Y(last(v))+5, name; class="ink"))
    end
    svg(path, 700, bottom+58, "Same equation, different knowledge of future inputs", body; dark=false)
end

const out = isempty(ARGS) ? joinpath(@__DIR__, "src", "assets") : mkpath(only(ARGS))
file(name) = joinpath(out, name * ".svg")
const delays, forecasts = DelayStudy.study().cv, ForecastInformation.study().rows
overview(file("overview")); motor_figure(file("motor"))
delay_card(file("card-delay"), delays); forecast_card(file("card-forecast"), forecasts); gap_card(file("card-gaps"), FieldDiagnostics.study())
noise_card(file("card-noise")); law_card(file("card-law")); live_card(file("card-live"))
delay_figure(file("delay-search"), delays); forecast_figure(file("forecast-information"), forecasts)
