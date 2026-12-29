# Draws laGP.jl's chemical yield figures (examples/chemical_yield_rsm.jl) above the same figures from the
# Blood port, and prints how far apart the two are.
#
#     julia --project=../examples tools/chemical_yield.jl RUN.json OUTDIR [exact]
#
# RUN.json comes from tools/chemical_yield.blood; pass `exact` here if it was passed there.

using laGP, CairoMakie, Printf
using Distributions: Normal, cdf, pdf

const SIDE = 80
const AXIS = range(0, 1, length=SIDE)
const XX = [a[k] for a in vec([(x1, x2) for x1 in AXIS, x2 in AXIS]), k in 1:2]
const DESIGN = [0 4; 4 0; 1 1; 5 7; 7 5; 3 3; 6 2; 2 6] ./ 7   # what Random.seed!(42) gives the example

function yield_at(t, p)
    48.0 + 45.0 * exp(-25.0 * (t - 0.533)^2 - 8.0 * (p - 0.611)^2) +
        26.0 * exp(-20.0 * (t - 0.167)^2 - 15.0 * (p - 0.20)^2) +
        22.0 * exp(-18.0 * (t - 0.833)^2 - 12.0 * (p - 0.833)^2)
end

function expected_improvement(mu, sigma, best)
    sigma > 1e-10 || return 0.0
    z = (mu - best) / sigma
    (mu - best) * cdf(Normal(), z) + sigma * pdf(Normal(), z)
end

function fit(X, Y, exact)
    d, g = darg_sep(X), garg(Y)
    gp = new_gp_sep(X, Y, [r.start for r in d.ranges], exact ? 1e-8 : g.start)
    lo, hi = d.ranges[1].min, d.ranges[1].max
    exact ? mle_gp_sep!(gp, :d; tmin=lo, tmax=hi) : jmle_gp_sep!(gp; drange=(lo, hi), grange=(g.min, g.max))
    pred = pred_gp_sep(gp, XX; lite=true)
    sd = sqrt.(max.(pred.s2, 0))
    (n=length(Y), d=copy(gp.d), g=gp.g, llik=llik_gp_sep(gp), mean=pred.mean, std=sd,
     ei=expected_improvement.(pred.mean, sd, maximum(Y)))
end

function optimize_yield(exact, rounds=15)
    X, Y, fits = copy(DESIGN), yield_at.(DESIGN[:, 1], DESIGN[:, 2]), []
    for round in 0:rounds
        push!(fits, fit(X, Y, exact))
        round == rounds && break
        next = XX[argmax(fits[end].ei), :]
        X, Y = vcat(X, next'), vcat(Y, yield_at(next...))
    end
    (x=X, y=Y, fits=fits)
end

# The file is flat JSON of numbers, so a small reader saves the examples project a dependency.
numbers(s) = parse.(Float64, split(s, ','))
field(s, name) = numbers(match(Regex("\"$name\":\\[([^\\]]*)\\]"), s)[1])
scalar(s, name) = parse(Float64, match(Regex("\"$name\":([-+.0-9eE]+)"), s)[1])

function read_run(path)
    head, rest = split(read(path, String), "\"fits\":[", limit=2)
    fits = [(n=Int(scalar(f, "n")), d=field(f, "d"), g=scalar(f, "g"), llik=scalar(f, "llik"),
             mean=field(f, "mean"), std=field(f, "std"), ei=field(f, "ei"))
            for f in split(rest, "},{")]
    (x=permutedims(reshape(field(head, "x"), 2, :)), y=field(head, "y"), fits=fits), scalar(head, "ms")
end

const T = 150 .+ 150 .* AXIS
const P = 1 .+ 9 .* AXIS
const NAMES = ("laGP.jl", "Blood")

"A heatmap with its experiments and, if there is one, the next experiment as a star."
function panel!(where_, title, values, limits, colormap, label, run, n; next=false, contours=false)
    ax = Axis(where_[1, 1]; xlabel="Temperature (C)", ylabel="Pressure (atm)", title)
    grid = reshape(values, SIDE, SIDE)
    hm = heatmap!(ax, T, P, grid; colormap, colorrange=limits)
    contours && contour!(ax, T, P, grid; color=:white, linewidth=0.5, levels=12)
    at(i) = (150 .+ 150 .* run.x[i, 1], 1 .+ 9 .* run.x[i, 2])
    n > 0 && scatter!(ax, at(1:n)...; color=:white, markersize=8, strokecolor=:black, strokewidth=0.8)
    next && scatter!(ax, at(n+1:n+1)...; color=:red, marker=:star5, markersize=18, strokecolor=:black, strokewidth=1)
    Colorbar(where_[1, 2], hm; label)
end

"One row per implementation, sharing color limits within each column."
function compare(path, runs, k, columns; next=false)
    fig = Figure(size=(1100, 880))
    for (c, (title, key, colormap, label, contours)) in enumerate(columns)
        limits = extrema(vcat((getfield(r.fits[k], key) for r in runs)...))
        for (row, run) in enumerate(runs)
            fit = run.fits[k]
            panel!(fig[row, c], "$(NAMES[row]): $title", getfield(fit, key), limits, colormap, label, run, fit.n; next, contours)
        end
    end
    save(path, fig, px_per_unit=2)
end

function convergence(path, runs)
    fig = Figure(size=(1100, 420))
    truth = maximum(yield_at(t, p) for t in range(0, 1, length=100), p in range(0, 1, length=100))
    for (c, run) in enumerate(runs)
        ax = Axis(fig[1, c]; xlabel="Iteration", ylabel="Best Yield (%)", title="$(NAMES[c]): Bayesian Optimization Convergence")
        best = accumulate(max, run.y)
        scatterlines!(ax, 1:length(best)-8, best[9:end], color=:blue, linewidth=2, markersize=8, label="BO best yield")
        hlines!(ax, [truth], color=:red, linestyle=:dash, linewidth=1.5, label="True optimum ($(round(truth, digits=1))%)")
        hlines!(ax, [best[8]], color=:gray, linestyle=:dot, linewidth=1, label="Initial best ($(round(best[8], digits=1))%)")
        axislegend(ax, position=:rb)
    end
    save(path, fig, px_per_unit=2)
end

function main(input, out, mode="")
    exact = mode == "exact"
    blood, blood_ms = read_run(input)
    optimize_yield(exact)   # so that the timing leaves compilation out
    julia_ms = minimum(1000 * @elapsed(optimize_yield(exact)) for _ in 1:3)
    runs = (optimize_yield(exact), blood)

    println("round  next (T, P)                          max |difference| in mean, std, EI    d and g, relative")
    for k in eachindex(runs[1].fits)
        a, b = runs[1].fits[k], runs[2].fits[k]
        gap(key) = maximum(abs.(getfield(a, key) .- getfield(b, key)))
        chosen(r) = k > 15 ? "-" : @sprintf("%.1f, %.2f", 150 + 150r.x[8+k, 1], 1 + 9r.x[8+k, 2])
        @printf("%5d  julia %-12s blood %-12s  %.1e  %.1e  %.1e   %.1e\n", k, chosen(runs[1]), chosen(runs[2]),
                gap(:mean), gap(:std), gap(:ei), maximum(abs.([a.d; a.g] ./ [b.d; b.g] .- 1)))
    end
    for (name, r) in zip(NAMES, runs)
        f = r.fits[end]
        @printf("%-8s d = %.5f, %.5f  g = %.4e  llik = %.4f  best = %.4f%%\n", name, f.d..., f.g, f.llik, maximum(r.y))
    end
    @printf("16 fits and grids: laGP.jl %.1f ms, Blood %.1f ms\n", julia_ms, blood_ms)

    mean = ("GP Mean", :mean, :viridis, "Predicted Yield (%)", true)
    std = ("GP Uncertainty (Std)", :std, :plasma, "Std (%)", false)
    ei = ("Expected Improvement", :ei, :inferno, "EI", false)
    compare(joinpath(out, "compare_initial.png"), runs, 1, (mean, std))
    for k in (1, 5, 10, 15)
        compare(joinpath(out, "compare_iter_$k.png"), runs, k, (("GP Mean (Iteration $k)", mean[2:end]...), ei); next=true)
    end
    compare(joinpath(out, "compare_final.png"), runs, 16, (mean, std))
    convergence(joinpath(out, "compare_convergence.png"), runs)
end

main(ARGS...)
