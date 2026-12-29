# Draws what tools/race.blood found, and prints the averages.
#
#     julia --project=../examples tools/race.jl

using CairoMakie, Statistics

const DIR = "data/satdrag"
const INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

"Error after `n` runs, one row a repeat."
function marks(policy, field)
    rows = map(0:3) do repeat
        text = read(joinpath(DIR, "race-$policy-$repeat.json"), String)
        [parse(Float64, m[1]) for m in eachmatch(Regex("\"$field\":([^,}]+)"), text)]
    end
    permutedims(reduce(hcat, rows))
end

"Runs `errors` needs to get down to `goal`, on straight lines between the marks in log-log."
function reach(n, errors, goal)
    k = findfirst(<=(goal), errors)
    k === nothing && return NaN
    t = (log(errors[k-1]) - log(goal)) / (log(errors[k-1]) - log(errors[k]))
    exp(log(n[k-1]) + t * (log(n[k]) - log(n[k-1])))
end

const POLICIES = (("random", "Random order"), ("map", "Chosen for the map"), ("roam", "Chosen all over"), ("roam-absolute", "All over, absolute"))
const COLORS = Dict("random" => "#666666", "map" => "#257de0", "roam" => "#f47230")
n = marks("random", "n")[1, :]

for field in ("mapped", "elsewhere", "mapped_abs", "elsewhere_abs"), (policy, label) in POLICIES
    e = marks(policy, field)
    average = vec(mean(e; dims=1))
    goal = mean(marks("random", field)[:, end])
    println(rpad(field, 14), rpad(label, 20), join(rpad.(round.(average; digits=2), 6)), "  last: ", round.(extrema(e[:, end]); digits=2),
            "  random's last error at ", round(reach(n, average, goal); digits=-2))
end

fig = Figure(size=(1100, 460), fontsize=14)
panels = (("mapped", "At the 5,000 places on the map"), ("elsewhere", "At 5,000 other places"))
axes = map(enumerate(panels)) do (i, (field, title))
    ax = Axis(fig[1, i]; title, titlealign=:left, titlecolor=INK, xscale=log10, yscale=log10,
              xlabel="Simulator runs used", ylabel=i == 1 ? "Error (%)" : "",
              xticks=(n, ["2k", "4k", "6k", "9k", "13k", "18k"]), yticks=([2, 3, 4, 6, 8], ["2", "3", "4", "6", "8"]),
              xticklabelcolor=MUTED, yticklabelcolor=MUTED, xlabelcolor=MUTED, ylabelcolor=MUTED,
              xgridcolor=GRID, ygridcolor=GRID, topspinevisible=false, rightspinevisible=false,
              leftspinecolor=GRID, bottomspinecolor=GRID, xtickcolor=GRID, ytickcolor=GRID)
    for (policy, label) in POLICIES[1:3]
        e = marks(policy, field)
        rangebars!(ax, n, vec(minimum(e; dims=1)), vec(maximum(e; dims=1)); color=(COLORS[policy], 0.5), linewidth=2)
        scatterlines!(ax, n, vec(mean(e; dims=1)); color=COLORS[policy], linewidth=2, markersize=9, strokecolor=:white, strokewidth=1, label)
    end
    ax
end
linkaxes!(axes...)
Legend(fig[2, 1:2], axes[1]; orientation=:horizontal, framevisible=false, labelcolor=INK)
Label(fig[3, 1:2], "Averages of four different starts; bars show the lowest and highest. Hubble drag, nearest-neighbour local GPs."; color=MUTED, fontsize=12)
save(joinpath(DIR, "race.png"), fig, px_per_unit=2)
