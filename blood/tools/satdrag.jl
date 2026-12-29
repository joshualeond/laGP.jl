# Draws what tools/satdrag.blood found.
#
#     julia --project=../examples tools/satdrag.jl

using CairoMakie

const DIR = "data/satdrag"
f64s(name) = collect(reinterpret(Float64, read(joinpath(DIR, name))))

report = read(joinpath(DIR, "report.json"), String)
trials = [(n=parse(Int, t[1]), method=t[2], rmspe=parse(Float64, t[3]))
          for t in eachmatch(r"\"n\":(\d+),\"method\":\"([\w-]+)\",\"ms\":[^,]+,\"rmspe\":([^,]+)", report)]
# Mean error over the saved laGP predictions in Gramacy's repository (vecchia/satdrag/pred, up to ten splits, end = 25).
published = [(10_000, 4.705), (50_000, 2.664), (100_000, 2.099)]

fig = Figure(size=(1350, 420))
ax = Axis(fig[1, 1]; xscale=log10, yscale=log10, xlabel="Training runs", ylabel="Prediction error, RMSPE (%)",
          title="Error on 10,000 unseen runs", xticks=([1e4, 1e5, 1e6], ["10k", "100k", "1M"]),
          yticks=([1, 2, 5], ["1", "2", "5"]))
for (method, label, color, marker) in (("nn", "Blood, nearest neighbours", "#2a78d6", :circle), ("alc", "Blood, ALC", "#1baf7a", :rect),
                                        ("alc-near", "Blood, ALC from the nearest 100", "#eb6834", :utriangle))
    t = filter(t -> t.method == method, trials)
    scatterlines!(ax, [r.n for r in t], [r.rmspe for r in t]; color, marker, linewidth=2, markersize=10, label)
end
scatter!(ax, first.(published), last.(published); color=:white, strokecolor=:black, strokewidth=1.5, marker=:diamond, markersize=12, label="Published laGP (R)")
hlines!(ax, [1.0]; color=:gray, linestyle=:dash, linewidth=1)
text!(ax, 1e4, 1.0; text="the article's 1%", align=(:left, :bottom), offset=(0, 2), color=:gray30, fontsize=12)
axislegend(ax; position=:rt, labelsize=12)

surface = f64s("surface.bin")
side = isqrt(length(surface))
ax = Axis(fig[1, 2]; xlabel="Yaw (radians)", ylabel="Pitch (radians)", title="Emulated drag, other inputs mid-range")
yaw, pitch = range(-π, π, length=side), range(-π / 2, π / 2, length=side)
hm = heatmap!(ax, yaw, pitch, reshape(surface, side, side); colormap=:viridis)
contour!(ax, yaw, pitch, reshape(surface, side, side); color=:white, linewidth=0.5, levels=10)
Colorbar(fig[1, 3], hm; label="Drag coefficient")

truth, guess = f64s("zz.bin"), f64s("mean-990000-nn.bin")
ax = Axis(fig[1, 4]; xlabel="Simulator", ylabel="Emulator", title="Drag coefficient, 990k training runs", aspect=1)
scatter!(ax, truth, guess; color=("#2a78d6", 0.25), markersize=4)
ablines!(ax, 0, 1; color=:black, linewidth=1)
save(joinpath(DIR, "satdrag.png"), fig, px_per_unit=2)
