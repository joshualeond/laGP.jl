#!/usr/bin/env julia
# Hot-path microbenchmarks for laGP.jl performance work.
#
# Run: julia --project=. benchmarks/benchmark_hotpaths.jl
#
# Reports median wall time and allocations for:
#   construct, predict, dllik, two updates, ALC smoke, extend 6→50,
#   and single-threaded aGP ALC/NN (n=1000, 25 queries).
#
# Note: aGP ALC uses incremental sequential kernels (ALCSeqState); wall time
# should be dominated by GEMM Ki*Kcand per design step, not full kernel rebuilds.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using laGP
using LinearAlgebra
using Printf
using Random
using Statistics: median

function summarize(label::AbstractString, times::Vector{Float64}, bytes::Int)
    @printf("%-28s  median=%8.3f ms  alloc=%7.2f MiB\n",
            label, 1000 * median(times), bytes / 1024^2)
end

function bench(f; reps::Int=7, warmup::Int=2)
    for _ in 1:warmup
        f()
    end
    GC.gc()
    times = Vector{Float64}(undef, reps)
    local bytes = 0
    for i in 1:reps
        GC.gc(false)
        val, t, b = @timed f()
        times[i] = t
        bytes = b  # last-rep allocs (stable after warmup)
        _ = val
    end
    # more accurate alloc via separate @allocated after warmup
    bytes = @allocated f()
    return times, bytes
end

function main()
    Random.seed!(42)
    n = 1000
    m = 7
    n_test = 100
    X = rand(n, m)
    Z = randn(n)
    XX = rand(n_test, m)
    d0 = fill(2.0, m)
    d1 = fill(1.5, m)
    g = 1e-6
    d_iso = 2.0

    println("="^70)
    println("laGP hot-path benchmarks")
    println("n=$n, m=$m, n_test=$n_test")
    println("BLAS threads: ", BLAS.get_num_threads())
    println("Julia threads: ", Threads.nthreads())
    println("="^70)
    println()

    # Warm package paths
    gp0 = new_gp(X, Z, d_iso, g)
    pred_gp(gp0, XX; lite=true)
    dllik_gp(gp0)
    gps = new_gp_sep(X, Z, d0, g)
    pred_gp_sep(gps, XX; lite=true)
    dllik_gp_sep(gps)
    update_gp_sep!(gps; d=d1)
    update_gp_sep!(gps; d=d0)

    println("--- Full GP / MLE primitives ---")
    times, bytes = bench(() -> new_gp(X, Z, d_iso, g))
    summarize("Construct GP (iso)", times, bytes)

    times, bytes = bench(() -> new_gp_sep(X, Z, d0, g))
    summarize("Construct GP (sep)", times, bytes)

    gp = new_gp(X, Z, d_iso, g)
    times, bytes = bench(() -> pred_gp(gp, XX; lite=true))
    summarize("Predict 100 (iso)", times, bytes)

    gps = new_gp_sep(X, Z, d0, g)
    times, bytes = bench(() -> pred_gp_sep(gps, XX; lite=true))
    summarize("Predict 100 (sep)", times, bytes)

    gp = new_gp(X, Z, d_iso, g)
    times, bytes = bench(() -> dllik_gp(gp))
    summarize("Likelihood grad (iso)", times, bytes)

    gps = new_gp_sep(X, Z, d0, g)
    times, bytes = bench(() -> dllik_gp_sep(gps))
    summarize("Likelihood grad (sep)", times, bytes)

    times, bytes = bench() do
        gp = new_gp_sep(X, Z, d0, g)
        update_gp_sep!(gp; d=d1)
        update_gp_sep!(gp; d=d0)
        gp
    end
    summarize("Two sep updates (+new)", times, bytes)

    times, bytes = bench() do
        gp = new_gp_sep(X, Z, copy(d0), g)
        update_gp_sep!(gp; d=d1)
        update_gp_sep!(gp; d=d0)
        nothing
    end
    # isolate update-only allocs: construct once outside
    gp = new_gp_sep(X, Z, copy(d0), g)
    times, bytes = bench() do
        update_gp_sep!(gp; d=d1)
        update_gp_sep!(gp; d=d0)
        nothing
    end
    summarize("Two sep updates only", times, bytes)

    println()
    println("--- Local design / ALC ---")
    # ALC smoke: fixed GP, 1000 candidates, 1 ref
    n_local = 30
    idx = 1:n_local
    gp_local = new_gp(X[idx, :], Z[idx], d_iso, g)
    Xcand = X
    Xref = XX[1:1, :]
    times, bytes = bench(() -> alc_gp(gp_local, Xcand, Xref); reps=5)
    summarize("ALC 1000 cands (n=30)", times, bytes)

    # Extend 6→50 with workspace
    function extend_with_work()
        gp = new_gp(X[1:6, :], Z[1:6], d_iso, g)
        work = laGP._ExtendGPWorkspace{Float64}(50, m)
        for i in 7:50
            laGP._extend_gp!(gp, @view(X[i, :]), Z[i], work)
        end
        gp
    end
    function extend_without_work()
        gp = new_gp(X[1:6, :], Z[1:6], d_iso, g)
        for i in 7:50
            extend_gp!(gp, @view(X[i, :]), Z[i])
        end
        gp
    end
    times, bytes = bench(extend_without_work; reps=5)
    summarize("Extend 6→50 (no pool)", times, bytes)
    times, bytes = bench(extend_with_work; reps=5)
    summarize("Extend 6→50 (pool)", times, bytes)

    # aGP macro (single-threaded for stable comparison)
    n_agp = 1000
    n_q = 25
    Xa = X[1:n_agp, 1:2]
    Za = Z[1:n_agp]
    XXq = XX[1:n_q, 1:2]
    d2 = 0.5
    g2 = 1e-3

    times, bytes = bench(() -> agp(Xa, Za, XXq; start=6, endpt=50, close=1000,
                                   d=d2, g=g2, method=:nn, parallel=false); reps=3, warmup=1)
    summarize("aGP NN  n=1000 q=25", times, bytes)

    times, bytes = bench(() -> agp(Xa, Za, XXq; start=6, endpt=50, close=1000,
                                   d=d2, g=g2, method=:alc, parallel=false); reps=3, warmup=1)
    summarize("aGP ALC n=1000 q=25", times, bytes)

    times, bytes = bench(() -> agp(Xa, Za, XXq; start=6, endpt=50, close=1000,
                                   d=d2, g=g2, method=:mspe, parallel=false); reps=3, warmup=1)
    summarize("aGP MSPE n=1000 q=25", times, bytes)

    println()
    println("Done.")
end

main()
