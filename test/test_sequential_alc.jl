using Test
using Random
using laGP

# Sequential ALC internals (not exported)
using laGP: ALCSeqState, ALCWorkspace
using laGP: _alc_seq_init!, _alc_seq_score!, _alc_seq_take!, _alc_seq_append_design!
using laGP: _alc_gp_idx!, _mspe_seq_score!, _mspe_gp_idx!

"""Compare sequential ALC scores to oneshot `_alc_gp_idx!` on the same design/candidates."""
function _compare_seq_vs_oneshot!(alc_seq::Vector{T}, alc_one::Vector{T},
                                  seq::ALCSeqState{T}, gp, X::Matrix{T},
                                  cand_pool::Vector{Int}, Xref::Matrix{T},
                                  work::ALCWorkspace{T}) where {T}
    ncand = seq.ncand
    @assert ncand > 0
    _alc_seq_score!(alc_seq, seq, gp)
    _alc_gp_idx!(alc_one, gp, X, @view(cand_pool[1:ncand]), Xref, work)
    @test @view(alc_seq[1:ncand]) ≈ @view(alc_one[1:ncand]) rtol=1e-10 atol=1e-12
end

"""One take → extend → append step via encapsulated `_alc_seq_take!`."""
function _seq_take_extend!(seq::ALCSeqState{T}, gp, cand_pool::Vector{Int},
                           X::Matrix{T}, Z::Vector{T}, alc_buf::Vector{T},
                           x_new::Vector{T}; sep::Bool=false) where {T}
    ncand = seq.ncand
    _alc_seq_score!(alc_buf, seq, gp)
    best_local = argmax(@view alc_buf[1:ncand])
    best_global = _alc_seq_take!(seq, cand_pool, best_local, x_new)
    z_new = Z[best_global]

    if sep
        extend_gp_sep!(gp, x_new, z_new)
    else
        extend_gp!(gp, x_new, z_new)
    end
    _alc_seq_append_design!(seq, x_new, gp.d)
    return best_global
end

@testset "Sequential ALC matches oneshot" begin
    Random.seed!(42)
    n_train = 80
    m = 2
    X = randn(n_train, m)
    Z = sin.(X[:, 1]) .+ 0.1 .* cos.(X[:, 2]) .+ 0.01 .* randn(n_train)
    d = 0.5
    g = 1e-4
    start_n = 6
    endpt = start_n + 10  # capacity for several appends
    Xref = [0.1 0.2]  # 1×m

    # Candidates: global indices into full training X
    cand_idx0 = collect(7:min(50, n_train))
    n_pool0 = length(cand_idx0)

    @testset "iso: initial design sequential == oneshot" begin
        gp = new_gp(copy(X[1:start_n, :]), copy(Z[1:start_n]), d, g)
        cand_pool = copy(cand_idx0)
        n_pool = length(cand_pool)

        seq = ALCSeqState{Float64}(endpt, n_pool, m)
        _alc_seq_init!(seq, gp, X, cand_pool, Xref)

        alc_seq = Vector{Float64}(undef, n_pool)
        alc_one = Vector{Float64}(undef, n_pool)
        work = ALCWorkspace{Float64}()
        _compare_seq_vs_oneshot!(alc_seq, alc_one, seq, gp, X, cand_pool, Xref, work)

        # Also check public oneshot path on dense candidate rows
        alc_public = alc_gp(gp, X[cand_pool, :], Xref)
        @test alc_seq ≈ alc_public rtol=1e-10 atol=1e-12
    end

    @testset "iso: after take→extend→append, scores still match" begin
        gp = new_gp(copy(X[1:start_n, :]), copy(Z[1:start_n]), d, g)
        cand_pool = copy(cand_idx0)
        n_pool = length(cand_pool)

        seq = ALCSeqState{Float64}(endpt, n_pool, m)
        _alc_seq_init!(seq, gp, X, cand_pool, Xref)

        alc_seq = Vector{Float64}(undef, n_pool)
        alc_one = Vector{Float64}(undef, n_pool)
        work = ALCWorkspace{Float64}()
        x_new = Vector{Float64}(undef, m)

        n_steps = 3
        for step in 1:n_steps
            _seq_take_extend!(seq, gp, cand_pool, X, Z, alc_seq, x_new; sep=false)
            @test size(gp.X, 1) == start_n + step
            @test seq.n == size(gp.X, 1)
            @test seq.ncand == n_pool - step
            _compare_seq_vs_oneshot!(alc_seq, alc_one, seq, gp, X, cand_pool, Xref, work)
        end
    end

    @testset "sep: initial design sequential == oneshot" begin
        d_sep = [0.4, 0.7]
        gp = new_gp_sep(copy(X[1:start_n, :]), copy(Z[1:start_n]), d_sep, g)
        cand_pool = copy(cand_idx0)
        n_pool = length(cand_pool)

        seq = ALCSeqState{Float64}(endpt, n_pool, m)
        _alc_seq_init!(seq, gp, X, cand_pool, Xref)

        alc_seq = Vector{Float64}(undef, n_pool)
        alc_one = Vector{Float64}(undef, n_pool)
        work = ALCWorkspace{Float64}()
        _compare_seq_vs_oneshot!(alc_seq, alc_one, seq, gp, X, cand_pool, Xref, work)

        alc_public = alc_gp(gp, X[cand_pool, :], Xref)
        @test alc_seq ≈ alc_public rtol=1e-10 atol=1e-12
    end

    @testset "sep: after take→extend→append, scores still match" begin
        d_sep = [0.4, 0.7]
        gp = new_gp_sep(copy(X[1:start_n, :]), copy(Z[1:start_n]), d_sep, g)
        cand_pool = copy(cand_idx0)
        n_pool = length(cand_pool)

        seq = ALCSeqState{Float64}(endpt, n_pool, m)
        _alc_seq_init!(seq, gp, X, cand_pool, Xref)

        alc_seq = Vector{Float64}(undef, n_pool)
        alc_one = Vector{Float64}(undef, n_pool)
        work = ALCWorkspace{Float64}()
        x_new = Vector{Float64}(undef, m)

        n_steps = 3
        for step in 1:n_steps
            _seq_take_extend!(seq, gp, cand_pool, X, Z, alc_seq, x_new; sep=true)
            @test size(gp.X, 1) == start_n + step
            @test seq.n == size(gp.X, 1)
            @test seq.ncand == n_pool - step
            _compare_seq_vs_oneshot!(alc_seq, alc_one, seq, gp, X, cand_pool, Xref, work)
        end
    end

    @testset "iso: MSPE sequential == oneshot at initial design" begin
        gp = new_gp(copy(X[1:start_n, :]), copy(Z[1:start_n]), d, g)
        cand_pool = copy(cand_idx0)
        n_pool = length(cand_pool)

        seq = ALCSeqState{Float64}(endpt, n_pool, m)
        _alc_seq_init!(seq, gp, X, cand_pool, Xref)

        mspe_seq = Vector{Float64}(undef, n_pool)
        mspe_one = Vector{Float64}(undef, n_pool)
        work = ALCWorkspace{Float64}()

        _mspe_seq_score!(mspe_seq, seq, gp, Xref)
        _mspe_gp_idx!(mspe_one, gp, X, cand_pool, Xref, work)
        @test mspe_seq ≈ mspe_one rtol=1e-10 atol=1e-12

        mspe_public = mspe_gp(gp, X[cand_pool, :], Xref)
        @test mspe_seq ≈ mspe_public rtol=1e-10 atol=1e-12
    end
end
