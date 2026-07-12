# Sequential ALC / MSPE acquisition for local designs
#
# Invariants (callers must maintain):
# - Rows of Kcand match gp.X order for the active local design 1:n
# - Columns of Kcand, rows of Xcand, and cand_pool indices stay aligned for
#   active candidates 1:ncand (swap-remove keeps this invariant)
# - Required call order: init → (score → take! → extend GP → append_design!)*
#
# Prefer `_alc_seq_take!` over manual pool edits + `_alc_seq_drop_cand!` so
# candidate coordinates, kernel columns, and cand_pool cannot desynchronize.

using LinearAlgebra: mul!
using LoopVectorization: @turbo

"""
Stateful sequential ALC evaluator for a single reference point.

Instead of recomputing k(X_local, X_cand) from scratch every design step,
maintains a dense candidate matrix and kernel block that grow/shrink with
the local design — matching the R laGP pattern of contiguous Xcand, and
cutting total kernel work from O(∑ n·ncand) to O(endpt·ncand).
"""
mutable struct ALCSeqState{T}
    Xcand::Matrix{T}       # capacity_cand × m (active rows 1:ncand)
    Kcand::Matrix{T}       # capacity_n × capacity_cand (active 1:n × 1:ncand)
    Kikx::Matrix{T}        # same shape as Kcand (workspace for Ki * Kcand)
    k_ref::Vector{T}       # capacity_n (active 1:n)
    Xref::Vector{T}        # length m
    n::Int
    ncand::Int
    m::Int
    capacity_n::Int
    capacity_cand::Int
end

function ALCSeqState{T}(capacity_n::Int, capacity_cand::Int, m::Int) where {T}
    capacity_n = max(capacity_n, 1)
    capacity_cand = max(capacity_cand, 1)
    m = max(m, 1)
    return ALCSeqState{T}(
        Matrix{T}(undef, capacity_cand, m),
        Matrix{T}(undef, capacity_n, capacity_cand),
        Matrix{T}(undef, capacity_n, capacity_cand),
        Vector{T}(undef, capacity_n),
        Vector{T}(undef, m),
        0, 0, m, capacity_n, capacity_cand)
end

"""
Initialize sequential ALC state from the initial local design and candidate pool.
"""
function _alc_seq_init!(state::ALCSeqState{T}, gp::GP{T}, X::Matrix{T},
                        cand_pool::AbstractVector{<:Integer},
                        Xref_mat::AbstractMatrix{T}) where {T}
    n = size(gp.X, 1)
    m = size(gp.X, 2)
    ncand = length(cand_pool)
    @assert n <= state.capacity_n
    @assert ncand <= state.capacity_cand
    @assert m == state.m

    state.n = n
    state.ncand = ncand
    @inbounds for j in 1:m
        state.Xref[j] = Xref_mat[1, j]
    end

    # Dense candidate coordinates (rows)
    @inbounds for j in 1:ncand
        idx = cand_pool[j]
        for k in 1:m
            state.Xcand[j, k] = X[idx, k]
        end
    end

    # Kcand[i,j] = k(X_local[i], Xcand[j])
    _fill_Kcand_block!(state.Kcand, gp.X, state.Xcand, gp.d, n, ncand)

    # k_ref[i] = k(X_local[i], Xref)
    inv_d = one(T) / gp.d
    @inbounds for i in 1:n
        dist_sq = zero(T)
        @turbo for k in 1:m
            diff = gp.X[i, k] - state.Xref[k]
            dist_sq += diff * diff
        end
        state.k_ref[i] = exp(-dist_sq * inv_d)
    end
    return state
end

function _fill_Kcand_block!(K::Matrix{T}, Xlocal::Matrix{T}, Xcand::Matrix{T},
                            d::T, n::Int, ncand::Int) where {T}
    m = size(Xlocal, 2)
    inv_d = one(T) / d
    @inbounds for j in 1:ncand
        for i in 1:n
            dist_sq = zero(T)
            @turbo for k in 1:m
                diff = Xlocal[i, k] - Xcand[j, k]
                dist_sq += diff * diff
            end
            K[i, j] = exp(-dist_sq * inv_d)
        end
    end
    return K
end

"""
Score all active candidates into `alc[1:ncand]` using the cached kernel block.
Uses one GEMM: Kikx = Ki * Kcand.
"""
function _alc_seq_score!(alc::AbstractVector{T}, state::ALCSeqState{T},
                         gp::GP{T}) where {T}
    return _alc_seq_score_core!(alc, state, gp)
end

function _alc_seq_score!(alc::AbstractVector{T}, state::ALCSeqState{T},
                         gp::GPsep{T}) where {T}
    return _alc_seq_score_core!(alc, state, gp)
end

function _alc_seq_score_core!(alc::AbstractVector{T}, state::ALCSeqState{T},
                              gp::Union{GP{T},GPsep{T}}) where {T}
    n = state.n
    ncand = state.ncand
    m = state.m
    @assert n == size(gp.X, 1)
    ncand == 0 && return alc

    K = @view state.Kcand[1:n, 1:ncand]
    Kikx = @view state.Kikx[1:n, 1:ncand]
    mul!(Kikx, gp.Ki, K)

    df = T(n)
    df_rat = df / (df - 2)
    scale = (gp.phi / df) * df_rat
    g = gp.g
    thr = sqrt(eps(T))
    k_ref = state.k_ref
    Xref = state.Xref
    Xcand = state.Xcand

    @inbounds for j in 1:ncand
        # mui = 1 + g - kx' * Ki * kx
        dot_kx = zero(T)
        @turbo for i in 1:n
            dot_kx += K[i, j] * Kikx[i, j]
        end
        mui = one(T) + g - dot_kx
        if mui <= thr
            alc[j] = T(-Inf)
            continue
        end
        inv_mui = one(T) / mui

        # kg = k_ref' * gvec with gvec = -Kikx / mui  =>  kg = -(k_ref' * Kikx) / mui
        a = zero(T)
        @turbo for i in 1:n
            a += k_ref[i] * Kikx[i, j]
        end
        kg = -a * inv_mui

        kxy = _kxy_ref_cand(gp, Xref, Xcand, j, m)
        kt = kg * kg * mui + 2 * kg * kxy + kxy * kxy * inv_mui
        alc[j] = scale * kt
    end
    return alc
end

@inline function _kxy_ref_cand(gp::GP{T}, Xref::Vector{T}, Xcand::Matrix{T},
                               j::Int, m::Int) where {T}
    inv_d = one(T) / gp.d
    dist_sq = zero(T)
    @turbo for k in 1:m
        diff = Xref[k] - Xcand[j, k]
        dist_sq += diff * diff
    end
    return exp(-dist_sq * inv_d)
end

@inline function _kxy_ref_cand(gp::GPsep{T}, Xref::Vector{T}, Xcand::Matrix{T},
                               j::Int, m::Int) where {T}
    dist_sq = zero(T)
    d = gp.d
    @turbo for k in 1:m
        diff = Xref[k] - Xcand[j, k]
        dist_sq += diff * diff / d[k]
    end
    return exp(-dist_sq)
end

"""
Remove candidate `j` by swap-with-last (updates dense Xcand and kernel columns).
Does not change design size `n`.

Prefer `_alc_seq_take!` from local_gp call sites so `cand_pool` stays aligned.
"""
function _alc_seq_drop_cand!(state::ALCSeqState{T}, j::Int) where {T}
    ncand = state.ncand
    @assert 1 <= j <= ncand
    n = state.n
    m = state.m
    last = ncand
    if j != last
        @inbounds for k in 1:m
            state.Xcand[j, k] = state.Xcand[last, k]
        end
        @inbounds for i in 1:n
            state.Kcand[i, j] = state.Kcand[i, last]
        end
    end
    state.ncand = ncand - 1
    return state
end

"""
    _alc_seq_take!(state, cand_pool, j, x_out) -> global_idx

Copy candidate `j` coordinates into `x_out`, swap-remove from `state` and
`cand_pool`, return the global index. After this, `state.ncand` is decremented
and columns remain aligned with the shortened pool.

Z is not fetched — the caller looks up `Z[global_idx]`.
"""
function _alc_seq_take!(state::ALCSeqState{T}, cand_pool::AbstractVector{<:Integer},
                        j::Int, x_out::AbstractVector{T}) where {T}
    @assert 1 <= j <= state.ncand
    @assert length(cand_pool) >= state.ncand
    ncand = state.ncand
    m = state.m
    global_idx = cand_pool[j]

    @inbounds for k in 1:m
        x_out[k] = state.Xcand[j, k]
    end

    if j != ncand
        cand_pool[j] = cand_pool[ncand]
    end
    # Active pool is 1:state.ncand after drop; physical cand_pool length may stay larger.

    _alc_seq_drop_cand!(state, j)
    return global_idx
end

"""
After extending the GP with `x_new`, append the new kernel row for remaining
candidates and the new k_ref entry.
"""
function _alc_seq_append_design!(state::ALCSeqState{T}, x_new::AbstractVector{T},
                                 d::T) where {T}
    n1 = state.n + 1
    @assert n1 <= state.capacity_n
    ncand = state.ncand
    m = state.m
    inv_d = one(T) / d

    # New k_ref entry
    dist_sq_ref = zero(T)
    @inbounds @turbo for k in 1:m
        diff = x_new[k] - state.Xref[k]
        dist_sq_ref += diff * diff
    end
    state.k_ref[n1] = exp(-dist_sq_ref * inv_d)

    # New Kcand row: k(x_new, Xcand[j])
    @inbounds for j in 1:ncand
        dist_sq = zero(T)
        @turbo for k in 1:m
            diff = x_new[k] - state.Xcand[j, k]
            dist_sq += diff * diff
        end
        state.Kcand[n1, j] = exp(-dist_sq * inv_d)
    end
    state.n = n1
    return state
end

"""
MSPE scores from sequential ALC state (ALC values rewritten in-place).
"""
function _mspe_seq_score!(mspe::AbstractVector{T}, state::ALCSeqState{T},
                          gp::GP{T}, Xref_mat::AbstractMatrix{T}) where {T}
    _alc_seq_score!(mspe, state, gp)
    n = state.n
    df = T(n)
    pred_ref = pred_gp(gp, Xref_mat; lite=true)
    s2avg = mean(pred_ref.s2)
    dnp = (df + one(T)) / (df - one(T))
    dnp2 = dnp * (df - 2) / df
    ncand = state.ncand
    @inbounds for i in 1:ncand
        mspe[i] = dnp * s2avg - dnp2 * mspe[i]
    end
    return mspe
end

# --- Separable sequential ALC (same state, sep kernels) ---

function _fill_Kcand_block_sep!(K::Matrix{T}, Xlocal::Matrix{T}, Xcand::Matrix{T},
                                d::Vector{T}, n::Int, ncand::Int) where {T}
    m = size(Xlocal, 2)
    @inbounds for j in 1:ncand
        for i in 1:n
            dist_sq = zero(T)
            @turbo for k in 1:m
                diff = Xlocal[i, k] - Xcand[j, k]
                dist_sq += diff * diff / d[k]
            end
            K[i, j] = exp(-dist_sq)
        end
    end
    return K
end

function _alc_seq_init!(state::ALCSeqState{T}, gp::GPsep{T}, X::Matrix{T},
                        cand_pool::AbstractVector{<:Integer},
                        Xref_mat::AbstractMatrix{T}) where {T}
    n = size(gp.X, 1)
    m = size(gp.X, 2)
    ncand = length(cand_pool)
    @assert n <= state.capacity_n
    @assert ncand <= state.capacity_cand
    @assert m == state.m

    state.n = n
    state.ncand = ncand
    @inbounds for j in 1:m
        state.Xref[j] = Xref_mat[1, j]
    end

    @inbounds for j in 1:ncand
        idx = cand_pool[j]
        for k in 1:m
            state.Xcand[j, k] = X[idx, k]
        end
    end

    _fill_Kcand_block_sep!(state.Kcand, gp.X, state.Xcand, gp.d, n, ncand)

    @inbounds for i in 1:n
        dist_sq = zero(T)
        @turbo for k in 1:m
            diff = gp.X[i, k] - state.Xref[k]
            dist_sq += diff * diff / gp.d[k]
        end
        state.k_ref[i] = exp(-dist_sq)
    end
    return state
end

function _alc_seq_append_design!(state::ALCSeqState{T}, x_new::AbstractVector{T},
                                 d::Vector{T}) where {T}
    n1 = state.n + 1
    @assert n1 <= state.capacity_n
    ncand = state.ncand
    m = state.m

    dist_sq_ref = zero(T)
    @inbounds for k in 1:m
        diff = x_new[k] - state.Xref[k]
        dist_sq_ref += diff * diff / d[k]
    end
    state.k_ref[n1] = exp(-dist_sq_ref)

    @inbounds for j in 1:ncand
        dist_sq = zero(T)
        @turbo for k in 1:m
            diff = x_new[k] - state.Xcand[j, k]
            dist_sq += diff * diff / d[k]
        end
        state.Kcand[n1, j] = exp(-dist_sq)
    end
    state.n = n1
    return state
end
