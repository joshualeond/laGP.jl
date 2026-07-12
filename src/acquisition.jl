# Acquisition functions for sequential design

using LinearAlgebra: mul!, Symmetric
using LoopVectorization: @turbo

# Workspace to avoid allocations in tight ALC loops
mutable struct ALCWorkspace{T}
    k_ref_vec::Vector{T}
    k_ref::Matrix{T}
    kx::Vector{T}
    Kikx::Vector{T}
    gvec::Vector{T}
    kxy::Vector{T}
    kx_batch::Matrix{T}
    Kikx_batch::Matrix{T}
end

ALCWorkspace{T}() where {T} = ALCWorkspace{T}(T[], Matrix{T}(undef, 0, 0), T[], T[], T[], T[],
                                                Matrix{T}(undef, 0, 0), Matrix{T}(undef, 0, 0))

const _ALC_BATCH_SIZE = 128
# Below this local design size, per-candidate small matvecs beat batch GEMM.
const _ALC_SMALL_N = 48

"""
    _preallocate_alc_workspace!(work, n_cap, n_ref_cap, n_cand_cap)

Grow ALC workspace once to cover the full local-design capacity so sequential
steps do not reallocate as `n` and candidate counts change.
"""
function _preallocate_alc_workspace!(work::ALCWorkspace{T}, n_cap::Int, n_ref_cap::Int,
                                     n_cand_cap::Int) where {T}
    n_cap = max(n_cap, 1)
    if length(work.kx) < n_cap
        resize!(work.kx, n_cap)
        resize!(work.Kikx, n_cap)
        resize!(work.gvec, n_cap)
        resize!(work.k_ref_vec, n_cap)
    end
    if n_ref_cap > 1
        if size(work.k_ref, 1) < n_cap || size(work.k_ref, 2) < n_ref_cap
            work.k_ref = Matrix{T}(undef, n_cap, n_ref_cap)
        end
        if length(work.kxy) < n_ref_cap
            resize!(work.kxy, n_ref_cap)
        end
    end
    batch_cols = min(max(n_cand_cap, 1), _ALC_BATCH_SIZE)
    if size(work.kx_batch, 1) < n_cap || size(work.kx_batch, 2) < batch_cols
        work.kx_batch = Matrix{T}(undef, n_cap, batch_cols)
        work.Kikx_batch = Matrix{T}(undef, n_cap, batch_cols)
    end
    return work
end

function _ensure_alc_workspace!(work::ALCWorkspace{T}, n::Int, n_ref::Int) where {T}
    if length(work.kx) < n
        # Grow with spare capacity so sequential n→n+1 steps do not realloc each time
        new_len = max(n, max(length(work.kx) * 2, 16))
        resize!(work.kx, new_len)
        resize!(work.Kikx, new_len)
        resize!(work.gvec, new_len)
        resize!(work.k_ref_vec, new_len)
    end
    if n_ref > 1
        if size(work.k_ref, 1) < n || size(work.k_ref, 2) < n_ref
            rows = max(n, size(work.k_ref, 1), 1)
            cols = max(n_ref, size(work.k_ref, 2), 1)
            work.k_ref = Matrix{T}(undef, rows, cols)
        end
        if length(work.kxy) < n_ref
            resize!(work.kxy, max(n_ref, max(length(work.kxy) * 2, 4)))
        end
    end
    return work
end

function _ensure_alc_batch_workspace!(work::ALCWorkspace{T}, n::Int, n_cand::Int) where {T}
    batch_size = min(n_cand, _ALC_BATCH_SIZE)
    if size(work.kx_batch, 1) < n || size(work.kx_batch, 2) < batch_size
        rows = max(n, size(work.kx_batch, 1), 1)
        cols = max(batch_size, size(work.kx_batch, 2), 1)
        work.kx_batch = Matrix{T}(undef, rows, cols)
        work.Kikx_batch = Matrix{T}(undef, rows, cols)
    end
    return batch_size
end

# ============================================================================
# SIMD-optimized batched kernel computation
# ============================================================================

"""
    _compute_squared_distances_batched!(D_sq, X1, X2)

Compute squared distances between all rows of X1 and X2 using SIMD.
D_sq[i,j] = ||X1[i,:] - X2[j,:]||²

# Arguments
- `D_sq::Matrix`: pre-allocated output matrix (n1 x n2)
- `X1::Matrix`: first set of points (n1 x m)
- `X2::Matrix`: second set of points (n2 x m)
"""
function _compute_squared_distances_batched!(D_sq::Matrix{T}, X1::Matrix{T}, X2::Matrix{T}) where {T}
    n1, m = size(X1)
    n2 = size(X2, 1)
    @inbounds for j in 1:n2
        for i in 1:n1
            dist_sq = zero(T)
            @turbo for k in 1:m
                diff = X1[i, k] - X2[j, k]
                dist_sq += diff * diff
            end
            D_sq[i, j] = dist_sq
        end
    end
    return D_sq
end

"""
    _apply_kernel_isotropic!(K, D_sq, d)

Apply isotropic squared exponential kernel in-place using SIMD.
K[i,j] = exp(-D_sq[i,j] / d)

# Arguments
- `K::Matrix`: output matrix (modified in-place)
- `D_sq::Matrix`: squared distance matrix
- `d::Real`: lengthscale parameter (laGP parameterization)
"""
function _apply_kernel_isotropic!(K::Matrix{T}, D_sq::Matrix{T}, d::T) where {T}
    inv_d = one(T) / d
    @turbo for idx in eachindex(K)
        K[idx] = exp(-D_sq[idx] * inv_d)
    end
    return K
end

@inline function _matvec_small!(y::AbstractVector{T}, A::AbstractMatrix{T},
                                x::AbstractVector{T}) where {T}
    n = size(A, 1)
    @inbounds for i in 1:n
        acc = zero(T)
        @turbo for j in 1:n
            acc += A[i, j] * x[j]
        end
        y[i] = acc
    end
    return y
end

# Allow @view gvec / kx of length n (parent may be longer)
@inline function _matvec_small!(y::AbstractVector{T}, A::AbstractMatrix{T},
                                x::AbstractVector{T}, n::Int) where {T}
    @inbounds for i in 1:n
        acc = zero(T)
        @turbo for j in 1:n
            acc += A[i, j] * x[j]
        end
        y[i] = acc
    end
    return y
end

# ============================================================================
# Fused kernel computation helpers (avoid intermediate distance matrices)
# ============================================================================

"""
    _compute_kernel_isotropic!(K, X1, X2, d)

Compute isotropic squared exponential kernel between rows of X1 and X2.
K[i,j] = exp(-||X1[i,:] - X2[j,:]||² / d)
"""
function _compute_kernel_isotropic!(K::AbstractMatrix{T}, X1::AbstractMatrix{T},
                                    X2::AbstractMatrix{T}, d::T) where {T}
    n1, m = size(X1)
    n2 = size(X2, 1)
    inv_d = one(T) / d
    @inbounds for j in 1:n2
        for i in 1:n1
            dist_sq = zero(T)
            @turbo for k in 1:m
                diff = X1[i, k] - X2[j, k]
                dist_sq += diff * diff
            end
            K[i, j] = exp(-dist_sq * inv_d)
        end
    end
    return K
end

"""
    _compute_kernel_vector!(k, X, x, d)

Compute isotropic squared exponential kernel between rows of X and vector x.
k[i] = exp(-||X[i,:] - x||² / d)
"""
function _compute_kernel_vector!(k::AbstractVector{T}, X::AbstractMatrix{T},
                                 x::AbstractVector{T}, d::T) where {T}
    n, m = size(X)
    inv_d = one(T) / d
    @inbounds for i in 1:n
        dist_sq = zero(T)
        @turbo for j in 1:m
            diff = X[i, j] - x[j]
            dist_sq += diff * diff
        end
        k[i] = exp(-dist_sq * inv_d)
    end
    return k
end

"""
    _compute_kernel_vector_row!(k, X1, X2, row, d)

Compute isotropic kernel between rows of X1 and a specific row of X2.
k[i] = exp(-||X1[i,:] - X2[row,:]||² / d)
"""
function _compute_kernel_vector_row!(k::AbstractVector{T}, X1::AbstractMatrix{T},
                                     X2::AbstractMatrix{T}, row::Int, d::T) where {T}
    n, m = size(X1)
    inv_d = one(T) / d
    @inbounds for i in 1:n
        dist_sq = zero(T)
        @turbo for j in 1:m
            diff = X1[i, j] - X2[row, j]
            dist_sq += diff * diff
        end
        k[i] = exp(-dist_sq * inv_d)
    end
    return k
end

function _compute_kernel_candidates!(K::AbstractMatrix{T}, X::AbstractMatrix{T},
                                     Xcand::AbstractMatrix{T},
                                     cand_idx::AbstractVector{<:Integer},
                                     first::Int, count::Int, d::T) where {T}
    n, m = size(X)
    inv_d = one(T) / d
    @inbounds for col in 1:count
        idx = cand_idx[first + col - 1]
        for i in 1:n
            dist_sq = zero(T)
            @turbo for j in 1:m
                diff = X[i, j] - Xcand[idx, j]
                dist_sq += diff * diff
            end
            K[i, col] = exp(-dist_sq * inv_d)
        end
    end
    return K
end

# ============================================================================
# ALC inner computation
# ============================================================================

"""
    _alc_inner_sum(k_ref, gvec, kxy, mui, inv_mui, phi, df, n, n_ref)

Compute the ALC sum using SIMD-optimized loops.
"""
function _alc_inner_sum(k_ref::AbstractMatrix{T}, gvec::AbstractVector{T}, kxy::AbstractVector{T},
                        mui::T, inv_mui::T, phi::T, df::T, n::Int, n_ref::Int) where {T}
    alc_sum = zero(T)
    @inbounds for j in 1:n_ref
        kg = zero(T)
        @turbo for k in 1:n
            kg += k_ref[k, j] * gvec[k]
        end
        kxy_j = kxy[j]
        ktKikx_j = kg * kg * mui + 2 * kg * kxy_j + kxy_j * kxy_j * inv_mui
        alc_sum += phi * ktKikx_j / df
    end
    return alc_sum
end

"""
    _alc_gp_idx!(alc, gp, Xcand, cand_idx, Xref)

Internal low-allocation ALC kernel that computes criteria for rows in `Xcand`
specified by `cand_idx`. Results are written into `alc`.
"""
function _alc_gp_idx!(alc::AbstractVector{T}, gp::GP{T},
                      Xcand::AbstractMatrix{T},
                      cand_idx::AbstractVector{<:Integer},
                      Xref::AbstractMatrix{T}) where {T}
    work = ALCWorkspace{T}()
    return _alc_gp_idx!(alc, gp, Xcand, cand_idx, Xref, work)
end

function _alc_score_candidate!(alc::AbstractVector{T}, i::Int, idx::Int,
                               kx::AbstractVector{T}, Kikx::AbstractVector{T},
                               gvec::AbstractVector{T}, kxy::AbstractVector{T},
                               k_ref_vec::AbstractVector{T}, k_ref::AbstractMatrix{T},
                               gp::GP{T}, Xcand::AbstractMatrix{T}, Xref::AbstractMatrix{T},
                               n::Int, n_ref::Int, m::Int, df::T, df_rat::T, inv_d::T) where {T}
    # mui = 1 + g - kx' * Ki * kx
    dot_kx = zero(T)
    @turbo for j in 1:n
        dot_kx += kx[j] * Kikx[j]
    end
    mui = one(T) + gp.g - dot_kx

    if mui <= sqrt(eps(T))
        alc[i] = T(-Inf)
        return
    end

    inv_mui = one(T) / mui
    @turbo for j in 1:n
        gvec[j] = -Kikx[j] * inv_mui
    end

    if n_ref == 1
        dist_sq = zero(T)
        @turbo for j in 1:m
            diff = Xref[1, j] - Xcand[idx, j]
            dist_sq += diff * diff
        end
        kxy_val = exp(-dist_sq * inv_d)

        kg = zero(T)
        @turbo for j in 1:n
            kg += k_ref_vec[j] * gvec[j]
        end
        ktKikx = kg * kg * mui + 2 * kg * kxy_val + kxy_val * kxy_val * inv_mui
        alc[i] = (gp.phi / df) * df_rat * ktKikx
    else
        _compute_kernel_vector_row!(kxy, Xref, Xcand, idx, gp.d)
        alc_sum = _alc_inner_sum(k_ref, gvec, kxy, mui, inv_mui, gp.phi, df, n, n_ref)
        alc[i] = alc_sum * df_rat / n_ref
    end
    return
end

function _alc_gp_idx!(alc::AbstractVector{T}, gp::GP{T},
                      Xcand::AbstractMatrix{T},
                      cand_idx::AbstractVector{<:Integer},
                      Xref::AbstractMatrix{T},
                      work::ALCWorkspace{T}) where {T}
    n = size(gp.X, 1)
    n_ref = size(Xref, 1)
    df = T(n)

    _ensure_alc_workspace!(work, n, n_ref)

    # Pre-compute k(X, Xref) into capacity-backed buffers (use leading n / n_ref)
    k_ref_vec = @view work.k_ref_vec[1:n]
    if n_ref == 1
        _compute_kernel_vector_row!(k_ref_vec, gp.X, Xref, 1, gp.d)
        k_ref = work.k_ref  # unused for n_ref==1
    else
        k_ref = @view work.k_ref[1:n, 1:n_ref]
        _compute_kernel_isotropic!(k_ref, gp.X, Xref, gp.d)
    end

    gvec = @view work.gvec[1:n]
    kxy = n_ref > 1 ? (@view work.kxy[1:n_ref]) : work.kxy

    df_rat = df / (df - 2)
    inv_d = one(T) / gp.d
    m = size(gp.X, 2)

    n_cand = length(cand_idx)
    n_cand == 0 && return alc

    # Local designs keep n small; sequential small matvecs beat batch GEMM there.
    # For larger n, batch GEMM amortizes BLAS overhead.
    if n <= _ALC_SMALL_N
        kx = @view work.kx[1:n]
        Kikx = @view work.Kikx[1:n]
        @inbounds for (i, idx) in enumerate(cand_idx)
            _compute_kernel_vector_row!(kx, gp.X, Xcand, idx, gp.d)
            _matvec_small!(Kikx, gp.Ki, kx)
            _alc_score_candidate!(alc, i, idx, kx, Kikx, gvec, kxy, k_ref_vec, k_ref,
                                  gp, Xcand, Xref, n, n_ref, m, df, df_rat, inv_d)
        end
    else
        Ki = Symmetric(gp.Ki)
        batch_size = _ensure_alc_batch_workspace!(work, n, n_cand)
        kx_batch = work.kx_batch
        Kikx_batch = work.Kikx_batch

        @inbounds for first in 1:batch_size:n_cand
            count = min(batch_size, n_cand - first + 1)
            kx_block = @view kx_batch[1:n, 1:count]
            Kikx_block = @view Kikx_batch[1:n, 1:count]
            _compute_kernel_candidates!(kx_block, gp.X, Xcand, cand_idx, first, count, gp.d)
            mul!(Kikx_block, Ki, kx_block)

            for col in 1:count
                i = first + col - 1
                idx = cand_idx[i]
                kx = @view kx_batch[1:n, col]
                Kikx = @view Kikx_batch[1:n, col]
                _alc_score_candidate!(alc, i, idx, kx, Kikx, gvec, kxy, k_ref_vec, k_ref,
                                      gp, Xcand, Xref, n, n_ref, m, df, df_rat, inv_d)
            end
        end
    end

    return alc
end

"""
    alc_gp(gp, Xcand, Xref)

Compute Active Learning Cohn (ALC) acquisition values.

ALC measures expected variance reduction at reference points Xref
if we were to add each candidate point from Xcand to the design.
"""
function alc_gp(gp::GP{T}, Xcand::AbstractMatrix{T}, Xref::AbstractMatrix{T}) where {T}
    n_cand = size(Xcand, 1)
    alc = Vector{T}(undef, n_cand)
    _alc_gp_idx!(alc, gp, Xcand, 1:n_cand, Xref)
    return alc
end

"""
    _mspe_gp_idx!(mspe, gp, Xcand, cand_idx, Xref)

Internal low-allocation MSPE kernel for candidate indices.
"""
function _mspe_gp_idx!(mspe::AbstractVector{T}, gp::GP{T},
                       Xcand::AbstractMatrix{T},
                       cand_idx::AbstractVector{<:Integer},
                       Xref::AbstractMatrix{T}) where {T}
    n = size(gp.X, 1)
    df = T(n)

    # Reuse mspe buffer to store ALC first
    _alc_gp_idx!(mspe, gp, Xcand, cand_idx, Xref)

    # Predict at reference locations
    pred_ref = pred_gp(gp, Xref; lite=true)
    s2avg = mean(pred_ref.s2)

    # Compute MSPE scaling factors
    dnp = (df + one(T)) / (df - one(T))
    dnp2 = dnp * (df - 2) / df

    # MSPE = dnp * s2avg - dnp2 * alc
    @inbounds for i in 1:length(cand_idx)
        mspe[i] = dnp * s2avg - dnp2 * mspe[i]
    end

    return mspe
end

function _mspe_gp_idx!(mspe::AbstractVector{T}, gp::GP{T},
                       Xcand::AbstractMatrix{T},
                       cand_idx::AbstractVector{<:Integer},
                       Xref::AbstractMatrix{T},
                       work::ALCWorkspace{T}) where {T}
    n = size(gp.X, 1)
    df = T(n)

    # Reuse mspe buffer to store ALC first
    _alc_gp_idx!(mspe, gp, Xcand, cand_idx, Xref, work)

    # Predict at reference locations
    pred_ref = pred_gp(gp, Xref; lite=true)
    s2avg = mean(pred_ref.s2)

    # Compute MSPE scaling factors
    dnp = (df + one(T)) / (df - one(T))
    dnp2 = dnp * (df - 2) / df

    # MSPE = dnp * s2avg - dnp2 * alc
    @inbounds for i in 1:length(cand_idx)
        mspe[i] = dnp * s2avg - dnp2 * mspe[i]
    end

    return mspe
end

"""
    mspe_gp(gp, Xcand, Xref)

Compute Mean Squared Prediction Error (MSPE) acquisition values.

MSPE is related to ALC and includes the current prediction variance.

# Arguments
- `gp::GP`: Gaussian Process model
- `Xcand::Matrix`: candidate points (n_cand x m)
- `Xref::Matrix`: reference points (n_ref x m)

# Returns
- `Vector`: MSPE values for each candidate point
"""
function mspe_gp(gp::GP{T}, Xcand::AbstractMatrix{T}, Xref::AbstractMatrix{T}) where {T}
    n_cand = size(Xcand, 1)
    mspe = Vector{T}(undef, n_cand)
    _mspe_gp_idx!(mspe, gp, Xcand, 1:n_cand, Xref)
    return mspe
end

# ============================================================================
# Separable GP Acquisition Functions
# ============================================================================

"""
    _compute_kernel_vector_sep!(k, X, x, d)

Compute separable squared exponential kernel between rows of X and vector x.
k[i] = exp(-sum((X[i,j] - x[j])^2 / d[j] for j in 1:m))
"""
function _compute_kernel_vector_sep!(k::AbstractVector{T}, X::AbstractMatrix{T},
                                     x::AbstractVector{T}, d::Vector{T}) where {T}
    n, m = size(X)
    @inbounds for i in 1:n
        dist_sq = zero(T)
        @turbo for j in 1:m
            diff = X[i, j] - x[j]
            dist_sq += diff * diff / d[j]
        end
        k[i] = exp(-dist_sq)
    end
    return k
end

"""
    _compute_kernel_vector_row_sep!(k, X1, X2, row, d)

Compute separable kernel between rows of X1 and a specific row of X2.
k[i] = exp(-sum((X1[i,j] - X2[row,j])^2 / d[j] for j in 1:m))
"""
function _compute_kernel_vector_row_sep!(k::AbstractVector{T}, X1::AbstractMatrix{T},
                                         X2::AbstractMatrix{T}, row::Int, d::Vector{T}) where {T}
    n, m = size(X1)
    @inbounds for i in 1:n
        dist_sq = zero(T)
        @turbo for j in 1:m
            diff = X1[i, j] - X2[row, j]
            dist_sq += diff * diff / d[j]
        end
        k[i] = exp(-dist_sq)
    end
    return k
end

"""
    _compute_kernel_sep!(K, X1, X2, d)

Compute separable squared exponential kernel between rows of X1 and X2.
K[i,j] = exp(-sum((X1[i,k] - X2[j,k])^2 / d[k] for k in 1:m))
"""
function _compute_kernel_sep!(K::AbstractMatrix{T}, X1::AbstractMatrix{T},
                              X2::AbstractMatrix{T}, d::Vector{T}) where {T}
    n1, m = size(X1)
    n2 = size(X2, 1)
    @inbounds for j in 1:n2
        for i in 1:n1
            dist_sq = zero(T)
            @turbo for k in 1:m
                diff = X1[i, k] - X2[j, k]
                dist_sq += diff * diff / d[k]
            end
            K[i, j] = exp(-dist_sq)
        end
    end
    return K
end

"""
    _alc_gp_idx!(alc, gp::GPsep, Xcand, cand_idx, Xref)

Internal low-allocation ALC kernel for separable GP.
Computes ALC criteria for rows in `Xcand` specified by `cand_idx`.
"""
function _alc_gp_idx!(alc::AbstractVector{T}, gp::GPsep{T},
                      Xcand::AbstractMatrix{T},
                      cand_idx::AbstractVector{<:Integer},
                      Xref::AbstractMatrix{T}) where {T}
    work = ALCWorkspace{T}()
    return _alc_gp_idx!(alc, gp, Xcand, cand_idx, Xref, work)
end

function _alc_gp_idx!(alc::AbstractVector{T}, gp::GPsep{T},
                      Xcand::AbstractMatrix{T},
                      cand_idx::AbstractVector{<:Integer},
                      Xref::AbstractMatrix{T},
                      work::ALCWorkspace{T}) where {T}
    n = size(gp.X, 1)
    n_ref = size(Xref, 1)
    df = T(n)

    _ensure_alc_workspace!(work, n, n_ref)

    # Pre-compute k(X, Xref) using separable kernel into capacity-backed buffers
    k_ref_vec = @view work.k_ref_vec[1:n]
    if n_ref == 1
        _compute_kernel_vector_row_sep!(k_ref_vec, gp.X, Xref, 1, gp.d)
        k_ref = work.k_ref
    else
        k_ref = @view work.k_ref[1:n, 1:n_ref]
        _compute_kernel_sep!(k_ref, gp.X, Xref, gp.d)
    end

    Ki = Symmetric(gp.Ki)
    kx = @view work.kx[1:n]
    Kikx = @view work.Kikx[1:n]
    gvec = @view work.gvec[1:n]
    kxy = n_ref > 1 ? (@view work.kxy[1:n_ref]) : work.kxy

    df_rat = df / (df - 2)
    m = size(gp.X, 2)

    @inbounds for (i, idx) in enumerate(cand_idx)
        # kx = k(X, Xcand[idx,:]) using separable kernel
        _compute_kernel_vector_row_sep!(kx, gp.X, Xcand, idx, gp.d)

        # Kikx = Ki * kx (in-place); local designs stay small
        if n <= 64
            _matvec_small!(Kikx, gp.Ki, kx)
        else
            mul!(Kikx, Ki, kx)
        end

        # mui = 1 + g - kx' * Ki * kx
        dot_kx = zero(T)
        @turbo for j in 1:n
            dot_kx += kx[j] * Kikx[j]
        end
        mui = one(T) + gp.g - dot_kx

        if mui <= sqrt(eps(T))
            alc[i] = T(-Inf)
            continue
        end

        inv_mui = one(T) / mui
        @turbo for j in 1:n
            gvec[j] = -Kikx[j] * inv_mui
        end

        if n_ref == 1
            # kxy scalar using separable kernel
            dist_sq = zero(T)
            @turbo for j in 1:m
                diff = Xref[1, j] - Xcand[idx, j]
                dist_sq += diff * diff / gp.d[j]
            end
            kxy_val = exp(-dist_sq)

            kg = zero(T)
            @turbo for j in 1:n
                kg += k_ref_vec[j] * gvec[j]
            end
            ktKikx = kg * kg * mui + 2 * kg * kxy_val + kxy_val * kxy_val * inv_mui
            alc[i] = (gp.phi / df) * df_rat * ktKikx
        else
            # kxy = k(Xcand[idx,:], Xref) using separable kernel
            _compute_kernel_vector_row_sep!(kxy, Xref, Xcand, idx, gp.d)
            alc_sum = _alc_inner_sum(k_ref, gvec, kxy, mui, inv_mui, gp.phi, df, n, n_ref)
            alc[i] = alc_sum * df_rat / n_ref
        end
    end

    return alc
end

"""
    alc_gp(gp::GPsep, Xcand, Xref)

Compute Active Learning Cohn (ALC) acquisition values for separable GP.
"""
function alc_gp(gp::GPsep{T}, Xcand::AbstractMatrix{T}, Xref::AbstractMatrix{T}) where {T}
    n_cand = size(Xcand, 1)
    alc = Vector{T}(undef, n_cand)
    _alc_gp_idx!(alc, gp, Xcand, 1:n_cand, Xref)
    return alc
end
