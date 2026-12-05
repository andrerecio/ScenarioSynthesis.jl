# Objective of the weight search and its derivatives: docs/method/methodology.md §4.4 and (8.3).

"""
    default_epsilon(K::Integer)
    default_epsilon(design)

Default strength of the Dirichlet prior on the weights, `0.005 / K` for `K` mixture components
(the baseline, the alternative scenarios and the backstop, if any). See
[`synthesis_weights`](@ref).
"""
function default_epsilon(K::Integer)
    K >= 1 || throw(ArgumentError("the number of components must be positive; got $K"))
    return 0.005 / K
end
default_epsilon(design::EvaluationDesign) = default_epsilon(_ncomponents(design))

# EMR at α with its gradient and Hessian (8.3). `g` and `H` are overwritten; the value is returned.
function _emr_derivatives!(g::Vector{T}, H::Matrix{T}, β::Vector{T}, M::Matrix{T},
                           α::Vector{T}) where {T}
    K = length(α)
    fill!(g, zero(T))
    fill!(H, zero(T))
    π = zero(T)
    tiny = sqrt(floatmin(T))
    @inbounds for i in eachindex(β)
        b = β[i]
        b > 0 || continue          # no reference mass: nothing to misclassify
        F = zero(T)
        for j in 1:K
            F += M[i, j] * α[j]
        end
        s = b + F
        π += b * (F / s)
        w1 = (b / s)^2
        if s >= tiny
            w2 = 2 * w1 / s
            for k in 1:K
                mk = M[i, k]
                mk == 0 && continue
                g[k] += w1 * mk
                wk = w2 * mk
                for j in 1:k
                    H[j, k] -= wk * M[i, j]
                end
            end
        else
            # A node far in a tail where the reference and the mixture underflow: 2 w1 / s would
            # overflow, and Inf times a zero mass is NaN. The term 2 b² m_j m_k / s³ is formed as
            # 2 v_j v_k with v = (b / s) m / √s, whose factors cannot overflow.
            q = (b / s) / sqrt(s)
            for k in 1:K
                mk = M[i, k]
                mk == 0 && continue
                g[k] += w1 * mk
                vk = 2 * q * mk
                for j in 1:k
                    H[j, k] -= vk * (q * M[i, j])
                end
            end
        end
    end
    @inbounds for k in 1:K, j in 1:(k - 1)
        H[k, j] = H[j, k]
    end
    return π
end

# λ(α) = log π(α) + ε Σ log α_j, (4.2).
function _objective(β::Vector{T}, M::Matrix{T}, α::Vector{T}, ε::T) where {T}
    value = log(_emr(β, M, α))
    if ε > 0
        @inbounds for j in eachindex(α)
            value += ε * log(α[j])
        end
    end
    return value
end

# Gradient and Hessian of λ from those of π, (4.7), in place.
function _objective_derivatives!(g::Vector{T}, H::Matrix{T}, π::T, α::Vector{T}, ε::T) where {T}
    K = length(α)
    g ./= π
    @inbounds for k in 1:K, j in 1:K
        H[j, k] = H[j, k] / π - g[j] * g[k]
    end
    if ε > 0
        @inbounds for j in 1:K
            g[j] += ε / α[j]
            H[j, j] -= ε / α[j]^2
        end
    end
    return nothing
end
