# Concordance measures: docs/method/methodology.md §3 and (8.3)–(8.4).

# p f / (p + f), the integrand of the expected misclassification rate; zero where either vanishes.
@inline function _harmonic(p::Real, f::Real)
    s = p + f
    return s > 0 ? p * (f / s) : zero(s)
end

function _check_weights(design::EvaluationDesign, α::AbstractVector{<:Real})
    K = _ncomponents(design)
    length(α) == K || throw(DimensionMismatch("$(length(α)) weights for $K components"))
    all(a -> isfinite(a) && a >= 0, α) ||
        throw(ArgumentError("weights must be finite and non-negative"))
    # Weights in a low precision miss one by its rounding: the optimiser rounds each of them back
    # to the design's, and `w ./ sum(w)` rounds the sum and every quotient, half a unit in the last
    # place of 1 a weight at most. Half a unit for them all refused one in four vectors of ten
    # Float32 weights normalised that way. Summed in at least Float64.
    T = eltype(α)
    total = sum(promote_type(T, Float64), α)
    tol = T === Float16 || T === Float32 ? K * eps(T) / 2 : 1.0e-8
    isapprox(total, 1; atol = tol) ||
        throw(ArgumentError("weights must sum to one; their sum is $total"))
    return nothing
end

function _check_component(design::EvaluationDesign, j::Integer)
    K = _ncomponents(design)
    1 <= j <= K || throw(BoundsError(design.mass, j))
    return nothing
end

# (8.3), first formula. No checks on α: the optimiser calls this at every step. Summed in
# Float64 at least and returned in the design's type. Summed in that type, a term too small to
# change the sum was lost: a Float16 design of 8192 equal masses, the reference's own, had an
# EMR of 0.125 for 0.5, and a Float32 one of a million masses 0.50452.
function _emr(β::AbstractVector, M::AbstractMatrix, α::AbstractVector)
    T = float(promote_type(eltype(β), eltype(M), eltype(α)))
    W = promote_type(T, Float64)
    s = zero(W)
    @inbounds for i in eachindex(β)
        F = zero(W)
        for j in eachindex(α)
            F += W(M[i, j]) * W(α[j])
        end
        s += _harmonic(W(β[i]), F)
    end
    return T(s)
end

function _emr(β::AbstractVector, M::AbstractMatrix, j::Integer)
    T = float(promote_type(eltype(β), eltype(M)))
    W = promote_type(T, Float64)
    s = zero(W)
    @inbounds for i in eachindex(β)
        s += _harmonic(W(β[i]), W(M[i, j]))
    end
    return T(s)
end

# (8.4), written with the cross moments: (mass'α)² / (α' C α). Components with zero weight are
# skipped, so an infinite moment only matters for components that are in the mixture. A term is
# α_j (α_k C_jk): with weights of at most 1 it cannot overflow, and an infinite moment stays
# infinite. Formed as (α_j α_k) C_jk, two weights of 1e-200 multiplied to zero, and zero times
# an infinite moment gave an ESS of NaN for one of 0. Computed in Float64 at least, as the EMR.
function _ess(design::EvaluationDesign, α::AbstractVector)
    mass, C = design.mass, design.C
    T = float(promote_type(eltype(mass), eltype(C), eltype(α)))
    W = promote_type(T, Float64)
    num = zero(W)
    den = zero(W)
    small = false
    @inbounds for k in eachindex(α)
        α[k] > 0 || continue
        small |= mass[k] > 0 && C[k, k] < floatmin(eltype(C))
        num += W(mass[k]) * W(α[k])
        for j in eachindex(α)
            α[j] > 0 || continue
            den += W(α[j]) * (W(α[k]) * W(C[j, k]))
        end
    end
    isinf(den) && return zero(T)
    if small || den < floatmin(W)
        any(j -> α[j] > 0 && mass[j] > 0, eachindex(α)) || return zero(T)
        if num < floatmin(W)
            # A tiny weight times a tiny column can underflow even before squaring.
            wide = sum(j -> BigFloat(α[j]) * BigFloat(mass[j]), eachindex(α))
            return T(_scaled_ess(design, α, wide))
        end
        return T(_scaled_ess(design, α, num))
    end
    return T(_ess_ratio(num, den))
end

# The ESS of component j alone, in Float64 at least and returned in the design's type. In that
# type the square of a mass above √floatmax overflowed, 256 in Float16, and with C infinite the
# ESS was NaN, where the same weights given as a vector gave 0.
function _ess(design::EvaluationDesign, j::Integer)
    mass, C = design.mass, design.C
    T = float(promote_type(eltype(mass), eltype(C)))
    W = promote_type(T, Float64)
    if mass[j] > 0 && C[j, j] < floatmin(T)
        return T(_scaled_ess(design, j, W(mass[j])))
    end
    return T(_ess_ratio(W(mass[j]), W(C[j, j])))
end

# A positive column can have a second moment too small to store, even zero. In that case
# normalise the mixture on the nodes before squaring it. Keep infinite moments from the
# design authoritative, since quadrature can detect divergence beyond the nodes.
function _scaled_ess(design, α, mass::W) where {W}
    den = zero(W)
    for i in eachindex(design.β)
        f = if α isa Integer
            W(design.M[i, α]) / mass
        else
            sum(j -> _product_ratio(W(α[j]), W(design.M[i, j]), mass), eachindex(α))
        end
        iszero(f) && continue
        iszero(design.β[i]) && return zero(W)
        den += _product_ratio(f, f, W(design.β[i]))
    end
    return inv(den)
end

# Where the square overflows or underflows, form (mass / C) mass instead.
function _ess_ratio(m, c)
    iszero(m) && return zero(m)
    m2 = m^2
    return floatmin(typeof(m)) <= m2 < Inf ? m2 / c : (m / c) * m
end

"""
    emr(design, α)
    emr(design, j::Integer)
    emr(design)
    emr(p, f; method = Quadrature())

Expected misclassification rate (EMR) between a reference density `p` and a density `f`,

    π = ∫ f(y) p(y) / (f(y) + p(y)) dy  ∈ (0, 0.5],

the expected posterior probability of the wrong density for a draw from one of the two, each
equally likely a priori: the error rate of a classifier that assigns the draw to each density with
its posterior probability. It is 0.5 only when the two coincide, falls towards 0 as they
separate, and is symmetric in `p` and `f`. It is not the error rate of the best classifier, the
one that picks the more probable density, which lies between `π / 2` and `π` (methodology §3.1).

- `emr(design, α)`: `f` is the mixture of the components of `design` with weights `α`, which must
  be non-negative and sum to one.
- `emr(design, j)`: `f` is component `j` alone.
- `emr(design)`: the vector of the EMR of each component alone.
- `emr(p, f)`: two densities, discretised with `method`: by quadrature for one variable, or two
  when both are built on a Gaussian copula; otherwise with [`MonteCarlo`](@ref).

# Examples

```julia
emr(Normal(), Normal(1, 1))        # 0.398
```
"""
function emr(design::EvaluationDesign, α::AbstractVector{<:Real})
    _check_weights(design, α)
    return _emr(design.β, design.M, α)
end

function emr(design::EvaluationDesign, j::Integer)
    _check_component(design, j)
    return _emr(design.β, design.M, j)
end

emr(design::EvaluationDesign) = [_emr(design.β, design.M, j) for j in 1:_ncomponents(design)]

"""
    ess(design, α)
    ess(design, j::Integer)
    ess(design)
    ess(p, f; method = Quadrature())

Effective sample size of importance sampling for a density `f` when the draws come from the
reference `p`, as a fraction in `[0, 1]` (the paper reports it as a percentage):

    ESS = 1 / ∫ f(y)² / p(y) dy.

It is 1 only when the two coincide. It is 0 when the integral diverges: when `f` has tails
sufficiently heavier than those of `p`, or puts mass where `p` has none. For a synthesis,
`1 - ess` measures how incomplete the scenario set is relative to the reference.

By [`Quadrature`](@ref), a divergence in an infinite tail gives exactly 0. It is decided from
the tail indices when the reference and the component are Student-t or skew-t densities, or
tilts on percentiles or moved and scaled copies of them, and otherwise from the integrand far
out, 1e50 and 1e100 interquartile ranges of the reference from its median. There a tail within
about 1e-6 of divergence, an integrand that falls like `|y|^-(1 + 1e-6)` or slower, counts as
divergent, although its integral is finite. One at a finite end of
the support (a gamma component against a log-normal reference, near zero) gives
exactly 0 when the cross moment overflows at once, a tiny number such as 1e-283 when it is only
astronomically large, both with `converged = true`; and, for a divergence that is a small power
or a logarithm, a plausible-looking small value with `converged = false` and a warning
(`Uniform(0, 1)` against a `Beta(2, 2)` reference gives 0.06, which is really 0). Check
`converged` of the design before reading a small effective sample size.

For two variables the integral can diverge though that of each variable does not: a component
with Student-t marginals of 50 degrees of freedom against a reference with 90 and 5, all at
correlation 0.5. That too gives exactly 0, with `converged = true`. It is decided from the
correlations and from how fast the tails of the marginals fall, by their tail indices where they
have them, and also next to a finite end that the supports share (methodology §12.6). The
misclassification rates and the weights do not depend on it.

The cross moments of a design are stored in its type, so that one beyond the largest number of
that type is infinite, and the effective sample size then comes out 0: for masses that add to
one, any below about `1 / floatmax(T)`; and any at all for a mass above `√floatmax(T)`, whose
cross moment is at least its square. This matters only in a low precision: in Float16, an ESS
below 1.5e-5, or masses above 256, which are best normalised. When a positive component's
second moment is too small to store accurately, the ESS is computed on the nodes after
normalising the mixture.

The arguments are as for [`emr`](@ref). Unlike the EMR, the ESS is not symmetric: `p` is the
density the draws come from.

# Examples

```julia
ess(Normal(), Normal(1, 1))        # exp(-1) = 0.368
ess(TDist(4), TDist(2))            # 0.0: the second density has much heavier tails
```
"""
function ess(design::EvaluationDesign, α::AbstractVector{<:Real})
    _check_weights(design, α)
    return _ess(design, α)
end

function ess(design::EvaluationDesign, j::Integer)
    _check_component(design, j)
    return _ess(design, j)
end

ess(design::EvaluationDesign) = [_ess(design, j) for j in 1:_ncomponents(design)]

const _Density = Union{ContinuousUnivariateDistribution,ContinuousMultivariateDistribution}

emr(p::_Density, f::_Density; method::EvaluationMethod = Quadrature()) =
    emr(discretize(p, (f,), method), 1)

ess(p::_Density, f::_Density; method::EvaluationMethod = Quadrature()) =
    ess(discretize(p, (f,), method), 1)
