# Evaluation design: docs/method/methodology.md §8.3.

"""
    EvaluationMethod

Supertype of the ways to build an [`EvaluationDesign`](@ref) with [`discretize`](@ref).
[`Quadrature`](@ref) is deterministic, for one variable or two on a Gaussian copula;
[`MonteCarlo`](@ref) is the sampling method of the paper, in any number of variables.
"""
abstract type EvaluationMethod end

"""
    EvaluationDesign(nodes, β, M)

Discrete representation of a reference density `p` and of `K` component densities `p_1, …, p_K` on
a common set of `n` nodes — everything the concordance measures and the weight optimiser need.

# Fields

- `nodes`: the `n` evaluation points.
- `β`: base probabilities, the mass of the reference at each node.
- `M`: `n × K` matrix of component masses, `M[i, j]` being the mass of component `j` at node `i`.
- `mass`: total mass of each component in `M`, the sum of its column.
- `captured`: mass of each component found on the nodes before any normalisation of `M`; see
  [`captured_mass`](@ref). The same as `mass` unless the weights were normalised.
- `refmass`: mass of the reference captured by the design.
- `C`: `K × K` matrix of cross moments `∫ p_j p_k / p`, from which the effective sample size of any
  mixture follows. An entry is `Inf` when the integral diverges in an infinite tail; for a
  divergence at a finite end of the support see [`ess`](@ref). It is stored in the design's type,
  and is `Inf` too where it exceeds the largest number of that type (65504 in Float16).
- `converged`: `false` when the method that built the design could not reach its tolerance.

With weights `α` and `F = M α`, the expected misclassification rate of the mixture is
`Σ_i β_i F_i / (β_i + F_i)` and its effective sample size is `(mass'α)² / (α' C α)`; see
[`emr`](@ref) and [`ess`](@ref).

Designs are normally built by [`discretize`](@ref). The three-argument constructor takes masses
computed elsewhere — a reference sample with importance weights, say, with `β = fill(1/n, n)` and
the weights of component `j` in column `j` of `M` — and derives `mass`, `refmass` and `C` from
them. If the columns of `M` were normalised, the masses they had before can be recorded with the
keyword `captured`.
"""
struct EvaluationDesign{T<:AbstractFloat,N<:AbstractVector}
    nodes::N
    β::Vector{T}
    M::Matrix{T}
    mass::Vector{T}
    captured::Vector{T}
    refmass::T
    C::Matrix{T}
    converged::Bool

    function EvaluationDesign(nodes::N, β::Vector{T}, M::Matrix{T}, mass::Vector{T},
                              captured::Vector{T}, refmass::T, C::Matrix{T},
                              converged::Bool) where {T<:AbstractFloat,N<:AbstractVector}
        n, K = size(M)
        K >= 1 || throw(ArgumentError("an evaluation design needs at least one component"))
        # Without nodes, every component had a mass of 0, an EMR of 0 and an ESS of 0.
        n >= 1 || throw(ArgumentError("an evaluation design needs at least one node"))
        length(nodes) == n ||
            throw(DimensionMismatch("$(length(nodes)) nodes but $n rows of component masses"))
        length(β) == n ||
            throw(DimensionMismatch("$(length(β)) base probabilities but $n rows of component masses"))
        length(mass) == K && length(captured) == K && size(C) == (K, K) ||
            throw(DimensionMismatch("captured masses and cross moments must match the $K components"))
        all(x -> isfinite(x) && x >= 0, β) ||
            throw(ArgumentError("base probabilities must be finite and non-negative"))
        all(x -> isfinite(x) && x >= 0, M) ||
            throw(ArgumentError("component masses must be finite and non-negative"))
        # Masses that add up beyond the largest number of the type gave an ESS of NaN. A
        # captured mass may be infinite (an average density ratio beyond that number, with the
        # weights normalised), but not negative or not a number: -1 and NaN were accepted and
        # returned by `captured_mass`.
        all(x -> isfinite(x) && x >= 0, mass) ||
            throw(ArgumentError("the masses of the components must add up to finite numbers; got $mass: scale them down"))
        all(x -> x >= 0, captured) ||
            throw(ArgumentError("captured masses must be non-negative; got $captured"))
        return new{T,N}(nodes, β, M, mass, captured, refmass, C, converged)
    end
end

function EvaluationDesign(nodes::AbstractVector, β::AbstractVector{<:Real}, M::AbstractMatrix{<:Real};
                          captured::Union{Nothing,AbstractVector{<:Real}} = nothing)
    T = float(promote_type(eltype(β), eltype(M)))
    βv = Vector{T}(β)
    Mm = Matrix{T}(M)
    length(βv) == size(Mm, 1) ||
        throw(DimensionMismatch("$(length(βv)) base probabilities but $(size(Mm, 1)) rows of component masses"))
    mass = vec(sum(Mm; dims = 1))
    found = captured === nothing ? copy(mass) : Vector{T}(captured)
    return EvaluationDesign(nodes, βv, Mm, mass, found, sum(βv), _cross_moments(βv, Mm), true)
end

# C[j, k] = Σ_i M[i, j] M[i, k] / β[i]. Mass placed by two components where the reference has
# none makes the moment infinite, however small the masses. A term is formed as
# (smaller mass / β[i]) × larger mass, and summed in Float64 at least. The product of the two
# masses, formed first, underflowed to zero and the term was dropped: masses of 1e-200 where the
# reference has none gave an ESS of 1 for one of 0, and Float16 masses of 1/8192, the
# reference's own, an ESS of Inf. Where the quotient overflows the term is formed from
# fractions and exponents (`_product_ratio`): a mass of 1e-10 where the reference has 1e-320
# gave an infinite moment, and an ESS of 0, for a term of 1e-300.
function _cross_moments(β::Vector{T}, M::Matrix{T}) where {T}
    n, K = size(M)
    W = promote_type(T, Float64)
    C = zeros(T, K, K)
    @inbounds for k in 1:K, j in 1:k
        s = zero(W)
        for i in 1:n
            smaller, larger = minmax(W(M[i, j]), W(M[i, k]))
            smaller > 0 || continue
            if iszero(β[i])
                s = W(Inf)
                break
            end
            ratio = smaller / W(β[i])
            s += isfinite(ratio) ? ratio * larger : _product_ratio(smaller, larger, W(β[i]))
        end
        C[j, k] = C[k, j] = T(s)
    end
    return C
end

# a b / c for positive finite numbers, with no overflow or underflow on the way: Inf or 0 only
# where the result itself is beyond the range.
function _product_ratio(a::T, b::T, c::T) where {T}
    fa, ea = frexp(a)
    fb, eb = frexp(b)
    fc, ec = frexp(c)
    return ldexp(fa * fb / fc, ea + eb - ec)
end

_ncomponents(design::EvaluationDesign) = size(design.M, 2)

"""
    captured_mass(design)

Mass of each component that falls on the nodes of `design`, before any normalisation.

For a design built by quadrature this is the integral of each component density, so it is 1 up to
the tolerance for a proper density; a different value means the density is not normalised or was
not resolved. For a design built by [`MonteCarlo`](@ref) it is the average of the density ratio
over the draws: an estimate of the mass the component places where the reference has mass. A
value well below 1 means that part of the component lies outside the reach of the reference, which
self-normalised weights hide (methodology §8.2).
"""
captured_mass(design::EvaluationDesign) = copy(design.captured)

function Base.show(io::IO, design::EvaluationDesign)
    return print(io, "EvaluationDesign(", length(design.β), " nodes, ", _ncomponents(design),
                 " components)")
end

function Base.show(io::IO, ::MIME"text/plain", design::EvaluationDesign)
    K = _ncomponents(design)
    println(io, "EvaluationDesign with ", length(design.β), " nodes and ", K,
            K == 1 ? " component" : " components")
    println(io, "  reference mass captured: ", round(design.refmass; sigdigits = 10))
    print(io, "  component mass captured: ", round.(design.captured; sigdigits = 10))
    design.converged || print(io, "\n  tolerance not reached")
    return nothing
end

"""
    discretize(reference, components, method = Quadrature())

Build the [`EvaluationDesign`](@ref) of `reference` and of the densities in `components` (a vector
or tuple, in the order in which weights will be given) with `method`.

The design depends on the densities only, not on any weights, so one design serves every
evaluation of [`emr`](@ref) and [`ess`](@ref) and the whole search for optimal weights.

# Examples

```julia
reference = SkewT(2.7, 2.2, -0.5, 3.4)
design = discretize(reference, [SkewT(1.3, 1.1, 0.0, 50.0), SkewT(1.9, 1.1, 0.0, 50.0)])
emr(design, [0.6, 0.4])
```
"""
function discretize end
