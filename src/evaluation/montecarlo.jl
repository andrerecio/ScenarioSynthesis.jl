# Monte Carlo evaluation design, the method of the paper: docs/method/methodology.md §8.1–8.3.

"""
    MonteCarlo(n; rng = Random.default_rng(), normalize = true)

Evaluation of the densities on a random sample of `n` draws from the reference, with importance
weights for the components: the method of the paper, and a method for [`discretize`](@ref).

Every draw is a node with base probability `1/n`, and component `j` has weight proportional to
`p_j(y) / p(y)` on it. The expected misclassification rate and the effective sample size computed
on such a design are the sample estimators of the paper.

With normalised weights, the default, the estimate of the expected misclassification rate lies
between 0 and 0.5 on every sample, as the rate itself does. Its error falls as `1/√n` only for a
component with a positive effective sample size (`∫ p_j² / p` finite), and is larger the smaller
that size: a standard deviation of about 0.002 at `n = 10^6` for an effective sample size of
0.8% (a scenario of the paper's Table 5). For a component heavier-tailed than the reference,
whose effective sample size is 0, it falls more slowly than `1/√n`. With weights that are not
normalised each draw contributes a number between 0 and 1, so that the standard deviation is at
most `0.5 / √n`, `5e-4` at `n = 10^6`; but the estimate is not bounded by 0.5, and a small sample
can exceed it: two draws below 0.5 give 2/3 for `Uniform(0, 0.5)` against `Uniform(0, 1)`.
[`Quadrature`](@ref), the default for one variable and for two on a Gaussian copula, has no
sampling error.

# Keywords

- `rng`: the random number generator. It is advanced by every use, so that two designs built with
  the same `MonteCarlo` object are based on different samples; pass a freshly seeded generator
  (`rng = Xoshiro(1)`) for a reproducible one.
- `normalize`: `true` scales the weights of each component to sum to one, as in the paper. This
  is the choice for densities known up to a constant, but it also hides any mass a component has
  where the reference has none; [`captured_mass`](@ref) reports it. `false` keeps the weights
  `p_j(y) / (n p(y))` as they are, for properly normalised densities.

The reference needs `rand` and `logpdf`, the components `logpdf`. Distributions of several
variables are evaluated in the same way: this is the method that works in any dimension.

Two limits of the sample estimators, neither of which shows in the numbers themselves: the
effective sample size of a component with heavier tails than the reference is overstated,
erratically, because the draws that matter are too rare to be in the sample; and a component with
mass outside the support of the reference looks more concordant than it is when the weights are
normalised. Quadrature has neither limit.

# Examples

```julia
using Random
method = MonteCarlo(100_000; rng = Xoshiro(1))
design = discretize(Normal(), [Normal(0.5, 1), Normal(-0.3, 0.8)], method)
emr(design, [0.4, 0.6])
```
"""
struct MonteCarlo{R<:AbstractRNG} <: EvaluationMethod
    n::Int
    rng::R
    normalize::Bool

    function MonteCarlo(n::Integer; rng::AbstractRNG = default_rng(), normalize::Bool = true)
        n >= 2 || throw(ArgumentError("the number of draws must be at least 2; got $n"))
        return new{typeof(rng)}(Int(n), rng, normalize)
    end
end

function Base.show(io::IO, method::MonteCarlo)
    return print(io, "MonteCarlo(", method.n, " draws, ",
                 method.normalize ? "self-normalised weights" : "weights not normalised", ")")
end

# Log density of `d` at the draws, computed once for each distinct distribution. A tilt on
# percentiles is its baseline rescaled piecewise, so the baseline shared by the scenarios — whose
# density is the expensive part — is evaluated a single time.
function _log_density!(cache::IdDict{Any,Vector{Float64}}, d, y::Vector{Float64})
    haskey(cache, d) && return cache[d]
    values = _log_density(cache, d, y)
    cache[d] = values
    return values
end

_log_density(cache, d, y::Vector{Float64}) = Float64[logpdf(d, x) for x in y]

function _log_density(cache, d::PercentileTilt, y::Vector{Float64})
    base = _log_density!(cache, d.baseline, y)
    logscale = log.(d.scale)
    return Float64[base[i] + logscale[_interval(d, y[i])] for i in eachindex(y)]
end

function _log_density(cache, d::ScoreTilt, y::Vector{Float64})
    base = _log_density!(cache, d.baseline, y)
    return Float64[base[i] == -Inf ? -Inf : base[i] + _score_exponent(d.scores, d.tilting, y[i]) - d.lognorm
                   for i in eachindex(y)]
end

function discretize(reference::ContinuousUnivariateDistribution,
                    components::Union{AbstractVector,Tuple}, method::MonteCarlo)
    K = length(components)
    K >= 1 || throw(ArgumentError("at least one component is needed"))
    all(d -> d isa ContinuousUnivariateDistribution, components) ||
        throw(ArgumentError("the components must be continuous univariate distributions, as the reference is"))
    n = method.n
    y = convert(Vector{Float64}, rand(method.rng, reference, n))
    cache = IdDict{Any,Vector{Float64}}()
    logp = _log_density!(cache, reference, y)
    return _importance_design(y, logp, [_log_density!(cache, d, y) for d in components], method)
end

# The design of a sample: `nodes` drawn from the reference, with its log density `logp` and the
# log density `logds[j]` of each component at them.
function _importance_design(nodes::AbstractVector, logp::Vector{Float64},
                            logds::Vector{Vector{Float64}}, method::MonteCarlo)
    n, K = length(nodes), length(logds)
    all(isfinite, logp) ||
        throw(ArgumentError("the log density of the reference is not finite at one of its own draws"))

    M = Matrix{Float64}(undef, n, K)
    captured = Vector{Float64}(undef, K)
    for (j, logd) in enumerate(logds)
        # Ratios relative to the largest one, so that nothing overflows before the normalisation.
        top = -Inf
        @inbounds for i in 1:n
            r = logd[i] - logp[i]
            isnan(r) && throw(ArgumentError("the log density of component $j is not a number at a draw of the reference"))
            top = max(top, r)
        end
        top < Inf ||
            throw(ArgumentError("the density of component $j is infinite at a draw of the reference"))
        if top == -Inf
            method.normalize &&
                throw(ArgumentError("component $j has no density at any of the $n draws of the reference, so its weights cannot be normalised"))
            captured[j] = 0.0
            fill!(view(M, :, j), 0.0)
            continue
        end
        total = 0.0
        @inbounds for i in 1:n
            r = exp(logd[i] - logp[i] - top)
            M[i, j] = r
            total += r
        end
        captured[j] = _exp_times(top, total / n)
        factor = method.normalize ? inv(total) : _exp_times(top, 1 / n)
        # Without normalisation the weights add up to the captured mass, which can overflow
        # where each weight does not: a hundred log ratios of 710 gave weights of 2.5e306 and a
        # mass and a captured mass of Inf, and an ESS of NaN.
        (isfinite(factor) && (method.normalize || isfinite(captured[j]))) ||
            throw(ArgumentError("the weights of component $j overflow; use `normalize = true`"))
        @inbounds for i in 1:n
            M[i, j] *= factor
        end
        method.normalize || isfinite(sum(view(M, :, j))) ||
            throw(ArgumentError("the weights of component $j overflow; use `normalize = true`"))
    end

    β = fill(1 / n, n)
    mass = vec(sum(M; dims = 1))
    return EvaluationDesign(nodes, β, M, mass, captured, 1.0, _cross_moments(β, M), true)
end

# exp(t) s for 0 < s <= 1: as written where exp(t) is a number, and from the logarithms where
# only the product is. Above a largest log ratio of 709.78 exp(t) overflowed while the mean ratio
# did not: `captured_mass` was Inf, and without normalisation the weights were refused as
# overflowing.
_exp_times(t::Float64, s::Float64) = (e = exp(t); isfinite(e) ? e * s : exp(t + log(s)))

# Several variables: the draws are the columns of a matrix, and each is a node.
function discretize(reference::ContinuousMultivariateDistribution,
                    components::Union{AbstractVector,Tuple}, method::MonteCarlo)
    K = length(components)
    K >= 1 || throw(ArgumentError("at least one component is needed"))
    d = length(reference)
    all(c -> c isa ContinuousMultivariateDistribution && length(c) == d, components) ||
        throw(ArgumentError("the components must be continuous distributions of the same $d variables as the reference"))
    Y = convert(Matrix{Float64}, rand(method.rng, reference, method.n))
    cache = IdDict{Any,Vector{Float64}}()
    density(c) = get!(() -> convert(Vector{Float64}, logpdf(c, Y)), cache, c)
    logp = density(reference)
    return _importance_design(collect(eachcol(Y)), logp, [density(c) for c in components], method)
end
