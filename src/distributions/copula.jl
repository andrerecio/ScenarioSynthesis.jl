# Joint distributions from marginals and a Gaussian copula: docs/method/methodology.md §12.4.

"""
    GaussianCopulaDistribution(marginals, correlation)

Joint distribution of several variables with the given `marginals` (continuous univariate
distributions, one for each variable) tied together by a Gaussian copula with the given
`correlation`: a matrix, or a single number for two variables. Its smallest eigenvalue must be at
least `1e-10` (in two variables, `|ρ| ≤ 1 − 1e-10`): a correlation of variables that are linearly
dependent, or nearly, is refused.

Each variable keeps exactly its marginal distribution, whatever the correlation. The dependence
is that of a normal vector: with `z` normal with unit variances and correlations `correlation`,
variable `k` is the quantile of its marginal at the probability `Φ(z_k)`. There is no dependence
in the tails beyond what the correlation implies. `correlation` is the correlation of `z`, not of
the variables themselves, which is somewhat smaller in absolute value for skewed or heavy-tailed
marginals.

It is a `ContinuousMultivariateDistribution`: `rand`, `pdf`, `logpdf`, `length`, `mean` and `var`
are defined. The marginals are in the field `marginals`, the correlation matrix in `correlation`.

This is the construction of Adrian, Giannone, Luciani and West (2026) for the joint analysis of
growth and inflation. A scenario with other point forecasts is the same distribution moved, see
[`location_shift`](@ref).

# Examples

```julia
growth = SkewT(2.5, 1.3, -0.3, 3.0)
inflation = SkewT(1.3, 0.75, 1.0, 30.0)
d = GaussianCopulaDistribution([growth, inflation], 0.3)
rand(d, 5)                    # five draws, one in each column
logpdf(d, [2.0, 1.8])
```
"""
struct GaussianCopulaDistribution <: Distributions.ContinuousMultivariateDistribution
    marginals::Vector{ContinuousUnivariateDistribution}
    correlation::Matrix{Float64}
    # Derived once: the lower Cholesky factor of the correlation, the matrix of the quadratic form
    # of the copula density, R⁻¹ − I, and log det R.
    factor::Matrix{Float64}
    form::Matrix{Float64}
    logdet::Float64

    function GaussianCopulaDistribution(marginals::AbstractVector, correlation::AbstractMatrix{<:Real})
        d = length(marginals)
        d >= 1 || throw(ArgumentError("at least one marginal distribution is needed"))
        all(m -> m isa ContinuousUnivariateDistribution, marginals) ||
            throw(ArgumentError("the marginals must be continuous univariate distributions"))
        size(correlation) == (d, d) ||
            throw(DimensionMismatch("$d marginals but a correlation matrix of size $(size(correlation))"))
        R = Matrix{Float64}(correlation)
        all(isfinite, R) || throw(ArgumentError("the correlation matrix must be finite"))
        maximum(abs, R - R') <= 1.0e-10 ||
            throw(ArgumentError("the correlation matrix must be symmetric"))
        all(i -> abs(R[i, i] - 1) <= 1.0e-10, 1:d) ||
            throw(ArgumentError("the correlation matrix must have ones on its diagonal"))
        R = (R + R') / 2
        for i in 1:d
            R[i, i] = 1.0
        end
        # Positive definite with a margin. Whether a Cholesky factor exists decides nothing for a
        # matrix of rank below d: rounding made about half of them pass, with a log determinant
        # near -35 and a density of +14.6 at the origin and -1e11 a hundredth away from the
        # subspace. The smallest eigenvalue does not depend on the order of the variables; in two
        # it is 1 - |ρ|.
        λ = eigmin(Symmetric(R))
        λ >= _MIN_EIGENVALUE ||
            throw(ArgumentError("the correlation matrix must be positive definite, with a smallest " *
                                "eigenvalue of at least $_MIN_EIGENVALUE (in two variables, |ρ| up " *
                                "to 1 - $_MIN_EIGENVALUE); got $λ: the variables are linearly " *
                                "dependent, or nearly"))
        C = cholesky(Symmetric(R))
        L = Matrix(C.L)
        form = inv(Symmetric(R)) - I
        return new(collect(ContinuousUnivariateDistribution, marginals), R, L, Matrix(form),
                   2 * sum(log, diag(L)))
    end
end

const _MIN_EIGENVALUE = 1.0e-10   # smallest eigenvalue of a correlation matrix

function GaussianCopulaDistribution(marginals::AbstractVector, correlation::Real)
    length(marginals) == 2 ||
        throw(ArgumentError("a single correlation is for two variables; give a matrix for $(length(marginals))"))
    -1 < correlation < 1 ||
        throw(ArgumentError("the correlation must be strictly between -1 and 1; got $correlation"))
    return GaussianCopulaDistribution(marginals, [1.0 correlation; correlation 1.0])
end

Base.length(d::GaussianCopulaDistribution) = length(d.marginals)
Base.eltype(::Type{GaussianCopulaDistribution}) = Float64
params(d::GaussianCopulaDistribution) = (d.marginals, d.correlation)
mean(d::GaussianCopulaDistribution) = Float64[mean(m) for m in d.marginals]
var(d::GaussianCopulaDistribution) = Float64[var(m) for m in d.marginals]

function insupport(d::GaussianCopulaDistribution, x::AbstractVector{<:Real})
    return length(x) == length(d) && all(k -> insupport(d.marginals[k], x[k]), eachindex(d.marginals))
end

function Base.show(io::IO, d::GaussianCopulaDistribution)
    print(io, "GaussianCopulaDistribution(")
    join(io, d.marginals, ", ")
    if length(d) == 2
        print(io, "; correlation = ", d.correlation[1, 2], ")")
    else
        print(io, "; ", length(d), " variables)")
    end
    return nothing
end

# What a user set, and not what the constructor derived from it.
function Base.show(io::IO, ::MIME"text/plain", d::GaussianCopulaDistribution)
    println(io, "GaussianCopulaDistribution of ", length(d), " variables")
    for (k, m) in enumerate(d.marginals)
        println(io, "  ", k, ": ", m)
    end
    if length(d) == 2
        print(io, "  correlation: ", d.correlation[1, 2])
    else
        print(io, "  correlation: ")
        show(io, d.correlation)
    end
    return nothing
end

# The marginal distribution of variable `k`, where it is known.
_marginal(d::ContinuousUnivariateDistribution, k::Int) = d
_marginal(d::GaussianCopulaDistribution, k::Int) = d.marginals[k]
_marginal(d::Distributions.AbstractMvNormal, k::Int) = Distributions.Normal(mean(d)[k], sqrt(var(d)[k]))
function _marginal(d::Distributions.AbstractMixtureModel, k::Int)
    parts = [_marginal(part, k) for part in Distributions.components(d)]
    return any(isnothing, parts) ? nothing :
           MixtureModel(collect(ContinuousUnivariateDistribution, parts), Distributions.probs(d))
end
_marginal(d, k::Int) = nothing

# Logarithms of the two tail probabilities, accurate where the probabilities underflow:
# methodology §12.4. For a mixture Distributions computes them as the logarithm of a rounded
# probability, `log(1 - cdf)` on the right, which is −Inf about eight standard deviations out for
# a normal part. An affine transformation passes them on to its base, so it needs a method too, and
# so does a truncated distribution. Those of a Student-t are lost by StatsFuns far out
# (`_without_skew`): on a marginal TDist(1) the grid stopped with a normal score that was not finite.
_logcdf(m, x::Real) = logcdf(m, x)
_logccdf(m, x::Real) = logccdf(m, x)
_logcdf(m::Distributions.UnivariateMixture, x::Real) = _logmixture(_logcdf, m, x)
_logccdf(m::Distributions.UnivariateMixture, x::Real) = _logmixture(_logccdf, m, x)
function _logcdf(m::Distributions.AffineDistribution, x::Real)
    z = (x - m.μ) / m.σ
    return m.σ > 0 ? _logcdf(m.ρ, z) : _logccdf(m.ρ, z)
end
function _logccdf(m::Distributions.AffineDistribution, x::Real)
    z = (x - m.μ) / m.σ
    return m.σ > 0 ? _logccdf(m.ρ, z) : _logcdf(m.ρ, z)
end
_logcdf(m::Distributions.TDist, x::Real) = logcdf(_without_skew(m), x)
_logccdf(m::Distributions.TDist, x::Real) = logccdf(_without_skew(m), x)
function _logcdf(m::Distributions.Truncated, x::Real)
    lo, hi = _truncation(m)
    return x <= lo ? -Inf : x >= hi ? 0.0 : min(_logmass_between(m.untruncated, lo, x) - m.logtp, 0.0)
end
function _logccdf(m::Distributions.Truncated, x::Real)
    lo, hi = _truncation(m)
    return x <= lo ? 0.0 : x >= hi ? -Inf : min(_logmass_between(m.untruncated, x, hi) - m.logtp, 0.0)
end

# `_mass_between` in logarithms.
function _logmass_between(d, a::Real, b::Real)
    a == -Inf && return _logcdf(d, b)
    b == Inf && return _logccdf(d, a)
    more, less = _logcdf(d, a) > -logtwo ? (_logccdf(d, a), _logccdf(d, b)) : (_logcdf(d, b), _logcdf(d, a))
    return more == -Inf ? more : more + _log1mexp(less - more)
end

# log Σ wᵢ exp(f(partᵢ, x)), without leaving logarithms.
function _logmixture(f, m, x::Real)
    terms = [log(w) + f(part, x) for (part, w) in zip(Distributions.components(m), Distributions.probs(m)) if w > 0]
    top = maximum(terms)
    isfinite(top) || return top
    return top + log(sum(t -> exp(t - top), terms))
end

# Standard normal score of the outcome `x` under the marginal `m`: Φ⁻¹(F(x)), computed from the
# logarithm of the nearer tail so that it stays accurate far from the centre.
function _normal_score(m::ContinuousUnivariateDistribution, x::Real)
    lower = _logcdf(m, x)
    return lower <= -logtwo ? norminvlogcdf(lower) : norminvlogccdf(_logccdf(m, x))
end

# The outcome with standard normal score `z` under the marginal `m`.
_from_score(m::ContinuousUnivariateDistribution, z::Real) =
    z <= 0 ? quantile(m, normcdf(z)) : cquantile(m, normccdf(z))

# Log density of the copula at the scores `z`: −½ log det R − ½ z'(R⁻¹ − I)z. The terms of
# R⁻¹ − I that are 0 are left out, so that a score of a variable independent of the others may be
# infinite.
function _copula_logdensity(d::GaussianCopulaDistribution, z::AbstractVector{<:Real})
    q = 0.0
    @inbounds for j in eachindex(z), i in eachindex(z)
        f = d.form[i, j]
        iszero(f) || (q += z[i] * f * z[j])
    end
    return -(d.logdet + q) / 2
end

# A score is infinite at an end of a bounded support, where the marginal's density need not be 0.
# There the copula's density is 0 if the variable is correlated with another, and does not depend
# on the score otherwise: an independent copula of two uniforms had a log density of -Inf on the
# edges of the square, for 0. An outcome that is not a number has a log density that is not a
# number, as for the normal distributions of Distributions; it was -Inf.
function Distributions._logpdf(d::GaussianCopulaDistribution, x::AbstractVector{<:Real})
    any(isnan, x) && return NaN
    total = 0.0
    z = Vector{Float64}(undef, length(d))
    for (k, m) in enumerate(d.marginals)
        lf = logpdf(m, x[k])
        isnan(lf) && return NaN
        lf == -Inf && return -Inf
        total += lf
        z[k] = _normal_score(m, x[k])
    end
    for k in eachindex(z)
        (isfinite(z[k]) || all(iszero, view(d.form, :, k))) || return -Inf
    end
    return total + _copula_logdensity(d, z)
end

function Distributions._rand!(rng::AbstractRNG, d::GaussianCopulaDistribution, x::AbstractVector{<:Real})
    n = length(d)
    e = randn(rng, n)
    @inbounds for k in 1:n
        z = 0.0
        for j in 1:k
            z += d.factor[k, j] * e[j]
        end
        x[k] = _from_score(d.marginals[k], z)
    end
    return x
end

"""
    location_shift(baseline, median)

The distribution `baseline` moved, without any change of shape, so that its median is `median`.
For a joint distribution of several variables (a [`GaussianCopulaDistribution`](@ref)), `median`
has one value for each variable: every marginal is moved and the dependence is unchanged.

This is how Adrian, Giannone, Luciani and West (2026) turn the point forecast of a scenario into
a density: the scenario has the uncertainty of the baseline around its own forecast. The other
construction, in which the scenario stays inside the baseline and takes the forecast as its
median by reweighting, is [`tilt`](@ref). A shift moves every percentile by the same amount; a
tilt moves the median and leaves the tails where they were.

# Examples

```julia
baseline = SkewT(1.3, 1.146, 0.0, 50.0)
credit_crunch = location_shift(baseline, -0.35)
quantile.(credit_crunch, [0.15, 0.5, 0.85]) - quantile.(baseline, [0.15, 0.5, 0.85])   # -1.65 each
```
"""
function location_shift(baseline::ContinuousUnivariateDistribution, median::Real)
    isfinite(median) || throw(ArgumentError("the median must be finite; got $median"))
    return _moved(baseline, Float64(median), _median(baseline))
end

# The median of a symmetric skew-t is its location, exactly.
_median(d::ContinuousUnivariateDistribution) = Float64(quantile(d, 0.5))
_median(d::SkewT) = iszero(d.α) ? Float64(d.ξ) : Float64(quantile(d, 0.5))

function location_shift(baseline::GaussianCopulaDistribution, median::AbstractVector{<:Real})
    length(median) == length(baseline) ||
        throw(DimensionMismatch("$(length(baseline)) variables but $(length(median)) medians"))
    marginals = [location_shift(m, x) for (m, x) in zip(baseline.marginals, median)]
    return GaussianCopulaDistribution(marginals, baseline.correlation)
end

location_shift(baseline::ContinuousUnivariateDistribution, median) =
    throw(ArgumentError("a distribution of one variable is moved to a single median; got $median"))
location_shift(baseline::GaussianCopulaDistribution, median::Real) =
    throw(ArgumentError("a distribution of $(length(baseline)) variables needs a median for each; got $median"))

# A skew-t moved is a skew-t; anything else is wrapped by Distributions. The new location is the
# new median plus the distance of the old location from the old median, which is exactly zero for
# a symmetric skew-t: its location is then the forecast itself, not the forecast to rounding.
_moved(d::SkewT, to::Float64, from::Float64) =
    to == from ? d : SkewT(to + (d.ξ - from), d.ω, d.α, d.ν)
_moved(d::ContinuousUnivariateDistribution, to::Float64, from::Float64) =
    to == from ? d : d + (to - from)
