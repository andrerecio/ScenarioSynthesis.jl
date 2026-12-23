# Entropic tilting of a baseline on percentiles: docs/method/methodology.md §6.2, (6.6)–(6.7).

"""
    PercentileTilt

The distribution closest to a baseline, in Kullback–Leibler divergence, among those with given
percentiles: the entropic tilt of the baseline on percentile scores. Built by [`tilt`](@ref).

Its density is the baseline's, rescaled on each interval between the target percentiles so that
the interval carries its target probability. It therefore has jumps at the targets. Density,
distribution function, quantiles and sampling are exact given the baseline's; `mean`, `var`,
`std`, `skewness` and `kurtosis` are computed by quadrature, and exist when the baseline's do.

# Fields

- `baseline`: the distribution that was tilted.
- `probs`, `values`: the targets — `values[k]` is the `probs[k]` quantile of the tilt.
- `scale`: the factor applied to the baseline density on each of the `length(probs) + 1`
  intervals, from the lowest.
"""
struct PercentileTilt{D<:ContinuousUnivariateDistribution} <: ContinuousUnivariateDistribution
    baseline::D
    probs::Vector{Float64}
    values::Vector{Float64}
    scale::Vector{Float64}
    mass::Vector{Float64}       # baseline probability of each interval
    target::Vector{Float64}     # target probability of each interval
end

# A mixture's ccdf can be computed as 1 - cdf, losing the entire upper tail. Sum the
# probabilities of the parts instead, including inside shifted and reflected mixtures.
_cdf(d, x) = cdf(d, x)
_ccdf(d, x) = ccdf(d, x)
_cdf(d::Distributions.UnivariateMixture, x) =
    sum(w * _cdf(m, x) for (m, w) in zip(Distributions.components(d), Distributions.probs(d)) if w > 0)
_ccdf(d::Distributions.UnivariateMixture, x) =
    sum(w * _ccdf(m, x) for (m, w) in zip(Distributions.components(d), Distributions.probs(d)) if w > 0)
_cdf(d::Distributions.AffineDistribution, x) =
    (d.σ > 0 ? _cdf : _ccdf)(d.ρ, (x - d.μ) / d.σ)
_ccdf(d::Distributions.AffineDistribution, x) =
    (d.σ > 0 ? _ccdf : _cdf)(d.ρ, (x - d.μ) / d.σ)

# A Student-t has its tails from StatsFuns, which loses them far out: the upper one of TDist(1) is
# 0 at 1e8 and its logarithm -Inf at 1e9, for 3.2e-9 and -21.9. The skew-t without skew is the same
# distribution, with tails that hold.
_without_skew(d::Distributions.TDist) = SkewT(0.0, 1.0, 0.0, Float64(d.ν))
_cdf(d::Distributions.TDist, x) = cdf(_without_skew(d), x)
_ccdf(d::Distributions.TDist, x) = ccdf(_without_skew(d), x)

# The upper tail of a truncated distribution is in Distributions the difference of two c.d.f.s
# near 1, good to 1e-16 and no better: a normal truncated at 0 and tilted to a median of 8 had a
# mass of 0.967, and one of 9 was refused. Here it is the mass between the point and the bound,
# from the tail that loses less.
_truncation(d::Distributions.Truncated) =
    (d.lower === nothing ? -Inf : Float64(d.lower), d.upper === nothing ? Inf : Float64(d.upper))
function _cdf(d::Distributions.Truncated, x)
    lo, hi = _truncation(d)
    return x <= lo ? 0.0 : x >= hi ? 1.0 : min(_mass_between(d.untruncated, lo, x) / d.tp, 1.0)
end
function _ccdf(d::Distributions.Truncated, x)
    lo, hi = _truncation(d)
    return x <= lo ? 1.0 : x >= hi ? 0.0 : min(_mass_between(d.untruncated, x, hi) / d.tp, 1.0)
end

# Invert the same upper tail directly. The component quantiles bracket the mixture
# quantile, even when 1 - u rounds to one and quantile(d, 1 - u) would be infinite.
_quantile(d, u) = quantile(d, u)
_cquantile(d, u) = cquantile(d, u)
_quantile(d::Distributions.AffineDistribution, u) =
    d.μ + d.σ * (d.σ > 0 ? _quantile : _cquantile)(d.ρ, u)
_cquantile(d::Distributions.AffineDistribution, u) =
    d.μ + d.σ * (d.σ > 0 ? _cquantile : _quantile)(d.ρ, u)
function _cquantile(d::Distributions.UnivariateMixture, u)
    iszero(u) && return maximum(d)
    lo, hi = extrema(_cquantile(m, u) for (m, w) in zip(Distributions.components(d), Distributions.probs(d)) if w > 0)
    lo == hi && return lo
    if isinf(hi)
        hi = floatmax(Float64)
        _ccdf(d, hi) > u && return Inf
    end
    while true
        mid = lo / 2 + hi / 2
        lo < mid < hi || return hi
        if _ccdf(d, mid) > u
            lo = mid
        else
            hi = mid
        end
    end
end
# Of a truncated distribution, the point at which the untruncated one has the probability of the
# nearer tail: the part cut off on that side and u or 1 - u of what is left. The ends exactly.
function _quantile(d::Distributions.Truncated, u)
    iszero(u) && return Float64(minimum(d))
    isone(u) && return Float64(maximum(d))
    lo, hi = _truncation(d)
    below = _cdf(d.untruncated, lo) + u * d.tp
    x = below <= 0.5 ? _quantile(d.untruncated, below) :
        _cquantile(d.untruncated, _ccdf(d.untruncated, hi) + (1 - u) * d.tp)
    return clamp(x, lo, hi)
end
function _cquantile(d::Distributions.Truncated, u)
    iszero(u) && return Float64(maximum(d))
    isone(u) && return Float64(minimum(d))
    lo, hi = _truncation(d)
    above = _ccdf(d.untruncated, hi) + u * d.tp
    x = above <= 0.5 ? _cquantile(d.untruncated, above) :
        _quantile(d.untruncated, _cdf(d.untruncated, lo) + (1 - u) * d.tp)
    return clamp(x, lo, hi)
end

# Probability that `d` gives to (a, b], from whichever tail loses less to cancellation.
function _mass_between(d, a::Real, b::Real)
    a == -Inf && return _cdf(d, b)
    b == Inf && return _ccdf(d, a)
    return _cdf(d, a) > 0.5 ? _ccdf(d, a) - _ccdf(d, b) : _cdf(d, b) - _cdf(d, a)
end

"""
    tilt(baseline, prob => value)
    tilt(baseline, probs => values)
    tilt(baseline, score => target; breakpoints = [])
    tilt(baseline, scores => targets; breakpoints = [])

Entropic tilt of `baseline`: the distribution closest to it in Kullback–Leibler divergence among
those that satisfy the targets.

**Percentiles.** With probabilities on the left, the `probs[k]` quantile of the tilt is
`values[k]`. This is how a scenario that comes only as a point forecast becomes a density: the
point forecast is taken as its median, `tilt(baseline, 0.5 => forecast)`; with more information,
`tilt(baseline, [0.15, 0.5, 0.85] => [low, forecast, high])`. The result is a
[`PercentileTilt`](@ref), in closed form.

**Scores.** With functions of the outcome on the left, the expected value of `scores[k]` under
the tilt is `targets[k]`: `tilt(baseline, identity => m)` gives the tilt with mean `m`,
`tilt(baseline, (identity, abs2) => (m, v + m^2))` the one with mean `m` and variance `v`. The
result is a [`ScoreTilt`](@ref), found by Newton's method on integrals of the baseline density.
Points where a score has a kink go in `breakpoints`; its jumps are looked for, and can be given
there too.

A tilt on an unbounded score does not always exist. The integral of `exp(τ's(y))` against the
baseline must be finite, and for a baseline with Student-t tails it is not for a mean alone: there
is then no tilt, and an error says so. A mean and a variance, on `(identity, abs2)`, do have a tilt
there, whatever the variance, unless the mean is the baseline's and the variance is larger than
the baseline's. (More than 4 degrees of freedom are needed, for `y^2` to have a variance.) On
exponential tails the variance can be no larger than that of the tilt on the mean alone.

A tilt on a bounded score always exists, but quadrature does not always reach it, and the tilt is
then refused. That happens where the baseline density is infinite at an end of the support
(`Beta(0.3, 0.3)` and `Beta(2, 0.5)` refuse a mean and indicators; `Beta(0.5, 0.5)` refuses a
probability of 0.01 for the last 1e-9 below 1, though not for the last 0.001). A score whose jumps
crowd together, more than a thousand of them or a staircase with steps closer and closer to a
point, is refused with a request for its jumps as `breakpoints`.

[`tilting_ess`](@ref) measures how far the tilt had to move the baseline.

# Examples

```julia
baseline = SkewT(1.3, 1.1, 0.0, 50.0)
scenario = tilt(baseline, 0.5 => -0.35)
median(scenario)              # -0.35
quantile(scenario, 0.85)      # 1.95: the upper half keeps the shape of the baseline
tilting_ess(scenario)         # 0.26: a scenario far from the baseline

shifted = tilt(Normal(1.3, 1.1), identity => 0.5)    # the same as Normal(0.5, 1.1)
tilting_ess(shifted)          # 0.59
```
"""
tilt(baseline::ContinuousUnivariateDistribution, target::Pair{<:Real,<:Real}) =
    _percentile_tilt(baseline, [first(target)] => [last(target)])

# Percentiles when the left-hand side is made of numbers, scores when it is made of functions.
function tilt(baseline::ContinuousUnivariateDistribution, @nospecialize(targets::Pair);
              breakpoints = Float64[])
    what, values = targets
    several = what isa Union{AbstractVector,Tuple}
    if what isa Real || (several && all(x -> x isa Real, what))
        isempty(breakpoints) ||
            throw(ArgumentError("`breakpoints` are for tilting on scores; percentiles need none"))
        return _percentile_tilt(baseline, targets)
    end
    scores = several ? collect(Any, what) : Any[what]
    return _score_tilt(baseline, scores, _float_vector(values),
                       breakpoints)
end

# A number or a collection of numbers as a vector: `collect` makes a number a 0-dimensional array.
_float_vector(x) = x isa Real ? [Float64(x)] : collect(Float64, x)

# Percentiles a tilt can have, whatever the baseline: probabilities strictly between 0 and 1, and
# probabilities and finite values both strictly increasing. Also checked by `Scenario`.
function _check_percentiles(probs::Vector{Float64}, values::Vector{Float64})
    m = length(probs)
    m >= 1 || throw(ArgumentError("at least one percentile is needed"))
    length(values) == m ||
        throw(DimensionMismatch("$m probabilities but $(length(values)) values"))
    all(p -> 0 < p < 1, probs) ||
        throw(ArgumentError("probabilities must be strictly between 0 and 1; got $probs"))
    all(isfinite, values) || throw(ArgumentError("percentile values must be finite; got $values"))
    (issorted(probs; lt = <=) && issorted(values; lt = <=)) ||
        throw(ArgumentError("probabilities and values must both be strictly increasing; got $probs => $values"))
    return nothing
end

function _percentile_tilt(baseline::ContinuousUnivariateDistribution, targets::Pair)
    probs = _float_vector(first(targets))
    values = _float_vector(last(targets))
    _check_percentiles(probs, values)
    m = length(probs)

    edges = [-Inf; values; Inf]
    mass = [_mass_between(baseline, edges[k], edges[k + 1]) for k in 1:(m + 1)]
    target = diff([0.0; probs; 1.0])
    all(>(0), mass) ||
        throw(ArgumentError("the baseline gives no probability to one of the intervals cut by $values: no tilt has these percentiles"))
    scale = target ./ mass
    # A mass below about 1e-308 is positive, but the scale it needs is not a number.
    all(isfinite, scale) ||
        throw(ArgumentError("the baseline gives one of the intervals cut by $values a probability too small to scale (masses $mass): no tilt of it has these percentiles in floating point"))
    return PercentileTilt(baseline, probs, values, scale, mass, target)
end

"""
    tilting_ess(d)

Effective sample size of a tilt — a [`PercentileTilt`](@ref) or a [`ScoreTilt`](@ref) — relative
to its baseline, as a fraction in `[0, 1]`: 1 when the baseline already meets the targets, small
when the targets are far from what the baseline supports. It equals `ess(d.baseline, d)`, in
closed form for percentiles. A very low value marks a scenario so discordant with the baseline
that it may deserve a density of its own.
"""
tilting_ess(d::PercentileTilt) = inv(sum(d.target .^ 2 ./ d.mass))

# Interval of the tilt that holds y: (values[k-1], values[k]].
_interval(d::PercentileTilt, y::Real) = searchsortedfirst(d.values, y)

Base.minimum(d::PercentileTilt) = minimum(d.baseline)
Base.maximum(d::PercentileTilt) = maximum(d.baseline)
insupport(d::PercentileTilt, y::Real) = insupport(d.baseline, y)
partype(d::PercentileTilt) = Float64

function logpdf(d::PercentileTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    return logpdf(d.baseline, y) + log(d.scale[_interval(d, y)])
end

pdf(d::PercentileTilt, y::Real) = exp(logpdf(d, y))

# In an outer interval the tail probability is the baseline's times a constant, and the other
# 1 less it; where that tail is above one half, so that the difference would lose digits, the
# other is counted from the target instead, as in the inner intervals, and the tail is 1 less
# it. Always the difference, the probability next to a target at 1e-12,
# `cdf(tilt(Normal(), 1e-12 => 0.0), nextfloat(0.0))`, was 2.2e-5 below its value at 0, next to
# one at 1e-20 it was 0, and its logarithm -Inf; always the product, the probability below a
# target at prevfloat(1.0) rounded to 1, above its value at the target.
function cdf(d::PercentileTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    k = _interval(d, y)
    if k == 1
        below = d.scale[1] * _cdf(d.baseline, y)
        return below <= 0.5 ? below : 1 - ccdf(d, y)
    elseif k > length(d.probs)
        tail = d.scale[k] * _ccdf(d.baseline, y)
        tail <= 0.5 && return 1 - tail
    end
    return d.probs[k - 1] + d.scale[k] * _mass_between(d.baseline, d.values[k - 1], y)
end

function ccdf(d::PercentileTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    k = _interval(d, y)
    if k > length(d.probs)
        above = d.scale[k] * _ccdf(d.baseline, y)
        return above <= 0.5 ? above : 1 - cdf(d, y)
    elseif k == 1
        tail = d.scale[1] * _cdf(d.baseline, y)
        tail <= 0.5 && return 1 - tail
    end
    return (1 - d.probs[k]) + d.scale[k] * _mass_between(d.baseline, y, d.values[k])
end

# In an outer interval the tilt is the baseline times a constant, so the logarithm of its tail
# probability is that of the baseline's plus the logarithm of the constant: finite where the
# probability itself underflows (methodology §12.4). Where the probability is above one half,
# its logarithm is that of 1 less the complement, which the functions above count from a target.
# Taken from the constant, which is rounded, it was good to 1e-16 and no better: next to a
# target at 1e-12, `logccdf` was -9.99978e-13 above the target and -1.0e-12 below it, so not
# monotone.
function logcdf(d::PercentileTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    k = _interval(d, y)
    if k == 1
        d.scale[1] * _cdf(d.baseline, y) <= 0.5 && return log(d.scale[1]) + _logcdf(d.baseline, y)
    elseif k > length(d.probs)
        tail = d.scale[k] * _ccdf(d.baseline, y)
        tail <= 0.5 && return log1p(-tail)
    end
    below = cdf(d, y)
    return below <= 0.5 ? log(below) : log1p(-ccdf(d, y))
end

function logccdf(d::PercentileTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    k = _interval(d, y)
    if k > length(d.probs)
        d.scale[k] * _ccdf(d.baseline, y) <= 0.5 && return log(d.scale[k]) + _logccdf(d.baseline, y)
    elseif k == 1
        tail = d.scale[1] * _cdf(d.baseline, y)
        tail <= 0.5 && return log1p(-tail)
    end
    above = ccdf(d, y)
    return above <= 0.5 ? log(above) : log1p(-cdf(d, y))
end

# In the interval of the point: the baseline probability below it, counted from the lower edge
# (from the start of the line in the first interval), or in the upper half of the baseline the
# probability above it, counted from the upper edge (from the end of the line in the last). Both
# are sums, and neither rounds away. Counted from the lower edge in both halves, the sum rounded
# to 1 next to an upper target far in the tail: just below 0.85,
# `tilt(Normal(), [0.15, 0.85] => [0.0, 12.0])` had its quantile Inf, and 0.04 short of the right
# value before that; `tilt(Normal(), 0.85 => 12.0)` lost the same digits in its first interval.
# Counted from the end of the line in the last interval, it rounded to 1 next to a lower target
# far in the tail: just above 0.15, `tilt(Normal(), 0.15 => -12.0)` had its quantile -Inf. Past a
# lower edge in the upper half, a difference lost the digits.
function quantile(d::PercentileTilt, u::Real)
    0 <= u <= 1 || throw(DomainError(u, "a probability must be between 0 and 1"))
    m = length(d.probs)
    k = searchsortedfirst(d.probs, u)          # interval whose target probability holds u
    k <= m && u == d.probs[k] && return d.values[k]
    below = k == 1 ? u / d.scale[1] : _cdf(d.baseline, d.values[k - 1]) + (u - d.probs[k - 1]) / d.scale[k]
    below <= 0.5 && return _quantile(d.baseline, below)
    k > m && return _cquantile(d.baseline, (1 - u) / d.scale[k])
    return _cquantile(d.baseline, _ccdf(d.baseline, d.values[k]) + (d.probs[k] - u) / d.scale[k])
end

# The same from the upper tail, with the roles of the two halves exchanged. The interval is the
# first whose upper target has a tail probability 1 - p of at most u, and the probabilities are
# counted from the targets as above, all differences with 1 - p formed by `_beyond`. Computed as
# quantile(d, 1 - u), 1 - u rounded, and next to a lower target far in the tail
# `cquantile(tilt(Normal(), 0.15 => -12.0), prevfloat(0.85))` was -8.2095 for -8.1631.
function cquantile(d::PercentileTilt, u::Real)
    0 <= u <= 1 || throw(DomainError(u, "a probability must be between 0 and 1"))
    m = length(d.probs)
    k = something(findfirst(p -> _beyond(u, p) >= 0, d.probs), m + 1)
    k <= m && iszero(_beyond(u, d.probs[k])) && return d.values[k]
    above = k > m ? u / d.scale[k] : _ccdf(d.baseline, d.values[k]) + _beyond(u, d.probs[k]) / d.scale[k]
    above <= 0.5 && return _cquantile(d.baseline, above)
    k == 1 && return _quantile(d.baseline, (1 - u) / d.scale[1])
    return _quantile(d.baseline, _cdf(d.baseline, d.values[k - 1]) - _beyond(u, d.probs[k - 1]) / d.scale[k])
end

# u - (1 - p), how far an upper-tail probability u is beyond that of a target at p, without the
# rounding of 1 - p: u + p = s + e exactly (Knuth's two-sum), and s - 1 is exact where it is
# small.
function _beyond(u::Real, p::Real)
    a, b = promote(float(u), float(p))
    s = a + b
    t = s - a
    e = (a - (s - t)) + (b - t)
    return (s - 1) + e
end

# An interval is drawn with its target probability, then a point in it from the baseline
# restricted to it: by rejection when the baseline visits the interval often enough, otherwise by
# inverting the distribution function.
function Base.rand(rng::AbstractRNG, d::PercentileTilt)
    u = rand(rng)
    k = searchsortedfirst(d.probs, u)
    d.mass[k] >= 0.05 || return quantile(d, u)
    lo = k == 1 ? -Inf : d.values[k - 1]
    hi = k > length(d.values) ? Inf : d.values[k]
    while true
        y = rand(rng, d.baseline)
        lo < y <= hi && return y
    end
end

# "P15" for 0.15, "P2.5" for 0.025.
function _percent_label(p::Real)
    percent = round(100p; digits = 6)
    return "P" * (isinteger(percent) ? string(Int(percent)) : string(percent))
end

function Base.show(io::IO, d::PercentileTilt)
    targets = join(("$(_percent_label(p)) = $v" for (p, v) in zip(d.probs, d.values)), ", ")
    return print(io, "PercentileTilt(", d.baseline, "; ", targets, ")")
end
