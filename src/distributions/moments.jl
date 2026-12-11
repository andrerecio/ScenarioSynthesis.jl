# Moments of the tilted distributions, by quadrature of their densities.

const _TiltedDistribution = Union{PercentileTilt,ScoreTilt}

# Integrals are taken in the outcome up to this distance; see `_expectation` for what is beyond.
# Densities square the outcome, so they stop being computable near the square root of the
# largest number, 1e154, not near the largest number itself.
const _LARGEST_OUTCOME = 1.0e140

# Points that cut the support for integrating against the density of a tilt: its jumps, quantiles
# of the tilt and of its baseline down to far in both tails, and the two ends of the support.
function _moment_cuts(d::_TiltedDistribution)
    lo, hi = Float64(minimum(d)), Float64(maximum(d))
    points = Float64[]
    _mesh_points!(points, d, _mesh_levels(1.0e-10))
    filter!(x -> lo < x < hi, points)
    return [lo; unique!(sort!(points)); hi]
end

# Whether |y|^k times the density can be integrated out to an infinite end of the support: its
# logarithm, plus that of the distance, must be falling far out, and by a margin — at a tail
# index of exactly k (the variance of a Student-t with two degrees of freedom) it is level, and
# rounding would decide. Looked at very far out first, and nearer when the density cannot be
# evaluated there.
function _moment_end(d, k::Int, centre::Float64, spread::Float64, direction::Int)
    height(distance) = logpdf(d, centre + direction * distance * spread) + (k + 1) * log(distance)
    for (near, far) in ((1.0e50, 1.0e100), (1.0e12, 1.0e24), (1.0e4, 1.0e8))
        a, b = height(near), height(far)
        (isnan(a) || isnan(b)) && continue
        return b == -Inf || b < a - 1.0e-6 * log(far / near)
    end
    return false
end

# The tail index of a density that falls like |y|^-(index + 1) in both infinite tails, where the
# type says what it is: the moments of order k < index exist and no others. A tilt on percentiles
# is its baseline times a constant in each outer interval, and has the baseline's index; an
# affine map of a distribution (`2 * TDist(ν)`, `TDist(ν) + 1`, which Distributions prints as
# `LocationScale`) moves and stretches its tails and keeps theirs. Without the second, a tilt of
# 2 * TDist(2.0000005) that left it unchanged had a variance of Inf for 16,000,004. `nothing`
# where the type does not say, and the tails are then examined numerically.
_tail_index(d) = nothing
_tail_index(d::Union{Distributions.TDist,SkewT}) = Float64(d.ν)
_tail_index(d::PercentileTilt) = _tail_index(d.baseline)
_tail_index(d::Distributions.AffineDistribution) = _tail_index(d.ρ)

# Whether the moment of order k exists. From the tail index where it is known: the margin of the
# numerical test cannot tell an index just above k from k itself, and the variance of a tilt that
# left a Student-t with 2.0000005 degrees of freedom unchanged, 4,000,001, was Inf.
function _has_moment(d, k::Int, cuts::Vector{Float64})
    index = _tail_index(d)
    index === nothing || return (cuts[1] > -Inf && cuts[end] < Inf) || k < index
    centre = cuts[(length(cuts) + 1) ÷ 2]
    spread = cuts[end - 1] > cuts[2] ? cuts[end - 1] - cuts[2] : 1.0
    return (cuts[1] > -Inf || _moment_end(d, k, centre, spread, -1)) &&
           (cuts[end] < Inf || _moment_end(d, k, centre, spread, 1))
end

# Expected value of (y − centre)^k, with the density normalised by its own integral over the same
# pieces (`_moment_in_units`).
function _expectation(d, k::Int, centre::Float64, cuts::Vector{Float64})
    moment, unit = _moment_in_units(d, k, centre, cuts)
    for _ in 1:k
        moment *= unit
    end
    return moment
end

# The same in units of the interquartile range, rounded to a power of two so that the change of
# units is exact, and that unit: the expected value of ((y − centre) / unit)^k. A standardised
# moment is a ratio of two of these, in which the unit cancels. Taken in the units of the
# outcome, the fourth power overflowed where the kurtosis does not: a tilt that left
# SkewT(0, 1e100, 2, 10) unchanged had a skewness but no kurtosis. The unit is that of the body
# of the distribution, not the span of the cuts: QuadGK controls the error of the norm of the
# integrand, and in units 1e6 times the spread, the span for 1.5 degrees of freedom, the moment
# was a part of it too small to be controlled, and the mean of a skew-t 2e-10 off.
#
# Beyond the last cut on an infinite side the outcome is written as edge ± width (exp(u) − 1) and
# the integral taken over u. A moment close to the edge of existence has an integrand that falls
# like a small power of the outcome, on which quadrature in the outcome itself converges too
# slowly to be of use (16% off for the variance of a Student-t with 2.05 degrees of freedom); in
# u the same integrand falls exponentially.
#
# Closer still to the edge, part of the moment lies beyond the largest outcome at which a density
# can be computed: of the variance of a Student-t with 2.001 degrees of freedom, 70% lies beyond
# 1e154, where the square of the outcome overflows. That far out the integrand is a pure power of
# the outcome, an exponential in u, to more digits than are carried; what is left beyond the last
# outcome used is added from its rate of decay there. Where the tail index is known the rate is:
# in u the density falls at the rate index, and its product with the power at index − k.
# Read off the integrand instead, the rate is a difference of two close numbers and loses digits
# near the edge: the variance at 2 + 1e-10 degrees of freedom came out 1e-4 off.
#
# Next to a finite end of the support where the density is infinite, the outcome is written as
# end + (knot − end) exp(−u), as for the integrals of a tilt on scores (`_log_stretched_integral`):
# a density that grows like a power of the distance to the end falls exponentially in u. In the
# outcome, quadrature could not get close enough to the end, where numbers are 1e-16 apart, and
# met the end itself, where the density is infinite: the mean of a tilt of Beta(0.5, 0.5) on its
# mean stopped with a DomainError, and those of tilts of Beta(2, 0.3) and of Gamma(0.3) + 1 on
# their medians missed their tolerance. The stretch ends where outcomes are told apart to six
# digits (`_closest`), and what lies beyond is added from its rate of decay there. Knots closer
# than e times that to the end are left out of the pieces, and the stretch passes through them.
#
# The result is refused if its error estimate is not small.
function _moment_in_units(d, k::Int, centre::Float64, cuts::Vector{Float64})
    lo, hi = cuts[1], cuts[end]
    pole(finish) = isfinite(finish) && !(logpdf(d, finish) < Inf)
    poles = (pole(lo), pole(hi))
    near(y) = (poles[1] && y - lo < ℯ * _closest(lo)) || (poles[2] && hi - y < ℯ * _closest(hi))
    knots = filter(!near, cuts[2:(end - 1)])
    isempty(knots) && (knots = cuts[2:(end - 1)])
    inner = [isfinite(lo) && !poles[1] ? [lo] : Float64[]; knots; isfinite(hi) && !poles[2] ? [hi] : Float64[]]
    width = inner[end] > inner[1] ? inner[end] - inner[1] : 1.0
    isfinite(width) || (width = inner[end] / 2 - inner[1] / 2)
    spread = Float64(quantile(d, 0.75)) - Float64(quantile(d, 0.25))
    unit = isfinite(spread) && spread > 0 ? exp2(round(log2(spread))) : 1.0
    # Density, density times the power, and the same in absolute value as a scale for the error.
    # In logarithms: far out the density is too small for a number while its product with the
    # power and with the stretch of the tail variable is not.
    function weighted(y, logjacobian)
        lw = logpdf(d, y) + logjacobian
        (isnan(lw) || lw == -Inf) && return zeros(3)
        distance = abs(y - centre)
        size = distance == 0 ? 0.0 : exp(lw + k * log(distance / unit))
        return [exp(lw), (y < centre && isodd(k)) ? -size : size, size]
    end
    total, err = length(inner) >= 2 ?
                 quadgk(y -> weighted(y, 0.0), inner...; rtol = 1.0e-10, maxevals = _TILT_MAXEVALS) :
                 (zeros(3), 0.0)
    index = _tail_index(d)
    known = index !== nothing && isfinite(index)
    for (finish, direction) in ((lo, -1), (hi, 1))
        edge = direction < 0 ? inner[1] : inner[end]
        edge == finish && continue
        tail, tail_err = isfinite(finish) ? _pole_side(weighted, finish, edge, cuts) :
                         _infinite_side(weighted, d, k, centre, edge, direction, width, known ? index : nothing)
        total += tail
        err += tail_err
    end
    err <= 1.0e-6 * max(total[3], total[1]) ||
        error("a moment of order $k of $d could not be computed: the quadrature did not reach its tolerance")
    return total[2] / total[1], unit
end

# The integral of `weighted` from `edge`, the outermost cut, out to an infinite end in
# `direction`, written in u as above; `index` is the tail index where it is known.
function _infinite_side(weighted, d, k::Int, centre::Float64, edge::Float64, direction::Int, width::Float64,
                        index::Union{Nothing,Float64})
    limit = _LARGEST_OUTCOME
    reach = log(limit / (width + abs(edge)))
    # A Student-t or a skew-t, the baselines whose tail index is known, computes its density in
    # units of its own scale, and the bound on the outcome is not its own: its tail is taken out
    # to e^30 widths, or as far as numbers go. Beyond 1e140 the tail was skipped, whole, for the
    # others too: the mean of a tilt that left SkewT(0, 1e135, 2, 1.5) unchanged was 2.6e-4 short
    # of that of its baseline. For the others it is now refused. Taken to e^30 widths whatever the
    # width, the outcome overflowed: the mean of a tilt that left SkewT(0, 1e300, 2, 1.5)
    # unchanged stopped with a DomainError, and at a scale of 1e295 it was 2.7e-7 off.
    if index !== nothing
        limit = floatmax(Float64) / 4
        reach = max(reach, min(30.0, log(limit / (width + abs(edge)))))
    end
    reach > 0 ||
        error("a moment of order $k of $d could not be computed: its tail lies beyond $limit, where densities may not be computable")
    at(u) = weighted(edge + direction * width * expm1(u), log(width) + u)
    # Pieces of very different lengths: the integrand may be gone after u = 1 or last to the end.
    stops = [filter(<(reach), [0.0, 1.0, 10.0, 100.0]); reach]
    tail, tail_err = quadgk(at, stops...; rtol = 1.0e-10, maxevals = _TILT_MAXEVALS)
    back = min(10.0, reach / 2)
    last, before = at(reach), at(reach - back)
    # A power of the distance from the centre falls in u at its own rate only where that distance
    # is about width exp(u): far out, or not at a shorter reach. What is left beyond the reach is
    # then that of the power itself, the integrand there times the distance from the centre over
    # the rate, divided by the stretch width exp(u).
    beyond = (abs(edge - centre) + width * expm1(reach)) / (width * exp(reach))
    for i in 1:3
        last[i] == 0 && continue
        if index !== nothing
            rate = i == 1 ? index : index - k
            factor = beyond
        else
            before[i] == 0 && continue
            rate = log(abs(before[i]) / abs(last[i])) / back
            factor = 1.0
        end
        rate > 0 || error("a moment of order $k of $d could not be computed: its integrand does not fall in the tail")
        tail[i] += factor * last[i] / rate
    end
    return tail, tail_err
end

# The integral of `weighted` from `edge`, the outermost knot, to `finish`, a finite end of the
# support where the density is infinite, written in u as above.
function _pole_side(weighted, finish::Float64, edge::Float64, cuts::Vector{Float64})
    span = abs(edge - finish)
    reach = log(span / _closest(finish))
    reach > 1 ||
        return quadgk(y -> weighted(y, 0.0), minmax(edge, finish)...; rtol = 1.0e-10, maxevals = _TILT_MAXEVALS)
    at(u) = weighted(finish + (edge - finish) * exp(-u), log(span) - u)
    passed = [log(span / abs(y - finish)) for y in cuts if min(edge, finish) < y < max(edge, finish)]
    stops = sort!(unique!([0.0; filter(u -> 0 < u < reach, [1.0; 10.0; 100.0; passed]); reach]))
    tail, tail_err = quadgk(at, stops...; rtol = 1.0e-10, maxevals = _TILT_MAXEVALS)
    back = min(10.0, reach / 2)
    last, before = at(reach), at(reach - back)
    for i in 1:3
        (last[i] == 0 || before[i] == 0) && continue
        rate = log(abs(before[i]) / abs(last[i])) / back
        rate > 0 || error("a moment could not be computed: the density does not fall in u towards the end $finish of its support")
        tail[i] += last[i] / rate
    end
    return tail, tail_err
end

"""
    mean(d::PercentileTilt)
    mean(d::ScoreTilt)

Mean of a tilted distribution, by quadrature of its density. `NaN` when it does not exist: a tilt
on percentiles keeps the tails of its baseline up to a factor, and with them the moments the
baseline has and no others.

`var`, `std`, `skewness` and `kurtosis` (in excess of 3) are defined in the same way. Following
the Student-t distribution of Distributions.jl, whatever the baseline, a variance that is
infinite while the mean exists is `Inf`, and so is a kurtosis while the variance exists. (Other
distributions there differ: `Pareto` has an infinite mean where a tilt of it has `NaN`.)
"""
function mean(d::_TiltedDistribution)
    cuts = _moment_cuts(d)
    return _has_moment(d, 1, cuts) ? _mean(d, cuts) : NaN
end

# The mean as the median plus the expected distance from it. Computed as the expected value of y
# itself, its error was the tolerance of the quadrature times the distance from 0, not times the
# spread: a tilt that left Normal(1e11, 1) unchanged had a mean 1.2e-4 off and a skewness of
# 3.7e-4. At 1e12 the moments are still refused: there the spacing of the numbers, not the
# centre, keeps the quadrature from its tolerance.
function _mean(d::_TiltedDistribution, cuts::Vector{Float64})
    centre = Float64(quantile(d, 0.5))
    return centre + _expectation(d, 1, centre, cuts)
end

function var(d::_TiltedDistribution)
    cuts = _moment_cuts(d)
    _has_moment(d, 1, cuts) || return NaN
    _has_moment(d, 2, cuts) || return Inf
    return _expectation(d, 2, _mean(d, cuts), cuts)
end

# The central moment of order k over the standard deviation to the power k; `missing_value` when
# the variance exists and the moment of order k does not.
function _standardised_moment(d::_TiltedDistribution, k::Int, missing_value::Float64)
    cuts = _moment_cuts(d)
    _has_moment(d, 2, cuts) || return NaN
    _has_moment(d, k, cuts) || return missing_value
    centre = _mean(d, cuts)
    return first(_moment_in_units(d, k, centre, cuts)) / first(_moment_in_units(d, 2, centre, cuts))^(k / 2)
end

skewness(d::_TiltedDistribution) = _standardised_moment(d, 3, NaN)
kurtosis(d::_TiltedDistribution) = _standardised_moment(d, 4, Inf) - 3
