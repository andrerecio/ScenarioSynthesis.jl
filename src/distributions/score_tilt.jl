# Entropic tilting of a baseline on general scores: docs/method/methodology.md §6.2–6.3.

const _TILT_RTOL = 1.0e-11        # relative tolerance of the tilting integrals
const _TILT_TOL = 1.0e-10         # residual of each target, in standard deviations of its score
const _TILT_MAXITER = 100
const _TILT_MAXEVALS = 200_000
const _TILT_FARTHEST = 500.0      # largest Kullback–Leibler divergence from the baseline accepted
const _TILT_EDGE = 1.0e-6         # a score varying less than this, relative to the baseline, is at an edge
                                  # (the message `_EDGE_MESSAGE` says "a millionth")
const _TILT_REACH = 100.0         # largest change of τ's between two knots in one Newton step
const _TILT_ACCEPT = 0.1          # share of the fall of K that its quadratic model predicts, needed for a step
const _TILT_INSIDE = 0.1          # share of itself that the coefficient of a one-way score keeps in one step
const _TILT_NEAREST = 1.0e-14     # that coefficient times the score's standard deviation: closer to zero is at it

"""
    ScoreTilt

The distribution closest to a baseline, in Kullback–Leibler divergence, among those under which
given functions of the outcome — the scores — have given expected values: the entropic tilt of
the baseline on general scores. Built by [`tilt`](@ref).

Its density is the baseline's times `exp(τ's(y))`, normalised, with the tilting vector `τ` found
by Newton's method. Density, distribution function, quantiles and moments (`mean`, `var`, `std`,
`skewness`, `kurtosis`) are computed by quadrature of the baseline density; sampling inverts the
distribution function and is slow.

# Fields

- `baseline`: the distribution that was tilted.
- `scores`: the score functions.
- `targets`: the expected value of each score under the tilt.
- `tilting`: the tilting vector `τ`.
- `lognorm`: logarithm of the integral of `exp(τ's(y))` against the baseline.
"""
struct ScoreTilt{D<:ContinuousUnivariateDistribution} <: ContinuousUnivariateDistribution
    baseline::D
    scores::Vector{Any}         # not a tuple: nothing is compiled anew for each new score
    targets::Vector{Float64}
    tilting::Vector{Float64}
    lognorm::Float64
    ess::Float64
    knots::Vector{Float64}      # points cutting the support, increasing: quantiles of the
                                # baseline and of the tilt, breakpoints, jumps of the scores
    below::Vector{Float64}      # probability at or below each knot
    above::Vector{Float64}      # probability above each knot
end

_score(s, y::Real) = Float64(s(y))::Float64

function _score_exponent(scores::Vector{Any}, τ::Vector{Float64}, y::Real)
    total = 0.0
    for k in eachindex(τ)
        # A score may be infinite where its coefficient is zero.
        τ[k] == 0 || (total += τ[k] * _score(scores[k], y))
    end
    return total
end

# The integrals behind a Newton step, at the tilting vector τ: with g = s − m,
#   K = log ∫ exp(τ'g) p0,   and the mean and covariance of g under the tilt.
# K is convex in τ, its gradient is that mean and its Hessian that covariance, so the tilt is its
# minimiser. `status` is :ok, :infinite when an integrand does not fall far out, so that its
# integral is infinite, or :inaccurate when quadrature misses its tolerance or meets a value that
# is not a number; the rest only with :ok. The two are told apart because only the first means
# that there is no tilt: a tolerance missed had been taken for it, and tilts that exist were
# refused as if they did not (tanh on TDist(0.5), "no finite variance").
#
# Beyond the outermost knot on an infinite side the integrals are taken in u, with the outcome
# written as knot ± width (exp(u) − 1), as in `_expectation` (`_stretched_side`). An integrand that
# falls like a small power of the outcome falls exponentially in u; in the outcome QuadGK missed its
# tolerance, or met a DomainError as it cut its own map of the infinite piece, for log(1 + y²) on
# TDist(5) tilted near the end of its domain, τ < 2.5, from τ = 2.22 on.
#
# Each term is formed in logarithms, relative to the largest exponent met at the knots: far out the
# baseline density underflows while its products with the powers of the score do not, and a tilt
# far from its baseline has terms too large for a number.
#
# The covariance about the target, in the same pass, is the second moment about it less the square
# of the mean. Where a score's mean under the tilt is many of its standard deviations from the
# target the two cancel: for the indicator of y > 9 on a normal baseline, whose variance 1e-19 is
# far below eps times the square of a target of 0.2, it came out -1.4e-17 and the score was taken
# for a constant. It is then computed again about the mean, in a pass of its own, which holds it to
# a tolerance relative to itself.
function _tilt_integrals(baseline, scores::Vector{Any}, m::Vector{Float64}, τ::Vector{Float64},
                         cuts::Vector{Float64})
    q = length(m)
    knots = cuts[2:(end - 1)]
    shift = -Inf
    for y in knots
        e = _tilt_exponent(baseline, scores, m, τ, y)
        isfinite(e) && e > shift && (shift = e)
    end
    isfinite(shift) || (shift = 0.0)
    pass = nothing
    for attempt in 1:4
        pass = _tilt_pass(baseline, scores, m, τ, Float64[], cuts, shift)
        pass.status === :ok || return (status = pass.status,)
        pass.peak <= shift + _HEADROOM && break
        attempt == 4 && return (status = :inaccurate,)
        shift = pass.peak
    end
    value = pass.value
    Z = value[1]
    Z > 0 || return (status = :inaccurate,)
    gradient = value[2:(q + 1)] ./ Z
    hessian = zeros(q, q)
    at = q + 1
    for k in 1:q, l in k:q
        hessian[k, l] = hessian[l, k] = value[at += 1] / Z - gradient[k] * gradient[l]
    end
    # A thousandth of the second moment: at most three digits lost to the difference.
    if any(k -> !(hessian[k, k] > 1.0e-3 * value[_moment_index(q, k, k)] / Z), 1:q)
        second = _tilt_pass(baseline, scores, m, τ, m .+ gradient, cuts, shift)
        second.status === :ok || return (status = second.status,)
        at = 0
        for k in 1:q, l in k:q
            hessian[k, l] = hessian[l, k] = second.value[at += 1] / Z
        end
    end
    return (status = :ok, K = shift + log(Z), gradient = gradient, hessian = hessian)
end

# Where the second moment of scores k ≤ l is in the vector of one pass.
_moment_index(q::Int, k::Int, l::Int) = 1 + q + (k - 1) * q - ((k - 1) * (k - 2)) ÷ 2 + (l - k + 1)

# log p0(y) + τ'(s(y) − m).
function _tilt_exponent(baseline, scores::Vector{Any}, m::Vector{Float64}, τ::Vector{Float64}, y::Float64)
    lp = logpdf(baseline, y)
    lp == -Inf && return lp
    e = lp
    for k in eachindex(τ)
        τ[k] == 0 || (e += τ[k] * (_score(scores[k], y) - m[k]))
    end
    return e
end

# a exp(l), and a b exp(l), formed in logarithms.
_signed_exp(l::Float64, a::Float64) = a == 0 ? 0.0 : copysign(exp(l + log(abs(a))), a)
_signed_exp(l::Float64, a::Float64, b::Float64) =
    (a == 0 || b == 0) ? 0.0 : copysign(exp(l + log(abs(a)) + log(abs(b))), a * b)

# One pass of `_tilt_integrals`, relative to exp(shift): with an empty `centre`, the integrals of
# w, w g and w g g' (upper triangle, row by row), w = exp(τ'g) p0; with a centre c, those of
# w (s − c)(s − c)' alone. Also the largest exponent met, `peak`. The centre is a vector either
# way: `nothing` for the first gave the integrand two types, and every quadrature was compiled
# twice for each baseline.
function _tilt_pass(baseline, scores::Vector{Any}, m::Vector{Float64}, τ::Vector{Float64}, centre::Vector{Float64},
                    cuts::Vector{Float64}, shift::Float64)
    q = length(m)
    about_target = isempty(centre)
    n = about_target ? 1 + q + (q * (q + 1)) ÷ 2 : (q * (q + 1)) ÷ 2
    peak = Ref(-Inf)
    s = zeros(q)
    function integrand(y, logjacobian)
        out = zeros(n)
        lp = logpdf(baseline, y)
        lp == -Inf && return out
        e = lp
        for k in 1:q
            s[k] = _score(scores[k], y)
            τ[k] == 0 || (e += τ[k] * (s[k] - m[k]))
        end
        isnan(e) && return fill!(out, NaN)
        e == -Inf && return out
        e > peak[] && (peak[] = e)
        l = min(e - shift, _HEADROOM) + logjacobian
        # A score that overflows (y⁴ beyond 1e77) where the weight is 0 adds nothing, as it did
        # before the terms were formed in logarithms; there exp(l + log Inf) was Inf.
        all(isfinite, s) || return exp(l) == 0 ? out : fill!(out, NaN)
        at = 0
        if about_target
            out[at += 1] = exp(l)
            for k in 1:q
                out[at += 1] = _signed_exp(l, s[k] - m[k])
            end
            for k in 1:q, j in k:q
                out[at += 1] = _signed_exp(l, s[k] - m[k], s[j] - m[j])
            end
        else
            for k in 1:q, j in k:q
                out[at += 1] = _signed_exp(l, s[k] - centre[k], s[j] - centre[j])
            end
        end
        return out
    end
    # The pieces between the knots, and those out to a finite end, in one QuadGK call, in the
    # outcome. Not in QuadGK's own map of an infinite interval, which took the tails before they
    # were stretched: that map is not scaled to the baseline, and knots at ±1e20 (the quantiles
    # of 1e-10 of TDist(0.5)) went to its ends exactly, so that the pieces next to them were
    # lost. The tails towards an infinite end are added in u, held to the tolerance relative to
    # the whole: relative to their own small values they took three times the evaluations.
    inner = filter(isfinite, cuts)
    value, err = try
        total, total_err = length(inner) >= 2 ?
                           quadgk(y -> integrand(y, 0.0), inner...; rtol = _TILT_RTOL, maxevals = _TILT_MAXEVALS) :
                           (zeros(n), 0.0)
        atol = _TILT_RTOL * norm(total)
        for (finish, knot, direction) in ((cuts[1], cuts[2], -1), (cuts[end], cuts[end - 1], 1))
            isfinite(finish) && continue
            piece, piece_err, finite = _stretched_side(integrand, knot, direction, _side_width(inner, direction),
                                                       _TILT_RTOL, atol)
            finite || return (status = :infinite, peak = peak[])
            total += piece
            total_err += piece_err
        end
        total, total_err
    catch problem
        problem isa DomainError || rethrow()
        return (status = :inaccurate, peak = peak[])
    end
    # The covariance about the mean is held to less: it only steers the search, whose solution
    # the gradient decides. Next to the pole at 1 of Beta(0.8, 0.8), a variance of 5e-8, that of
    # the indicator of y > 1 - 1e-9, was left with an error of 5e-14 that no cut removes.
    (all(isfinite, value) && err <= (about_target ? 1.0e-7 : 1.0e-3) * maximum(abs, value)) ||
        return (status = :inaccurate, peak = peak[])
    return (status = :ok, value = value, peak = peak[])
end

# The scale of the stretch beyond the outermost of `knots` in `direction`: the gap between it and
# the next knot, but no less than a millionth of the span of the knots. Not the span itself, as in
# `_expectation`: with a breakpoint at 1e6 on a normal baseline, the tail on the other side lay
# within u < 1e-5, before every node of the first piece, and its mass was lost.
function _side_width(knots::Vector{Float64}, direction::Int)
    length(knots) >= 2 || return 1.0
    gap = direction < 0 ? knots[2] - knots[1] : knots[end] - knots[end - 1]
    width = max(gap, 1.0e-6 * (knots[end] - knots[1]))
    return width > 0 ? width : 1.0
end

# The integral of f(y, log of the Jacobian) from `knot` to the infinite end in `direction`, in u,
# with y = knot ± width (exp(u) − 1), out to the largest outcome used for moments; what lies
# beyond is added from the rate at which each term falls there, as in `_expectation`. Also
# whether every term falls there: a term that does not has an infinite integral. f returns a
# vector; `atol` is an absolute tolerance on its norm, besides `rtol`.
function _stretched_side(f, knot::Float64, direction::Int, width::Float64, rtol::Float64, atol::Float64 = 0.0)
    reach = log(_LARGEST_OUTCOME / (width + abs(knot)))
    if !(reach > 0)
        value, err = quadgk(y -> f(y, 0.0), minmax(knot, direction * Inf)...; rtol, atol, maxevals = _TILT_MAXEVALS)
        return value, err, true
    end
    at(u) = f(knot + direction * width * expm1(u), log(width) + u)
    stops = [filter(<(reach), [0.0, 1.0, 10.0, 100.0]); reach]
    value, err = quadgk(at, stops...; rtol, atol, maxevals = _TILT_MAXEVALS)
    back = min(10.0, reach / 2)
    last, before = at(reach), at(reach - back)
    for i in eachindex(value)
        (last[i] == 0 || before[i] == 0) && continue
        rate = log(abs(before[i]) / abs(last[i])) / back
        rate > 0 || return value, err, false
        value[i] += last[i] / rate
    end
    return value, err, true
end

# Whether exp(τ's) p0 can be integrated out to an infinite end of the support: its logarithm,
# plus that of the distance, must be falling far out. Looked at very far out first, and nearer
# when the scores cannot be evaluated there.
function _integrable_end(baseline, scores::Vector{Any}, τ::Vector{Float64}, centre::Float64,
                         spread::Float64, direction::Int)
    height(distance) = _score_exponent(scores, τ, centre + direction * distance * spread) +
                       logpdf(baseline, centre + direction * distance * spread) + log(distance)
    for (near, far) in ((1.0e50, 1.0e100), (1.0e12, 1.0e24), (1.0e4, 1.0e8))
        a, b = height(near), height(far)
        (isnan(a) || isnan(b)) && continue
        return b == -Inf || b < a
    end
    return false
end

function _integrable(baseline, scores::Vector{Any}, τ::Vector{Float64}, cuts::Vector{Float64})
    centre = cuts[(length(cuts) + 1) ÷ 2]
    spread = cuts[end - 1] > cuts[2] ? cuts[end - 1] - cuts[2] : 1.0
    return (cuts[1] > -Inf || _integrable_end(baseline, scores, τ, centre, spread, -1)) &&
           (cuts[end] < Inf || _integrable_end(baseline, scores, τ, centre, spread, 1))
end

# Whether exp(τ's) p0 can be integrated up to a finite end of the support, `edge`: its logarithm,
# plus that of the distance from the end, must be falling as the end is approached, and by a
# margin, as in `_moment_end` — at the edge of existence it is level, and rounding would decide.
#
# Looked at between the end and the knot nearest to it, `knot`, on the scale of that end: a far
# point as close to the end as outcomes are told apart there (`_closest`), or 1e-100 of the way to
# the knot (1e-24, then 1e-8, where the scores cannot be evaluated), and a near point halfway from
# it to the knot in the logarithm of the distance. Never across a knot: a knot may be a jump of a
# score, and a jump between the two points read as a rise towards the end (an indicator of the
# last 1e-8 below 1 had an effective sample size of 0).
# Never on the span of all the knots, which a far breakpoint stretches: a gamma moved to 1000 with
# a breakpoint at 1e6 was looked at a distance 1 from its end, where its exponential factor rules,
# and had 0 too; and a baseline far from 0 relative to its width (a uniform on [1e5, 1e5 + 1]) left
# no room, and every tilt of it had 0. Where the knot is too close to the end for the two points,
# or the scores cannot be evaluated there, there is no test, and the integral decides, by the decay
# of its integrand where its stretch ends (`_stretched_pass`).
function _integrable_bound(baseline, scores::Vector{Any}, τ::Vector{Float64}, edge::Float64, knot::Float64)
    room = abs(knot - edge)
    inward = knot > edge ? 1.0 : -1.0
    function height(distance)
        y = edge + inward * distance
        return _score_exponent(scores, τ, y) + logpdf(baseline, y) + log(abs(y - edge))
    end
    for depth in (1.0e-100, 1.0e-24, 1.0e-8)
        far = max(_closest(edge), depth * room)
        16 * far <= room || return true
        near = sqrt(far * room)
        a, b = height(near), height(far)
        (isnan(a) || isnan(b)) && continue
        return b == -Inf || b < a - 1.0e-6 * log(near / far)
    end
    return true
end

_integrable_bounds(baseline, scores::Vector{Any}, τ::Vector{Float64}, cuts::Vector{Float64}) =
    (cuts[1] == -Inf || _integrable_bound(baseline, scores, τ, cuts[1], cuts[2])) &&
    (cuts[end] == Inf || _integrable_bound(baseline, scores, τ, cuts[end], cuts[end - 1]))

# Points between the knots at which a score jumps. Each gap between two knots is looked at in
# `_JUMP_STEPS` even steps. A stretch across which a score changes is halved, keeping the half
# with the larger change, down to two neighbouring numbers: a change that has not shrunk with the
# stretch is a jump, and one that has shrunk a millionfold is not. The stretches halved are
#
# - each eighth of the gap: one jump in each, however small next to the change of a smooth score
#   across the eighth;
# - each step whose change is more than four times that of one of its neighbours: the jumps that
#   stand out of the smooth part of a score, such as the two ends of an interval, down to one in
#   each step.
#
# The ends of a gap are looked at just inside it: what a score does at a knot itself does not
# matter, and an interval that starts at a knot is seen there. With eighths alone, an interval
# 0.13 baseline scales wide could go unseen, and the distribution function came out wrong by 0.12.
#
# A step between two neighbouring numbers is not a jump when rounding or the slope of the score
# explains it:
#
# - rounding: a change of at most `_JUMP_ROUNDING` units in the last place of the score, in the
#   precision the score returns. A smooth score that levels off (tanh far out, a normal
#   distribution function) moves by single units there, and a score that returns Float32 is a
#   staircase of single-precision units, millions of them on a normal baseline;
# - the slope: a step at most `_JUMP_SLOPE` times the change of the score over the
#   `_JUMP_NEIGHBOURS` numbers on either side. A smooth score moves by a step at every number
#   where its argument is quantised (log y next to 1, log(y − 1e5), y − 0.3 between two knots 1e-12
#   apart), and by a large one where it is unbounded at a knot (log y next to 0); the neighbouring
#   numbers show the same steps there, and nothing near a true jump.
#
# Each such step had been taken for a jump and made a knot: fifteen for tanh on a skew-t baseline
# with three degrees of freedom; once the search was repeated, millions for log y on Beta(0.8, 0.8),
# and the tilt was refused. A score computed in single precision and returned as a Float64
# (Float32(tanh(y)) + 0.1) is a staircase whose flat stretches are longer than the neighbours
# looked at: its steps are taken for jumps, and the passes below run into their limit.
#
# Two jumps in one step whose values at its ends differ (a staircase) are found one at a time: one
# in a first pass, and the other in a pass over the gaps next to it, which is what `_find_jumps!`
# does. A staircase whose steps crowd towards a point needs a pass for each step; when the passes
# have run out, or added `_JUMP_KNOTS` knots, and still find jumps, the tilt is refused with a
# request for `breakpoints`. Jumps that bring the score back to where it was within one step are
# not seen: the two ends of an interval narrower than a step, which the tabulation of the tilt may
# catch (`_tabulate`), and three jumps in one step that go up, down and up again. Of those one is
# found, and the other two are an interval next to it that neither the passes nor the tabulation
# see: the distribution function is then wrong near them without a sign, by 2e-3 for jumps 0.002
# apart on a normal baseline. `breakpoints` are the way to point such jumps out.
#
# Only the gaps between knots are searched: at first those of the baseline's knots and
# breakpoints, then those that the tilt's own quantiles add beyond them (`_score_tilt`). Beyond
# the outermost knot on either side, a jump is not looked for.
const _JUMP_STEPS = 64
const _JUMP_PASSES = 8           # passes of the search for jumps that may add knots
const _JUMP_KNOTS = 1000         # knots the passes may add in all
const _JUMP_ROUNDING = 8         # a change of at most this many units in the last place is rounding
const _JUMP_NEIGHBOURS = 8       # numbers on either side of a step over which the slope is measured
const _JUMP_SLOPE = 16           # a step at most this many times the change over them is the slope's

# Adds the jumps of the scores to `knots`, sorted: a first pass over every gap, then passes over
# the gaps next to the jumps just found, until one finds nothing; an error when that does not
# happen within `_JUMP_PASSES` passes and `_JUMP_KNOTS` knots.
function _find_jumps!(knots::Vector{Float64}, scores::Vector{Any})
    near = nothing
    added = 0
    for pass in 1:(_JUMP_PASSES + 1)
        found = _jumps(scores, knots, near)
        isempty(found) && break
        near = unique!(sort!(found))
        added += length(near)
        (pass <= _JUMP_PASSES && added <= _JUMP_KNOTS) ||
            throw(ArgumentError("the search for jumps of the scores did not come to an end: it found more than $_JUMP_KNOTS of them, or new ones after $_JUMP_PASSES passes over the gaps next to those found. A score whose jumps crowd together, such as a staircase with steps closer and closer to a point, needs its jumps as `breakpoints`. A score computed in single precision is a staircase of rounding steps, taken for rounding when the score returns a Float32"))
        append!(knots, near)
        unique!(sort!(knots))
    end
    return knots
end

# The jumps of the scores in the gaps of `knots` that lie beyond the stretch `searched`, added to
# `knots`: the quantiles of a tilt added as knots reach further out than those of its baseline.
function _find_jumps_beyond!(knots::Vector{Float64}, scores::Vector{Any}, searched::NTuple{2,Float64})
    below = filter(<=(searched[1]), knots)
    above = filter(>=(searched[2]), knots)
    length(below) >= 2 && append!(knots, _find_jumps!(below, scores))
    length(above) >= 2 && append!(knots, _find_jumps!(above, scores))
    return unique!(sort!(knots))
end

# The jumps between `knots`, in every gap, or only in those with an end in `near` (sorted).
function _jumps(scores::Vector{Any}, knots::Vector{Float64}, near = nothing)
    found = Float64[]
    points = zeros(_JUMP_STEPS + 1)
    values = zeros(_JUMP_STEPS + 1)
    for s in scores, i in 1:(length(knots) - 1)
        nextfloat(knots[i]) < prevfloat(knots[i + 1]) || continue
        near === nothing || insorted(knots[i], near) || insorted(knots[i + 1], near) || continue
        points .= range(knots[i], knots[i + 1]; length = _JUMP_STEPS + 1)
        points[1], points[end] = nextfloat(knots[i]), prevfloat(knots[i + 1])
        for j in eachindex(values)
            values[j] = _score(s, points[j])
        end
        from, to = points[1], points[end]
        eighth = _JUMP_STEPS ÷ 8
        for j in 1:eighth:(_JUMP_STEPS - eighth + 1)
            _bisect_jump!(found, s, points[j], points[j + eighth], values[j], values[j + eighth], from, to)
        end
        change(j) = 1 <= j <= _JUMP_STEPS ? abs(values[j + 1] - values[j]) : 0.0
        for j in 1:_JUMP_STEPS
            change(j) > 4 * min(change(j - 1), change(j + 1)) &&
                _bisect_jump!(found, s, points[j], points[j + 1], values[j], values[j + 1], from, to)
        end
    end
    return found
end

# `_JUMP_ROUNDING` units in the last place of the larger of two values of a score, in the precision
# of `raw`, a value the score returned before it was made a Float64.
function _rounding(flo::Float64, fhi::Float64, raw = 0.0)
    larger = max(abs(flo), abs(fhi))
    unit = raw isa Union{Float16,Float32} ? Float64(eps(oftype(raw, larger))) : eps(larger)
    return _JUMP_ROUNDING * unit
end

# The stretch (lo, hi) lies in the part (from, to) of a gap that is looked at.
function _bisect_jump!(found::Vector{Float64}, s, lo::Float64, hi::Float64, flo::Float64, fhi::Float64,
                       from::Float64, to::Float64)
    change = abs(fhi - flo)
    (isfinite(change) && change > _rounding(flo, fhi)) || return found
    while abs(fhi - flo) > 1.0e-6 * change
        mid = (lo + hi) / 2
        lo < mid < hi || break
        fmid = _score(s, mid)
        if abs(fmid - flo) >= abs(fhi - fmid)
            hi, fhi = mid, fmid
        else
            lo, flo = mid, fmid
        end
    end
    step = abs(fhi - flo)
    step > max(1.0e-6 * change, _rounding(flo, fhi, s(hi))) || return found
    # lo and hi are neighbouring numbers here.
    left, right = max(prevfloat(lo, _JUMP_NEIGHBOURS), from), min(nextfloat(hi, _JUMP_NEIGHBOURS), to)
    slope = max(_change(flo, _score(s, left)), _change(_score(s, right), fhi))
    step > _JUMP_SLOPE * slope && push!(found, lo)
    return found
end

# A change that is not a number, next to a step, says nothing about the slope there.
_change(a::Float64, b::Float64) = (d = abs(a - b); isnan(d) ? 0.0 : d)

_no_tilt(reason::String) = throw(ArgumentError("no entropic tilt of the baseline has these targets: " * reason))

const _EDGE_MESSAGE = "they are at the edge of what the scores can take, beyond it, or too close to it to compute: under a tilt to them a score would vary by less than a millionth of its standard deviation under the baseline"
const _HEAVY_MESSAGE = "The tails of the baseline are too heavy for these targets of an unbounded score: on a Student-t-type baseline a mean has no tilt unless a variance is given too, and a variance can be too large"

# Tilting vector by Newton's method on the convex function K, started at zero.
#
# Zero can lie on the edge of the vectors at which the integral is finite: for (y, y²) on tails
# heavier than a normal's every τ₂ < 0 has a finite integral and no τ₂ > 0 has. A first step
# towards τ₂ > 0, as for a mean and a variance whose second moment about the baseline's mean is
# above the baseline's variance, then has no length at which the integral is finite, though the
# solution is inside, at some τ₂ < 0. The search stopped there and said that there is no tilt: on
# the December 2007 baseline of the papers, a skew-t with 50 degrees of freedom, it refused a mean
# of 0.5 with a variance of 1. When no length of a step will do, the search starts again from
# inside (`_inside_start`), and keeps its steps there (`_inside_step`).
#
# A step goes no further than to change τ's(y) by a reach between two knots, or between the
# outermost knots and a span of them beyond, and is halved until K falls by at least
# `_TILT_ACCEPT` of what its quadratic model predicts. The reach starts at `_TILT_REACH` and grows
# fourfold each time a step cut to it is taken whole and K falls by three quarters of the
# prediction or more: a tilt far narrower than its baseline needs long steps, as for y² on a
# normal baseline to 1e-3, at τ = -499.5, where τ y² changes by 45 between the outermost knots
# for each unit of τ. K is far from
# quadratic for a target far from what the baseline gives: from τ = 0 the full step towards a
# probability of 0.8 for an event of baseline probability 3e-5, y > 4 on a normal, is 25,000, and
# the weaker test it replaces (K falls at all, Armijo with 1e-4) took a step of 49, where the event
# held all but 1e-17 of the mass. There the score hardly varied, the next step was too long for
# halving to recover, and the tilt was refused as being at the edge.
#
# A score that hardly varies under the tilt, by less than `_TILT_EDGE` of its standard deviation
# under the baseline, means a target at or beyond the largest or smallest value the score takes,
# which no density meets and towards which the search runs on. The search stops there when it is
# met at a solution or twice running without the score varying more, not on the first meeting:
# that can be a step that went too far, after which the search comes back.
function _solve_tilt(baseline, scores::Vector{Any}, m::Vector{Float64}, cuts::Vector{Float64})
    q = length(m)
    τ = zeros(q)
    state = _tilt_integrals(baseline, scores, m, τ, cuts)
    state.status === :infinite &&
        _no_tilt("a score has no finite variance under the baseline. Tilting on an unbounded score, such as a mean, needs a baseline with light tails")
    state.status === :ok ||
        _no_tilt("quadrature could not compute the mean and the variance of the scores under the baseline. A bounded score has a tilt, but where the baseline density is infinite at an end of its support quadrature may not get close enough to that end (Beta(0.3, 0.3), Beta(2, 0.5))")
    spread = sqrt.(max.(diag(state.hessian), 0.0))      # of each score under the baseline
    any(<=(1.0e-150), spread) &&
        throw(ArgumentError("a score is constant under the baseline, or varies by less than 1e-150"))
    # The knots, the middle of each gap between them and up to a finite end, and a span of them
    # beyond the outermost ones, where the indicator of a tail event, 0 at every knot, takes its
    # other value. Without the middle of the gap up to 1, the indicator of y > 1 - 1e-9 on
    # Beta(0.5, 2) was 0 at every probe, its first step (2.7e16) was not cut, and forty halvings
    # took a second to refuse a tilt that exists.
    knots = cuts[2:(end - 1)]
    width = knots[end] > knots[1] ? knots[end] - knots[1] : 1.0
    middles = [(cuts[i] + cuts[i + 1]) / 2 for i in 1:(length(cuts) - 1)]
    probes = filter(y -> cuts[1] < y < cuts[end], sort!([knots[1] - width; knots; middles; knots[end] + width]))
    atknots = [_score(scores[k], y) for k in 1:q, y in probes]
    wasedge = falses(q)
    before = fill(Inf, q)
    reach = _TILT_REACH
    origin = state
    inside = false          # whether the search has started again from inside (`_inside_start`)
    way = zeros(q)          # ±1 then for a score that can be tilted one way only
    for iteration in 1:_TILT_MAXITER
        K, g, H = state.K, state.gradient, state.hessian
        K < -_TILT_FARTHEST && _no_tilt("they are out of reach of the baseline")
        deviation = sqrt.(max.(diag(H), 0.0))
        residual = maximum(abs.(g) ./ deviation)
        solved = residual <= _TILT_TOL
        # In units of each score's standard deviation, so that the test for dependence is one of
        # correlation. Under the baseline itself, before it can be met: with targets that the
        # baseline meets the search stopped at once, and (identity, y -> 2y) => (0, 0) on a
        # normal was a tilt where (0.1, 0.2) was refused.
        factor = cholesky(Symmetric(H ./ (deviation * deviation')); check = false)
        dependent = !issuccess(factor) || minimum(diag(factor.U)) < 1.0e-6
        iteration == 1 && dependent &&
            throw(ArgumentError("the scores are linearly dependent under the baseline: drop one of them"))
        edge = deviation .<= _TILT_EDGE .* spread
        any(edge) && (solved || any(edge .& wasedge .& (deviation .<= before))) && _no_tilt(_EDGE_MESSAGE)
        solved && return _polish(baseline, scores, m, cuts, τ, K, g, H, deviation, residual)
        wasedge, before = edge, deviation
        dependent && _no_tilt(_EDGE_MESSAGE)
        step = inside ? _inside_step(τ, way, g, H, deviation) : -((factor \ (g ./ deviation)) ./ deviation)
        any(k -> way[k] != 0 && abs(τ[k]) * spread[k] < _TILT_NEAREST && step[k] * τ[k] < 0, 1:q) &&
            _no_tilt("the search for them ends on the edge of the tilting vectors at which the integral of exp(τ's) against the baseline is finite. " * _HEAVY_MESSAGE)
        span = _span(atknots, step)
        capped = span > reach
        capped && (step .*= reach / span)

        # A candidate is taken when the integral exists there and K falls by enough of what its
        # quadratic model predicts, up to the accuracy to which K is known.
        t = 1.0
        next = nothing
        infinite = inaccurate = false
        while t > 1.0e-12
            Δ = t .* step
            candidate = τ .+ Δ
            if _integrable(baseline, scores, candidate, cuts)
                trial = _tilt_integrals(baseline, scores, m, candidate, cuts)
                if trial.status === :ok
                    predicted = -(dot(g, Δ) + dot(Δ, H * Δ) / 2)
                    if trial.K <= K - _TILT_ACCEPT * predicted + 1.0e-10
                        # A whole step that was cut, and that the model predicted well: the reach grows.
                        capped && t == 1 && K - trial.K >= 0.75 * predicted && (reach *= 4)
                        τ, next = candidate, trial
                        break
                    end
                elseif trial.status === :infinite
                    infinite = true
                else
                    inaccurate = true
                end
            else
                infinite = true
            end
            t /= 2
        end
        if next === nothing
            if !inside
                start = _inside_start(baseline, scores, m, cuts, origin, spread)
                if start !== nothing
                    inside = true
                    τ, state, way = start
                    fill!(wasedge, false)
                    fill!(before, Inf)
                    reach = _TILT_REACH
                    continue
                end
            end
            inaccurate &&
                _no_tilt("quadrature could not compute the integrals of exp(τ's) against the baseline for the tilting vectors tried on the way to them, which may exist: for mass moved next to an end of the support where the baseline density is infinite, for instance, quadrature may not get close enough to that end. Jumps of the scores far out may need `breakpoints`")
            infinite &&
                _no_tilt("the integral of exp(τ's) against the baseline is infinite for every tilting vector tried on the way to them. " * _HEAVY_MESSAGE)
            _no_tilt("the search for the tilting vector stalled")
        end
        state = next
    end
    return _no_tilt("the search for the tilting vector did not converge in $_TILT_MAXITER iterations; the targets are probably out of reach")
end

# A tilting vector to start from when zero is on the edge of those at which the integral is
# finite, its integrals, and the way each score can be tilted: 1 or -1 where only positive or only
# negative coefficients have a finite integral, 0 for the others. `nothing` when no score alone can
# be tilted one way only: there is then no inside to look for by moving along one.
#
# A score that goes one way alone can go both ways once another holds the tails down: y on a
# log-normal baseline, upwards only with y² at a negative coefficient. It is not kept on its side,
# or the solutions on the other are lost.
#
# The scores that go one way get h of their standard deviations that way, those of what the other
# scores leave unexplained: of y² far from 0 nearly all is 2μy, and in units of the whole every
# start was too close to the edge (330 standard deviations from 0 a tilt that exists was refused).
# The others get what the quadratic model at zero gives for them then, or zero where the integral
# is infinite with that. Of these vectors, over a range of h, the one with the lowest K. A start too
# close to the edge, or one that leaves the other scores at zero, is far from the solution: with
# a quarter of a standard deviation alone the search still refused 21 of 62 targets that have a
# tilt.
function _inside_start(baseline, scores::Vector{Any}, m::Vector{Float64}, cuts::Vector{Float64},
                       origin, spread::Vector{Float64})
    q = length(m)
    integrable(units) = _integrable(baseline, scores, units ./ spread, cuts)
    alone = map(1:q) do k
        up, down = (integrable([i == k ? h : 0.0 for i in 1:q]) for h in (1.0e-6, -1.0e-6))
        up == down ? 0.0 : up ? 1.0 : -1.0
    end
    all(iszero, alone) && return nothing
    way = [alone[k] == 0 || integrable([i == k ? -1.0e-6 * alone[i] : alone[i] for i in 1:q]) ? 0.0 : alone[k]
           for k in 1:q]
    towards = copy(all(iszero, way) ? alone : way)
    oneway, others = findall(!iszero, towards), findall(iszero, towards)
    R = origin.hessian ./ (spread * spread')
    pull = origin.gradient ./ spread
    model = isempty(others) ? nothing : cholesky(Symmetric(R[others, others]); check = false)
    explained = model !== nothing && issuccess(model)
    if explained
        for k in oneway
            left = 1 - dot(R[others, k], model \ R[others, k])
            left > 0 && (towards[k] /= sqrt(left))
        end
    end
    best = nothing
    for h in 2.0 .^ (-3:4), modelled in (explained ? (true, false) : (false,))
        τ = h .* towards
        modelled && (τ[others] = -(model \ (pull[others] .+ R[others, oneway] * τ[oneway])))
        τ ./= spread
        _integrable(baseline, scores, τ, cuts) || continue
        state = _tilt_integrals(baseline, scores, m, τ, cuts)
        state.status === :ok && (best === nothing || state.K < best[2].K) && (best = (τ, state, way))
    end
    return best
end

# The Newton step of a search that started inside: to the minimum of the quadratic model of K among
# the vectors at which every one-way score keeps its sign and a share `_TILT_INSIDE` of its
# coefficient. From τ + step = τ the step goes towards the minimum over the scores not yet held
# until the first of them meets its bound, holds it there, and goes on with the others.
#
# A step that crosses the edge cannot just be shortened: next to the edge every step is then
# short, in the other scores too, and the search stops where it is. For Gamma(3) and a mean of
# 1.7 with a variance of 0.9, close to the 0.96 at which the edge is reached, it refused a tilt
# that exists.
function _inside_step(τ::Vector{Float64}, way::Vector{Float64}, g::Vector{Float64}, H::Matrix{Float64},
                      deviation::Vector{Float64})
    q = length(τ)
    # In units of each score's standard deviation, as the full step.
    R = H ./ (deviation * deviation')
    pull = g ./ deviation
    bound = -(1 - _TILT_INSIDE) .* τ .* deviation
    step, held = zeros(q), falses(q)
    while !all(held)
        free = .!held
        goal = copy(step)
        goal[free] = -(cholesky(Symmetric(R[free, free])) \ (pull[free] .+ R[free, held] * step[held]))
        share, met = 1.0, 0
        for k in 1:q
            (free[k] && way[k] != 0 && way[k] * goal[k] < way[k] * bound[k]) || continue
            s = (bound[k] - step[k]) / (goal[k] - step[k])
            s < share && ((share, met) = (s, k))
        end
        step .+= share .* (goal .- step)
        met == 0 && break
        step[met] = bound[met]
        held[met] = true
    end
    return step ./ deviation
end

# One more Newton step from a tilting vector within the tolerance, kept when it brings the residual
# down. The search stops at the first such vector, anywhere below 1e-10 standard deviations, while
# its integrals are good to about 1e-13: a tilt a hundred times narrower than its normal baseline
# stopped at 2.4e-11, and its distribution function seven standard deviations out was 4e-8 off.
function _polish(baseline, scores::Vector{Any}, m::Vector{Float64}, cuts::Vector{Float64}, τ::Vector{Float64},
                 K::Float64, g::Vector{Float64}, H::Matrix{Float64}, deviation::Vector{Float64}, residual::Float64)
    factor = cholesky(Symmetric(H ./ (deviation * deviation')); check = false)
    issuccess(factor) || return τ, K
    candidate = τ .- ((factor \ (g ./ deviation)) ./ deviation)
    _integrable(baseline, scores, candidate, cuts) || return τ, K
    trial = _tilt_integrals(baseline, scores, m, candidate, cuts)
    trial.status === :ok || return τ, K
    closer = maximum(abs.(trial.gradient) ./ sqrt.(max.(diag(trial.hessian), 0.0))) < residual
    return closer ? (candidate, trial.K) : (τ, K)
end

# The range of step's over the points where the scores were taken (`atknots`, one column a
# point), leaving out those where a score is not finite; 0 when it takes one value, so that a step
# is not cut.
function _span(atknots::Matrix{Float64}, step::Vector{Float64})
    lo, hi = Inf, -Inf
    for j in axes(atknots, 2)
        v = dot(step, view(atknots, :, j))
        isfinite(v) || continue
        lo, hi = min(lo, v), max(hi, v)
    end
    return hi > lo ? hi - lo : 0.0
end

# Mass of the tilt on (a, b): the baseline density times exp(τ's − log normaliser); with its
# error estimate in `_tilt_piece`. A piece out to an infinite end is integrated in u
# (`_stretched_side`), with `width` the scale of the stretch (`_side_width`): in the outcome a tail
# that falls like a small power missed its tolerance.
#
# The terms of τ's cancel in a narrow tilt far from 0, and the density carries their rounding:
# τ₁y and τ₂y² are near 1e7 for Normal(32.3, 0.137) tilted to a five-hundredth of its variance, and
# the density is good to 1e-9. A tolerance of 1e-10 could not be met, and the tilt took minutes, 10⁷
# evaluations for each piece. It is no tighter than that rounding.
function _tilt_piece(baseline, scores::Vector{Any}, τ::Vector{Float64}, lognorm::Float64, a::Float64, b::Float64,
                     width::Float64 = 1.0)
    a < b || return 0.0, 0.0
    function logdensity(y)
        lp = logpdf(baseline, y)
        return lp == -Inf ? lp : _score_exponent(scores, τ, y) - lognorm + lp
    end
    rtol = 1.0e-10
    for y in (a, b)
        isfinite(y) || continue
        terms = abs(lognorm) + sum(k -> τ[k] == 0 ? 0.0 : abs(τ[k] * _score(scores[k], y)), eachindex(τ))
        isfinite(terms) && (rtol = max(rtol, 4 * eps() * terms))
    end
    isfinite(a) && isfinite(b) && return quadgk(y -> exp(logdensity(y)), a, b; rtol)
    (isfinite(a) || isfinite(b)) || return quadgk(y -> exp(logdensity(y)), a, b; rtol)
    knot, direction = isfinite(a) ? (a, 1) : (b, -1)
    value, err, finite = _stretched_side((y, lj) -> [exp(logdensity(y) + lj)], knot, direction, width, rtol)
    finite || error("the tilted density does not fall in its tail beyond $knot: it cannot be integrated")
    return value[1], err
end

_tilt_mass(baseline, scores::Vector{Any}, τ::Vector{Float64}, lognorm::Float64, a::Float64, b::Float64) =
    first(_tilt_piece(baseline, scores, τ, lognorm, a, b))

# Effective sample size of the tilt relative to its baseline: 1 / ∫ p_j² / p_0, zero when the
# integral is infinite. That is decided by the tail test on 2τ, as for the tilt itself, by the
# same test at a finite end of the support (`_integrable_bound`), and by the decay of the
# integrand where a stretched tail ends; never by a quadrature that misses its tolerance, whose
# result is returned with a warning. An integral that comes out below 1 beyond its error, zero or
# not a number, which ∫ p_j² / p_0 ≥ 1 cannot be, is an error: it was an effective sample size of
# 1 for a tilt whose integral is infinite at the lower end of a gamma baseline.
function _tilt_ess(baseline, scores::Vector{Any}, τ::Vector{Float64}, lognorm::Float64, cuts::Vector{Float64})
    doubled = 2 .* τ
    (_integrable(baseline, scores, doubled, cuts) && _integrable_bounds(baseline, scores, doubled, cuts)) ||
        return 0.0
    function logintegrand(y)
        lp = logpdf(baseline, y)
        return lp == -Inf ? lp : 2 * (_score_exponent(scores, τ, y) - lognorm) + lp
    end
    logvalue, relerr = _log_stretched_integral(logintegrand, cuts)
    logvalue == Inf && return 0.0
    (isfinite(logvalue) && logvalue >= -max(1.0e-6, 10 * relerr)) ||
        error("the effective sample size of a tilt relative to its baseline could not be computed: the integral of the squared density ratio came out $(exp(logvalue)), and it cannot be below 1")
    relerr <= 1.0e-6 ||
        @warn "The effective sample size of a tilt relative to its baseline is known only to a relative accuracy of $relerr: the integral of the squared density ratio did not reach its tolerance."
    return min(exp(-logvalue), 1.0)
end

# Logarithm of the integral of exp(logf(y)) over the pieces between `cuts`, the outer ones
# possibly infinite, and its relative error estimate.
#
# Beyond the last finite cut on an infinite side the outcome is written as edge ± width (exp(u) −
# 1) and the integral taken over u, as in `_expectation`: an integrand that falls like a small
# power of the outcome falls exponentially in u, where quadrature in the outcome itself misses its
# tolerance. What lies beyond the largest outcome used is added from the rate of decay there; an
# integrand that does not decay there has an infinite integral.
#
# Between the outermost cut and a finite end of the support, the same is done in the logarithm of
# the distance from the end: the outcome is written as end + (cut − end) exp(−u). An integrand
# that grows like a power of the distance below −1 near the end, such as p_j² / p_0 for a gamma
# baseline tilted on log y nearly to half its shape, falls exponentially in u; in the outcome
# quadrature cannot get close enough to the end to converge. Near an end at 1 numbers are 1e-16
# apart, and of ∫ (1 − y)^(−0.8) a part of 6e-4 lies closer than that. The stretch ends where
# outcomes are no longer told apart to six digits (`_closest`), and what lies beyond is added
# from the rate of decay there, or integrated in the outcome where the integrand stays bounded
# (`_bounded_towards`). It starts at the outermost knot at least e times that far from
# the end; knots closer to it are left out. An end at 1000 is 1.2e-7 from where the stretch must
# end, and a tilt's quantile of 1e-11 was 3.9e-8 from it: the piece in between, in the outcome,
# had the effective sample size wrong by 5%.
#
# The integrand is taken relative to the largest value it has been seen to take, at first at the
# cuts: for a tilt far from its baseline ∫ p_j² / p_0 is too large for a number, and it peaks
# beyond the cuts (at twice the distance, for a normal tilted on its mean) or, for a narrow tilt,
# between two of them. A pass that saw a value too large relative to that is done again. Not one
# that saw more than `_ESS_UNDERFLOW`, which decides the effective sample size: for a normal tilted
# to nearly twice its variance or exactly that, the peak lies 1e4 standard deviations out or more
# and was met by the refined nodes of the first pass only. Relative to it the second saw nothing,
# its integral was 0, and the tilt was refused with an error.
const _HEADROOM = 600.0
# An integrand of ∫ p_j² / p_0 that reaches exp of this makes an effective sample size below the
# smallest number, exp(-745), however narrow its peak.
const _ESS_UNDERFLOW = 800.0

# A stretched end: the cut it starts from, the end of the support it goes to (±Inf for an
# infinite side), the last u, and the cuts left out between the first and the second, in order
# towards the end.
const _Stretch = Tuple{Float64,Float64,Float64,Vector{Float64}}

function _log_stretched_integral(logf, cuts::Vector{Float64})
    lo, hi = cuts[1], cuts[end]
    far_enough(k) = !(isfinite(lo) && k - lo < ℯ * _closest(lo)) && !(isfinite(hi) && hi - k < ℯ * _closest(hi))
    knots = filter(far_enough, cuts[2:(end - 1)])
    isempty(knots) && (knots = cuts[2:(end - 1)])
    width = knots[end] > knots[1] ? knots[end] - knots[1] : 1.0
    inner = copy(knots)
    sides = _Stretch[]
    for (finish, knot) in ((lo, knots[1]), (hi, knots[end]))
        reach = isfinite(finish) ? log(abs(knot - finish) / _closest(finish)) :
                log(_LARGEST_OUTCOME / (width + abs(knot)))
        if reach > 0
            between = sort!(filter(k -> min(knot, finish) < k < max(knot, finish), cuts); rev = finish < knot)
            push!(sides, (knot, finish, reach, between))
        elseif isfinite(finish)              # only when every knot is that close to the end
            finish < knot ? pushfirst!(inner, finish) : push!(inner, finish)
        end
    end
    # The cuts but not the ends of a bounded support, where a density may be infinite.
    shift = mapreduce(y -> (l = logf(y); isfinite(l) ? l : -Inf), max, knots; init = -Inf)
    isfinite(shift) || (shift = 0.0)
    for attempt in 1:4
        logvalue, relerr, peak = _stretched_pass(logf, inner, width, sides, shift)
        peak > _ESS_UNDERFLOW && return peak, 0.0
        peak <= shift + _HEADROOM && return logvalue, relerr
        shift = peak
    end
    return error("an integral of a tilt could not be scaled to the range of floating-point numbers")
end

# The smallest distance from a finite end of the support, `finish`, at which outcomes are told
# apart to six digits.
_closest(finish::Float64) = max(2.0^20 * eps(abs(finish)), 1.0e-300)

# The logarithm of the integrand in u, Jacobian included, on a stretched end.
function _stretched_log(logf, u::Float64, knot::Float64, finish::Float64, width::Float64)
    isfinite(finish) || return logf(knot + sign(finish) * width * expm1(u)) + log(width) + u
    return logf(finish + (knot - finish) * exp(-u)) + log(abs(knot - finish)) - u
end

# One pass of `_log_stretched_integral` relative to exp(shift); also returns the largest
# logarithm of the integrand met.
function _stretched_pass(logf, inner::Vector{Float64}, width::Float64, sides::Vector{_Stretch}, shift::Float64)
    peak = Ref(-Inf)
    function relative(l)
        (isnan(l) || l == -Inf) && return 0.0
        l > peak[] && (peak[] = l)
        return exp(min(l - shift, _HEADROOM))
    end
    value, err = length(inner) >= 2 ?
                 quadgk(y -> relative(logf(y)), inner...; rtol = 1.0e-10, maxevals = _TILT_MAXEVALS) :
                 (0.0, 0.0)
    for (knot, finish, reach, between) in sides
        at(u) = relative(_stretched_log(logf, u, knot, finish, width))
        stops = [filter(<(reach), [0.0, 1.0, 10.0, 100.0]); reach]
        tail, tail_err = quadgk(at, stops...; rtol = 1.0e-10, maxevals = _TILT_MAXEVALS)
        edge = isfinite(finish) ? finish + (knot - finish) * exp(-reach) : finish
        # The cuts left out beyond the edge of the stretch are where the integrand may jump: the
        # indicator of y > 1 - 1e-12 on a uniform baseline. Tested from the edge, the integrand
        # seemed unbounded towards 1, the rest was taken from its decay below the jump, and the
        # integral came out (1 - m)^2 / (1 - P), the part below the jump, 0.81 for m = 0.1.
        beyond = filter(k -> abs(k - finish) < abs(edge - finish), between)
        from = isempty(beyond) ? edge : beyond[end]
        if isfinite(finish) && _bounded_towards(logf, finish, from)
            rest, rest_err = quadgk(y -> relative(logf(y)), sort!([edge; beyond; finish])...; rtol = 1.0e-10,
                                    maxevals = 10^3 * (1 + length(beyond)))
            tail += rest
            tail_err += rest_err
        else
            back = min(10.0, reach / 2)
            last, before = at(reach), at(reach - back)
            if last > 0 && before > 0
                rate = log(before / last) / back
                rate > 0 || return Inf, 0.0, -Inf
                tail += last / rate
            end
        end
        value += tail
        err += tail_err
    end
    return shift + log(value), err / value, peak[]
end

# Whether an integrand stays bounded between a finite end of the support and `edge`, where a
# stretch towards it stops. What lies beyond the stretch is then integrated in the outcome:
# taken from the rate of decay, as a power of the distance, it was 9% short for a density that
# is finite at the end but changes over that distance, 2e-5 from an end at 1e5, and the
# effective sample size of a truncated normal of width 0.001 there was 2e-3 too large. A power
# of the distance below −0.045 grows by more than 0.5 over the 2^16 that the test spans (from
# 2^20 to 16 units in the last place of an end away from 0), where the outcome loses digits; a
# density that changes by that much over the distance is not resolved by the numbers there.
function _bounded_towards(logf, finish::Float64, edge::Float64)
    inner, near = logf(edge), logf(finish + (edge - finish) / 65536)
    return !isnan(inner) && !isnan(near) && (near == -Inf || near <= inner + 0.5)
end

# Built through `_BUILD_SCORE_TILT`, which inference does not follow. A tilt holds a dozen
# quadratures of its own; built inside the integrand of another one, as in
# `quadgk(y -> pdf(tilt(baseline, tanh => 0.4), y), 0, 1)`, each was inferred again with the types
# widened for the recursion, and the first call spent minutes in inference.
_score_tilt(baseline::ContinuousUnivariateDistribution, @nospecialize(functions), targets::Vector{Float64},
            breakpoints) =
    _BUILD_SCORE_TILT[](baseline, functions, targets, breakpoints)::ScoreTilt{typeof(baseline)}

function _build_score_tilt(baseline::ContinuousUnivariateDistribution, @nospecialize(functions),
                           targets::Vector{Float64}, breakpoints)
    scores = collect(Any, functions)
    q = length(scores)
    q >= 1 || throw(ArgumentError("at least one score is needed"))
    length(targets) == q || throw(DimensionMismatch("$q scores but $(length(targets)) targets"))
    all(isfinite, targets) || throw(ArgumentError("targets must be finite; got $targets"))
    all(s -> !isempty(methods(s)), scores) ||
        throw(ArgumentError("scores must be functions of the outcome"))
    # Checked as `Quadrature` checks its own: the filter below dropped a NaN or an infinite one
    # without a word.
    all(x -> x isa Real && isfinite(x), breakpoints) ||
        throw(ArgumentError("breakpoints must be finite; got $(collect(breakpoints))"))

    lo, hi = Float64(minimum(baseline)), Float64(maximum(baseline))
    knots = Float64[]
    _mesh_points!(knots, baseline, _mesh_levels(1.0e-10))
    filter!(x -> lo < x < hi, knots)
    cores = isempty(knots) ? NTuple{2,Float64}[] : [extrema(knots)]
    append!(knots, collect(Float64, breakpoints))
    filter!(x -> lo < x < hi, knots)
    unique!(sort!(knots))
    isempty(knots) && throw(ArgumentError("the baseline has no spread to tilt"))
    # A breakpoint far beyond the baseline's knots leaves a piece whose quadrature nodes all fall
    # where the tilt has died out: it integrates to zero, and its eighths do not. It is cut as
    # the quadrature evaluator cuts such a piece (`_grade!`).
    _grade!(knots, cores)
    searched = (knots[1], knots[end])
    # Also between the outermost knots and a finite end of the support, which were not searched:
    # the indicator of y > 1 - 1e-9 on Beta(0.5, 2) lay there, and quadrature saw no mass beyond
    # it under any tilt, so that K seemed to fall without bound and the tilt was refused as out
    # of reach.
    ends = [lo; knots; hi]
    _find_jumps!(filter(isfinite, ends), scores) |> found -> append!(knots, filter(y -> lo < y < hi, found))
    unique!(sort!(knots))
    cuts = [lo; knots; hi]

    τ, K = _solve_tilt(baseline, scores, targets, cuts)
    lognorm = K + dot(τ, targets)
    # The knots so far are quantiles of the baseline. A tilt far from it, or much narrower, has
    # its mass and its tails elsewhere, and a probability counted from a knot far from it loses
    # its relative accuracy: the lower tail of a normal tilted twenty standard deviations came
    # out as 1 − ccdf, wrong by 1e-15 and not monotone. Quantiles of the tilt itself, from a
    # first tabulation, are added where the knots do not resolve it yet. The second tabulation
    # takes the pieces the first one has integrated and checked already: on a Cauchy baseline the
    # two infinite ones are most of the cost.
    #
    # Those beyond the knots of the baseline make gaps that have not been searched for jumps. A
    # jump out there, such as that of the indicator of a tail event, fell between two of them, and
    # the distribution function next to it was wrong by up to 0.7% (1{y > 7} on a normal baseline).
    # The jumps found there are knots, and the tilting vector is found again: the search had
    # integrated the infinite piece that held them, adaptively, and the tail probability of
    # 1{y > 30} on an exponential baseline came out 7e-6 wrong.
    #
    # For a jump beyond the outermost knot the first search works without it: the tail is
    # integrated adaptively, in u, and the variance of the score about its mean, to a tolerance
    # relative to itself. Before both, the indicator of y > 8 on a normal baseline, probability
    # 6e-16, could not be tilted to 0.01 without the jump as a breakpoint. A search for jumps out
    # to where the baseline's tail is 1e-300 found them all, but also every step of floor(y) out
    # there: on Gamma(2, 1) more than a thousand, and the tilt was refused.
    pieces = Dict{NTuple{2,Float64},NTuple{2,Float64}}()
    d = _tabulate(baseline, scores, targets, τ, lognorm, knots, pieces)
    append!(knots, _unresolved_quantiles(d))
    filter!(x -> lo < x < hi, knots)
    unique!(sort!(knots))
    before = length(knots)
    _find_jumps_beyond!(knots, scores, searched)
    if length(knots) > before
        τ, K = _solve_tilt(baseline, scores, targets, [lo; knots; hi])
        lognorm = K + dot(τ, targets)
        empty!(pieces)
    end
    d = _tabulate(baseline, scores, targets, τ, lognorm, knots, pieces)
    ess = _tilt_ess(baseline, scores, τ, d.lognorm, [lo; knots; hi])
    return ScoreTilt(baseline, scores, targets, τ, d.lognorm, ess, knots, d.below, d.above)
end

const _BUILD_SCORE_TILT = Ref{Any}(_build_score_tilt)

# The tilt with the mass of each piece between `knots` tabulated from both ends; its effective
# sample size is left out. `pieces` holds the integrals of pieces, with their error estimates,
# from an earlier call with the same τ and log normaliser; those are not checked again.
#
# Each finite piece is integrated in one and in eighths, and the two must agree. A score that
# jumps twice within one step of `_jumps`, up and down again, and whose second jump is still not
# found, leaves a stretch that quadrature sees or misses depending on where its nodes fall; the
# distribution function, which cuts the piece anywhere, may then miss it, without a sign. The
# disagreement is that sign.
#
# A piece too narrow to be cut in eighths (`_checkable`), or one that ends where the baseline
# density is infinite, is not checked: near an end at 1 its eighths are a few units in the last
# place wide, quadrature nodes round to the end, and QuadGK stopped on an infinite integrand for
# a tilt that exists (an indicator on a beta baseline with both shapes 1/2). The same is done when
# the eighths cannot be integrated at all.
function _tabulate(baseline, scores::Vector{Any}, targets::Vector{Float64}, τ::Vector{Float64},
                   lognorm::Float64, knots::Vector{Float64},
                   pieces::Dict{NTuple{2,Float64},NTuple{2,Float64}} = Dict{NTuple{2,Float64},NTuple{2,Float64}}())
    cuts = [Float64(minimum(baseline)); knots; Float64(maximum(baseline))]
    mass = zeros(length(cuts) - 1)
    provisional = ScoreTilt(baseline, scores, targets, τ, lognorm, NaN, knots, Float64[], Float64[])
    for i in eachindex(mass)
        a, b = cuts[i], cuts[i + 1]
        checked = haskey(pieces, (a, b))
        mass[i], err = get!(() -> _tabulated_piece(provisional, a, b, i == 1, i == length(mass)), pieces, (a, b))
        (!checked && _checkable(baseline, a, b, i == 1, i == length(mass))) || continue
        eighths = _in_eighths(baseline, scores, τ, lognorm, a, b)
        eighths === nothing && continue
        parts, parts_err = eighths
        # Absolutely, 1e-300: a piece of a far tail, 2.3e-319 between the jumps of floor(y) at -39
        # and -38 on a normal baseline, is made of subnormal numbers, and it and its eighths
        # differed in the fifth digit.
        abs(mass[i] - parts) <= 1.0e-8 * max(mass[i], parts) + 10 * (err + parts_err) + 1.0e-300 ||
            error("the tilted density integrates to $(mass[i]) between $a and $b in one piece and to $parts in eighths: a score has jumps or spikes that were not found, such as the two ends of an interval too narrow to be seen between the knots. Give them as `breakpoints`")
    end
    total = sum(mass)
    abs(total - 1) <= 1.0e-6 ||
        error("the tilted density integrates to $total instead of 1; the scores may have jumps or spikes that were not found and need `breakpoints`")
    # The pieces are integrated one by one here and together in the search: made consistent.
    mass ./= total
    lognorm += log(total)
    below = cumsum(mass)[1:(end - 1)]
    above = reverse(cumsum(reverse(mass)))[2:end]
    return ScoreTilt(baseline, scores, targets, τ, lognorm, NaN, copy(knots), below, above)
end

# The mass of the piece (a, b) of a tilt whose knots are set and whose tables are not, with an
# error estimate. A piece that ends at an end of the support at which the baseline density is
# infinite (`lowest`, `highest`: the piece starts, or ends, at an end of the support) is taken in
# the logarithm of the distance to it (`_log_pole`). In the outcome it came out 3% short next to
# the end at 1 of Beta(1/2, 1/2); and next to a knot a few units in the last place from that end,
# a far quantile of the tilt, QuadGK met the end itself and stopped.
function _tabulated_piece(d::ScoreTilt, a::Float64, b::Float64, lowest::Bool, highest::Bool)
    lowest && _pole(d, true) && return exp(_log_pole(d, b, true)), 0.0
    highest && _pole(d, false) && return exp(_log_pole(d, a, false)), 0.0
    return _tilt_piece(d.baseline, d.scores, d.tilting, d.lognorm, a, b, _side_width(d.knots, isfinite(a) ? 1 : -1))
end

# Whether the piece (a, b) can be checked in eighths: finite, each eighth at least 64 units in the
# last place wide, and not ending where the baseline density is infinite (`lowest`, `highest`: the
# piece starts, or ends, at an end of the support).
function _checkable(baseline, a::Float64, b::Float64, lowest::Bool, highest::Bool)
    (isfinite(a) && isfinite(b)) || return false
    b - a >= 8 * 64 * eps(max(abs(a), abs(b))) || return false
    unbounded(y) = !(logpdf(baseline, y) < Inf)
    return !(lowest && unbounded(a)) && !(highest && unbounded(b))
end

# The mass of the tilt on (a, b) as the sum of its eighths, with its error estimate; `nothing`
# when an eighth cannot be integrated.
function _in_eighths(baseline, scores::Vector{Any}, τ::Vector{Float64}, lognorm::Float64, a::Float64, b::Float64)
    steps = range(a, b; length = 9)
    parts, parts_err = 0.0, 0.0
    for j in 1:8
        value, e = try
            _tilt_piece(baseline, scores, τ, lognorm, steps[j], steps[j + 1])
        catch problem
            problem isa DomainError || rethrow()
            return nothing
        end
        parts += value
        parts_err += e
    end
    return parts, parts_err
end

# Quantiles of a tilt at the levels of the knots of its baseline (`_mesh_levels`) that its knots
# do not resolve: a level is resolved in a tail when a knot has a probability within a factor of
# ten of it beyond it, and the median when the knot that splits the tilt (`_low_side`) leaves at
# least a twentieth of it on its far side. A tilt whose probabilities beyond the outermost knots
# of its baseline stay within a factor of ten of their levels needs none.
#
# A quantile that cannot be computed (a `DomainError` from QuadGK) is left out. One that rounds to
# an end of the support is left out by the caller: the far quantiles of a tilt on Beta(1/2, 1/2)
# towards 1, whose outermost knot is 2e-14 from 1.
function _unresolved_quantiles(d::ScoreTilt)
    extra = Float64[]
    split = searchsortedfirst(d.below, 0.5)
    (split <= length(d.knots) && d.above[split] >= 0.05) || _push_quantile!(extra, quantile, d, 0.5)
    for u in _mesh_levels(1.0e-10)
        u < 0.5 || continue
        any(p -> u / 10 <= p <= 10u, d.below) || _push_quantile!(extra, quantile, d, u)
        any(p -> u / 10 <= p <= 10u, d.above) || _push_quantile!(extra, cquantile, d, u)
    end
    return extra
end

function _push_quantile!(extra::Vector{Float64}, f, d::ScoreTilt, u::Float64)
    y = try
        f(d, u)
    catch problem
        problem isa DomainError || rethrow()
        return extra
    end
    return push!(extra, y)
end

tilting_ess(d::ScoreTilt) = d.ess

Base.minimum(d::ScoreTilt) = minimum(d.baseline)
Base.maximum(d::ScoreTilt) = maximum(d.baseline)
insupport(d::ScoreTilt, y::Real) = insupport(d.baseline, y)
partype(d::ScoreTilt) = Float64

function logpdf(d::ScoreTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    lp = logpdf(d.baseline, y)
    lp == -Inf && return lp
    return lp + _score_exponent(d.scores, d.tilting, y) - d.lognorm
end

pdf(d::ScoreTilt, y::Real) = exp(logpdf(d, y))

_piece(d::ScoreTilt, a::Float64, b::Float64) =
    _tilt_mass(d.baseline, d.scores, d.tilting, d.lognorm, a, b)

# Probability at or below y, counted from the lower end, and above y, counted from the upper end:
# from the nearest knot, so that both tails keep their relative accuracy. Beyond the outermost
# knot it is counted from the end of the support when that is finite, and taken relative to the
# density at y when it is not (`_log_tail`), however large it is: integrated from −∞ in the
# outcome itself, a heavy tail came out short.
function _lower(d::ScoreTilt, y::Float64)
    k = searchsortedlast(d.knots, y)
    k == 0 && return _far(d, y, true) ? exp(_log_tail(d, y, true)) : _from_end(d, y, true)
    return d.below[k] + _piece(d, d.knots[k], y)
end

function _upper(d::ScoreTilt, y::Float64)
    k = searchsortedfirst(d.knots, y)
    k > length(d.knots) && return _far(d, y, false) ? exp(_log_tail(d, y, false)) : _from_end(d, y, false)
    return d.above[k] + _piece(d, y, d.knots[k])
end

# Whether y lies beyond the outermost knot on one side (`lower` or upper), towards an infinite end.
_far(d::ScoreTilt, y::Float64, lower::Bool) =
    lower ? y < d.knots[1] && minimum(d) == -Inf : y > d.knots[end] && maximum(d) == Inf

# The probability beyond y on one side, integrated from the end of the support: in the outcome,
# or in the logarithm of the distance to the end where the baseline density is infinite there.
_from_end(d::ScoreTilt, y::Float64, lower::Bool) =
    _at_pole(d, y, lower) ? exp(_log_pole(d, y, lower)) :
    lower ? _piece(d, Float64(minimum(d)), y) : _piece(d, y, Float64(maximum(d)))

# Whether y lies beyond the outermost knot on one side (`lower` or upper), towards a finite end of
# the support at which the baseline density is infinite (Beta(1/2, 1/2), a gamma of shape below 1).
_at_pole(d::ScoreTilt, y::Float64, lower::Bool) = (lower ? y < d.knots[1] : y > d.knots[end]) && _pole(d, lower)

# Logarithm of the probability between y and an end of the support at which the baseline density
# is infinite, y beyond the outermost knot (`_at_pole`). In the outcome, QuadGK's nodes met the end
# itself: within 1e-13 of an end at 1, or among the subnormal numbers next to 0, where the density
# is infinite, and cdf, ccdf and the far quantiles of a tilt on Beta(1/2, 1/2) or on a gamma of
# shape 0.3 stopped with a DomainError (from 1e-9 for cquantile on Beta(1/2, 1/2), and so did a
# quadrature design with such a tilt); next to 0, F was off by 8e-8 at 1e-300 and by 6% at 1e-320.
#
# The integral is taken over u, with the outcome at the distance t exp(−u) from the end, t that of
# y, relative to the integrand at y: a density that grows like a power of the distance falls
# exponentially in u. It stops where outcomes are no longer told apart to six digits
# (`_closest`: 1e-300 from 0, 2e-10 from 1), and what lies beyond is added from the rate of decay
# there. When y itself is that close, the probability is that of the power of the distance that
# the density follows between y and the point at half its distance from the end (twice, where
# half rounds to y or to the end): t p(y) / a, with a the exponent of the distance in the
# probability. Within 1e-300 of an end at 0 that power is the one at 1e-300. The integral in the
# outcome remains where the density at y is not a number or the rate of decay is not positive,
# which a density that follows a power of the distance near its end does not give.
function _log_pole(d::ScoreTilt, y::Float64, lower::Bool)
    finish = lower ? Float64(minimum(d)) : Float64(maximum(d))
    inward = lower ? 1.0 : -1.0
    t = abs(y - finish)
    height(s) = (x = finish + inward * s; logpdf(d, x) + log(abs(x - finish)))
    in_outcome() = log(lower ? _piece(d, finish, y) : _piece(d, y, finish))
    reach = log(t / _closest(finish))
    if reach > 1
        c = height(t)
        isfinite(c) || return in_outcome()
        at(u) = logpdf(d, finish + inward * t * exp(-u)) + log(t) - u
        relative(u) = (l = at(u); (isnan(l) || l == -Inf) ? 0.0 : exp(l - c))
        stops = [filter(<(reach), [0.0, 1.0, 10.0, 100.0]); reach]
        value, _ = quadgk(relative, stops...; rtol = 1.0e-10, maxevals = 10^5)
        back = min(10.0, reach / 2)
        last = at(reach)
        rate = (at(reach - back) - last) / back
        (isfinite(rate) && rate > 0) || return in_outcome()
        return c + log(value + exp(last - c) / rate)
    end
    # The density at a subnormal number may not be one (that of Gamma(0.3, 2) at 5e-324 is infinite).
    room = abs((lower ? d.knots[1] : d.knots[end]) - finish)
    r = t < 1.0e-300 && 2.0e-300 <= room ? 1.0e-300 : t
    x = finish + inward * r / 2
    (x == finish || x == finish + inward * r) && (x = finish + inward * 2 * r)
    s = abs(x - finish)
    c = height(r)
    a = (c - height(s)) / log(r / s)
    (isfinite(c) && isfinite(a) && a > 0) || return in_outcome()
    return c - log(a) + a * log(t / r)
end

# Whether the end of the support on one side (`lower` or upper) is finite, with the baseline
# density infinite there.
function _pole(d::ScoreTilt, lower::Bool)
    finish = lower ? Float64(minimum(d)) : Float64(maximum(d))
    return isfinite(finish) && !(logpdf(d.baseline, finish) < Inf)
end

# Logarithms of `_lower` and `_upper`, finite where they underflow.
function _log_lower(d::ScoreTilt, y::Float64)
    _far(d, y, true) && return _log_tail(d, y, true)
    _at_pole(d, y, true) && return _log_pole(d, y, true)
    p = _lower(d, y)
    return p > _TINY_TAIL ? log(p) : _log_tail(d, y, true, p)
end

function _log_upper(d::ScoreTilt, y::Float64)
    _far(d, y, false) && return _log_tail(d, y, false)
    _at_pole(d, y, false) && return _log_pole(d, y, false)
    p = _upper(d, y)
    return p > _TINY_TAIL ? log(p) : _log_tail(d, y, false, p)
end

# The knot that splits the tilt most evenly decides which end a probability is counted from.
_low_side(d::ScoreTilt, y::Float64) =
    y <= d.knots[min(searchsortedfirst(d.below, 0.5), length(d.knots))]

function cdf(d::ScoreTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    y <= minimum(d) && return 0.0
    y >= maximum(d) && return 1.0
    x = Float64(y)
    return _low_side(d, x) ? _lower(d, x) : 1 - _upper(d, x)
end

function ccdf(d::ScoreTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    y <= minimum(d) && return 1.0
    y >= maximum(d) && return 0.0
    x = Float64(y)
    return _low_side(d, x) ? 1 - _lower(d, x) : _upper(d, x)
end

function logcdf(d::ScoreTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    y <= minimum(d) && return -Inf
    y >= maximum(d) && return 0.0
    x = Float64(y)
    return _low_side(d, x) ? _log_lower(d, x) : log1p(-_upper(d, x))
end

function logccdf(d::ScoreTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    y <= minimum(d) && return 0.0
    y >= maximum(d) && return -Inf
    x = Float64(y)
    return _low_side(d, x) ? log1p(-_lower(d, x)) : _log_upper(d, x)
end

# Below this a probability counted from a knot, or from a finite end of the support, is
# integrated again relative to the density at its end: the integrand is near the smallest normal
# numbers, and further out the probability underflows.
const _TINY_TAIL = 1.0e-250

# Logarithm of the probability below `y` (`lower`) or above it, as log p(y) + log ∫ p / p(y):
# finite where the probability underflows (methodology §12.4). `p` is the probability computed
# directly, NaN if it has not been. Where the density falls towards an infinite end at `y` the
# integral is taken whatever the size of the probability. Elsewhere `p` is the answer unless it
# is tiny (`_TINY_TAIL`). It is also the answer when the density at `y` is zero or the integral
# fails.
#
# The integral runs over the distance from `y` in units of h, the length over which the density
# falls by a factor e just beyond `y`. On an infinite interval QuadGK's nodes are spaced on a
# scale of one unit of the outcome. A tail that falls away faster than that (a narrow baseline,
# or a normal tail 2e5 scales out) lies between all the nodes, and the integral came out 0.
#
# A heavy tail, whose density eight lengths h out is still above e^-6 of that at `y` (a power
# tail |y|^-α with α < 11; an exponential one has fallen by e^-8), is integrated over v, with
# the distance h (exp(v) − 1): the tail then falls exponentially in v. Integrated in the outcome
# itself, the tail of a Student-t with three degrees of freedom came out short by e^-7.5 1e20
# scales out and by e^-100 1e60 out, and with it the quantiles below 1e-60 (1.2e54 for 3.3e66
# at 1e-200). In the distance in units of h, a density falling like |y|^-1.65 took 1300
# evaluations, against 165. What lies beyond the outcomes at which the baseline's density is a
# number (1.3e154 for a Student-t, which squares the outcome) is left out: for a Cauchy
# baseline, a relative error of 7e-5 at 1e150.
#
# The knots beyond `y` stay breakpoints. The tolerance allows for the rounding of l − c, which is
# of the order of eps·|c|. With a fixed 1e-10, a value of c in the tens of billions used up
# QuadGK's ten million evaluations on every call.
function _log_tail(d::ScoreTilt, y::Float64, lower::Bool, p::Float64 = NaN)
    outward = lower ? -1.0 : 1.0
    finish = lower ? Float64(minimum(d)) : Float64(maximum(d))
    c = logpdf(d, y)
    δ = 1.0e-6 * max(1.0, abs(y))
    slope = (logpdf(d, y + outward * δ) - c) / δ
    falling = isfinite(c) && isfinite(slope) && slope < 0
    open = falling && isinf(finish)
    if !open
        isnan(p) && (p = _from_end(d, y, lower))
        (p > _TINY_TAIL || !isfinite(c)) && return log(p)
    end
    h = falling ? -1 / slope : max(1.0, abs(y))
    probe = y + outward * 8 * h
    stretched = open && isfinite(probe) && logpdf(d, probe) > c - 6
    stop = stretched ? Inf : abs(finish - y) / h
    rtol = max(1.0e-10, 64 * eps() * abs(c))
    function relative(t)
        x = y + outward * h * (stretched ? expm1(t) : t)
        l = isfinite(x) ? logpdf(d, x) : -Inf
        return (isnan(l) || l == -Inf) ? 0.0 : exp(l - c + (stretched ? t : 0.0))
    end
    value, _ = if (lower ? y <= d.knots[1] : y >= d.knots[end])
        quadgk(relative, 0.0, stop; rtol, maxevals = 10^5)
    else
        beyond = sort!([abs(k - y) / h for k in d.knots if outward * (k - y) > 0])
        quadgk(relative, 0.0, (stretched ? log1p.(beyond) : beyond)..., stop; rtol, maxevals = 10^5)
    end
    isfinite(value) && value > 0 && return c + log(h * value)
    return log(isnan(p) ? _from_end(d, y, lower) : p)
end

# The point at which the mass of the tilt between `anchor` and it equals `need`, looked for from
# `anchor` towards `limit`, which may be infinite. Newton steps inside a bracket, halving otherwise.
# Each mass is integrated from the near end of the bracket, short of `need`: an overshoot
# subtracted back would leave the mass with the absolute accuracy of the overshoot, not its own.
function _mass_point(d::ScoreTilt, anchor::Float64, limit::Float64, need::Float64)
    need > 0 || return anchor
    direction = limit > anchor ? 1.0 : -1.0
    near, far = anchor, limit            # the mass up to `near` is short of `need`, up to `far` not
    at_near = 0.0                        # the mass between the anchor and `near`
    y, found = anchor, 0.0               # `found` is the mass between the anchor and y
    width = d.knots[end] > d.knots[1] ? d.knots[end] - d.knots[1] : 1.0
    for iteration in 1:400
        # With no far end yet, no further than twice as far from the anchor as already searched.
        reach = isfinite(far) ? far : near + direction * max(width, 2 * abs(near - anchor))
        candidate = y + direction * (need - found) / pdf(d, y)
        inside = isfinite(candidate) && direction * (candidate - near) > 0 && direction * (reach - candidate) > 0
        if !inside || iteration % 4 == 0
            candidate = isfinite(far) ? (near + far) / 2 : reach
        end
        found = at_near + (direction > 0 ? _piece(d, near, candidate) : _piece(d, candidate, near))
        y = candidate
        if found > need
            far = y
        else
            near, at_near = y, found
        end
        abs(found - need) <= 1.0e-10 * need && return y
        isfinite(far) && abs(far - near) <= 4 * eps(max(abs(near), abs(far))) && return y
    end
    return y
end

# The length over which the density falls by a factor e just beyond y, outwards: at most the
# span of the knots, which it is also where the density does not fall.
function _fall_length(d::ScoreTilt, y::Float64, outward::Float64)
    width = d.knots[end] > d.knots[1] ? d.knots[end] - d.knots[1] : 1.0
    δ = 1.0e-6 * max(1.0, abs(y))
    slope = (logpdf(d, y + outward * δ) - logpdf(d, y)) / δ
    return isfinite(slope) && slope < 0 ? min(-1 / slope, width) : width
end

# The point beyond the outermost knot on one side (`lower` or upper) with probability `u` beyond
# it, for `u` well below the probability beyond that knot. Searched on the logarithm of that
# probability, computed as the distribution function computes it there: an error relative to
# `u`. Counted from the knot instead, the error allowed was relative to the probability beyond
# the knot, and the far quantiles came out arbitrary: −21.35 for the 1e-20 quantile of a normal
# whose answer is −9.69.
#
# The point is y = origin ± exp(z), and the search runs on z, the logarithm of a distance: to the
# end of the support when it is finite; when it is not, from a point h inside the knot, h the
# length over which the density falls by a factor e at the knot. Newton steps inside a bracket,
# halving otherwise; with no outer end to the bracket yet, a step goes out in z by twice the
# distance already searched, and by at least 1. A power tail, F ∝ |y|^-ν far out or
# F ∝ (y − end)^a near a finite end, is a straight line in z, which Newton's method solves in one
# step, and the distance to an end goes from 1e-11 to 1e-300 in a few steps. On y itself, with no
# outer end yet, a step at most tripled the distance from the knot: over 130 steps from the knot
# of a Student-t with three degrees of freedom (5e3) to its 1e-200 quantile (3e66). Halving y
# towards an end at 0 stopped at 4e-132 in its 400 steps: the quantiles of an exponential with
# mean 2 came out 3.9e-132 from 1e-150 down.
# Measured from the span of the knots inside the knot rather than from h, z would resolve y too
# coarsely where a breakpoint lies far out: with one at 1e6, the far quantiles of a normal came
# out wrong by 6e-8 in probability.
#
# The distance to a finite end stays above 1e-300, well clear of the subnormal numbers, and above
# twice the spacing of the numbers at that end; the distance from the knot to an infinite end
# below a large finite number. A quantile beyond those is extrapolated along the line in z from
# where the search stopped, and rounds to the end of the support (or to a subnormal number) where
# it lies closer to the end than the numbers there.
function _tail_point(d::ScoreTilt, u::Float64, lower::Bool)
    outward = lower ? -1.0 : 1.0
    knot = lower ? d.knots[1] : d.knots[end]
    finish = lower ? Float64(minimum(d)) : Float64(maximum(d))
    # σ = 1 when z grows outwards, towards an infinite end; −1 when it falls, towards a finite one.
    σ, origin, start, last = if isfinite(finish)
        -1.0, finish, log(abs(knot - finish)), log(max(1.0e-300, 2 * eps(abs(finish))))
    else
        h = _fall_length(d, knot, outward)
        1.0, knot - outward * h, log(h), log(floatmax(Float64)) - 1
    end
    σ * (last - start) > 0 || return knot
    point(z) = origin + σ * outward * exp(z)
    target = log(u)
    inner, outer = start, σ * Inf      # more than u beyond point(inner), not beyond point(outer)
    z, y = start, knot
    l = log(lower ? d.below[1] : d.above[end])       # log of the probability beyond y
    step, previous = Inf, Inf                         # the last two steps in z
    for iteration in 1:400
        reach = isfinite(outer) ? outer : σ * min(σ * last, σ * inner + max(1.0, 2 * abs(inner - start)))
        # The logarithm of the tail probability changes with z at the rate −σ p(y) exp(z) / tail(y).
        newton = z + σ * (l - target) * exp(l - logpdf(d, y) - z)
        inside = isfinite(newton) && σ * (newton - inner) > 0 && σ * (reach - newton) > 0
        # From this close, one more step is as accurate as the tail probability itself, and stopping
        # at 1e-10 alone met the noise of its quadrature.
        inside && abs(l - target) <= 1.0e-7 && return point(newton)
        # Halving when the step leaves the bracket or, once there is one, when it is not half the
        # step before the last.
        candidate = inside && (isinf(outer) || 2 * abs(newton - z) <= abs(previous)) ? newton :
                    isfinite(outer) ? (inner + outer) / 2 : reach
        previous, step = step, candidate - z
        next = point(candidate)
        # Where y no longer moves, the search has converged, or it is at the end of the range with
        # more than u beyond it. The answer is then further out on the line in z, and rounds to the
        # end of the support (or to a subnormal number) there.
        next == y && return z == last && isfinite(newton) ? point(newton) : y
        z, y = candidate, next
        l = lower ? _log_lower(d, y) : _log_upper(d, y)
        l > target ? (inner = z) : (outer = z)
        abs(l - target) <= 1.0e-10 && return y
        isfinite(outer) || continue
        a, b = point(inner), point(outer)
        abs(b - a) <= 4 * eps(max(abs(a), abs(b))) && return y
    end
    return y
end

function quantile(d::ScoreTilt, u::Real)
    0 <= u <= 1 || throw(DomainError(u, "a probability must be between 0 and 1"))
    u == 0 && return Float64(minimum(d))
    u == 1 && return Float64(maximum(d))
    u > 0.5 && return cquantile(d, 1 - u)
    n = length(d.knots)
    k = searchsortedfirst(d.below, u)      # first knot with at least u below it
    k == 1 && 2u < d.below[1] && return _tail_point(d, Float64(u), true)
    k == 1 && return _mass_point(d, d.knots[1], Float64(minimum(d)), d.below[1] - u)
    k > n && return _mass_point(d, d.knots[n], Float64(maximum(d)), u - d.below[n])
    return _mass_point(d, d.knots[k - 1], d.knots[k], u - d.below[k - 1])
end

function cquantile(d::ScoreTilt, v::Real)
    0 <= v <= 1 || throw(DomainError(v, "a probability must be between 0 and 1"))
    v == 0 && return Float64(maximum(d))
    v == 1 && return Float64(minimum(d))
    v > 0.5 && return quantile(d, 1 - v)
    n = length(d.knots)
    k = searchsortedfirst(d.above, v; rev = true)      # first knot with at most v above it
    k == 1 && return _mass_point(d, d.knots[1], Float64(minimum(d)), v - d.above[1])
    k > n && 2v < d.above[n] && return _tail_point(d, Float64(v), false)
    k > n && return _mass_point(d, d.knots[n], Float64(maximum(d)), d.above[n] - v)
    return _mass_point(d, d.knots[k], d.knots[k - 1], v - d.above[k])
end

Base.rand(rng::AbstractRNG, d::ScoreTilt) = quantile(d, rand(rng))

function Base.show(io::IO, d::ScoreTilt)
    q = length(d.scores)
    return print(io, "ScoreTilt(", d.baseline, "; ", q, q == 1 ? " score, target = " : " scores, targets = ",
                 q == 1 ? d.targets[1] : d.targets, ")")
end
