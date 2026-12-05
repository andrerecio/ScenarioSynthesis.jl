# Entropic tilting of a baseline on general scores: docs/method/methodology.md §6.2–6.3.

const _TILT_RTOL = 1.0e-11        # relative tolerance of the tilting integrals
const _TILT_TOL = 1.0e-10         # residual of each target, in standard deviations of its score
const _TILT_MAXITER = 100
const _TILT_MAXEVALS = 200_000
const _TILT_FARTHEST = 500.0      # largest Kullback–Leibler divergence from the baseline accepted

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
# minimiser. `nothing` when the integrals are not finite or do not reach their tolerance.
function _tilt_integrals(baseline, scores::Vector{Any}, m::Vector{Float64}, τ::Vector{Float64},
                         cuts::Vector{Float64})
    q = length(m)
    function integrand(y)
        out = zeros(1 + q + (q * (q + 1)) ÷ 2)
        lp = logpdf(baseline, y)
        lp == -Inf && return out
        g = Float64[_score(scores[k], y) - m[k] for k in 1:q]
        w = exp(dot(τ, g) + lp)
        w == 0 && return out
        out[1] = w
        at = q + 1
        for k in 1:q
            out[1 + k] = w * g[k]
            for l in k:q
                out[at += 1] = w * g[k] * g[l]
            end
        end
        return out
    end
    value, err = try
        quadgk(integrand, cuts...; rtol = _TILT_RTOL, maxevals = _TILT_MAXEVALS)
    catch e
        e isa DomainError || rethrow()
        return nothing
    end
    (all(isfinite, value) && value[1] > 0 && err <= 1.0e-7 * maximum(abs, value)) || return nothing
    Z = value[1]
    gradient = value[2:(q + 1)] ./ Z
    hessian = zeros(q, q)
    at = q + 1
    for k in 1:q, l in k:q
        hessian[k, l] = hessian[l, k] = value[at += 1] / Z - gradient[k] * gradient[l]
    end
    return (K = log(Z), gradient = gradient, hessian = hessian)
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
# matter, and an interval that starts at a knot is seen there. Two jumps in one step, such as the
# ends of an interval narrower than it, are not found; the tabulation of the tilt checks for what
# they leave behind (`_tabulate`), and `breakpoints` are the way to point them out. With eighths
# alone, an interval 0.13 baseline scales wide could go unseen, and the distribution function
# came out wrong by 0.12.
const _JUMP_STEPS = 64

function _jumps(scores::Vector{Any}, knots::Vector{Float64})
    found = Float64[]
    points = zeros(_JUMP_STEPS + 1)
    values = zeros(_JUMP_STEPS + 1)
    for s in scores, i in 1:(length(knots) - 1)
        nextfloat(knots[i]) < prevfloat(knots[i + 1]) || continue
        points .= range(knots[i], knots[i + 1]; length = _JUMP_STEPS + 1)
        points[1], points[end] = nextfloat(knots[i]), prevfloat(knots[i + 1])
        for j in eachindex(values)
            values[j] = _score(s, points[j])
        end
        eighth = _JUMP_STEPS ÷ 8
        for j in 1:eighth:(_JUMP_STEPS - eighth + 1)
            _bisect_jump!(found, s, points[j], points[j + eighth], values[j], values[j + eighth])
        end
        change(j) = 1 <= j <= _JUMP_STEPS ? abs(values[j + 1] - values[j]) : 0.0
        for j in 1:_JUMP_STEPS
            change(j) > 4 * min(change(j - 1), change(j + 1)) &&
                _bisect_jump!(found, s, points[j], points[j + 1], values[j], values[j + 1])
        end
    end
    return found
end

function _bisect_jump!(found::Vector{Float64}, s, lo::Float64, hi::Float64, flo::Float64, fhi::Float64)
    change = abs(fhi - flo)
    (isfinite(change) && change > 0) || return found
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
    abs(fhi - flo) > 1.0e-6 * change && push!(found, lo)
    return found
end

_no_tilt(reason::String) = throw(ArgumentError("no entropic tilt of the baseline has these targets: " * reason))

# Tilting vector by Newton's method with step halving on the convex function K, started at zero.
function _solve_tilt(baseline, scores::Vector{Any}, m::Vector{Float64}, cuts::Vector{Float64})
    τ = zeros(length(m))
    state = _tilt_integrals(baseline, scores, m, τ, cuts)
    state === nothing &&
        _no_tilt("a score has no finite variance under the baseline. Tilting on an unbounded score, such as a mean, needs a baseline with light tails; bounded scores, such as percentiles, always work")
    spread = sqrt.(max.(diag(state.hessian), 0.0))      # of each score under the baseline
    any(<=(1.0e-150), spread) && throw(ArgumentError("a score is constant under the baseline"))
    for iteration in 1:_TILT_MAXITER
        K, g, H = state.K, state.gradient, state.hessian
        K < -_TILT_FARTHEST && _no_tilt("they are out of reach of the baseline")
        deviation = sqrt.(max.(diag(H), 0.0))
        # A score that no longer varies under the tilt: the target is the largest or smallest value
        # the score takes, which only a distribution with no density would meet.
        any(deviation .<= 1.0e-6 .* spread) &&
            _no_tilt("they are at the edge of what the scores can take, or beyond it")
        maximum(abs.(g) ./ deviation) <= _TILT_TOL && return τ, K

        # In units of each score's standard deviation, so that the test for dependence is one of
        # correlation.
        factor = cholesky(Symmetric(H ./ (deviation * deviation')); check = false)
        if !issuccess(factor) || minimum(diag(factor.U)) < 1.0e-6
            iteration == 1 &&
                throw(ArgumentError("the scores are linearly dependent under the baseline: drop one of them"))
            _no_tilt("they are at the edge of what the scores can take, or beyond it")
        end
        step = -((factor \ (g ./ deviation)) ./ deviation)
        slope = dot(g, step)

        # A candidate is taken when the integral exists there and K falls as predicted, up to the
        # accuracy to which K is known.
        t = 1.0
        next = nothing
        outside = false
        while t > 1.0e-12
            candidate = τ .+ t .* step
            if _integrable(baseline, scores, candidate, cuts)
                trial = _tilt_integrals(baseline, scores, m, candidate, cuts)
                if trial !== nothing && trial.K <= K + 1.0e-4 * t * slope + 1.0e-10
                    τ, next = candidate, trial
                    break
                end
                trial === nothing && (outside = true)
            else
                outside = true
            end
            t /= 2
        end
        if next === nothing
            outside &&
                _no_tilt("the integral of exp(τ's) against the baseline is infinite for every tilting vector on the way to them. The tails of the baseline are too heavy for an unbounded score (a mean, for a Student-t-type baseline); bounded scores, such as percentiles, always work")
            _no_tilt("the search for the tilting vector stalled")
        end
        state = next
    end
    return _no_tilt("the search for the tilting vector did not converge in $_TILT_MAXITER iterations; the targets are probably out of reach")
end

# Mass of the tilt on (a, b): the baseline density times exp(τ's − log normaliser); with its
# error estimate in `_tilt_piece`.
function _tilt_piece(baseline, scores::Vector{Any}, τ::Vector{Float64}, lognorm::Float64, a::Float64, b::Float64)
    a < b || return 0.0, 0.0
    return quadgk(a, b; rtol = 1.0e-10) do y
        lp = logpdf(baseline, y)
        lp == -Inf ? 0.0 : exp(_score_exponent(scores, τ, y) - lognorm + lp)
    end
end

_tilt_mass(baseline, scores::Vector{Any}, τ::Vector{Float64}, lognorm::Float64, a::Float64, b::Float64) =
    first(_tilt_piece(baseline, scores, τ, lognorm, a, b))

# Effective sample size of the tilt relative to its baseline: 1 / ∫ p_j² / p_0, zero when the
# integral is infinite. That is decided by the tail test on 2τ, as for the tilt itself, and by
# the decay of the integrand where its stretched tail ends; never by a quadrature that misses its
# tolerance, whose result is returned with a warning.
function _tilt_ess(baseline, scores::Vector{Any}, τ::Vector{Float64}, lognorm::Float64, cuts::Vector{Float64})
    _integrable(baseline, scores, 2 .* τ, cuts) || return 0.0
    function logintegrand(y)
        lp = logpdf(baseline, y)
        return lp == -Inf ? lp : 2 * (_score_exponent(scores, τ, y) - lognorm) + lp
    end
    logvalue, relerr = _log_stretched_integral(logintegrand, cuts)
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
# The integrand is taken relative to the largest value it has been seen to take, at first at the
# cuts: for a tilt far from its baseline ∫ p_j² / p_0 is too large for a number, and it peaks
# beyond the cuts (at twice the distance, for a normal tilted on its mean) or, for a narrow tilt,
# between two of them. A pass that saw a value too large relative to that is done again.
const _HEADROOM = 600.0

function _log_stretched_integral(logf, cuts::Vector{Float64})
    inner = filter(isfinite, cuts)
    width = inner[end] > inner[1] ? inner[end] - inner[1] : 1.0
    sides = Tuple{Float64,Float64,Float64}[]          # edge, direction, last u of each stretched tail
    for (edge, direction, open) in ((inner[1], -1.0, cuts[1] == -Inf), (inner[end], 1.0, cuts[end] == Inf))
        reach = log(_LARGEST_OUTCOME / (width + abs(edge)))
        open && reach > 0 && push!(sides, (edge, direction, reach))
    end
    # The cuts but not the ends of a bounded support, where a density may be infinite.
    shift = mapreduce(y -> (l = logf(y); isfinite(l) ? l : -Inf), max, cuts[2:(end - 1)]; init = -Inf)
    isfinite(shift) || (shift = 0.0)
    for attempt in 1:4
        logvalue, relerr, peak = _stretched_pass(logf, inner, width, sides, shift)
        peak <= shift + _HEADROOM && return logvalue, relerr
        shift = peak
    end
    return error("an integral of a tilt could not be scaled to the range of floating-point numbers")
end

_stretched_log(logf, u::Float64, edge::Float64, direction::Float64, width::Float64) =
    logf(edge + direction * width * expm1(u)) + log(width) + u

# One pass of `_log_stretched_integral` relative to exp(shift); also returns the largest
# logarithm of the integrand met.
function _stretched_pass(logf, inner::Vector{Float64}, width::Float64,
                         sides::Vector{Tuple{Float64,Float64,Float64}}, shift::Float64)
    peak = Ref(-Inf)
    function relative(l)
        (isnan(l) || l == -Inf) && return 0.0
        l > peak[] && (peak[] = l)
        return exp(min(l - shift, _HEADROOM))
    end
    value, err = length(inner) >= 2 ?
                 quadgk(y -> relative(logf(y)), inner...; rtol = 1.0e-10, maxevals = _TILT_MAXEVALS) :
                 (0.0, 0.0)
    for (edge, direction, reach) in sides
        at(u) = relative(_stretched_log(logf, u, edge, direction, width))
        stops = [filter(<(reach), [0.0, 1.0, 10.0, 100.0]); reach]
        tail, tail_err = quadgk(at, stops...; rtol = 1.0e-10, maxevals = _TILT_MAXEVALS)
        back = min(10.0, reach / 2)
        last, before = at(reach), at(reach - back)
        if last > 0 && before > 0
            rate = log(before / last) / back
            rate > 0 || return Inf, 0.0, -Inf
            tail += last / rate
        end
        value += tail
        err += tail_err
    end
    return shift + log(value), err / value, peak[]
end

function _score_tilt(baseline::ContinuousUnivariateDistribution, @nospecialize(functions),
                     targets::Vector{Float64}, breakpoints)
    scores = collect(Any, functions)
    q = length(scores)
    q >= 1 || throw(ArgumentError("at least one score is needed"))
    length(targets) == q || throw(DimensionMismatch("$q scores but $(length(targets)) targets"))
    all(isfinite, targets) || throw(ArgumentError("targets must be finite; got $targets"))
    all(s -> !isempty(methods(s)), scores) ||
        throw(ArgumentError("scores must be functions of the outcome"))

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
    append!(knots, _jumps(scores, knots))
    unique!(sort!(knots))
    cuts = [lo; knots; hi]

    τ, K = _solve_tilt(baseline, scores, targets, cuts)
    lognorm = K + dot(τ, targets)
    # The knots so far are quantiles of the baseline. A tilt far from it, or much narrower, has
    # its mass and its tails elsewhere, and a probability counted from a knot far from it loses
    # its relative accuracy: the lower tail of a normal tilted twenty standard deviations came
    # out as 1 − ccdf, wrong by 1e-15 and not monotone. Quantiles of the tilt itself, from a
    # first tabulation, are added where the knots do not resolve it yet.
    d = _tabulate(baseline, scores, targets, τ, lognorm, knots)
    extra = _unresolved_quantiles(d)
    if !isempty(extra)
        append!(knots, extra)
        filter!(x -> lo < x < hi, knots)
        unique!(sort!(knots))
        d = _tabulate(baseline, scores, targets, τ, lognorm, knots)
    end
    ess = _tilt_ess(baseline, scores, τ, d.lognorm, [lo; knots; hi])
    return ScoreTilt(baseline, scores, targets, τ, d.lognorm, ess, knots, d.below, d.above)
end

# The tilt with the mass of each piece between `knots` tabulated from both ends; its effective
# sample size is left out.
#
# Each finite piece is integrated in one and in eighths, and the two must agree. A score that
# jumps twice within one step of `_jumps` leaves a stretch that quadrature sees or misses
# depending on where its nodes fall; the distribution function, which cuts the piece anywhere,
# may then miss it, without a sign. The disagreement is that sign.
function _tabulate(baseline, scores::Vector{Any}, targets::Vector{Float64}, τ::Vector{Float64},
                   lognorm::Float64, knots::Vector{Float64})
    cuts = [Float64(minimum(baseline)); knots; Float64(maximum(baseline))]
    mass = zeros(length(cuts) - 1)
    for i in eachindex(mass)
        a, b = cuts[i], cuts[i + 1]
        mass[i], err = _tilt_piece(baseline, scores, τ, lognorm, a, b)
        (isfinite(a) && isfinite(b)) || continue
        steps = range(a, b; length = 9)
        parts, parts_err = 0.0, 0.0
        for j in 1:8
            value, e = _tilt_piece(baseline, scores, τ, lognorm, steps[j], steps[j + 1])
            parts += value
            parts_err += e
        end
        abs(mass[i] - parts) <= 1.0e-8 * max(mass[i], parts) + 10 * (err + parts_err) ||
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

# Quantiles of a tilt at the levels of the knots of its baseline (`_mesh_levels`) that its knots
# do not resolve: a level is resolved in a tail when a knot has a probability within a factor of
# ten of it beyond it, and the median when the knot that splits the tilt (`_low_side`) leaves at
# least a twentieth of it on its far side. A tilt close to its baseline needs none.
function _unresolved_quantiles(d::ScoreTilt)
    extra = Float64[]
    split = searchsortedfirst(d.below, 0.5)
    (split <= length(d.knots) && d.above[split] >= 0.05) || push!(extra, quantile(d, 0.5))
    for u in _mesh_levels(1.0e-10)
        u < 0.5 || continue
        any(p -> u / 10 <= p <= 10u, d.below) || push!(extra, quantile(d, u))
        any(p -> u / 10 <= p <= 10u, d.above) || push!(extra, cquantile(d, u))
    end
    return extra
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
# from the nearest knot, so that both tails keep their relative accuracy.
function _lower(d::ScoreTilt, y::Float64)
    k = searchsortedlast(d.knots, y)
    k == 0 && return _piece(d, Float64(minimum(d)), y)
    return d.below[k] + _piece(d, d.knots[k], y)
end

function _upper(d::ScoreTilt, y::Float64)
    k = searchsortedfirst(d.knots, y)
    k > length(d.knots) && return _piece(d, y, Float64(maximum(d)))
    return d.above[k] + _piece(d, y, d.knots[k])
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
    _low_side(d, x) || return log1p(-_upper(d, x))
    p = _lower(d, x)
    return p > _TINY_TAIL ? log(p) : _log_tail(d, x, true, p)
end

function logccdf(d::ScoreTilt, y::Real)
    isnan(y) && return oftype(float(y), NaN)
    y <= minimum(d) && return 0.0
    y >= maximum(d) && return -Inf
    x = Float64(y)
    _low_side(d, x) && return log1p(-_lower(d, x))
    p = _upper(d, x)
    return p > _TINY_TAIL ? log(p) : _log_tail(d, x, false, p)
end

# Below this a tail probability is integrated again relative to the density at its end: the
# integrand is near the smallest normal numbers, and further out the probability underflows.
const _TINY_TAIL = 1.0e-250

# Logarithm of the probability below `y` (`lower`) or above it, as log p(y) + log ∫ p / p(y):
# finite where the probability underflows (methodology §12.4). `p` is the probability computed
# directly, the answer when the density at `y` is zero or the integral fails.
#
# The integral runs over the distance from `y` in units of h, the length over which the density
# falls by a factor e just beyond `y`. On an infinite interval QuadGK's nodes are spaced on a
# scale of one unit of the outcome. A tail that falls away faster than that (a narrow baseline,
# or a normal tail 2e5 scales out) lies between all the nodes, and the integral came out 0. The
# knots beyond `y` stay breakpoints. The tolerance allows for the rounding of l − c, which is
# of the order of eps·|c|. With a fixed 1e-10, a value of c in the tens of billions used up
# QuadGK's ten million evaluations on every call.
function _log_tail(d::ScoreTilt, y::Float64, lower::Bool, p::Float64)
    c = logpdf(d, y)
    isfinite(c) || return log(p)
    outward = lower ? -1.0 : 1.0
    finish = lower ? Float64(minimum(d)) : Float64(maximum(d))
    δ = 1.0e-6 * max(1.0, abs(y))
    slope = (logpdf(d, y + outward * δ) - c) / δ
    h = isfinite(slope) && slope < 0 ? -1 / slope : max(1.0, abs(y))
    cuts = sort!([abs(k - y) / h for k in d.knots if outward * (k - y) > 0])
    push!(cuts, abs(finish - y) / h)
    rtol = max(1.0e-10, 64 * eps() * abs(c))
    value, _ = quadgk(0.0, cuts...; rtol, maxevals = 10^5) do u
        l = logpdf(d, y + outward * h * u)
        l == -Inf ? 0.0 : exp(l - c)
    end
    return isfinite(value) && value > 0 ? c + log(h * value) : log(p)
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

# The point beyond the outermost knot on one side (`lower` or upper) with probability `u` beyond
# it, for `u` well below the probability beyond that knot. Counted from the end of the support,
# as the distribution function is there, and searched on the logarithm of that probability: an
# error relative to `u`, however small `u` is. Counted from the knot instead, the error allowed
# was relative to the probability beyond the knot, and the far quantiles came out arbitrary:
# −21.35 for the 1e-20 quantile of a normal whose answer is −9.69.
function _tail_point(d::ScoreTilt, u::Float64, lower::Bool)
    outward = lower ? -1.0 : 1.0
    knot = lower ? d.knots[1] : d.knots[end]
    target = log(u)
    inner, outer = knot, lower ? Float64(minimum(d)) : Float64(maximum(d))   # more than u beyond `inner`, not beyond `outer`
    y = knot
    l = log(lower ? d.below[1] : d.above[end])       # log of the probability beyond y
    width = d.knots[end] > d.knots[1] ? d.knots[end] - d.knots[1] : 1.0
    for iteration in 1:400
        reach = isfinite(outer) ? outer : inner + outward * max(width, 2 * abs(inner - knot))
        # The logarithm of the tail probability falls outwards at the rate p(y) / tail(y).
        candidate = y + outward * (l - target) / exp(logpdf(d, y) - l)
        inside = isfinite(candidate) && outward * (candidate - inner) > 0 && outward * (reach - candidate) > 0
        if !inside || iteration % 4 == 0
            candidate = isfinite(outer) ? (inner + outer) / 2 : reach
        end
        candidate == y && return y
        y = candidate
        l = lower ? logcdf(d, y) : logccdf(d, y)
        l > target ? (inner = y) : (outer = y)
        abs(l - target) <= 1.0e-10 && return y
        isfinite(outer) && abs(outer - inner) <= 4 * eps(max(abs(inner), abs(outer))) && return y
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
