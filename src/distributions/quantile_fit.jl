# Skew-t from a few percentiles: docs/method/methodology.md §5.2.

const _FIT_NAMES = (:location, :scale, :shape, :dof)
const _FIT_LOWER = (location = -Inf, scale = 0.0, shape = -30.0, dof = 1.0)
const _FIT_UPPER = (location = Inf, scale = Inf, shape = 30.0, dof = 50.0)

"""
    SkewTFit

Result of [`fit_skewt`](@ref).

# Fields

- `distribution`: the fitted [`SkewT`](@ref).
- `probs`, `targets`: the percentiles that were given.
- `fitted`: the same percentiles of the fitted distribution.
- `residuals`: `targets - fitted`, those of the fitted distribution as returned, computed as
  `(targets - location) - scale * z` with `z` the percentiles of the standardised skew-t: where
  the targets are far from the origin this is more accurate than the difference of the two
  vectors, which carries the rounding of `fitted`.
- `rmse`: root-mean-square residual.
- `fixed`: names of the parameters that were held fixed.
- `at_bound`: names of the free parameters that ended on a bound.
- `profile`: best fit for each of a range of degrees of freedom, as the columns `dof`, `shape`
  and `rmse` (empty when the degrees of freedom were fixed).
- `dof_interval`: lowest and highest degrees of freedom of the profile that fit the percentiles
  within the tolerance or, when the best fit itself misses it, within the tolerance of the best
  fit. A wide interval means the percentiles do not determine the tails: the fitted degrees of
  freedom are then one of many equally good values.
- `converged`: whether the search that gave the result stopped at a minimum. The points of the
  profile are only starts and do not count.
"""
struct SkewTFit
    distribution::SkewT{Float64}
    probs::Vector{Float64}
    targets::Vector{Float64}
    fitted::Vector{Float64}
    residuals::Vector{Float64}
    rmse::Float64
    fixed::Vector{Symbol}
    at_bound::Vector{Symbol}
    profile::@NamedTuple{dof::Vector{Float64}, shape::Vector{Float64}, rmse::Vector{Float64}}
    dof_interval::Tuple{Float64,Float64}
    converged::Bool
end

function Base.show(io::IO, fit::SkewTFit)
    return print(io, "SkewTFit(", fit.distribution, ", rmse = ", round(fit.rmse; sigdigits = 3), ")")
end

function Base.show(io::IO, ::MIME"text/plain", fit::SkewTFit)
    println(io, "SkewTFit: ", fit.distribution)
    println(io, "  percentiles: ", join((_percent_label(p) for p in fit.probs), ", "))
    println(io, "  targets:     ", fit.targets)
    println(io, "  fitted:      ", round.(fit.fitted; digits = 4))
    print(io, "  root-mean-square residual: ", round(fit.rmse; sigdigits = 3))
    isempty(fit.fixed) || print(io, "\n  held fixed: ", join(fit.fixed, ", "))
    isempty(fit.at_bound) || print(io, "\n  at a bound: ", join(fit.at_bound, ", "))
    lo, hi = fit.dof_interval
    if !isempty(fit.profile.dof) && hi >= 2lo
        print(io, "\n  degrees of freedom weakly identified: any value from ", lo, " to ", hi,
              " fits within the tolerance (of the best fit, when that misses it)")
    end
    fit.converged || print(io, "\n  NOT converged")
    return nothing
end

# Location and scale that minimise Σ (q - ξ - ω z)² within their bounds, for given standardised
# quantiles z: the fitted quantiles are linear in them. `fixed` values take the place of NaN.
function _location_scale(q::Vector{Float64}, z::Vector{Float64}, ξfixed::Float64, ωfixed::Float64,
                         ξbounds::NTuple{2,Float64}, ωbounds::NTuple{2,Float64})
    m = length(q)
    best_scale(ξ) = clamp(sum(z[k] * (q[k] - ξ) for k in 1:m) / sum(abs2, z), ωbounds...)
    best_location(ω) = clamp(sum(q[k] - ω * z[k] for k in 1:m) / m, ξbounds...)
    isnan(ξfixed) || return ξfixed, (isnan(ωfixed) ? best_scale(ξfixed) : ωfixed)
    isnan(ωfixed) || return best_location(ωfixed), ωfixed
    # Both free: the unconstrained solution if it is inside the box, otherwise the best edge.
    zbar, qbar = sum(z) / m, sum(q) / m
    ω = sum((z[k] - zbar) * (q[k] - qbar) for k in 1:m) / sum(k -> (z[k] - zbar)^2, 1:m)
    ξ = qbar - ω * zbar
    (ξbounds[1] <= ξ <= ξbounds[2] && ωbounds[1] <= ω <= ωbounds[2]) && return ξ, ω
    ssr(ξ, ω) = sum(k -> (q[k] - ξ - ω * z[k])^2, 1:m)
    candidates = Tuple{Float64,Float64}[]
    for b in ωbounds
        isfinite(b) && push!(candidates, (best_location(b), b))
    end
    for b in ξbounds
        isfinite(b) && push!(candidates, (b, best_scale(b)))
    end
    return argmin(c -> ssr(c...), candidates)
end

# Levenberg–Marquardt for a small residual vector within box constraints, with the Jacobian by
# central differences. Returns the minimiser and whether it stopped for a good reason.
#
# - A variable on a bound whose gradient points out of the box is held there, and the step is
#   solved for the others alone (an active set). Solved with it and then cut back to the bound,
#   the step of the others can point uphill: with the shape at -30 the step in 1/ν came out
#   −0.0041 where the reduced one is +0.024, and the search stopped short of the optimum.
# - The length of an accepted step is corrected by a parabola along it, through the sum of
#   squares, its slope and its value at the end. Gauss–Newton leaves out the second derivatives
#   of the residuals, which matter when the residuals are large: at ν = 30 in an ill-fitting set
#   of percentiles its step in the shape was twice too long, and the search zigzagged to the
#   minimum, 2 percent closer each time, for a thousand iterations.
function _levenberg_marquardt(residual, x0::Vector{Float64}, lo::Vector{Float64}, hi::Vector{Float64};
                              maxiter::Int = 100)
    n = length(x0)
    x = clamp.(x0, lo, hi)
    r = residual(x)
    f = sum(abs2, r)
    n == 0 && return x, true
    damping = 1.0e-3
    for _ in 1:maxiter
        f <= 1.0e-26 && return x, true
        J = Matrix{Float64}(undef, length(r), n)
        for j in 1:n
            h = 1.0e-6 * (1 + abs(x[j]))
            up, down = copy(x), copy(x)
            up[j], down[j] = min(x[j] + h, hi[j]), max(x[j] - h, lo[j])
            J[:, j] = (residual(up) .- residual(down)) ./ (up[j] - down[j])
        end
        g = J' * r
        free = [!((x[j] <= lo[j] && g[j] > 0) || (x[j] >= hi[j] && g[j] < 0)) for j in 1:n]
        any(free) || return x, true         # every variable held by a bound: a constrained minimum
        A = J[:, free]' * J[:, free]
        improved = false
        while damping < 1.0e12
            D = copy(A)
            for j in axes(D, 1)
                D[j, j] += damping * (A[j, j] + 1.0e-12)
            end
            step = zeros(n)
            step[free] = D \ g[free]
            xnew = clamp.(x .- step, lo, hi)
            rnew = residual(xnew)
            fnew = sum(abs2, rnew)
            if fnew < f
                # f(x + t d) ≈ f + slope t + curvature t², and the step d is t = 1.
                d = xnew .- x
                slope = 2 * sum(g .* d)
                curvature = fnew - f - slope
                t = curvature > 0 ? -slope / (2 * curvature) : 1.0
                if 0 < t <= 3 && abs(t - 1) > 0.1
                    xt = clamp.(x .+ t .* d, lo, hi)
                    rt = residual(xt)
                    ft = sum(abs2, rt)
                    ft < fnew && ((xnew, rnew, fnew) = (xt, rt, ft))
                end
                small = f - fnew <= 1.0e-13 * f || maximum(abs, xnew .- x) <= 1.0e-11 * (1 + maximum(abs, x))
                x, r, f = xnew, rnew, fnew
                damping = max(damping / 10, 1.0e-12)
                improved = true
                small && return x, true
                break
            end
            damping *= 10
        end
        improved || return x, true          # no step improves: a minimum to working precision
    end
    return x, false
end

function _dof_grid(lo::Float64, hi::Float64)
    grid = filter(ν -> lo <= ν <= hi, [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0, 50.0, 100.0, Inf])
    return unique!(sort!(push!(grid, lo, hi)))
end

"""
    fit_skewt(probs => quantiles; fixed = (;), lower = (;), upper = (;), tolerance = 0.005)
    fit_skewt(probs, quantiles; ...)

Skew-t distribution whose quantiles at `probs` are closest, in the sum of squares, to the given
`quantiles`. Returns a [`SkewTFit`](@ref); the distribution is its field `distribution`.

This is how the densities of the paper are obtained from published numbers: a reference from five
percentiles of a risk assessment, a baseline from a point forecast and the bounds of a confidence
interval.

# Keywords

- `fixed`: parameters to hold fixed, by name — `location`, `scale`, `shape`, `dof` — for example
  `fixed = (dof = 50,)` for a baseline that is close to normal, or `(shape = 0, dof = Inf)` for a
  normal distribution.
- `lower`, `upper`: bounds on the free parameters, by the same names. The defaults are
  `shape` in `[-30, 30]` and `dof` in `[1, 50]`, with location and scale unrestricted;
  `upper = (dof = Inf,)` lets the fit reach the skew-normal. A parameter whose two bounds are
  equal is held fixed at that value.
- `tolerance`: residual below which a fit counts as reproducing the percentiles, used for
  `dof_interval`. Set it to about half the last printed digit of the percentiles. When the best
  fit misses it, `dof_interval` holds the degrees of freedom whose best fit is within
  `tolerance` of it.

With as many free parameters as percentiles the fit is exact when one exists. With five
percentiles and four free parameters it is nearly exact but the degrees of freedom are only weakly
determined: check `dof_interval` before reading anything into the fitted tails.

The fit does not depend on the units of the quantiles or on their origin: quantiles moved or
stretched give the same skew-t, moved or stretched.

# Examples

```julia
reference = fit_skewt([0.10, 0.25, 0.50, 0.75, 0.90] => [-1.69, 0.23, 1.84, 3.31, 4.80])
baseline  = fit_skewt([0.15, 0.50, 0.85] => [0.10, 1.30, 2.50]; fixed = (dof = 50,))
baseline.distribution          # SkewT(1.3, 1.146, 0.0, 50.0)
```
"""
fit_skewt(targets::Pair; kwargs...) = fit_skewt(first(targets), last(targets); kwargs...)

function fit_skewt(probs, quantiles; fixed::NamedTuple = (;), lower::NamedTuple = (;),
                   upper::NamedTuple = (;), tolerance::Real = 0.005)
    τ = _float_vector(probs)
    q = _float_vector(quantiles)
    m = length(τ)
    length(q) == m || throw(DimensionMismatch("$m probabilities but $(length(q)) quantiles"))
    order = sortperm(τ)
    τ, q = τ[order], q[order]
    (m >= 1 && all(p -> 0 < p < 1, τ) && allunique(τ)) ||
        throw(ArgumentError("probabilities must be distinct and strictly between 0 and 1; got $τ"))
    (all(isfinite, q) && issorted(q; lt = <=)) ||
        throw(ArgumentError("quantiles must be finite and increase with the probabilities; got $q"))
    tolerance >= 0 || throw(ArgumentError("tolerance must be non-negative; got $tolerance"))
    for given in (fixed, lower, upper), name in keys(given)
        name in _FIT_NAMES ||
            throw(ArgumentError("unknown parameter :$name; the parameters are $(join(_FIT_NAMES, ", "))"))
    end
    lo = merge(_FIT_LOWER, map(Float64, lower))
    hi = merge(_FIT_UPPER, map(Float64, upper))
    all(name -> lo[name] <= hi[name], _FIT_NAMES) ||
        throw(ArgumentError("a lower bound is above its upper bound"))
    (lo.scale >= 0 && lo.dof > 0) ||
        throw(ArgumentError("the scale cannot be negative and the degrees of freedom must be positive"))
    held = map(Float64, fixed)
    # A parameter whose bounds meet is held at that value: the search cannot vary it.
    for name in _FIT_NAMES
        (haskey(held, name) || lo[name] != hi[name]) && continue
        held = merge(held, NamedTuple{(name,)}((lo[name],)))
    end
    haskey(held, :scale) && !(0 < held.scale < Inf) &&
        throw(ArgumentError("a fixed scale must be positive and finite; got $(held.scale)"))
    haskey(held, :dof) && !(held.dof > 0) &&
        throw(ArgumentError("fixed degrees of freedom must be positive; got $(held.dof)"))
    haskey(held, :shape) && !isfinite(held.shape) && throw(ArgumentError("a fixed shape must be finite"))
    haskey(held, :location) && !isfinite(held.location) && throw(ArgumentError("a fixed location must be finite"))
    nfree = 4 - length(held)
    m >= nfree ||
        throw(ArgumentError("$m percentiles cannot determine $nfree free parameters; fix some of them with `fixed`"))

    # The search runs on the targets measured from the middle one in units of their spread, and
    # so do location, scale and their bounds: the fitted skew-t moves and stretches with the
    # targets, and every tolerance below is relative to their spread (implementation §4.2). In the
    # units given, a shape of 3 was set to 0 once the targets were 3e9 spreads from the origin or
    # their spread was below 1e-10, and at a spread of 1e-9 the search stopped on the absolute
    # floor of its sum of squares.
    centre = q[(m + 1) ÷ 2]
    spread = m > 1 ? q[end] - q[1] : _single_unit(q[1], held)
    qs = (q .- centre) ./ spread
    ξfixed = haskey(held, :location) ? (held.location - centre) / spread : NaN
    ωfixed = haskey(held, :scale) ? held.scale / spread : NaN
    ξbounds = ((lo.location - centre) / spread, (hi.location - centre) / spread)
    ωbounds = (lo.scale / spread, hi.scale / spread)
    standardised(α, ν) = [quantile(SkewT(0.0, 1.0, α, ν), p) for p in τ]
    function solve(α, ν)                       # best location and scale, and the residuals
        z = standardised(α, ν)
        ξ, ω = _location_scale(qs, z, ξfixed, ωfixed, ξbounds, ωbounds)
        return ξ, ω, qs .- ξ .- ω .* z
    end
    ssr(α, ν) = sum(abs2, solve(α, ν)[3])

    freeshape, freedof = !haskey(held, :shape), !haskey(held, :dof)

    # Shape for given degrees of freedom: from both signs, since each can hold a local minimum.
    # Also whether the search that gave it converged.
    function best_shape(ν, starts)
        freeshape || return held.shape, ssr(held.shape, ν), true
        best, value, settled = NaN, Inf, false
        for start in starts
            x, ok = _levenberg_marquardt(x -> solve(x[1], ν)[3], [start], [lo.shape], [hi.shape])
            v = ssr(x[1], ν)
            v < value && ((best, value, settled) = (x[1], v, ok))
        end
        return best, value, settled
    end

    # `converged` is that of the search whose result is returned. The points of the profile are
    # only starts: one that converges slowly, far from the optimum, says nothing about the fit.
    profile = (dof = Float64[], shape = Float64[], rmse = Float64[])
    if freedof
        # Profile over the degrees of freedom, then a joint search from its best point. The tails
        # enter through 1/ν, in which the quantiles are smooth up to the skew-normal at zero.
        starts = [-1.0, 1.0]
        for ν in _dof_grid(lo.dof, hi.dof)
            α, value, _ = best_shape(ν, starts)
            push!(profile.dof, ν)
            push!(profile.shape, α)
            push!(profile.rmse, spread * sqrt(value / m))
            freeshape && abs(α) > 0.1 && (starts = [α, -α])       # follow the branch along the profile
        end
        i = argmin(profile.rmse)
        α, ν = profile.shape[i], profile.dof[i]
        if freeshape
            x, converged = _levenberg_marquardt(x -> solve(x[1], inv(x[2]))[3], [α, inv(ν)],
                                                [lo.shape, inv(hi.dof)], [hi.shape, inv(lo.dof)])
        else
            x, converged = _levenberg_marquardt(x -> solve(α, inv(x[1]))[3], [inv(ν)], [inv(hi.dof)],
                                                [inv(lo.dof)])
            x = [α, x[1]]
        end
        ssr(x[1], inv(x[2])) < ssr(α, ν) && ((α, ν) = (x[1], inv(x[2])))
    else
        ν = held.dof
        α, _, converged = best_shape(ν, [-1.0, 1.0])
    end

    # Two shapes fit as well when their residuals differ by less than 1e-10 of the spread, or by
    # less than the rounding of the targets themselves.
    slack = 1.0e-10 * (1 + maximum(abs, qs)) + eps(maximum(abs, q)) / (2 * spread)
    as_good(a, b, ν) = sqrt(ssr(a, ν) / m) <= sqrt(ssr(b, ν) / m) + slack
    # Near zero the shape acts on the quantiles like a shift of location (their asymmetry grows
    # with its cube), so symmetric percentiles are fitted equally well by any tiny shape. Take
    # exact symmetry when it does as well.
    if freeshape && α != 0 && lo.shape <= 0 <= hi.shape && as_good(0.0, α, ν)
        α = 0.0
    end
    # Next to a bound of the shape the objective can be flat to rounding, and the search stops a
    # few millionths short of it: -29.999997749, with the sum of squares at -30 lower by 2e-15,
    # and nothing in `at_bound`. Take the bound when it does as well.
    if freeshape
        for bound in (lo.shape, hi.shape)
            if isfinite(bound) && α != bound && abs(α - bound) <= 1.0e-4 * (1 + abs(bound)) && as_good(bound, α, ν)
                α = bound
            end
        end
    end

    ξs, ωs, rs = solve(α, ν)
    if !haskey(held, :scale) && all(iszero, standardised(α, ν))
        # Only the median of a symmetric skew-t, which is its location whatever the scale.
        throw(ArgumentError("these percentiles do not determine the scale: the median of a symmetric skew-t is its location whatever the scale" *
                            (ξs == qs[1] ? ", so every scale fits" : ", so no scale fits") *
                            ". Give other percentiles, or fix the scale"))
    end
    ωs > 0 || throw(ArgumentError("no skew-t with a positive scale fits these percentiles within the bounds"))
    # Back to the units of the targets. A parameter held fixed is returned as it was given, and
    # one on a bound of the search on the bound that was given.
    ξ = haskey(held, :location) ? held.location : clamp(centre + spread * ξs, lo.location, hi.location)
    ω = haskey(held, :scale) ? held.scale : clamp(spread * ωs, lo.scale, hi.scale)
    # The residuals and the fitted percentiles are those of the distribution returned, whose
    # location and scale are rounded on the way back: those of the search, scaled back, differed
    # from them (an rmse of 1.7e-7 reported for 8.5e-7, with targets near 1e10). Formed as
    # (q - ξ) - ω z, which loses nothing where q - ξ is exact, rather than as q minus the
    # quantile ξ + ω z, which adds the rounding of the sum.
    z = standardised(α, ν)
    residuals = (q .- ξ) .- ω .* z
    fitted = [quantile(SkewT(ξ, ω, α, ν), p) for p in τ]
    # A scaled norm, which neither underflows nor overflows where the residuals do not. Squared
    # one by one, residuals of 1e-201 gave an rmse of 0, and residuals of 1e199 one of Inf,
    # which also put every degree of freedom of the profile within the tolerance of the best fit.
    rmse = norm(residuals) / sqrt(m)
    at_bound = Symbol[]
    near(value, bound) = value == bound || (isfinite(bound) && abs(value - bound) <= 1.0e-9 * (1 + abs(bound)))
    # Location and scale are compared with their bounds in the units of the search, in which a
    # scale of 1e-10 is near zero only when the spread is not as small.
    searched = (location = (ξs, ξbounds), scale = (ωs, ωbounds), shape = (α, (lo.shape, hi.shape)),
                dof = (ν, (lo.dof, hi.dof)))
    for name in _FIT_NAMES
        haskey(held, name) && continue
        value, (a, b) = searched[name]
        (near(value, a) || near(value, b)) && push!(at_bound, name)
    end
    # When the best fit misses the tolerance, the degrees of freedom within the tolerance of it:
    # collapsed to (ν̂, ν̂), the interval read as sharp identification on a flat profile (the
    # Tealbook reference of December 2018 at 0.005: rmse 0.0268 at 50, 0.0286 at 30).
    good = findall(<=(rmse <= tolerance ? tolerance : rmse + tolerance), profile.rmse)
    interval = isempty(good) ? (ν, ν) : extrema(vcat(profile.dof[good], ν))
    return SkewTFit(SkewT(ξ, ω, α, ν), τ, q, fitted, residuals, rmse, collect(keys(held)),
                    at_bound, profile, interval, converged)
end

# The unit of the search for a single percentile, which has no spread. Then at most one parameter
# is free: the unit is the fixed scale or, with the scale free and everything else fixed, the
# distance of the percentile from the location (1 if they coincide, where no positive scale fits
# and the search is refused anyway). With a unit of 1 the fit depended on the units given: a
# shape of 3 came out 0 at a scale of 1e-11, and a scale of 1e-11 was reported on its bound.
function _single_unit(q::Float64, held::NamedTuple)
    haskey(held, :scale) && return held.scale
    distance = haskey(held, :location) ? abs(q - held.location) : 0.0
    return 0 < distance < Inf ? distance : 1.0
end
