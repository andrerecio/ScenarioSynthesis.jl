# Scenarios and the backstop: docs/method/methodology.md §6 and §7.

# What is known about a scenario when it is not a full density.
struct _PercentileTargets
    probs::Vector{Float64}
    values::Vector{Float64}
end

struct _MedianBand
    median::Float64
    band::Tuple{Float64,Float64}
end

struct _ScoreTargets{S<:Tuple}
    scores::S
    targets::Vector{Float64}
    breakpoints::Vector{Float64}
end

# A point forecast for each variable, to be reached by moving the baseline (§12.2).
struct _LocationShift
    median::Vector{Float64}
end

"""
    Scenario(name, distribution)
    Scenario(name; median)
    Scenario(name; median, method = :shift)
    Scenario(name; median, band = (0.15, 0.85))
    Scenario(name; percentiles = probs => values)
    Scenario(name; mean)
    Scenario(name; score, target, breakpoints = [])

An alternative scenario: a name and what is known about the outcome under it.

- `Scenario(name, distribution)`: a fully specified predictive density, used as it is.
- `Scenario(name; median = m)`: only a point forecast, taken as the median. Its density is the
  entropic tilt of the baseline to that median.
- `Scenario(name; median = m, method = :shift)`: the same information used the other way, as in
  Adrian, Giannone, Luciani and West (2026): the density is the baseline moved to that median,
  shape unchanged (see [`location_shift`](@ref)). For a baseline of several variables `m` has
  one forecast for each, and this is the only construction available.
- `Scenario(name; median = m, band = (0.15, 0.85))`: a point forecast with an uncertainty band
  borrowed from the baseline — the two band percentiles are placed at the same distances from the
  median as in the baseline — and the density is the tilt to the three percentiles.
- `Scenario(name; percentiles = probs => values)`: several percentiles of the scenario; the density
  is the tilt of the baseline to them.
- `Scenario(name; mean = m)`: a point forecast taken as the mean. The tilt exists only for a
  baseline with light tails — a normal one, not a Student-t or skew-t one (see [`tilt`](@ref)).
  With a variance `v` as well, `score = (identity, abs2), target = (m, v + m^2)`, it exists on
  those too.
- `Scenario(name; score = s, target = m)`: the expected value `m` of a function `s` of the
  outcome, or several of each; the density is the tilt of the baseline on these scores. Points
  where a score jumps go in `breakpoints`.

The density of a scenario given a baseline is returned by [`scenario_density`](@ref).

# Examples

```julia
Scenario("Credit crunch"; median = -0.35)
Scenario("Credit crunch"; median = -0.35, method = :shift)
Scenario("Foreign slowdown"; median = [1.6, 1.7], method = :shift)     # growth and inflation
Scenario("Credit crunch"; median = -0.35, band = (0.15, 0.85))
Scenario("Credit crunch"; percentiles = [0.15, 0.5, 0.85] => [-1.6, -0.35, 0.9])
Scenario("Model B", Normal(1.2, 1.5))
Scenario("Credit crunch"; mean = -0.35)
Scenario("Deep recession"; score = y -> y < 0, target = 0.8)     # probability of a contraction
```
"""
struct Scenario{S}
    name::String
    spec::S

    # Only through the constructors below: a scenario is a distribution or targets for a tilt.
    Scenario{S}(name::String, spec::S) where {S} = new{S}(name, spec)
end

Scenario(name::AbstractString, d::Union{ContinuousUnivariateDistribution,ContinuousMultivariateDistribution}) =
    Scenario{typeof(d)}(String(name), d)

function Scenario(name::AbstractString; median::Union{Nothing,Real,AbstractVector{<:Real}} = nothing,
                  band::Union{Nothing,Tuple{Real,Real}} = nothing, percentiles = nothing,
                  mean::Union{Nothing,Real} = nothing, score = nothing, target = nothing,
                  breakpoints = Float64[], method::Symbol = :tilt)
    method in (:tilt, :shift) ||
        throw(ArgumentError("`method` must be :tilt or :shift; got :$method"))
    if method === :shift
        (median !== nothing && band === nothing && percentiles === nothing && mean === nothing &&
         score === nothing && target === nothing && isempty(breakpoints)) ||
            throw(ArgumentError("a scenario built by moving the baseline (`method = :shift`) takes a `median` and nothing else"))
        values = _float_vector(median)
        !isempty(values) && all(isfinite, values) ||
            throw(ArgumentError("the median must be finite; got $median"))
        return Scenario{_LocationShift}(String(name), _LocationShift(values))
    end
    median isa AbstractVector &&
        throw(ArgumentError("a median for several variables needs `method = :shift`: tilting is defined for one variable"))
    given = (percentiles !== nothing) + (median !== nothing || band !== nothing) +
            (mean !== nothing) + (score !== nothing || target !== nothing)
    given <= 1 ||
        throw(ArgumentError("give one of `percentiles`, `median` (with or without `band`), `mean`, or `score` with `target`"))
    if mean !== nothing || score !== nothing || target !== nothing
        if mean !== nothing
            score, target = identity, mean
        end
        (score !== nothing && target !== nothing) ||
            throw(ArgumentError("`score` and `target` go together"))
        scores = score isa Union{AbstractVector,Tuple} ? Tuple(score) : (score,)
        targets = _float_vector(target)
        length(scores) == length(targets) ||
            throw(DimensionMismatch("$(length(scores)) scores but $(length(targets)) targets"))
        all(isfinite, targets) || throw(ArgumentError("targets must be finite; got $targets"))
        # Checked here as the targets are, and as the tilt checks them: a NaN was kept, and the
        # scenario refused only when its density was built.
        points = _float_vector(breakpoints)
        all(isfinite, points) || throw(ArgumentError("breakpoints must be finite; got $points"))
        spec = _ScoreTargets(scores, targets, points)
        return Scenario{typeof(spec)}(String(name), spec)
    end
    isempty(breakpoints) || throw(ArgumentError("`breakpoints` are for a scenario given by scores"))
    if percentiles !== nothing
        percentiles isa Pair ||
            throw(ArgumentError("`percentiles` must be given as probabilities => values"))
        probs = _float_vector(first(percentiles))
        values = _float_vector(last(percentiles))
        # As the tilt checks them, whatever the baseline. Only their number was checked here:
        # [0.5, 0.5] => [1.0, 2.0] made a scenario, refused when its density was built.
        _check_percentiles(probs, values)
        return Scenario{_PercentileTargets}(String(name), _PercentileTargets(probs, values))
    end
    median === nothing &&
        throw(ArgumentError("a scenario needs a distribution, a `median`, `percentiles`, a `mean` or a `score` with its `target`"))
    isfinite(median) || throw(ArgumentError("the median must be finite; got $median"))
    if band === nothing
        return Scenario{_PercentileTargets}(String(name), _PercentileTargets([0.5], [Float64(median)]))
    end
    lo, hi = Float64.(band)
    0 < lo < 0.5 < hi < 1 ||
        throw(ArgumentError("`band` must be two probabilities on either side of 0.5; got $band"))
    return Scenario{_MedianBand}(String(name), _MedianBand(Float64(median), (lo, hi)))
end

function Base.show(io::IO, s::Scenario)
    print(io, "Scenario(\"", s.name, "\", ")
    spec = s.spec
    if spec isa _PercentileTargets
        print(io, join(("$(_percent_label(p)) = $v" for (p, v) in zip(spec.probs, spec.values)), ", "))
    elseif spec isa _MedianBand
        print(io, "median = ", spec.median, ", band = ", spec.band)
    elseif spec isa _LocationShift
        print(io, "median = ", length(spec.median) == 1 ? spec.median[1] : spec.median, ", method = :shift")
    elseif spec isa _ScoreTargets
        q = length(spec.targets)
        spec.scores === (identity,) ? print(io, "mean = ", spec.targets[1]) :
        print(io, q, q == 1 ? " score, target = " : " scores, targets = ", q == 1 ? spec.targets[1] : spec.targets)
    else
        print(io, spec)
    end
    return print(io, ")")
end

"""
    scenario_density(baseline, scenario)

Predictive density of `scenario` given the `baseline`: the scenario's own distribution if it has
one; the baseline moved to the scenario's point forecast if it was built with `method = :shift`
(see [`location_shift`](@ref)); otherwise the entropic tilt of the baseline to the scenario's
percentiles or scores (see [`tilt`](@ref)).
"""
scenario_density(::ContinuousUnivariateDistribution, s::Scenario{<:ContinuousUnivariateDistribution}) = s.spec

# The number of variables is checked here: a scenario of two variables against a baseline of one
# was returned as it was, and `plot_scenarios` drew it by its first marginal.
scenario_density(baseline::ContinuousMultivariateDistribution, s::Scenario{<:ContinuousMultivariateDistribution}) =
    _same_variables(baseline, s.spec, " \"$(s.name)\"")

function scenario_density(baseline::ContinuousUnivariateDistribution, s::Scenario{_LocationShift})
    length(s.spec.median) == 1 ||
        throw(DimensionMismatch("scenario \"$(s.name)\" has forecasts for $(length(s.spec.median)) variables but the baseline has one"))
    return location_shift(baseline, s.spec.median[1])
end

function scenario_density(baseline::GaussianCopulaDistribution, s::Scenario{_LocationShift})
    length(s.spec.median) == length(baseline) ||
        throw(DimensionMismatch("scenario \"$(s.name)\" has forecasts for $(length(s.spec.median)) variables but the baseline has $(length(baseline))"))
    return location_shift(baseline, s.spec.median)
end

scenario_density(baseline::ContinuousMultivariateDistribution, s::Scenario) =
    throw(ArgumentError("scenario \"$(s.name)\" cannot be built on a baseline of several variables: give a joint distribution, or point forecasts with `method = :shift` on a GaussianCopulaDistribution"))

scenario_density(::ContinuousUnivariateDistribution, s::Scenario{<:ContinuousMultivariateDistribution}) =
    throw(ArgumentError("scenario \"$(s.name)\" is a distribution of several variables but the baseline has one"))

scenario_density(baseline::ContinuousUnivariateDistribution, s::Scenario{_PercentileTargets}) =
    tilt(baseline, s.spec.probs => s.spec.values)

scenario_density(baseline::ContinuousUnivariateDistribution, s::Scenario{<:_ScoreTargets}) =
    _score_tilt(baseline, s.spec.scores, s.spec.targets, s.spec.breakpoints)

# (6.5): band percentiles at the baseline's distances from its median.
function scenario_density(baseline::ContinuousUnivariateDistribution, s::Scenario{_MedianBand})
    lo, hi = s.spec.band
    centre = quantile(baseline, 0.5)
    values = s.spec.median .+ (quantile(baseline, lo) - centre, 0.0, quantile(baseline, hi) - centre)
    return tilt(baseline, [lo, 0.5, hi] => collect(values))
end

# Every entry point converts its scenarios here, so the number of variables is checked here, and
# for a `Scenario` in `scenario_density`. Unchecked, `plot_scenarios` drew a scenario of two
# variables against a baseline of one by its first marginal, and dropped the second variable
# without a word.
_as_density(baseline, s::Scenario) = scenario_density(baseline, s)
_as_density(::ContinuousUnivariateDistribution, d::ContinuousUnivariateDistribution) = d
_as_density(baseline::ContinuousMultivariateDistribution, d::ContinuousMultivariateDistribution) =
    _same_variables(baseline, d, "")
_as_density(baseline, x) =
    throw(ArgumentError("expected a Scenario or a continuous distribution of the same variables as the baseline; got $(typeof(x))"))

# One scenario where a collection is expected failed inside, with a MethodError for `iterate` or
# `length`.
_check_collection(scenarios, call::AbstractString) =
    scenarios isa Union{_Density,Scenario} &&
    throw(ArgumentError("`$call` takes a collection of scenarios; got a single $(scenarios isa Scenario ? "Scenario" : "distribution"): write `[scenario]`"))

# The names are how the results are read: two components of the same name are kept, with a warning.
function _warn_repeated_names(names::Vector{String})
    repeated = unique(name for name in names if count(==(name), names) > 1)
    isempty(repeated) ||
        @warn "More than one component has the name $(join(repr.(repeated), ", ")): the results tell them apart only by their order."
    return nothing
end

# `d`, if it has as many variables as the baseline; `name` is that of the scenario, if it has one.
function _same_variables(baseline::ContinuousMultivariateDistribution, d::ContinuousMultivariateDistribution,
                         name::AbstractString)
    length(d) == length(baseline) ||
        throw(ArgumentError("a scenario$name of $(length(d)) variables for a baseline of $(length(baseline)): the scenarios must be distributions of the same variables as the baseline"))
    return d
end

function _middle(x::Vector{Float64})
    s = sort(x)
    n = length(s)
    return isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2
end

"""
    backstop(baseline, scenarios; probs = (0.15, 0.5, 0.85))

Backstop scenario: a synthetic density located at the centre of the alternative scenarios and more
dispersed than any of them, added to the mixture to reveal risks that the reference supports but
no scenario covers.

It is the entropic tilt of `baseline` to percentiles taken across the `scenarios` (a collection of
[`Scenario`](@ref)s or of distributions; the baseline itself is not among them): for each
probability in `probs`, the smallest of the scenarios' quantiles if it is below one half, the
largest if it is above, and their median at one half. With the default `probs` these are the
lowest 15th percentile, the median of the medians and the highest 85th percentile.

A large weight on the backstop in a synthesis signals an incomplete scenario set, except when the
backstop is one of the scenarios again. A scenario tilted on its median, or on a band at the 15th
and 85th percentiles, is the tilt of the baseline to its own three percentiles: alone, or in the
middle of three when it is also the widest, it is its own backstop. [`synthesize`](@ref) warns
when this happens.

For a baseline of several variables (a [`GaussianCopulaDistribution`](@ref)) the backstop is built
variable by variable in this way and keeps the dependence of the baseline.
"""
backstop(baseline::Union{ContinuousUnivariateDistribution,GaussianCopulaDistribution}, scenarios;
         probs = (0.15, 0.5, 0.85)) = _build_backstop(baseline, scenarios, probs)

function _build_backstop(baseline::GaussianCopulaDistribution, scenarios, probs)
    _check_collection(scenarios, "backstop(baseline, scenarios)")
    densities = [_as_density(baseline, s) for s in scenarios]
    isempty(densities) && throw(ArgumentError("a backstop needs at least one scenario"))
    all(d -> d isa GaussianCopulaDistribution && length(d) == length(baseline), densities) ||
        throw(ArgumentError("the backstop of several variables needs scenarios that are GaussianCopulaDistributions of the same variables"))
    marginals = [_build_backstop(m, [d.marginals[k] for d in densities], probs)
                 for (k, m) in enumerate(baseline.marginals)]
    return GaussianCopulaDistribution(marginals, baseline.correlation)
end

_build_backstop(baseline::ContinuousMultivariateDistribution, scenarios, probs) =
    throw(ArgumentError("the backstop of several variables is built on a GaussianCopulaDistribution baseline; pass `backstop = false` or a distribution to use as backstop"))

function _build_backstop(baseline::ContinuousUnivariateDistribution, scenarios, probs)
    _check_collection(scenarios, "backstop(baseline, scenarios)")
    densities = [_as_density(baseline, s) for s in scenarios]
    isempty(densities) && throw(ArgumentError("a backstop needs at least one scenario"))
    levels = _float_vector(probs)
    values = map(levels) do p
        q = Float64[quantile(d, p) for d in densities]
        p < 0.5 ? minimum(q) : p > 0.5 ? maximum(q) : _middle(q)
    end
    _check_percentiles(levels, values)
    # A baseline too narrow for the scenarios has no backstop. The tilt's own refusal, of
    # percentiles that the user never gave, did not say that they were the backstop's.
    try
        return tilt(baseline, levels => values)
    catch problem
        problem isa ArgumentError || rethrow()
        throw(ArgumentError("the backstop, the baseline tilted to the outermost percentiles of the scenarios, cannot be built: $(problem.msg). Leave it out (`backstop = false` in `synthesize`), or give `synthesize` a distribution to use in its place"))
    end
end
