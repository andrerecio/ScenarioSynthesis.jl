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

"""
    Scenario(name, distribution)
    Scenario(name; median)
    Scenario(name; median, band = (0.15, 0.85))
    Scenario(name; percentiles = probs => values)

An alternative scenario: a name and what is known about the outcome under it.

- `Scenario(name, distribution)`: a fully specified predictive density, used as it is.
- `Scenario(name; median = m)`: only a point forecast, taken as the median. Its density is the
  entropic tilt of the baseline to that median.
- `Scenario(name; median = m, band = (0.15, 0.85))`: a point forecast with an uncertainty band
  borrowed from the baseline — the two band percentiles are placed at the same distances from the
  median as in the baseline — and the density is the tilt to the three percentiles.
- `Scenario(name; percentiles = probs => values)`: several percentiles of the scenario; the density
  is the tilt of the baseline to them.

The density of a scenario given a baseline is returned by [`scenario_density`](@ref).

# Examples

```julia
Scenario("Credit crunch"; median = -0.35)
Scenario("Credit crunch"; median = -0.35, band = (0.15, 0.85))
Scenario("Credit crunch"; percentiles = [0.15, 0.5, 0.85] => [-1.6, -0.35, 0.9])
Scenario("Model B", Normal(1.2, 1.5))
```
"""
struct Scenario{S}
    name::String
    spec::S

    # Only through the constructors below: a scenario is a distribution or percentile targets.
    Scenario{S}(name::String, spec::S) where {S} = new{S}(name, spec)
end

Scenario(name::AbstractString, d::ContinuousUnivariateDistribution) =
    Scenario{typeof(d)}(String(name), d)

function Scenario(name::AbstractString; median::Union{Nothing,Real} = nothing,
                  band::Union{Nothing,Tuple{Real,Real}} = nothing, percentiles = nothing)
    if percentiles !== nothing
        (median === nothing && band === nothing) ||
            throw(ArgumentError("give either `percentiles` or `median` (with or without `band`), not both"))
        percentiles isa Pair ||
            throw(ArgumentError("`percentiles` must be given as probabilities => values"))
        probs = collect(Float64, first(percentiles))
        values = collect(Float64, last(percentiles))
        length(probs) == length(values) ||
            throw(DimensionMismatch("$(length(probs)) probabilities but $(length(values)) values"))
        return Scenario{_PercentileTargets}(String(name), _PercentileTargets(probs, values))
    end
    median === nothing &&
        throw(ArgumentError("a scenario needs a distribution, a `median` or `percentiles`"))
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
    else
        print(io, spec)
    end
    return print(io, ")")
end

"""
    scenario_density(baseline, scenario)

Predictive density of `scenario` given the `baseline`: the scenario's own distribution if it has
one, otherwise the entropic tilt of the baseline to the scenario's percentiles (see
[`tilt`](@ref)).
"""
scenario_density(::ContinuousUnivariateDistribution, s::Scenario{<:ContinuousUnivariateDistribution}) = s.spec

scenario_density(baseline::ContinuousUnivariateDistribution, s::Scenario{_PercentileTargets}) =
    tilt(baseline, s.spec.probs => s.spec.values)

# (6.5): band percentiles at the baseline's distances from its median.
function scenario_density(baseline::ContinuousUnivariateDistribution, s::Scenario{_MedianBand})
    lo, hi = s.spec.band
    centre = quantile(baseline, 0.5)
    values = s.spec.median .+ (quantile(baseline, lo) - centre, 0.0, quantile(baseline, hi) - centre)
    return tilt(baseline, [lo, 0.5, hi] => collect(values))
end

_as_density(baseline, s::Scenario) = scenario_density(baseline, s)
_as_density(baseline, d::ContinuousUnivariateDistribution) = d
_as_density(baseline, x) =
    throw(ArgumentError("expected a Scenario or a continuous univariate distribution; got $(typeof(x))"))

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

A large weight on the backstop in a synthesis signals an incomplete scenario set.
"""
backstop(baseline::ContinuousUnivariateDistribution, scenarios; probs = (0.15, 0.5, 0.85)) =
    _build_backstop(baseline, scenarios, probs)

function _build_backstop(baseline, scenarios, probs)
    densities = [_as_density(baseline, s) for s in scenarios]
    isempty(densities) && throw(ArgumentError("a backstop needs at least one scenario"))
    levels = collect(Float64, probs)
    values = map(levels) do p
        q = Float64[quantile(d, p) for d in densities]
        p < 0.5 ? minimum(q) : p > 0.5 ? maximum(q) : _middle(q)
    end
    return tilt(baseline, levels => values)
end
