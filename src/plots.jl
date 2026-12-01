# Plots. The functions are declared and documented here; their methods are in the Makie
# extension (ext/ScenarioSynthesisMakieExt.jl), loaded when a Makie backend is. What does not need
# Makie — where to evaluate a curve, over which range — is here, so that it is tested without it.

"""
    plot_densities(items...; limits = nothing, npoints = 400, axis = (;), figure = (;), kwargs...)
    plot_densities!(ax, items...; limits = nothing, npoints = 400, kwargs...)

Draw the densities of one or more distributions. Each item is a distribution or a pair
`label => distribution`; labelled curves go in the legend.

Needs a Makie backend: `using CairoMakie` (or GLMakie, WGLMakie) first. `plot_densities` returns
a new `Figure`; `plot_densities!` draws into the axis `ax` and returns the plots.

A density with jumps — a baseline tilted on percentiles, or a mixture of such tilts — is drawn
with vertical steps at the jumps, which an even grid of points would smear into slopes.

# Keywords

- `limits`: `(low, high)`, the range of the outcome. By default, from the 1st to the 99th
  percentile of the distributions, the widest over all of them.
- `npoints`: number of evenly spaced points on each curve.
- `axis`, `figure`: keywords for the `Axis` and the `Figure`, as `NamedTuple`s.
- Any other keyword goes to `lines!` and applies to every curve (`color`, `linestyle`,
  `linewidth`, …). To style curves one by one, call `plot_densities!` once for each.

# Examples

```julia
using CairoMakie, ScenarioSynthesis
baseline = SkewT(1.3, 1.146, 0.0, 50.0)
plot_densities("Baseline" => baseline, "Credit crunch" => tilt(baseline, 0.5 => -0.35))
```
"""
function plot_densities end

"""
    plot_densities!(ax, items...; limits = nothing, npoints = 400, kwargs...)

Draw densities into the axis `ax`: see [`plot_densities`](@ref).
"""
function plot_densities! end

"""
    plot_cdfs(items...; limits = nothing, npoints = 400, axis = (;), figure = (;), kwargs...)
    plot_cdfs!(ax, items...; limits = nothing, npoints = 400, kwargs...)

Draw the cumulative distribution functions of one or more distributions. Arguments and keywords
are those of [`plot_densities`](@ref).
"""
function plot_cdfs end

"""
    plot_cdfs!(ax, items...; limits = nothing, npoints = 400, kwargs...)

Draw cumulative distribution functions into the axis `ax`: see [`plot_cdfs`](@ref).
"""
function plot_cdfs! end

"""
    plot_synthesis(result; limits = nothing, npoints = 400, figure = (;))

The result of [`synthesize`](@ref) against its reference, in two panels: densities on the left,
cumulative distribution functions on the right. Each shows the reference, the baseline, and the
synthesis under the posterior-mode and the maximum-likelihood weights. Returns a `Figure`.

Needs a Makie backend: `using CairoMakie` (or GLMakie, WGLMakie) first. `limits` and `npoints`
are as in [`plot_densities`](@ref).

# Examples

```julia
using CairoMakie, ScenarioSynthesis
tb = ScenarioSynthesis.Tealbook.dec2007
reference = fit_skewt(tb.outlook_at_risk).distribution
baseline = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
result = synthesize(reference, baseline, tb.scenarios)
plot_synthesis(result; limits = (-6, 8))
```
"""
function plot_synthesis end

"""
    plot_scenarios(result; limits = nothing, npoints = 400, ncols = 2, axis = (;), figure = (;))
    plot_scenarios(baseline, scenarios; baseline_name = "Baseline", kwargs...)

One panel for each scenario, with its density over the baseline's: what each scenario says, and
how far it is from the baseline. Returns a `Figure`.

With a [`SynthesisResult`](@ref) the panels are the components of the synthesis other than the
baseline, the backstop included, and each is headed by its posterior-mode weight. With a baseline
and a collection of [`Scenario`](@ref)s (or distributions) the densities are built as
[`synthesize`](@ref) would build them.

Needs a Makie backend: `using CairoMakie` (or GLMakie, WGLMakie) first. `ncols` is the number of
panels in a row; the other keywords are as in [`plot_densities`](@ref).
"""
function plot_scenarios end

# Points at which the density of `d` has, or may have, a jump: for a tilt, the points that cut
# the baseline into pieces. The ends of a bounded support are left to the grid: next to one the
# density can be unbounded, and a point that close would set the scale of the whole plot.
_jump_points(d) = Float64[]
_jump_points(d::Distributions.AbstractMixtureModel) =
    mapreduce(_jump_points, vcat, Distributions.components(d); init = Float64[])
_jump_points(d::PercentileTilt) = vcat(d.values, _jump_points(d.baseline))
_jump_points(d::ScoreTilt) = vcat(filter(isfinite, d.knots), _jump_points(d.baseline))

# Abscissas for drawing a function of `d` between `lo` and `hi`: an even grid, and the two
# neighbouring numbers of every jump, so that a jump is drawn as a vertical step.
function _curve_points(d, lo::Float64, hi::Float64, npoints::Integer)
    npoints >= 2 || throw(ArgumentError("`npoints` must be at least 2; got $npoints"))
    xs = collect(range(lo, hi; length = npoints))
    for x in _jump_points(d)
        lo < x < hi && push!(xs, prevfloat(x), nextfloat(x))
    end
    return unique!(sort!(xs))
end

# The curve itself. A value that is not finite (a density unbounded at the end of its support,
# when the grid falls on it) becomes NaN, which a line plot leaves out.
function _curve(f, d, lo::Float64, hi::Float64, npoints::Integer)
    xs = _curve_points(d, lo, hi, npoints)
    ys = map(xs) do x
        y = Float64(f(d, x))
        isfinite(y) ? y : NaN
    end
    return xs, ys
end

# Range of the outcome: the one given, or the widest 1st-to-99th percentile range.
function _plot_limits(distributions, limits)
    if limits === nothing
        lo = minimum(d -> Float64(quantile(d, 0.01)), distributions)
        hi = maximum(d -> Float64(quantile(d, 0.99)), distributions)
    else
        length(limits) == 2 || throw(ArgumentError("`limits` must be (low, high); got $limits"))
        lo, hi = Float64(limits[1]), Float64(limits[2])
    end
    (isfinite(lo) && isfinite(hi) && lo < hi) ||
        throw(ArgumentError("the range of the plot must be finite and increasing; got ($lo, $hi)"))
    return lo, hi
end

# An item of a plot: a distribution, with or without a label.
_labelled(item::Pair{<:Any,<:ContinuousUnivariateDistribution}) = (string(item.first), item.second)
_labelled(d::ContinuousUnivariateDistribution) = (nothing, d)
_labelled(x) = throw(ArgumentError(
    "expected a distribution or a pair `label => distribution`; got a $(typeof(x))"))

const _PLOT_FUNCTIONS = (plot_densities, plot_densities!, plot_cdfs, plot_cdfs!, plot_synthesis,
                         plot_scenarios)

# Without a Makie backend the functions above have no methods: say why.
function __init__()
    Base.Experimental.register_error_hint(MethodError) do io, exc, _, _
        if any(f -> exc.f === f, _PLOT_FUNCTIONS) &&
           Base.get_extension(@__MODULE__, :ScenarioSynthesisMakieExt) === nothing
            print(io, "\nPlots need a Makie backend: run `using CairoMakie` (or GLMakie, WGLMakie) first.")
        end
    end
    return nothing
end
