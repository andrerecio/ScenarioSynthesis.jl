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
synthesis under the posterior-mode and the maximum-likelihood weights. Returns a `Figure`. A
synthesis without a baseline is drawn without one.

For a synthesis of two variables the figure has the joint densities on the left, each drawn by
the outlines of its regions of highest density as in [`plot_contours`](@ref) (with the keyword
`probs` of that function), and the densities of each variable on the right. `limits` is then a
range for each variable, `((low, high), (low, high))`, chosen or refused as there. With more
variables there is one panel of densities for each.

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

For a synthesis without a baseline every component has a panel, and its density is drawn over
the reference's: how far each scenario is from what the set is asked to span.

For two variables each panel has the outlines of the regions of highest density of the scenario
over those of the baseline, as in [`plot_contours`](@ref), whose keywords `probs` and `limits`
apply.

Needs a Makie backend: `using CairoMakie` (or GLMakie, WGLMakie) first. `ncols` is the number of
panels in a row; the other keywords are as in [`plot_densities`](@ref).
"""
function plot_scenarios end

"""
    plot_contours(items...; probs = (0.5, 0.9), limits = nothing, npoints = 200,
                  axis = (;), figure = (;), kwargs...)

Joint distributions of two variables, each drawn by the outlines of its regions of highest
density: with the default `probs`, the smallest region that holds half of the probability and
the smallest that holds 90 percent of it. Returns a `Figure`.

Each item is a distribution of two variables, such as a [`GaussianCopulaDistribution`](@ref) or
the [`mixture`](@ref) of a synthesis, or a pair `label => distribution`, which puts it in the
legend.

Needs a Makie backend: `using CairoMakie` (or GLMakie, WGLMakie) first.

# Keywords

- `probs`: the probabilities of the regions to outline.
- `limits`: the range of each variable, `((low, high), (low, high))`. By default each runs from
  the 1st to the 99th percentile of the marginal distributions, the widest over all of them, and
  is widened where a region asked for goes beyond it, up to ten times as wide; a region that
  goes on beyond that is refused. `limits` must be given for distributions whose marginals the
  package does not know. A range given that cuts a region, or that holds less than its
  probability, is refused rather than drawn wrong.
- `npoints`: number of evenly spaced points in each direction at which the densities are
  evaluated. There are more where needed. In a default range that is widened, as many more as
  it is wider; where a region would cover fewer than 1000 cells, as many more as give it that
  many: up to 2000 in each direction, and a region that still has fewer is refused. And one on
  each side of every jump of a marginal (a tilt on percentiles, the end of a bounded support),
  so that no cell lies across one. A grid too coarse for a density is refused as well: one
  whose cells add up to more than the whole distribution, or to less than its range holds.
- `axis`, `figure`: keywords for Makie's `Axis` and `Figure`.
- Any other keyword goes to Makie's `contour!` and applies to every distribution.

# Examples

```julia
using CairoMakie, ScenarioSynthesis
baseline = GaussianCopulaDistribution([SkewT(2.4, 1.3, 0.0, 50.0), SkewT(2.0, 0.76, 0.0, 50.0)], 0.3)
plot_contours("Baseline" => baseline, "Recession" => location_shift(baseline, [-0.7, 1.9]))
```
"""
function plot_contours end

"""
    plot_contours!(ax, items...; probs = (0.5, 0.9), limits = nothing, npoints = 200, kwargs...)

Draw the outlines of the regions of highest density of joint distributions of two variables into
the Makie axis `ax`: see [`plot_contours`](@ref). Returns the plot objects, one for each
distribution. Give `limits` when the axis shows more than one call's worth of distributions, so
that all are evaluated on the same range.
"""
function plot_contours! end

# Points at which the density of `d` has, or may have, a jump: for a tilt, the points that cut
# the baseline into pieces. The ends of a bounded support are left to the grid: next to one the
# density can be unbounded, and a point that close would set the scale of the whole plot.
_jump_points(d) = Float64[]
_jump_points(d::Distributions.AbstractMixtureModel) =
    mapreduce(_jump_points, vcat, Distributions.components(d); init = Float64[])
_jump_points(d::PercentileTilt) = vcat(d.values, _jump_points(d.baseline))
_jump_points(d::ScoreTilt) = vcat(filter(isfinite, d.knots), _jump_points(d.baseline))
# Moved and scaled, as `location_shift` leaves anything but a skew-t: the jumps of the base, mapped.
_jump_points(d::Distributions.AffineDistribution) = Float64[_mapped_jump(d, v) for v in _jump_points(d.ρ)]

# The wrapper evaluates its base at (x − μ)/σ, which rounds, so the density can jump a number or
# two away from μ + σv. The point is moved to the nearest number whose two neighbours lie on the
# two sides of the jump, so that the step is drawn there.
function _mapped_jump(d::Distributions.AffineDistribution, v::Float64)
    # The side of the jump on which the base has its value at v itself.
    lv = logpdf(d.ρ, v)
    gap(l) = l == lv ? 0.0 : abs(l - lv)
    right = gap(logpdf(d.ρ, nextfloat(v))) < gap(logpdf(d.ρ, prevfloat(v)))
    # Whether the density at x is on the side that comes later, from left to right in x.
    function later(x)
        z = (x - d.μ) / d.σ
        past = right ? z >= v : z > v
        return d.σ > 0 ? past : !past
    end
    x = Float64(d.μ + d.σ * v)
    for _ in 1:64
        if later(x)
            later(prevfloat(x)) || return x
            x = prevfloat(x)
        else
            later(nextfloat(x)) && return x
            x = nextfloat(x)
        end
    end
    return Float64(d.μ + d.σ * v)
end
# Truncated: the jumps of the untruncated density between the bounds, and the bounds that lie
# inside its support, where the density is finite on both sides.
function _jump_points(d::Distributions.Truncated)
    lo, hi = Float64(minimum(d)), Float64(maximum(d))
    inner = filter(x -> lo < x < hi, _jump_points(d.untruncated))
    base = d.untruncated
    for bound in (d.lower, d.upper)
        bound !== nothing && minimum(base) < bound < maximum(base) && push!(inner, Float64(bound))
    end
    return inner
end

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

# A distribution of one variable as a univariate one: a multivariate type of length one, an
# `MvNormal` say, by its marginal, as `summary_table` takes it. Curves are drawn at numbers, at
# which a multivariate type cannot be evaluated: `plot_synthesis` of such a synthesis failed with
# a `MethodError`, and `plot_scenarios` refused one variable as not one or two.
function _univariate(d)
    d isa ContinuousUnivariateDistribution && return d
    m = _marginal(d, 1)
    m === nothing &&
        throw(ArgumentError("a $(nameof(typeof(d))) of one variable cannot be drawn: its marginal is not known to the package"))
    return m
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

# Ranges of the two variables of joint distributions: those given, or for each variable the
# widest 1st-to-99th percentile range of the marginals.
function _joint_limits(distributions, limits)
    all(d -> d isa ContinuousMultivariateDistribution && length(d) == 2, distributions) ||
        throw(ArgumentError("contours are for distributions of two variables"))
    if limits === nothing
        return ntuple(2) do k
            marginals = [_marginal(d, k) for d in distributions]
            any(isnothing, marginals) &&
                throw(ArgumentError("the marginals of one of the distributions are not known: give `limits = ((low, high), (low, high))`"))
            _plot_limits(marginals, nothing)
        end
    end
    (length(limits) == 2 && all(l -> length(l) == 2, limits)) ||
        throw(ArgumentError("`limits` must be ((low, high), (low, high)), a range for each variable; got $limits"))
    return (_plot_limits(ContinuousUnivariateDistribution[], limits[1]),
            _plot_limits(ContinuousUnivariateDistribution[], limits[2]))
end

# The density of a distribution of two variables at every pair of `xs` and `ys`.
function _density_grid(d, xs::Vector{Float64}, ys::Vector{Float64})
    _on_grid(d) && return exp.(_grid_logdensity(d, (xs, ys)))
    return [Float64(pdf(d, [x, y])) for x in xs, y in ys]
end

# The levels of the density whose upper sets hold the probabilities `probs` on the grid, the
# cells taken from the highest density down: the regions of highest density. `cell` is the area
# of every cell of an even grid, or a matrix of the areas of the cells (`_contour_grid`). A level
# is NaN when the grid holds less than its probability. Also returned: the probability the grid
# holds; the sides of the grid (first and last value of the first variable, then of the second)
# on which the density reaches the lowest level; and the number of cells above each level. On
# such a side the region goes on beyond the range; the mass it has there is missing from the
# sums, so the level comes out too low and the outline too wide.
function _grid_levels(density::AbstractMatrix{<:Real}, cell::Union{Real,AbstractMatrix{<:Real}}, probs)
    # With none, the levels were an empty vector of `Any`, which Makie refused with an error of
    # its own, about iso values.
    isempty(probs) && throw(ArgumentError("`probs` must hold at least one probability"))
    finite(v) = isfinite(v) ? Float64(v) : 0.0
    if cell isa Real
        values = sort!(finite.(vec(density)); rev = true)
        held = cumsum(values) .* cell
    else
        size(cell) == size(density) || throw(DimensionMismatch("one area for each cell of the grid"))
        sorted = sort!([(finite(v), Float64(a)) for (v, a) in zip(vec(density), vec(cell))]; by = first, rev = true)
        values = first.(sorted)
        held = cumsum([v * a for (v, a) in sorted])
    end
    found = map(collect(Float64, probs)) do p
        0 < p < 1 || throw(ArgumentError("`probs` must be strictly between 0 and 1; got $p"))
        searchsortedfirst(held, p)
    end
    levels = [i <= length(values) ? values[i] : NaN for i in found]
    cells = [i <= length(values) ? i : 0 for i in found]
    lowest = isempty(levels) ? Inf : minimum(levels)
    reaches(side) = !isnan(lowest) && any(v -> finite(v) >= lowest, side)
    n, m = size(density)
    cut = (reaches(view(density, 1, :)), reaches(view(density, n, :)),
           reaches(view(density, :, 1)), reaches(view(density, :, m)))
    return levels, held[end], cut, cells
end

# How far the sum of a grid may stray from the probability of its range: half a percent.
const _GRID_MASS_TOL = 0.005

# What the cells of a grid on `span` must hold of `d` if they resolve its density: at least
# P₁ + P₂ − 1 when the range of variable k holds Pₖ of its marginal (0 with the marginals not
# known), and at most all of it.
function _grid_mass_bounds(d, span)
    least = 1.0
    for k in 1:2
        m = _marginal(d, k)
        m === nothing && return 0.0
        least -= Float64(cdf(m, span[k][1])) + Float64(ccdf(m, span[k][2]))
    end
    return max(least, 0.0)
end

# Refuses a grid whose cells add up to more than the whole distribution, as they do over a peak
# narrower than a cell, or to less than its range holds for certain, as they do when the nodes
# miss such a peak: it does not resolve the density, and the levels from it would be wrong. Over
# a smooth density the sum is close on cells of any size; `_region_grid` sees to those.
function _check_resolution(held::Real, least::Real)
    percent(x) = round(100 * x; digits = 1)
    held > 1 + _GRID_MASS_TOL &&
        throw(ArgumentError("the grid of the plot is too coarse for a distribution: its cells add up to $(percent(held)) percent of it, more than all of it. Raise `npoints`, or give a narrower range in `limits`"))
    held < least - _GRID_MASS_TOL &&
        throw(ArgumentError("the grid of the plot is too coarse for a distribution: its cells add up to $(percent(held)) percent of it, and its range holds at least $(percent(least)) percent. Raise `npoints`, or give a narrower range in `limits`"))
    return nothing
end

# Refuses levels from a grid that does not resolve the density, or from a range that does not
# hold every region whole. The arguments are what `_grid_levels` returns, and `least` that of
# `_grid_mass_bounds`.
function _check_levels(levels, held::Real, cut, probs, least::Real)
    _check_resolution(held, least)
    for (p, level) in zip(probs, levels)
        isnan(level) &&
            throw(ArgumentError("the range of the plot holds $(round(100 * held; digits = 1)) percent of a distribution, less than the $(round(100 * p; digits = 1)) percent of a region asked for: widen `limits` or lower `probs`"))
    end
    any(cut) &&
        throw(ArgumentError("the region that holds $(round(100 * maximum(probs); digits = 1)) percent of a distribution reaches the edge of the range of the plot, which would cut it: widen `limits` or lower `probs`"))
    return nothing
end

# The same levels, checked.
function _region_levels(density::AbstractMatrix{<:Real}, cell, probs, least::Real = 0.0)
    levels, held, cut, _ = _grid_levels(density, cell, probs)
    _check_levels(levels, held, cut, probs, least)
    return levels
end

# The points of a grid on one variable, from `lo` to `hi`: `npoints` evenly spaced, and a point
# on each side of every point in the range where the marginal `m` jumps — a point that cuts a
# tilt into pieces, or an end of a bounded support, each once — a thousandth of a step away, so
# that no cell lies on both sides of a jump. At an end of the range only the point inside: a range
# from the end of a support has the density 0 at its first node, and that node stood for half a
# cell inside. (A number away, the normal score of a truncated marginal is not finite.) The
# density next to the point must be finite: next to one where it is unbounded (a gamma with shape
# below 1, at 0) a node would carry that value over a whole cell.
function _grid_axis(m, lo::Float64, hi::Float64, npoints::Integer)
    xs = collect(range(lo, hi; length = npoints))
    m === nothing && return xs
    h = (hi - lo) / (npoints - 1)
    for x in unique!(vcat(_jump_points(m), Float64(minimum(m)), Float64(maximum(m))))
        lo <= x <= hi || continue
        below, above = min(prevfloat(x), x - h / 1000), max(nextfloat(x), x + h / 1000)
        left, right = Float64(pdf(m, below)), Float64(pdf(m, above))
        (left <= 2 * Float64(pdf(m, x - h / 2)) && right <= 2 * Float64(pdf(m, x + h / 2))) || continue
        lo <= below && push!(xs, below)
        above <= hi && push!(xs, above)
    end
    return unique!(sort!(xs))
end

# The length of the outcome each point of an axis stands for: from halfway to the point before
# it to halfway to the next, and half a step `h` beyond the ends. On the even part of the axis
# that is `h`; the two points next to a jump stand for its two sides.
function _axis_lengths(xs::Vector{Float64}, h::Float64)
    n = length(xs)
    return [(i == n ? xs[n] + h / 2 : (xs[i] + xs[i + 1]) / 2) - (i == 1 ? xs[1] - h / 2 : (xs[i - 1] + xs[i]) / 2)
            for i in 1:n]
end

# A grid on the two ranges with `npoints` evenly spaced points in each direction, and points on
# the two sides of every jump of a marginal (`_grid_axis`); the density on it; and the area of a
# cell: a number for an even grid, a matrix of the areas of the cells around each node when there
# are jumps. Without them, where an even grid puts a jump inside a cell the density at the node
# was taken for the whole cell: half a cell times the jump in each such cell, a level off by a
# percentage point for a tilt as strong as the credit crunch.
function _contour_grid(d, span, npoints::Integer)
    npoints >= 10 || throw(ArgumentError("`npoints` must be at least 10; got $npoints"))
    xs, ys = ntuple(k -> _grid_axis(_marginal(d, k), Float64(span[k][1]), Float64(span[k][2]), npoints), 2)
    length(xs) == length(ys) == npoints &&
        return xs, ys, _density_grid(d, xs, ys), (xs[2] - xs[1]) * (ys[2] - ys[1])
    h = ntuple(k -> (Float64(span[k][2]) - Float64(span[k][1])) / (npoints - 1), 2)
    return xs, ys, _density_grid(d, xs, ys), _axis_lengths(xs, h[1]) .* _axis_lengths(ys, h[2])'
end

# The most points in each direction that a contour plot takes by itself, to widen its range or to
# refine its grid. A copula of two skew-t marginals on 2000 × 2000 points, and its levels, take
# about 0.1 s; a mixture of six of them about 0.6 s.
const _MAX_POINTS = 2000

# The fewest cells a region of highest density is drawn from. On about 600 bivariate normals of
# every shape, cell size and probability, regions on 1000 cells or more held their probability to
# 0.22 percentage points, those on 100 to 300 cells to 1, and those on fewer than 30 were off by
# up to 58. (Half of a normal drawn next to one fifty times wider, on the range of the wider, had
# 3 cells, and its outline held 58 percent.)
const _REGION_CELLS = 1000

# The grid of `d` on `span` with `npoints` points in each direction, and with more where a region
# asked for has fewer than `_REGION_CELLS` cells: about as many more as give it that many, up to
# `_MAX_POINTS`. Returned: the grid, the density on it, the area of a cell, and what
# `_grid_levels` returns.
function _region_grid(d, span, probs, npoints::Integer)
    n = npoints
    while true
        xs, ys, density, cell = _contour_grid(d, span, n)
        levels, held, cut, cells = _grid_levels(density, cell, probs)
        fewest = isempty(cells) ? _REGION_CELLS : minimum(cells)
        (fewest >= _REGION_CELLS || n >= _MAX_POINTS || any(isnan, levels)) &&
            return xs, ys, density, cell, levels, held, cut, cells
        n = min(_MAX_POINTS, 1 + ceil(Int, 1.1 * (n - 1) * sqrt(_REGION_CELLS / max(fewest, 1))))
    end
end

# The grid, the density on it and the levels to draw, lowest first; refused when they would be
# wrong (`_check_levels`), or when a region has fewer than `_REGION_CELLS` cells on the finest
# grid the plot takes by itself.
function _contour_data(d, span, probs, npoints::Integer)
    xs, ys, density, _, levels, held, cut, cells = _region_grid(d, span, probs, npoints)
    _check_levels(levels, held, cut, probs, _grid_mass_bounds(d, span))
    for (p, k) in zip(probs, cells)
        k < _REGION_CELLS &&
            throw(ArgumentError("the grid of the plot is too coarse for a distribution: the region that holds $(round(100 * p; digits = 1)) percent of it covers $k cells of $(length(xs)) × $(length(ys)) points, too few for its outline. Give a narrower range in `limits`, or draw it apart from wider distributions"))
    end
    return xs, ys, density, sort!(unique(levels))
end

# How many times its default width the range of a variable may grow to hold the regions: where
# the default 200 points become 1991, just under `_MAX_POINTS`. A cap at 4 refused regions of
# 99.9 percent for 2.5 and 3 degrees of freedom, which need 5 to 9.5 times the width.
const _WIDEN_MAX = 10

# The default range of a contour plot, widened until it holds every region asked for of each
# of `distributions`, and the number of points in each direction that keeps the cells of the
# default range with `npoints` points, up to `_MAX_POINTS`: the levels of a heavy-tailed density
# on larger cells were wrong. Each side that cuts a region moves out by a quarter of the range of
# its variable, and every side moves when the range holds less than a region's probability. The
# range of a variable grows to `_WIDEN_MAX` times its default width at most; a region that goes
# on beyond is refused, and so is a grid that does not resolve a density.
function _widen_to_regions(distributions, span, probs, npoints::Integer)
    default = map(s -> s[2] - s[1], span)
    n = npoints
    for _ in 1:64
        cut = (false, false, false, false)
        for d in distributions
            _, _, _, _, levels, held, sides, _ = _region_grid(d, span, probs, n)
            _check_resolution(held, _grid_mass_bounds(d, span))
            cut = cut .| (any(isnan, levels) ? (true, true, true, true) : sides)
        end
        any(cut) || return span, n
        room = ntuple(k -> _WIDEN_MAX * default[k] - (span[k][2] - span[k][1]), 2)
        any(k -> (cut[2k - 1] || cut[2k]) && room[k] > 1e-9 * default[k], 1:2) || break
        span = ntuple(2) do k
            lo, hi = span[k]
            step = (hi - lo) / 4
            down, up = cut[2k - 1] ? step : 0.0, cut[2k] ? step : 0.0
            # The last step stops at the widest range.
            s = down + up > 0 ? clamp(room[k] / (down + up), 0.0, 1.0) : 0.0
            (lo - s * down, hi + s * up)
        end
        wider = maximum(k -> (span[k][2] - span[k][1]) / default[k], 1:2)
        n = max(npoints, min(_MAX_POINTS, 1 + ceil(Int, (npoints - 1) * wider - 1e-9)))
    end
    throw(ArgumentError("the region that holds $(round(100 * maximum(probs); digits = 1)) percent of a distribution reaches beyond a range $(_WIDEN_MAX) times as wide as the default one, from the 1st to the 99th percentile of each variable: give a range in `limits`, with `npoints` raised as much as the range is wider, or lower `probs`"))
end

# Ranges of a contour plot and the number of points in each direction: those given, or the
# default ranges widened to hold the regions, with the points that keep their cells.
function _contour_limits(distributions, limits, probs, npoints::Integer)
    span = _joint_limits(distributions, limits)
    return limits === nothing ? _widen_to_regions(distributions, span, probs, npoints) : (span, npoints)
end

# Name of a variable on an axis: the one given, or its number.
_variable_label(v::AbstractString) = all(isdigit, v) ? "Variable $v" : String(v)

_labelled_joint(item::Pair{<:Any,<:ContinuousMultivariateDistribution}) = (string(item.first), item.second)
_labelled_joint(d::ContinuousMultivariateDistribution) = (nothing, d)
_labelled_joint(x) = throw(ArgumentError(
    "expected a distribution of two variables or a pair `label => distribution`; got a $(typeof(x))"))

# An item of a plot: a distribution, with or without a label.
_labelled(item::Pair{<:Any,<:ContinuousUnivariateDistribution}) = (string(item.first), item.second)
_labelled(d::ContinuousUnivariateDistribution) = (nothing, d)
_labelled(x) = throw(ArgumentError(
    "expected a distribution or a pair `label => distribution`; got a $(typeof(x))"))

const _PLOT_FUNCTIONS = (plot_densities, plot_densities!, plot_cdfs, plot_cdfs!, plot_synthesis,
                         plot_scenarios, plot_contours, plot_contours!)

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
