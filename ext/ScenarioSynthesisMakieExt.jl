"""
Plots for ScenarioSynthesis with Makie: the methods of `plot_densities`, `plot_cdfs`,
`plot_contours`, `plot_synthesis` and `plot_scenarios`, which are declared and documented in the
package.
"""
module ScenarioSynthesisMakieExt

using Makie: Makie, Axis, Figure, Legend, LineElement, axislegend, band!, colsize!, contour!,
             lines!, linkaxes!, linkxaxes!, Relative, xlims!, ylims!
using Printf: @sprintf
using ScenarioSynthesis: ScenarioSynthesis, ContinuousMultivariateDistribution,
                         ContinuousUnivariateDistribution, Scenario, SynthesisResult, cdf, mixture,
                         pdf, _as_density, _check_collection, _contour_data, _curve, _labelled,
                         _labelled_joint, _marginal, _plot_limits, _univariate, _variable_label,
                         _contour_limits, _widen_to_regions

import ScenarioSynthesis: plot_cdfs, plot_cdfs!, plot_contours, plot_contours!, plot_densities,
                          plot_densities!, plot_scenarios, plot_synthesis

# Colours by what a curve is, the same in every figure: the reference in ink, the baseline in
# blue, a constructed density (the synthesis, a scenario) in orange, its variant in aqua. The
# first three hues stay apart under the common colour-vision deficiencies; line styles and the
# legend carry the identity as well.
const INK = "#191919"
const BLUE = "#257de0"
const ORANGE = "#f47230"
const AQUA = "#00b894"
# For any number of curves, in this order.
const PALETTE = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
const LINEWIDTH = 2
# The reference, wherever it is drawn; and the density behind each scenario in its panel: the
# baseline, or the reference for a synthesis that has no baseline.
const REFERENCE_STYLE = (; color = INK, linestyle = :dash, label = "Reference")
const BASELINE_BEHIND = (; color = BLUE, linestyle = :solid)
const REFERENCE_BEHIND = (; color = INK, linestyle = :dash)

function _draw!(ax, f, items; limits = nothing, npoints::Integer = 400, kwargs...)
    isempty(items) && throw(ArgumentError("nothing to plot: give at least one distribution"))
    labelled = map(_labelled, collect(items))
    lo, hi = _plot_limits(last.(labelled), limits)
    return map(labelled) do (label, d)
        xs, ys = _curve(f, d, lo, hi, npoints)
        label === nothing ? lines!(ax, xs, ys; linewidth = LINEWIDTH, kwargs...) :
                            lines!(ax, xs, ys; linewidth = LINEWIDTH, label, kwargs...)
    end
end

plot_densities!(ax, items...; kwargs...) = _draw!(ax, pdf, items; kwargs...)
plot_cdfs!(ax, items...; kwargs...) = _draw!(ax, cdf, items; kwargs...)

function _figure(f, items, ylabel, legend_position; limits = nothing, axis = (;), figure = (;),
                 kwargs...)
    isempty(items) && throw(ArgumentError("nothing to plot: give at least one distribution"))
    span = _plot_limits(map(last ∘ _labelled, collect(items)), limits)
    fig = Figure(; figure...)
    ax = Axis(fig[1, 1]; xlabel = "Outcome", ylabel, palette = (color = PALETTE,), axis...)
    _draw!(ax, f, items; limits = span, kwargs...)
    xlims!(ax, span...)
    f === pdf && ylims!(ax; low = 0)
    any(item -> item isa Pair, items) &&
        axislegend(ax; position = legend_position, framevisible = false)
    return fig
end

plot_densities(items...; kwargs...) = _figure(pdf, items, "Density", :rt; kwargs...)
plot_cdfs(items...; kwargs...) = _figure(cdf, items, "Cumulative probability", :lt; kwargs...)

# The outlines of the regions of highest density of one distribution of two variables.
function _outline!(ax, d, span, probs, npoints::Integer; kwargs...)
    xs, ys, density, levels = _contour_data(d, span, probs, npoints)
    return contour!(ax, xs, ys, density; levels, linewidth = LINEWIDTH, kwargs...)
end

function plot_contours!(ax, items...; probs = (0.5, 0.9), limits = nothing,
                        npoints::Integer = 200, kwargs...)
    isempty(items) && throw(ArgumentError("nothing to plot: give at least one distribution"))
    labelled = map(_labelled_joint, collect(items))
    span, n = _contour_limits(last.(labelled), limits, probs, npoints)
    return map(enumerate(labelled)) do (i, (_, d))
        _outline!(ax, d, span, probs, n; color = PALETTE[mod1(i, length(PALETTE))], kwargs...)
    end
end

function plot_contours(items...; probs = (0.5, 0.9), limits = nothing, npoints::Integer = 200,
                       axis = (;), figure = (;), kwargs...)
    isempty(items) && throw(ArgumentError("nothing to plot: give at least one distribution"))
    labelled = map(_labelled_joint, collect(items))
    span, n = _contour_limits(last.(labelled), limits, probs, npoints)
    fig = Figure(; figure...)
    ax = Axis(fig[1, 1]; xlabel = "Variable 1", ylabel = "Variable 2", axis...)
    plots = plot_contours!(ax, items...; probs, limits = span, npoints = n, kwargs...)
    xlims!(ax, span[1]...)
    ylims!(ax, span[2]...)
    named = findall(item -> first(item) !== nothing, labelled)
    isempty(named) ||
        Legend(fig[1, 2], [LineElement(; color = plots[i].color, linewidth = LINEWIDTH) for i in named],
               [first(labelled[i]) for i in named]; framevisible = false)
    return fig
end

# A synthesis of several variables: the densities of each variable, and for two variables the
# joint densities by the outlines of their regions of highest density.
function _synthesis_joint(result::SynthesisResult; limits = nothing, npoints::Integer = 400,
                          probs = (0.5, 0.9), figure = (;))
    d = length(result.variables)
    mode = mixture(result; weights = :mode)
    mle = mixture(result; weights = :mle)
    # The reference, the baseline if the synthesis has one, and the two syntheses, each with its
    # style. The ranges and the joint panel take all but the last.
    based = result.has_baseline
    drawn = based ? [result.reference, result.densities[result.mode.baseline], mode, mle] :
                    [result.reference, mode, mle]
    syntheses = ((; color = ORANGE, label = "Synthesis, posterior mode"),
                 (; color = AQUA, linestyle = :dash, label = "Synthesis, maximum likelihood"))
    styles = based ? (REFERENCE_STYLE, (; color = BLUE, label = result.names[result.mode.baseline]), syntheses...) :
                     (REFERENCE_STYLE, syntheses...)
    outlined = length(drawn) - 1
    marginals = [[_marginal(x, k) for x in drawn] for k in 1:d]
    any(m -> any(isnothing, m), marginals) &&
        throw(ArgumentError("the marginals of these distributions are not known to the package: draw them with `plot_contours` and `limits`"))
    (limits === nothing || (length(limits) == d && all(l -> length(l) == 2, limits))) ||
        throw(ArgumentError("`limits` must have a range (low, high) for each of the $d variables; got $limits"))
    span = [_plot_limits(marginals[k][1:outlined], limits === nothing ? nothing : limits[k]) for k in 1:d]
    grid = max(10, npoints ÷ 2)
    # The default range holds the regions of highest density whole: widened where it cuts one,
    # with the points that keep its cells.
    if d == 2 && limits === nothing
        widened, grid = _widen_to_regions(drawn[1:outlined], (span[1], span[2]), probs, grid)
        span = collect(widened)
    end
    labels = _variable_label.(result.variables)

    joint = d == 2
    fig = Figure(; size = joint ? (1000, 560) : (380 * d, 400), figure...)
    panels = map(1:d) do k
        ax = joint ? Axis(fig[k, 2]; title = labels[k], ylabel = "Density") :
                     Axis(fig[1, k]; title = labels[k], ylabel = k == 1 ? "Density" : "")
        for (m, style) in zip(marginals[k], styles)
            lines!(ax, _curve(pdf, m, span[k]..., npoints)...; linewidth = LINEWIDTH, style...)
        end
        xlims!(ax, span[k]...)
        ylims!(ax; low = 0)
        ax
    end
    if joint
        ax = Axis(fig[1:2, 1]; title = "Joint density", xlabel = labels[1], ylabel = labels[2])
        for (x, style) in zip(drawn[1:outlined], styles[1:outlined])
            _outline!(ax, x, (span[1], span[2]), probs, grid; color = style.color,
                      linestyle = get(style, :linestyle, :solid))
        end
        xlims!(ax, span[1]...)
        ylims!(ax, span[2]...)
        colsize!(fig.layout, 1, Relative(0.55))
        Legend(fig[3, 1:2], panels[1]; orientation = :horizontal, framevisible = false)
    else
        Legend(fig[2, 1:d], panels[1]; orientation = :horizontal, framevisible = false)
    end
    return fig
end

function plot_synthesis(result::SynthesisResult; limits = nothing, npoints::Integer = 400,
                        figure = (;), probs = (0.5, 0.9))
    length(result.variables) == 1 ||
        return _synthesis_joint(result; limits, npoints, probs, figure)
    # One variable, possibly in a multivariate type: drawn by its marginal.
    reference = _univariate(result.reference)
    mode = _univariate(mixture(result; weights = :mode))
    mle = _univariate(mixture(result; weights = :mle))
    # The baseline, if the synthesis has one.
    based = result.has_baseline
    baseline = based ? _univariate(result.densities[result.mode.baseline]) : nothing
    lo, hi = _plot_limits(based ? [reference, baseline, mode] : [reference, mode], limits)

    fig = Figure(; size = (900, 420), figure...)
    panels = (Axis(fig[1, 1]; title = "Density", xlabel = "Outcome"),
              Axis(fig[1, 2]; title = "Cumulative probability", xlabel = "Outcome"))
    for (ax, f) in zip(panels, (pdf, cdf))
        curve!(d; kwargs...) = lines!(ax, _curve(f, d, lo, hi, npoints)...; linewidth = LINEWIDTH, kwargs...)
        curve!(reference; REFERENCE_STYLE...)
        based && curve!(baseline; color = BLUE, label = result.names[result.mode.baseline])
        curve!(mode; color = ORANGE, label = "Synthesis, posterior mode")
        # On top and dashed: where the two syntheses coincide, both colours show.
        curve!(mle; color = AQUA, linestyle = :dash, label = "Synthesis, maximum likelihood")
        xlims!(ax, lo, hi)
    end
    ylims!(panels[1]; low = 0)
    Legend(fig[2, 1:2], panels[1]; orientation = :horizontal, framevisible = false)
    return fig
end

# One panel for each scenario, over one density that is the same in all of them: the baseline,
# or the reference of a synthesis without a baseline, drawn in the style `behind`.
function _scenario_panels(baseline_name, baseline, names, densities, headings; limits = nothing,
                          npoints::Integer = 400, ncols::Integer = 2, axis = (;), figure = (;),
                          behind = BASELINE_BEHIND)
    isempty(densities) && throw(ArgumentError("no scenario to plot"))
    ncols >= 1 || throw(ArgumentError("`ncols` must be at least 1; got $ncols"))
    lo, hi = _plot_limits([baseline; densities], limits)
    columns = min(ncols, length(densities))
    rows = cld(length(densities), columns)
    bx, by = _curve(pdf, baseline, lo, hi, npoints)

    fig = Figure(; size = (420 * columns, 250 * rows + 60), figure...)
    panels = map(enumerate(densities)) do (j, d)
        row, column = fldmod1(j, columns)
        ax = Axis(fig[row, column]; title = names[j], subtitle = headings[j], titlealign = :left,
                  xlabel = j + columns > length(densities) ? "Outcome" : "", axis...)
        band!(ax, bx, zero(by), replace(by, NaN => 0.0); color = (behind.color, 0.1))
        lines!(ax, bx, by; behind..., linewidth = LINEWIDTH, label = baseline_name)
        lines!(ax, _curve(pdf, d, lo, hi, npoints)...; color = ORANGE, linewidth = LINEWIDTH,
               label = "Scenario")
        xlims!(ax, lo, hi)
        ylims!(ax; low = 0)
        ax
    end
    linkxaxes!(panels...)
    Legend(fig[rows + 1, 1:columns], panels[1]; orientation = :horizontal, framevisible = false)
    return fig
end

# The same for two variables: outlines of the regions of highest density.
function _scenario_panels(baseline_name, baseline::ContinuousMultivariateDistribution, names,
                          densities, headings; limits = nothing, npoints::Integer = 200,
                          probs = (0.5, 0.9), ncols::Integer = 2, axis = (;), figure = (;),
                          variables = ["1", "2"], behind = BASELINE_BEHIND)
    isempty(densities) && throw(ArgumentError("no scenario to plot"))
    ncols >= 1 || throw(ArgumentError("`ncols` must be at least 1; got $ncols"))
    length(baseline) == 2 ||
        throw(ArgumentError("scenarios of $(length(baseline)) variables cannot be drawn: panels are for one variable or two"))
    span, n = _contour_limits([baseline; densities], limits, probs, npoints)
    columns = min(ncols, length(densities))
    rows = cld(length(densities), columns)
    labels = _variable_label.(variables)

    fig = Figure(; size = (420 * columns, 330 * rows + 60), figure...)
    panels = map(enumerate(densities)) do (j, d)
        row, column = fldmod1(j, columns)
        ax = Axis(fig[row, column]; title = names[j], subtitle = headings[j], titlealign = :left,
                  xlabel = j + columns > length(densities) ? labels[1] : "",
                  ylabel = column == 1 ? labels[2] : "", axis...)
        _outline!(ax, baseline, span, probs, n; behind...)
        _outline!(ax, d, span, probs, n; color = ORANGE)
        xlims!(ax, span[1]...)
        ylims!(ax, span[2]...)
        ax
    end
    linkaxes!(panels...)
    Legend(fig[rows + 1, 1:columns],
           [LineElement(; behind..., linewidth = LINEWIDTH), LineElement(; color = ORANGE, linewidth = LINEWIDTH)],
           [baseline_name, "Scenario"]; orientation = :horizontal, framevisible = false)
    return fig
end

function plot_scenarios(result::SynthesisResult; kwargs...)
    one = length(result.variables) == 1
    # One variable, possibly in a multivariate type: drawn by its marginal.
    densities = one ? map(_univariate, result.densities) : result.densities
    extra = one ? (;) : (; variables = result.variables)
    weight(j) = @sprintf("weight %.2f", result.mode.weights[j])
    # Without a baseline every component is a scenario, and what the panels share is the
    # reference.
    if !result.has_baseline
        reference = one ? _univariate(result.reference) : result.reference
        return _scenario_panels("Reference", reference, result.names, densities,
                                weight.(eachindex(densities)); extra..., behind = REFERENCE_BEHIND, kwargs...)
    end
    base = result.mode.baseline
    others = setdiff(eachindex(result.densities), base)
    return _scenario_panels(result.names[base], densities[base], result.names[others],
                            densities[others], weight.(others); extra..., kwargs...)
end

function plot_scenarios(baseline::ContinuousMultivariateDistribution, scenarios;
                        baseline_name::AbstractString = "Baseline", kwargs...)
    _check_collection(scenarios, "plot_scenarios(baseline, scenarios)")
    names = [s isa Scenario ? s.name : "Scenario $j" for (j, s) in enumerate(scenarios)]
    densities = ContinuousMultivariateDistribution[_as_density(baseline, s) for s in scenarios]
    length(baseline) == 1 &&
        return _scenario_panels(baseline_name, _univariate(baseline), names,
                                ContinuousUnivariateDistribution[_univariate(d) for d in densities],
                                fill("", length(names)); kwargs...)
    return _scenario_panels(baseline_name, baseline, names, densities, fill("", length(names));
                            kwargs...)
end

function plot_scenarios(baseline::ContinuousUnivariateDistribution, scenarios;
                        baseline_name::AbstractString = "Baseline", kwargs...)
    _check_collection(scenarios, "plot_scenarios(baseline, scenarios)")
    names = [s isa Scenario ? s.name : "Scenario $j" for (j, s) in enumerate(scenarios)]
    densities = ContinuousUnivariateDistribution[_as_density(baseline, s) for s in scenarios]
    return _scenario_panels(baseline_name, baseline, names, densities, fill("", length(names));
                            kwargs...)
end

end # module ScenarioSynthesisMakieExt
