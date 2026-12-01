"""
Plots for ScenarioSynthesis with Makie: the methods of `plot_densities`, `plot_cdfs`,
`plot_synthesis` and `plot_scenarios`, which are declared and documented in the package.
"""
module ScenarioSynthesisMakieExt

using Makie: Makie, Axis, Figure, Legend, axislegend, band!, lines!, linkxaxes!, xlims!, ylims!
using Printf: @sprintf
using ScenarioSynthesis: ScenarioSynthesis, ContinuousUnivariateDistribution, Scenario,
                         SynthesisResult, cdf, mixture, pdf, _as_density, _curve, _labelled,
                         _plot_limits

import ScenarioSynthesis: plot_cdfs, plot_cdfs!, plot_densities, plot_densities!, plot_scenarios,
                          plot_synthesis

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

function plot_synthesis(result::SynthesisResult; limits = nothing, npoints::Integer = 400,
                        figure = (;))
    baseline = result.densities[result.mode.baseline]
    mode = mixture(result; weights = :mode)
    mle = mixture(result; weights = :mle)
    lo, hi = _plot_limits([result.reference, baseline, mode], limits)

    fig = Figure(; size = (900, 420), figure...)
    panels = (Axis(fig[1, 1]; title = "Density", xlabel = "Outcome"),
              Axis(fig[1, 2]; title = "Cumulative probability", xlabel = "Outcome"))
    for (ax, f) in zip(panels, (pdf, cdf))
        curve!(d; kwargs...) = lines!(ax, _curve(f, d, lo, hi, npoints)...; linewidth = LINEWIDTH, kwargs...)
        curve!(result.reference; color = INK, linestyle = :dash, label = "Reference")
        curve!(baseline; color = BLUE, label = result.names[result.mode.baseline])
        curve!(mode; color = ORANGE, label = "Synthesis, posterior mode")
        # On top and dashed: where the two syntheses coincide, both colours show.
        curve!(mle; color = AQUA, linestyle = :dash, label = "Synthesis, maximum likelihood")
        xlims!(ax, lo, hi)
    end
    ylims!(panels[1]; low = 0)
    Legend(fig[2, 1:2], panels[1]; orientation = :horizontal, framevisible = false)
    return fig
end

function _scenario_panels(baseline_name, baseline, names, densities, headings; limits = nothing,
                          npoints::Integer = 400, ncols::Integer = 2, axis = (;), figure = (;))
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
        band!(ax, bx, zero(by), replace(by, NaN => 0.0); color = (BLUE, 0.1))
        lines!(ax, bx, by; color = BLUE, linewidth = LINEWIDTH, label = baseline_name)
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

function plot_scenarios(result::SynthesisResult; kwargs...)
    base = result.mode.baseline
    others = setdiff(eachindex(result.densities), base)
    headings = [@sprintf("weight %.2f", result.mode.weights[j]) for j in others]
    return _scenario_panels(result.names[base], result.densities[base], result.names[others],
                            result.densities[others], headings; kwargs...)
end

function plot_scenarios(baseline::ContinuousUnivariateDistribution, scenarios;
                        baseline_name::AbstractString = "Baseline", kwargs...)
    names = [s isa Scenario ? s.name : "Scenario $j" for (j, s) in enumerate(scenarios)]
    densities = ContinuousUnivariateDistribution[_as_density(baseline, s) for s in scenarios]
    return _scenario_panels(baseline_name, baseline, names, densities, fill("", length(names));
                            kwargs...)
end

end # module ScenarioSynthesisMakieExt
