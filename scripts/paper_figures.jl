# The figures of Adrian, Giannone, Luciani and West (2025), "Scenario Synthesis and Macroeconomic
# Risk", redrawn with the package from the published percentiles:
#
#   figure1   reference and baseline densities with the scenarios' point forecasts, December
#             2007 and December 2018;
#   figure2   four tilted scenario densities of December 2007 against the baseline;
#   figure3   the synthesis against the reference, density and cumulative distribution function,
#             December 2007 and December 2018 (one file for each date);
#   figure4   the same for December 2007 with scenarios tilted on three percentiles;
#   figure5   expected misclassification rate, effective sample size and the bound from the
#             Kullback-Leibler divergence for two unit-variance normals (Appendix A.3).
#
# The curves are exact densities; the paper draws histograms of its samples, and smooths the
# jumps of the tilted densities. Figure 1 lists the point forecasts under the densities instead
# of marking them on the baseline curve, where those of December 2007 overlap.
#
# Usage, from the root of the repository (the plotting packages are in the docs environment):
#
#   julia --project=docs scripts/paper_figures.jl                 # PNG files into ./figures
#   julia --project=docs scripts/paper_figures.jl out/dir pdf     # directory, format (png, pdf, svg)

using CairoMakie
using Distributions
using ScenarioSynthesis

const TB = ScenarioSynthesis.Tealbook

# Colours as in the package's own plots: reference in ink, baseline in blue, what is built from
# them in orange.
const INK = "#191919"
const GREY = "#666666"
const BLUE = "#257de0"
const ORANGE = "#f47230"

fitted_reference(targets) = fit_skewt(targets).distribution
fitted_baseline(data) = fit_skewt(data.baseline; fixed = (dof = 50,)).distribution

"""
    figure1()

Reference and baseline densities, with the point forecast of every alternative scenario listed
underneath on the same scale — those the paper leaves out as duplicates included, with a hollow
marker.
"""
function figure1()
    fig = Figure(; size = (1100, 700))
    limits = (-6.0, 8.0)
    for (column, (title, data)) in enumerate(("December 2007" => TB.dec2007, "December 2018" => TB.dec2018))
        baseline = fitted_baseline(data)
        top = Axis(fig[1, column]; title, ylabel = column == 1 ? "Density" : "")
        plot_densities!(top, fitted_reference(data.outlook_at_risk); limits, color = INK, linestyle = :dash)
        data.tealbook_risk === nothing ||
            plot_densities!(top, fitted_reference(data.tealbook_risk); limits, color = GREY, linestyle = :dashdot)
        plot_densities!(top, baseline; limits, color = BLUE)
        ylims!(top; low = 0)

        used = [s.name => s.spec.values[1] for s in data.scenarios]
        forecasts = [used; data.excluded]
        rows = length(forecasts):-1:1                                  # first scenario on top
        bottom = Axis(fig[2, column]; xlabel = "Real GDP growth, percent",
                      yticks = (rows, first.(forecasts)), ygridvisible = false)
        vlines!(bottom, median(baseline); color = BLUE, linewidth = 1)
        scatter!(bottom, last.(used), rows[1:length(used)]; color = ORANGE, markersize = 11)
        isempty(data.excluded) ||
            scatter!(bottom, last.(data.excluded), rows[(length(used) + 1):end]; color = :white,
                     strokecolor = ORANGE, strokewidth = 2, markersize = 11)
        ylims!(bottom, 0.4, length(forecasts) + 0.6)
        linkxaxes!(top, bottom)
        xlims!(bottom, limits...)
        hidexdecorations!(top; grid = false)
    end
    rowsize!(fig.layout, 2, Relative(0.34))
    Legend(fig[3, 1:2],
           [LineElement(; color = INK, linestyle = :dash, linewidth = 2),
            LineElement(; color = GREY, linestyle = :dashdot, linewidth = 2),
            LineElement(; color = BLUE, linewidth = 2),
            MarkerElement(; marker = :circle, color = ORANGE, markersize = 11),
            MarkerElement(; marker = :circle, color = :white, strokecolor = ORANGE, strokewidth = 2, markersize = 11)],
           ["Reference, Outlook-at-Risk", "Reference, Tealbook risk assessment (2018)",
            "Baseline, and its median below", "Scenario point forecast",
            "Scenario left out: same forecast as another"];
           orientation = :horizontal, nbanks = 2, framevisible = false)
    return fig
end

"""
    figure2()

Tilted densities of four scenarios of December 2007 over the baseline: two near it, one far in
its lower tail, and the backstop.
"""
function figure2()
    data = TB.dec2007
    baseline = fitted_baseline(data)
    wide = backstop(baseline, [scenario_density(baseline, s) for s in data.scenarios])
    chosen = [data.scenarios[[1, 2, 5]]; Scenario("Backstop", wide)]
    return plot_scenarios(baseline, chosen; limits = (-6, 8))
end

"The synthesis of a date against its Outlook-at-Risk reference; `band` tilts on three percentiles."
function synthesis(data; band::Bool = false)
    scenarios = band ? [Scenario(s.name; median = s.spec.values[1], band = (0.15, 0.85)) for s in data.scenarios] :
                       data.scenarios
    return synthesize(fitted_reference(data.outlook_at_risk), fitted_baseline(data), scenarios)
end

figure3(data) = plot_synthesis(synthesis(data); limits = (-6, 8))
figure4() = plot_synthesis(synthesis(TB.dec2007; band = true); limits = (-6, 8))

"""
    figure5()

Two unit-variance normals `a` apart: the expected misclassification rate and its lower bound
from the Kullback-Leibler divergence, against `a` and against the effective sample size.
"""
function figure5()
    as = range(0, 2; length = 81)
    rate = [emr(Normal(), Normal(a, 1)) for a in as]
    bound = @. 1 / (1 + exp(as^2 / 2))
    share = @. exp(-as^2)                                              # effective sample size

    fig = Figure(; size = (900, 400))
    left = Axis(fig[1, 1]; xlabel = "Distance between the means, a", ylabel = "Expected misclassification rate")
    right = Axis(fig[1, 2]; xlabel = "Effective sample size")
    for (ax, x) in ((left, as), (right, share))
        lines!(ax, x, rate; color = BLUE, linewidth = 2, label = "Expected misclassification rate")
        lines!(ax, x, bound; color = ORANGE, linewidth = 2, linestyle = :dash,
               label = "Lower bound from the Kullback-Leibler divergence")
    end
    xlims!(right, 0.4, 1)
    ylims!(right, 0.35, 0.505)
    Legend(fig[2, 1:2], left; orientation = :horizontal, framevisible = false)
    return fig
end

"All the figures, as `name => figure`."
figures() = ["figure1" => figure1(), "figure2" => figure2(),
             "figure3_dec2007" => figure3(TB.dec2007), "figure3_dec2018" => figure3(TB.dec2018),
             "figure4" => figure4(), "figure5" => figure5()]

function main(args = ARGS; io = stdout)
    directory = length(args) >= 1 ? args[1] : "figures"
    format = length(args) >= 2 ? args[2] : "png"
    mkpath(directory)
    for (name, fig) in figures()
        file = joinpath(directory, name * "." * format)
        save(file, fig)
        println(io, file)
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
